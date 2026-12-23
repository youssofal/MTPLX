"""Focused CPU, offline Metal compile, and Lead-only GPU parity tests for wide
shared Qwen4 kernels.

CPU-only tests run safely under ``MLX_DEFAULT_DEVICE=cpu`` without touching the
GPU or loading any model.  GPU parity tests are gated on ``mx.default_device()
== mx.gpu`` so Lead can run them during exclusive GPU verification.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
    mx.set_default_device(mx.cpu)

from mtplx.attention_context import attention_phase
from mtplx.backends.fences import M1_MAX_THREADS_PER_THREADGROUP
from mtplx.batching.qwen4_mtp_graph import _GraphCache
from mtplx.batching.qwen4_mtp_ir import reuse_recurrent_state
from mtplx.compile_state import compiled_step_body
from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR, StepIR
from mtplx.kernels import gdn_batched_commit, gdn_rows_fused, launch_cuts, qsa_pooled_row
from mtplx.models import qwen4_exp as q4
from tests.metal_source import module_source


_GPU_ONLY = pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Lead-only GPU parity test (skipped under MLX CPU mode)",
)

_YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16}


def _make_real_indexer(dtype=mx.bfloat16, *, rope=None, mrope: bool = True) -> q4.QSAIndexer:
    """Real QSAIndexer matching shipping Qwen4-35B / Flash-Next geometry."""

    rope_params = {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000,
        "rope_type": "default",
        **(rope or {}),
    }
    if mrope:
        rope_params["mrope_section"] = [11, 11, 10]
    args = q4.TextArgs.from_dict(
        {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 128,
            "layer_types": ["full_attention"] * 2,
            "rope_parameters": rope_params,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        }
    )
    built = q4.QSAIndexer(args)
    built.k_layernorm.weight = (
        1.0 + 0.1 * mx.random.normal((128,), key=mx.random.key(41))
    ).astype(dtype)
    mx.eval(built.parameters(), built._inv_freq)
    return built


def _compile_metal_offline(
    tmp_path: Path,
    source: str,
    *,
    std: str,
    label: str,
    include_dirs: tuple[str, ...] = (),
) -> None:
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        pytest.skip("xcrun not available for offline Metal compilation")
    src_file = tmp_path / f"{label}.metal"
    air_file = tmp_path / f"{label}.air"
    src_file.write_text(source)
    cmd = [xcrun, "-sdk", "macosx", "metal", f"-std={std}", "-c", str(src_file), "-o", str(air_file)]
    for inc in include_dirs:
        cmd.extend(["-I", inc])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Offline Metal compile failed ({label}):\n{proc.stderr}"


def _first_mismatch_slot(want: mx.array, got: mx.array) -> str:
    if want.dtype in (mx.bfloat16, mx.float16):
        w_bits = np.array(mx.view(want, mx.uint16))
        g_bits = np.array(mx.view(got, mx.uint16))
    elif want.dtype == mx.float32:
        w_bits = np.array(mx.view(want, mx.uint32))
        g_bits = np.array(mx.view(got, mx.uint32))
    else:
        w_bits = np.array(want)
        g_bits = np.array(got)
    diff = np.argwhere(w_bits != g_bits)
    if diff.size == 0:
        return "none"
    first = tuple(int(v) for v in diff[0])
    max_abs = float(np.max(np.abs(np.array(want.astype(mx.float32)) - np.array(got.astype(mx.float32)))))
    return f"first_idx={first} count={len(diff)} max_abs={max_abs:.3e}"


# ---------------------------------------------------------------------------
# QSA batched pooled-key row: CPU guards, wiring, and offline Metal compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("ratio", [2, 4, 8])
def test_qsa_pooled_row_batched_dispatch_geometry_and_serves_guards(
    batch: int, ratio: int
) -> None:
    geom = qsa_pooled_row.batched_dispatch_geometry(batch, 128, 32, ratio)
    assert geom["threads_per_tg"] == 32
    assert geom["threads_per_tg"] <= M1_MAX_THREADS_PER_THREADGROUP
    assert geom["grid"] == (32, batch, 1)
    assert geom["threadgroup"] == (32, 1, 1)
    assert geom["sram_bytes"] == 256
    assert geom["within_metal_grid_limit"] is True
    assert geom["m1_to_m5_safe"] is True
    assert geom["supported"] is True


def test_qsa_pooled_row_serves_batched_fail_closed_and_twin_contract() -> None:
    qsa_pooled_row.reset_for_tests()
    try:
        indexer = _make_real_indexer(mx.bfloat16, mrope=True)
        # Regression check for wideGpu01: real QSAIndexer builds a float32 twin cleanly.
        twin = qsa_pooled_row._float32_twin(indexer)
        assert twin.k_layernorm.weight.dtype == mx.float32
        assert callable(twin._extend_pooled_fixed)
        assert callable(twin._pooled_row_applies)

        raw = mx.zeros((4, 64, 128), dtype=mx.bfloat16)
        pooled = mx.zeros((4, 16, 128), dtype=mx.bfloat16)
        assert not qsa_pooled_row.serves_batched(indexer, pooled, raw)

        qsa_pooled_row._STATE.update(
            installed=True,
            geometry=qsa_pooled_row._geometry(indexer, mx.bfloat16),
            spelling=(0, 0),
            batched_installed=True,
            batched_spelling=(0, 0),
        )
        assert qsa_pooled_row.serves_batched(indexer, pooled, raw)
        assert not qsa_pooled_row.serves_batched(indexer, pooled[:2], raw)
        assert not qsa_pooled_row.serves_batched(indexer, pooled.astype(mx.float16), raw)
        assert not qsa_pooled_row.serves_batched(indexer, pooled, raw[:, :32, :])
        assert not qsa_pooled_row.serves_batched(indexer, pooled[0], raw[0])
        assert not qsa_pooled_row.serves_batched(
            indexer,
            mx.zeros((65, 1, 128), dtype=mx.bfloat16),
            mx.zeros((65, 4, 128), dtype=mx.bfloat16),
        )
        qsa_pooled_row._STATE["batched_installed"] = False
        assert not qsa_pooled_row.serves_batched(indexer, pooled, raw)
        assert qsa_pooled_row.serves(indexer, pooled[:1], raw[:1])
    finally:
        qsa_pooled_row.reset_for_tests()


@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("use_delta", [False, True])
def test_graph_cache_compiled_pool_cpu_portable_and_fused_wiring(
    monkeypatch, batch: int, use_delta: bool
) -> None:
    qsa_pooled_row.reset_for_tests()
    try:
        dtype = mx.bfloat16
        ratio, blocks, head_dim = 4, 16, 128
        indexer = _make_real_indexer(dtype, mrope=True)
        keys = mx.random.split(mx.random.key(700 + batch * 17 + int(use_delta)), 2)
        raw_keys = mx.random.normal((batch, blocks * ratio, head_dim), key=keys[0]).astype(dtype)
        pooled_init = mx.random.normal((batch, blocks, head_dim), key=keys[1]).astype(dtype)
        kv_dummy = mx.zeros((batch, 1, 1, head_dim), dtype=dtype)
        offsets = mx.array([(3 + 5 * b) % (blocks * ratio - ratio) for b in range(batch)], dtype=mx.int32)
        cursor = mx.zeros((batch, 4), dtype=mx.int32)
        cursor[:, 3] = mx.array([((b * 7) - 9) for b in range(batch)], dtype=mx.int32)
        delta = cursor[:, 3] if use_delta else None
        mx.eval(raw_keys, pooled_init, offsets, cursor)

        monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
        cache_ref = _GraphCache(
            (kv_dummy, kv_dummy, raw_keys, mx.array(pooled_init)),
            offsets,
            delta,
            blocks,
            ratio,
        )
        ref_out = cache_ref.compiled_pool(indexer, 4)
        mx.eval(ref_out)

        ref_bits = np.array(mx.view(ref_out, mx.uint16))
        init_bits = np.array(mx.view(pooled_init, mx.uint16))
        for b_idx, blk in enumerate(int(v) // ratio for v in offsets.tolist()):
            for other in range(blocks):
                if other != blk:
                    assert np.array_equal(ref_bits[b_idx, other], init_bits[b_idx, other])

        calls: list[dict] = []

        def _fake_pooled_row_batched(raw_in, blk_in, delta_in, gamma_in, freq_in, **kw):
            calls.append({"blk": blk_in, "delta": delta_in, "kw": kw})
            rows = mx.arange(batch, dtype=mx.int32)
            start = blk_in * kw["ratio"]
            gathered = raw_in[rows[:, None], start[:, None] + mx.arange(kw["ratio"], dtype=mx.int32)]
            avg = gathered.astype(mx.float32).mean(axis=1, keepdims=True).astype(gathered.dtype)
            pos = start + delta_in if delta_in is not None else start
            return q4._apply_partial_rope_batched(
                indexer.k_layernorm(avg), pos[:, None], freq_in, kw["amplitude"]
            )[:, 0, :]

        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        monkeypatch.setattr(qsa_pooled_row, "serves_batched", lambda *a, **k: True)
        monkeypatch.setattr(qsa_pooled_row, "pooled_row_batched", _fake_pooled_row_batched)

        cache_fused = _GraphCache(
            (kv_dummy, kv_dummy, raw_keys, mx.array(pooled_init)),
            offsets,
            delta,
            blocks,
            ratio,
        )
        got_out = cache_fused.compiled_pool(indexer, 4)
        mx.eval(got_out)
        assert len(calls) == 1
        assert (calls[0]["delta"] is not None) is use_delta
        assert "batched fixed bank" in qsa_pooled_row.engagement()["engaged"]
        assert np.array_equal(np.array(mx.view(got_out, mx.uint16)), ref_bits)

        cache_wide = _GraphCache(
            (kv_dummy, kv_dummy, raw_keys, mx.array(pooled_init)),
            offsets,
            delta,
            blocks,
            ratio,
        )
        wide_out = cache_wide.compiled_pool(indexer, ratio + 1)
        mx.eval(wide_out)
        assert len(calls) == 1
        assert np.array_equal(np.array(mx.view(wide_out, mx.uint16)), ref_bits)
    finally:
        qsa_pooled_row.reset_for_tests()


def test_offline_metal_compile_qsa_pooled_row_batched(tmp_path: Path) -> None:
    mlx_include = str(Path(mx.__file__).resolve().parent / "include")
    for t_name, std, pool_sum, pool_rot, pool_delta, pool_amp in (
        ("bfloat16_t", "metal3.1", 0, 0, 0, 0),
        ("bfloat16_t", "metal3.1", 0, 1, 1, 0),
        ("bfloat16_t", "metal3.1", 1, 2, 1, 1),
        ("half", "metal3.0", 0, 0, 0, 0),
        ("half", "metal3.0", 1, 1, 1, 1),
    ):
        params = [
            "const device T* raw [[buffer(0)]]",
            "const device int* block [[buffer(1)]]",
            "const device T* gamma [[buffer(2)]]",
            "const device float* inv_freq [[buffer(3)]]",
        ]
        idx = 4
        if pool_delta:
            params.append(f"const device int* delta [[buffer({idx})]]")
            idx += 1
        if pool_amp:
            params.append(f"const device float* amp [[buffer({idx})]]")
            idx += 1
        params.append(f"device T* row [[buffer({idx})]]")
        idx += 1
        for meta in (
            "const constant int* raw_shape",
            "const constant int64_t* raw_strides",
            "const constant int64_t* block_strides",
            "const constant int64_t* gamma_strides",
            "const constant int64_t* inv_freq_strides",
        ):
            params.append(f"{meta} [[buffer({idx})]]")
            idx += 1
        if pool_delta:
            params.append(f"const constant int64_t* delta_strides [[buffer({idx})]]")
            idx += 1
        params.append("uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]")
        params.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")

        utils_inc = '#include "mlx/backend/metal/kernels/utils.h"\n' if std == "metal3.1" else ""
        hdr = (
            "#include <metal_stdlib>\n"
            + utils_inc
            + "using namespace metal;\n"
            + f"using T = {t_name};\n"
            + "#define D 128u\n"
            + "#define HALF 32u\n"
            + "#define RATIO 4\n"
            + "#define MEAN_SCALE 0.25f\n"
            + "#define NORM_EPS 1e-6f\n"
            + f"#define POOL_AMP {pool_amp}\n"
            + f"#define POOL_DELTA {pool_delta}\n"
            + f"#define POOL_SUM {pool_sum}\n"
            + f"#define POOL_ROTATION {pool_rot}\n"
        )
        arguments = ",\n".join(params)
        full = f"{hdr}\nkernel void k_pool(\n{arguments}\n) {{\n{qsa_pooled_row._BATCHED_SOURCE}\n}}\n"
        _compile_metal_offline(
            tmp_path,
            full,
            std=std,
            label=f"qsa_pool_b_{t_name}_s{pool_sum}_o{pool_rot}_d{pool_delta}_a{pool_amp}",
            include_dirs=(mlx_include,),
        )


# ---------------------------------------------------------------------------
# QSA batched pooled-key row: Lead-only GPU Class A bit-exact parity
# ---------------------------------------------------------------------------


def _run_gpu_qsa_pooled_parity(dtype, batch: int, use_delta: bool, *, rope=None) -> None:
    qsa_pooled_row.reset_for_tests()
    try:
        indexer = _make_real_indexer(dtype, rope=rope, mrope=True)
        model = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))])
        rep = qsa_pooled_row.install(model, dtype=dtype)
        assert rep["installed"] is True, rep
        assert rep["batched_installed"] is True, rep
        assert rep["traces"] == 0, rep

        ratio, blocks, head_dim = 4, 32, 128
        keys = mx.random.split(mx.random.key(8800 + batch * 13 + int(use_delta) + int(rope is not None)), 2)
        raw_keys = (
            mx.random.normal((batch, blocks * ratio, head_dim), key=keys[0])
            * mx.exp(1.2 * mx.random.normal((batch, blocks * ratio, head_dim), key=keys[1]))
        ).astype(dtype)
        pooled_init = mx.zeros((batch, blocks, head_dim), dtype=dtype)
        kv_dummy = mx.zeros((batch, 1, 1, head_dim), dtype=dtype)
        offsets = mx.array([(b * 11 + 3) % (blocks * ratio - ratio) for b in range(batch)], dtype=mx.int32)
        cursor = mx.zeros((batch, 4), dtype=mx.int32)
        cursor[:, 3] = mx.array([b * 5 - 11 for b in range(batch)], dtype=mx.int32)
        delta = cursor[:, 3] if use_delta else None
        mx.eval(raw_keys, pooled_init, offsets, cursor)

        # Stock compiled reference (batched disabled).
        saved_flag = qsa_pooled_row._STATE["batched_installed"]
        qsa_pooled_row._STATE["batched_installed"] = False
        try:
            def run_stock(r_in, p_in, o_in, *opt_d):
                c_obj = _GraphCache((kv_dummy, kv_dummy, r_in, p_in), o_in, opt_d[0] if opt_d else None, blocks, ratio)
                return c_obj.compiled_pool(indexer, 4)

            with compiled_step_body():
                want = mx.compile(run_stock)(raw_keys, pooled_init, offsets, *((delta,) if use_delta else ()))
            mx.eval(want)
        finally:
            qsa_pooled_row._STATE["batched_installed"] = saved_flag
        assert "batched fixed bank" not in qsa_pooled_row.engagement()["engaged"]
        assert qsa_pooled_row.engagement()["traces"] == 0

        def run_fused(r_in, p_in, o_in, *opt_d):
            c_obj = _GraphCache((kv_dummy, kv_dummy, r_in, p_in), o_in, opt_d[0] if opt_d else None, blocks, ratio)
            return c_obj.compiled_pool(indexer, 4)

        with compiled_step_body():
            got = mx.compile(run_fused)(raw_keys, pooled_init, offsets, *((delta,) if use_delta else ()))
        mx.eval(got)

        eng = qsa_pooled_row.engagement()
        assert "batched fixed bank" in eng["engaged"], eng
        assert eng["traces"] >= 1, eng
        assert launch_cuts.bits_equal(want, got), (
            f"QSA batched pooled mismatch dtype={dtype} B={batch} delta={use_delta}: "
            f"{_first_mismatch_slot(want, got)}"
        )
    finally:
        qsa_pooled_row.reset_for_tests()


@_GPU_ONLY
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch", [1, 4, 8, 16])
@pytest.mark.parametrize("use_delta", [False, True])
def test_gpu_qsa_pooled_row_batched_bit_exact(dtype, batch: int, use_delta: bool) -> None:
    _run_gpu_qsa_pooled_parity(dtype, batch, use_delta)


@_GPU_ONLY
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gpu_qsa_pooled_row_batched_yarn_bit_exact(dtype) -> None:
    _run_gpu_qsa_pooled_parity(dtype, 4, True, rope=_YARN)


# ---------------------------------------------------------------------------
# GDN batched rows_fused: CPU live bounds, layout, slot-20 ABI, offline Metal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 20, 24, 25, 64])
@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8, 16])
@pytest.mark.parametrize("threads", [512, 256])
def test_gdn_rows_batched_live_bounds_m1_to_m5(
    hv: int, hk: int, batch: int, rows: int, threads: int
) -> None:
    assert threads <= M1_MAX_THREADS_PER_THREADGROUP
    assert gdn_rows_fused.threadgroup_memory_bytes(rows, 128) <= 32 * 1024
    expected = (2 <= rows <= 16) if batch == 1 else (2 <= batch <= 64 and 1 <= rows <= 4)
    assert gdn_rows_fused.batch_bounds_supported(batch, rows, hv, hk, 128, threads=threads) is expected


def test_gdn_rows_batched_live_bounds_rejects_invalid() -> None:
    assert gdn_rows_fused.MIN_ROWS == 2
    assert gdn_rows_fused.MAX_ROWS == 16
    assert gdn_rows_fused.MIN_BATCHED_ROWS == 1
    assert gdn_rows_fused.MAX_BATCHED_ROWS == 4
    assert gdn_rows_fused.MAX_BATCH == 64
    assert not gdn_rows_fused.batch_bounds_supported(0, 4, 32, 16, 128)
    assert gdn_rows_fused.batch_bounds_supported(25, 4, 32, 16, 128)
    assert gdn_rows_fused.batch_bounds_supported(64, 4, 32, 16, 128)
    assert not gdn_rows_fused.batch_bounds_supported(65, 4, 32, 16, 128)
    assert not gdn_rows_fused.batch_bounds_supported(4, 0, 32, 16, 128)
    assert not gdn_rows_fused.batch_bounds_supported(4, 5, 32, 16, 128)
    assert not gdn_rows_fused.batch_bounds_supported(4, 9, 32, 16, 128)
    assert not gdn_rows_fused.batch_bounds_supported(4, 17, 32, 16, 128)
    assert not gdn_rows_fused.batch_bounds_supported(4, 4, 32, 16, 64)
    assert not gdn_rows_fused.batch_bounds_supported(4, 4, 32, 16, 128, threads=1024)


@pytest.mark.parametrize("hv,c,v_dim", [(32, 8192, 4096), (48, 10240, 6144)])
@pytest.mark.parametrize("batch,rows", [(1, 4), (4, 3), (16, 4)])
def test_gdn_rows_zero_copy_strided_reshape_shipping_shapes(
    hv: int, c: int, v_dim: int, batch: int, rows: int
) -> None:
    wide_cols = c + v_dim + 2 * hv
    wide = mx.arange(batch * rows * wide_cols, dtype=mx.float32).reshape(batch, rows, wide_cols)
    mx.eval(wide)
    qkv, z, b, a = mx.split(wide, [c, c + v_dim, c + v_dim + hv], axis=-1)
    for part, width in ((qkv, c), (z, v_dim), (b, hv), (a, hv)):
        flat = part.reshape(batch * rows, width)
        mx.eval(flat)
        mv = memoryview(flat)
        assert mv.strides == (wide_cols * 4, 4)
        assert mv.c_contiguous is False
        assert np.array_equal(np.array(flat), np.array(part).reshape(batch * rows, width))


def _make_reuse_ir(batch: int, hv: int, kernel_name: str, out_slot: int) -> ProgramIR:
    dv, dk = 128, 128
    c = 2 * 16 * dk + hv * dv
    state_nbytes = batch * hv * dv * dk * 4
    meta_bytes = struct.pack("<9I", batch, 4, 16, hv, dk, dv, c, 3, 15)
    pre_meta = ArrayIR(
        buffer=1, offset=0, shape=(batch, hv, dv, dk),
        strides=(hv * dv * dk, dv * dk, dk, 1), dtype="float32",
        data_size=batch * hv * dv * dk, nbytes=state_nbytes, flags=3,
    )
    out_meta = ArrayIR(
        buffer=3, offset=0, shape=(batch, hv, dv, dk),
        strides=(hv * dv * dk, dv * dk, dk, 1), dtype="float32",
        data_size=batch * hv * dv * dk, nbytes=state_nbytes, flags=3,
    )
    writer = StepIR(
        kernel=0, kernel_name=kernel_name,
        dispatch=("threads", (512, 1, batch * hv), (512, 1, 1)),
        bindings=[(8, 1, 0, "r"), (out_slot, 2, 0, "w")], inline=[],
    )
    commit_bindings = [(j, 10 + j, 0, "r") for j in range(13)]
    commit_bindings[7] = (7, 1, 0, "r")
    commit_bindings[8] = (8, 2, 0, "r")
    commit_bindings[10] = (10, 4, 0, "r")
    commit_bindings[11] = (11, 5, 0, "w")
    commit_bindings[12] = (12, 3, 0, "w")
    commit_step = StepIR(
        kernel=1,
        kernel_name=f"custom_kernel_{gdn_batched_commit.COMMIT_KERNEL}__bfloat16_t_float_4",
        dispatch=("threads", (32, 128, batch * (hv + 1)), (32, 16, 1)),
        bindings=commit_bindings, inline=[],
    )
    return ProgramIR(
        name=f"test_gdn_reuse_b{batch}_s{out_slot}",
        inputs=[pre_meta], outputs=[out_meta],
        buffers=[
            BufferIR(id=1, role="input", index=0, nbytes=state_nbytes, clobbered=False),
            BufferIR(id=2, role="temp", index=-1, nbytes=state_nbytes),
            BufferIR(id=3, role="output", index=0, nbytes=state_nbytes),
            BufferIR(id=4, role="const", index=-1, nbytes=len(meta_bytes), data=meta_bytes),
            BufferIR(id=5, role="output", index=1, nbytes=batch * 3 * c * 2),
        ],
        steps=[writer, commit_step],
    )


@pytest.mark.parametrize("batch,hv", [(1, 48), (4, 32), (8, 32), (16, 48)])
def test_gdn_rows_slot20_abi_and_reuse_recurrent_state_batched(batch: int, hv: int) -> None:
    # Solo _SOURCE stays B==1 only; batched indexing lives only in _SOURCE_STOCK_CONV.
    # Both keep 12 inputs + 6 strides -> dstate_out at slot 20.
    for src in (gdn_rows_fused._SOURCE, gdn_rows_fused._SOURCE_STOCK_CONV):
        for ident in (
            "xnew_strides", "zrow_strides", "arow_strides",
            "brow_strides", "state_strides", "dstate_strides",
        ):
            assert ident in src
        assert "_shape" not in src
        assert "_ndim" not in src
    assert "bhv / (uint)HV" not in gdn_rows_fused._SOURCE
    assert "bhv / (uint)HV" in gdn_rows_fused._SOURCE_STOCK_CONV
    assert "bhv % (uint)HV" in gdn_rows_fused._SOURCE_STOCK_CONV
    assert not hasattr(gdn_rows_fused, "_sigmoid_op")
    assert "struct Sigmoid" not in module_source(gdn_rows_fused.__file__)

    # Inline-SiLU stock-conv (12 inputs -> dstate_out at slot 20) engages reuse.
    ir20 = _make_reuse_ir(
        batch, hv,
        f"custom_kernel_mtplx_gdn_rows_fused_sc_t512_hv{hv}_hk16_hd128__bfloat16_t_float_4",
        out_slot=20,
    )
    reuse_recurrent_state(ir20)
    # The state goes straight into an output buffer of its own; the unsettled copy and the old place are gone.
    assert {b.id for b in ir20.buffers} == {1, 4, 5, 6}
    assert (20, 6, 0, "w") in ir20.steps[0].bindings
    assert ir20.steps[1].bindings[8] == (8, 1, 0, "r")
    assert ir20.steps[1].barrier_before is True
    assert struct.unpack_from("<9I", next(b.data for b in ir20.buffers if b.id == 4))[8] == (15 | 16)

    # Fallback silu_table variant (13 inputs -> dstate_out at slot 21) safely skips slot-20 reuse.
    ir21 = _make_reuse_ir(
        batch, hv,
        f"custom_kernel_mtplx_gdn_rows_fused_sct_t512_hv{hv}_hk16_hd128__bfloat16_t_float_4",
        out_slot=21,
    )
    reuse_recurrent_state(ir21)
    assert {b.id for b in ir21.buffers} == {1, 2, 3, 4, 5}
    assert ir21.steps[1].barrier_before is False


def test_gdn_rows_forward_cpu_prefill_and_state_dtype_guards(monkeypatch) -> None:
    prev_device = mx.default_device()
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    try:
        dummy = SimpleNamespace(
            _mtplx_gdn_rows=frozenset({gdn_rows_fused.COMPILED, gdn_rows_fused.EAGER_VERIFY}),
            _mtplx_gdn_rows_batched=frozenset({gdn_rows_fused.COMPILED, gdn_rows_fused.EAGER_VERIFY}),
            num_v_heads=32, num_k_heads=16, head_v_dim=128, head_k_dim=128, conv_dim=8192,
            training=False,
            conv1d=SimpleNamespace(weight=mx.zeros((8192, 4, 1), dtype=mx.bfloat16), bias=None),
        )
        x = mx.zeros((4, 3, 2048), dtype=mx.bfloat16)
        qkv = mx.zeros((4, 3, 8192), dtype=mx.bfloat16)
        z = mx.zeros((4, 3, 4096), dtype=mx.bfloat16)
        a = mx.zeros((4, 3, 32), dtype=mx.bfloat16)
        b = mx.zeros((4, 3, 32), dtype=mx.bfloat16)

        mx.set_default_device(mx.cpu)
        with launch_cuts.traced_body():
            assert gdn_rows_fused.forward(dummy, x, qkv, z, a, b, None, None) is None

        mx.set_default_device(prev_device)
        with attention_phase("prefill"):
            assert gdn_rows_fused.forward(dummy, x, qkv, z, a, b, None, None) is None
        with launch_cuts.traced_body():
            assert gdn_rows_fused.forward(dummy, x[:1, :1, :], qkv[:1, :1, :], z[:1, :1, :], a[:1, :1, :], b[:1, :1, :], None, None) is None
            # Batched calls outside live B=2..16, S=1..4 decline cleanly.
            x_s5 = mx.zeros((4, 5, 2048), dtype=mx.bfloat16)
            assert gdn_rows_fused.forward(dummy, x_s5, mx.zeros((4, 5, 8192), dtype=mx.bfloat16), mx.zeros((4, 5, 4096), dtype=mx.bfloat16), mx.zeros((4, 5, 32), dtype=mx.bfloat16), mx.zeros((4, 5, 32), dtype=mx.bfloat16), None, None) is None
            x_b17 = mx.zeros((17, 4, 2048), dtype=mx.bfloat16)
            assert gdn_rows_fused.forward(dummy, x_b17, mx.zeros((17, 4, 8192), dtype=mx.bfloat16), mx.zeros((17, 4, 4096), dtype=mx.bfloat16), mx.zeros((17, 4, 32), dtype=mx.bfloat16), mx.zeros((17, 4, 32), dtype=mx.bfloat16), None, None) is None

        # Non-float32 delta state must decline cleanly and record a decline on GPU;
        # on genuine CPU-only, admission itself refuses cleanly.
        cache_bad_state = gdn_rows_fused._Cache(
            mx.zeros((4, 3, 8192), dtype=mx.bfloat16),
            mx.zeros((4, 32, 128, 128), dtype=mx.bfloat16),
        )
        if launch_cuts.on_gpu():
            assert launch_cuts.serves(gdn_rows_fused.CUT) is True, launch_cuts.report()[
                gdn_rows_fused.CUT
            ]["off_reason"]
            monkeypatch.setenv(launch_cuts.ENV, f"a,-{gdn_rows_fused.CUT}")
            with launch_cuts.traced_body():
                assert gdn_rows_fused.forward(dummy, x, qkv, z, a, b, None, cache_bad_state) is None
            assert launch_cuts.report()[gdn_rows_fused.CUT]["declined"].get("the delta state is not float32", 0) == 0

            monkeypatch.delenv(launch_cuts.ENV, raising=False)
            with launch_cuts.traced_body():
                assert gdn_rows_fused.forward(dummy, x, qkv, z, a, b, None, cache_bad_state) is None
            assert launch_cuts.report()[gdn_rows_fused.CUT]["declined"].get("the delta state is not float32", 0) >= 1
        else:
            assert launch_cuts.serves(gdn_rows_fused.CUT) is False
            with launch_cuts.traced_body():
                assert gdn_rows_fused.forward(dummy, x, qkv, z, a, b, None, cache_bad_state) is None
            assert launch_cuts.report()[gdn_rows_fused.CUT]["declined"].get("the delta state is not float32", 0) == 0

        # Direct rows_step enforces stock_conv=True and live B=2..64, S=1..4 for B > 1.
        conv_w = mx.zeros((8192, 4), dtype=mx.bfloat16)
        a_log = mx.zeros((32,), dtype=mx.float32)
        dt_bias = mx.zeros((32,), dtype=mx.bfloat16)
        norm_w = mx.ones((128,), dtype=mx.bfloat16)
        with pytest.raises(ValueError, match="stock_conv=True"):
            gdn_rows_fused.rows_step(
                qkv, z, a, b,
                mx.zeros((4, 3, 8192), dtype=mx.bfloat16), conv_w, a_log, dt_bias,
                mx.zeros((4, 32, 128, 128), dtype=mx.float32), norm_w,
                eps=1e-6, context=gdn_rows_fused.COMPILED, threads=512, stock_conv=False,
            )
        for bad_b, bad_s in ((4, 5), (65, 4)):
            with pytest.raises(ValueError, match="unsupported batched gdn_rows shape"):
                gdn_rows_fused.rows_step(
                    mx.zeros((bad_b, bad_s, 8192), dtype=mx.bfloat16),
                    mx.zeros((bad_b, bad_s, 4096), dtype=mx.bfloat16),
                    mx.zeros((bad_b, bad_s, 32), dtype=mx.bfloat16),
                    mx.zeros((bad_b, bad_s, 32), dtype=mx.bfloat16),
                    mx.zeros((bad_b, 3, 8192), dtype=mx.bfloat16), conv_w, a_log, dt_bias,
                    mx.zeros((bad_b, 32, 128, 128), dtype=mx.float32), norm_w,
                    eps=1e-6, context=gdn_rows_fused.COMPILED, threads=512, stock_conv=True,
                )
    finally:
        mx.set_default_device(prev_device)
        gdn_rows_fused.reset_for_tests()
        launch_cuts.reset_for_tests()


def test_gdn_rows_batched_probe_failure_and_exception_preserve_solo(monkeypatch) -> None:
    """A batched probe exception or mismatch must never disable the solo cut."""

    monkeypatch.setenv(launch_cuts.ENV, f"a,+{gdn_rows_fused.CUT}")
    if not launch_cuts.on_gpu():
        launch_cuts.reset_for_tests()
        gdn_rows_fused.reset_for_tests()
        try:
            assert launch_cuts.serves(gdn_rows_fused.CUT) is False
            assert gdn_rows_fused.engagement()["batched_proved"] is False
            assert gdn_rows_fused._PROBING[0] is False
        finally:
            gdn_rows_fused.reset_for_tests()
            launch_cuts.reset_for_tests()
        return

    for mode in ("raise", "mismatch"):
        launch_cuts.reset_for_tests()
        gdn_rows_fused.reset_for_tests()
        try:
            if mode == "raise":
                monkeypatch.setattr(
                    gdn_rows_fused, "_probe_batched",
                    lambda _dtypes: (_ for _ in ()).throw(RuntimeError("batched boom")),
                )
            else:
                monkeypatch.setattr(gdn_rows_fused, "_probe_batched", lambda _dtypes: "output differs")

            assert launch_cuts.serves(gdn_rows_fused.CUT) is True
            state = gdn_rows_fused.engagement()
            assert state["batched_proved"] is False
            assert state["batched_reason"] is not None
            assert ("batched boom" if mode == "raise" else "output differs") in state["batched_reason"]
            assert gdn_rows_fused._PROBING[0] is False
            declined = launch_cuts.report()[gdn_rows_fused.CUT]["declined"]
            assert any(k.startswith("batched_probe:") for k in declined), declined
        finally:
            gdn_rows_fused.reset_for_tests()
            launch_cuts.reset_for_tests()


def test_gdn_rows_install_skips_s9_and_isolates_batched_contexts(monkeypatch) -> None:
    """install() probes live B=2..16, S=1..4 only, never S=9 batched, with per-context isolation."""

    def _make_stub_layer() -> SimpleNamespace:
        return SimpleNamespace(
            conv1d=SimpleNamespace(weight=mx.zeros((1, 4, 1), dtype=mx.bfloat16)),
            A_log=mx.zeros((1,), dtype=mx.float32),
            dt_bias=mx.zeros((1,), dtype=mx.bfloat16),
        )

    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    try:
        if not launch_cuts.on_gpu():
            monkeypatch.setattr(gdn_rows_fused, "_gdn_modules", lambda _m: [_make_stub_layer()])
            rep_cpu = gdn_rows_fused.install(SimpleNamespace())
            assert rep_cpu["installed"] is False
            assert rep_cpu["bound"] == 0
            assert rep_cpu["batched_bound"] == 0
            assert launch_cuts.serves(gdn_rows_fused.CUT) is False
            assert launch_cuts.requested(gdn_rows_fused.CUT) is True
            monkeypatch.setenv(launch_cuts.ENV, f"a,-{gdn_rows_fused.CUT}")
            assert launch_cuts.requested(gdn_rows_fused.CUT) is False
            return

        with monkeypatch.context() as off_mp:
            off_mp.setenv(launch_cuts.ENV, f"a,-{gdn_rows_fused.CUT}")
            off_mp.setattr(gdn_rows_fused, "_gdn_modules", lambda _m: [_make_stub_layer()])
            rep_off = gdn_rows_fused.install(SimpleNamespace())
            assert rep_off["installed"] is False
            assert rep_off["bound"] == 0
            assert rep_off["batched_bound"] == 0

        assert launch_cuts.serves(gdn_rows_fused.CUT) is True, launch_cuts.report()[
            gdn_rows_fused.CUT
        ]["off_reason"]

        for scenario in ("all_ok", "eager_batched_fails", "batched_unproved"):
            gdn_rows_fused.reset_for_tests()
            layers = [_make_stub_layer(), _make_stub_layer()]
            layer_ids = {id(layer): idx for idx, layer in enumerate(layers)}
            probed: list[tuple[int, int, int, str]] = []
            gdn_rows_fused._STATE["batched_proved"] = scenario != "batched_unproved"
            gdn_rows_fused._STATE["batched_reason"] = None if scenario != "batched_unproved" else "probe failed"

            def _fake_layer_case(mod, rows, context, _seed, *, batch=1):
                idx = layer_ids[id(mod)]
                probed.append((idx, batch, rows, context))
                if scenario == "eager_batched_fails" and batch > 1 and context == gdn_rows_fused.EAGER_VERIFY:
                    return "output differs"
                return None

            with monkeypatch.context() as mp:
                mp.setattr(gdn_rows_fused, "_gdn_modules", lambda _m: layers)
                mp.setattr(gdn_rows_fused, "_static_reason", lambda _mod: None)
                mp.setattr(gdn_rows_fused, "_build_tables", lambda _dt: None)
                mp.setattr(gdn_rows_fused, "decay_check", lambda _a, _b: None)
                mp.setattr(gdn_rows_fused, "_layer_case", _fake_layer_case)
                rep = gdn_rows_fused.install(SimpleNamespace())

            # Batched never probes S > 4 (no wasted S=9 probe) and never creates shared max_s attr.
            batched_probes = [p for p in probed if p[1] > 1]
            assert all(r <= gdn_rows_fused.MAX_BATCHED_ROWS for _, _, r, _ in batched_probes), batched_probes
            assert all(not hasattr(layer, "_mtplx_gdn_rows_batched_max_s") for layer in layers)
            assert rep["bound"] == 2
            assert all(layer._mtplx_gdn_rows == frozenset(gdn_rows_fused.CONTEXTS) for layer in layers)

            if scenario == "all_ok":
                assert rep["batched_bound"] == 2
                assert all(layer._mtplx_gdn_rows_batched == frozenset(gdn_rows_fused.CONTEXTS) for layer in layers)
                assert {(b, r) for idx, b, r, _ in batched_probes if idx == 0} == {(4, 4), (2, 1)}
                assert {(b, r) for idx, b, r, _ in batched_probes if idx == 1} == {(4, 4)}
            elif scenario == "eager_batched_fails":
                assert rep["batched_bound"] == 2
                assert all(layer._mtplx_gdn_rows_batched == frozenset({gdn_rows_fused.COMPILED}) for layer in layers)
                # Layer 1 skips EAGER_VERIFY batched once layer 0 failed it.
                assert not any(idx == 1 and ctx == gdn_rows_fused.EAGER_VERIFY for idx, _, _, ctx in batched_probes)
            else:
                assert rep["batched_bound"] == 0
                assert batched_probes == []
                assert all(layer._mtplx_gdn_rows_batched is None for layer in layers)
    finally:
        gdn_rows_fused.reset_for_tests()
        launch_cuts.reset_for_tests()


def test_gdn_rows_inline_silu_fallback_declines_and_keeps_slot21(monkeypatch) -> None:
    """When silu_check fails or raises, inline SiLU fails closed to silu_table (slot 21)."""

    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    try:
        monkeypatch.setattr(
            gdn_rows_fused, "silu_check",
            lambda _dt, _ctx=gdn_rows_fused.COMPILED: (_ for _ in ()).throw(RuntimeError("silu boom")),
        )
        assert gdn_rows_fused._probe_inline_silu(mx.bfloat16, gdn_rows_fused.COMPILED) is False
        declined = launch_cuts.report()[gdn_rows_fused.CUT]["declined"]
        if launch_cuts.on_gpu():
            assert any(k.startswith("inline_silu_fallback:") for k in declined), declined
        else:
            assert declined == {}

        captured: list[dict] = []
        monkeypatch.setattr(
            mx.fast, "metal_kernel",
            lambda **kw: captured.append(kw) or kw,
        )
        gdn_rows_fused._kernel_stock_conv.cache_clear()
        try:
            gdn_rows_fused._kernel_stock_conv(1e-6, 512, 32, 16, 128, inline_silu=True)
            gdn_rows_fused._kernel_stock_conv(1e-6, 512, 32, 16, 128, inline_silu=False)
        finally:
            gdn_rows_fused._kernel_stock_conv.cache_clear()
        assert len(captured) == 2
        assert captured[0]["name"].startswith("mtplx_gdn_rows_fused_sc_")
        assert len(captured[0]["input_names"]) == 12
        assert "silu_table" not in captured[0]["input_names"]
        assert captured[1]["name"].startswith("mtplx_gdn_rows_fused_sct_")
        assert len(captured[1]["input_names"]) == 13
        assert captured[1]["input_names"][-1] == "silu_table"
    finally:
        gdn_rows_fused.reset_for_tests()
        launch_cuts.reset_for_tests()


def test_offline_metal_compile_batched_gdn_rows_and_stock_conv(tmp_path: Path) -> None:
    ops, why = gdn_rows_fused._library_ops()
    assert ops is not None, why
    mlx_include = str(Path(mx.__file__).resolve().parent / "include")

    base_sig = (
        "const device T* xnew [[buffer(0)]],\n"
        "const device T* zrow [[buffer(1)]],\n"
        "const device T* arow [[buffer(2)]],\n"
        "const device T* brow [[buffer(3)]],\n"
        "const device T* state [[buffer(4)]],\n"
        "const device T* cw [[buffer(5)]],\n"
        "const device float* A_log [[buffer(6)]],\n"
        "const device T* dt_bias [[buffer(7)]],\n"
        "const device StT* dstate [[buffer(8)]],\n"
        "const device T* norm_w [[buffer(9)]],\n"
        "const device T* beta_table [[buffer(10)]],\n"
        "const device float* gate_table [[buffer(11)]],\n"
    )
    out_and_strides = (
        "const constant int64_t* xnew_strides [[buffer({b0})]],\n"
        "const constant int64_t* zrow_strides [[buffer({b1})]],\n"
        "const constant int64_t* arow_strides [[buffer({b2})]],\n"
        "const constant int64_t* brow_strides [[buffer({b3})]],\n"
        "const constant int64_t* state_strides [[buffer({b4})]],\n"
        "const constant int64_t* dstate_strides [[buffer({b5})]],\n"
        "device T* y [[buffer({b6})]],\n"
        "device T* state_out [[buffer({b7})]],\n"
        "device StT* dstate_out [[buffer({b8})]],\n"
        "device T* q_out [[buffer({b9})]],\n"
        "device T* k_out [[buffer({b10})]],\n"
        "device T* v_out [[buffer({b11})]],\n"
        "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
    )
    sig_12 = base_sig + out_and_strides.format(**{f"b{i}": 12 + i for i in range(12)})
    sig_13 = (
        base_sig
        + "const device T* silu_table [[buffer(12)]],\n"
        + out_and_strides.format(**{f"b{i}": 13 + i for i in range(12)})
    )

    # 1. _SOURCE_STOCK_CONV with independent inline SiLU (USE_INLINE_SILU=1, 12 inputs -> slot 20).
    for t_name, hv, hk, threads, rows in (
        ("bfloat16_t", 32, 16, 512, 1),
        ("bfloat16_t", 32, 16, 512, 4),
        ("bfloat16_t", 48, 16, 512, 4),
        ("half", 32, 16, 256, 1),
        ("half", 32, 16, 512, 4),
        ("half", 48, 16, 256, 16),
    ):
        qk = hk * 128
        c = 2 * qk + hv * 128
        hdr = (
            "#include <metal_stdlib>\n"
            '#include "mlx/backend/metal/kernels/utils.h"\n'
            "using namespace metal;\n"
            + ops + gdn_rows_fused._SILU_OP + gdn_rows_fused._DECAY
            + "#define USE_INLINE_SILU 1\n"
            + f"using T = {t_name};\nusing StT = float;\n"
            + f"constant constexpr int S = {rows};\n"
            + "constant constexpr float NORM_EPS = 1.0e-6f;\n"
            + f"constant constexpr int THREADS = {threads};\n"
            + f"constant constexpr int C = {c};\n"
            + f"constant constexpr int QK = {qk};\n"
            + "constant constexpr int HD = 128;\n"
            + f"constant constexpr int HV = {hv};\n"
            + f"constant constexpr int HV_PER_HK = {hv // hk};\n"
        )
        _compile_metal_offline(
            tmp_path,
            f"{hdr}\nkernel void k_sc(\n{sig_12}\n) {{\n{gdn_rows_fused._SOURCE_STOCK_CONV}\n}}\n",
            std="metal3.1",
            label=f"gdn_sc_inline_{t_name}_hv{hv}_t{threads}_s{rows}",
            include_dirs=(mlx_include,),
        )

    # 2. _SOURCE_STOCK_CONV fallback with USE_INLINE_SILU=0 (13 inputs -> silu_table).
    for t_name, hv, threads, rows in (("bfloat16_t", 32, 512, 9), ("half", 48, 256, 16)):
        qk, c = 16 * 128, 2 * 16 * 128 + hv * 128
        hdr = (
            "#include <metal_stdlib>\n"
            '#include "mlx/backend/metal/kernels/utils.h"\n'
            "using namespace metal;\n"
            + ops + gdn_rows_fused._DECAY
            + "#define USE_INLINE_SILU 0\n"
            + f"using T = {t_name};\nusing StT = float;\n"
            + f"constant constexpr int S = {rows};\n"
            + "constant constexpr float NORM_EPS = 1.0e-6f;\n"
            + f"constant constexpr int THREADS = {threads};\n"
            + f"constant constexpr int C = {c};\n"
            + f"constant constexpr int QK = {qk};\n"
            + "constant constexpr int HD = 128;\n"
            + f"constant constexpr int HV = {hv};\n"
            + f"constant constexpr int HV_PER_HK = {hv // 16};\n"
        )
        _compile_metal_offline(
            tmp_path,
            f"{hdr}\nkernel void k_sct(\n{sig_13}\n) {{\n{gdn_rows_fused._SOURCE_STOCK_CONV}\n}}\n",
            std="metal3.1",
            label=f"gdn_sct_{t_name}_hv{hv}_t{threads}_s{rows}",
            include_dirs=(mlx_include,),
        )

    # 3. Standalone independent inline SiLU check kernel (Metal 3.1 bf16/fp16 + pure Metal 3.0 fp16).
    for t_name, std, use_utils in (
        ("bfloat16_t", "metal3.1", True),
        ("half", "metal3.1", True),
        ("half", "metal3.0", False),
    ):
        utils_inc = '#include "mlx/backend/metal/kernels/utils.h"\n' if use_utils else ""
        silu_src = (
            "#include <metal_stdlib>\n"
            + utils_inc
            + "using namespace metal;\n"
            + gdn_rows_fused._SILU_OP
            + f"using T = {t_name};\n"
            + "kernel void k_silu(const device T* values [[buffer(0)]], device T* out [[buffer(1)]], "
            + f"uint3 thread_position_in_grid [[thread_position_in_grid]]) {{\n{gdn_rows_fused._SILU_SOURCE}\n}}\n"
        )
        _compile_metal_offline(
            tmp_path,
            silu_src,
            std=std,
            label=f"gdn_silu_{t_name}_{std.replace('.', '_')}",
            include_dirs=(mlx_include,) if use_utils else (),
        )


# ---------------------------------------------------------------------------
# GDN batched rows_fused: Lead-only GPU Class A bit-exact parity
# ---------------------------------------------------------------------------


def _make_shipping_gdn_layer(
    hidden_size: int,
    hv: int,
    hk: int,
    hd: int,
    dtype,
    a_log_dtype,
    *,
    seed: int = 41,
) -> q4.GatedDeltaNet:
    from mlx.utils import tree_map

    mx.random.seed(seed)
    args = q4.TextArgs(
        hidden_size=hidden_size,
        linear_num_value_heads=hv,
        linear_num_key_heads=hk,
        linear_key_head_dim=hd,
        linear_value_head_dim=hd,
    )
    layer = q4.GatedDeltaNet(args)
    layer.eval()
    layer.conv1d.weight = mx.random.normal(layer.conv1d.weight.shape) * 0.3
    layer.A_log = mx.random.normal(layer.A_log.shape)
    layer.dt_bias = mx.random.normal(layer.dt_bias.shape)
    layer.norm.weight = 1.0 + 0.2 * mx.random.normal(layer.norm.weight.shape)
    layer.update(tree_map(lambda p: p.astype(dtype), layer.parameters()))
    layer.A_log = layer.A_log.astype(a_log_dtype)
    qk = hk * hd
    v_dim = hv * hd
    c = 2 * qk + v_dim
    weight = mx.concatenate(
        [getattr(layer, name).weight for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")],
        axis=0,
    ).astype(mx.float32)
    packed, scales, biases = mx.quantize(weight, group_size=32, bits=4)
    layer.in_proj_fused = q4._FusedGDNInProj(
        packed, scales.astype(dtype), biases.astype(dtype),
        32, 4, "affine", [c, c + v_dim, c + v_dim + hv],
    )
    mx.eval(layer.parameters())
    return layer


@_GPU_ONLY
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("context", [gdn_rows_fused.COMPILED, gdn_rows_fused.EAGER_VERIFY])
def test_gpu_gdn_rows_inline_silu_exhaustive_bit_exact(dtype, context: str) -> None:
    """Exhaustive 65,536-input Class A check keeping 12-input slot-20 ABI."""

    why = gdn_rows_fused.silu_check(dtype, context)
    assert why is None, why


@_GPU_ONLY
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "hv,hk,a_log_mode,batch,rows,context",
    [
        (32, 16, "float32", 2, 1, gdn_rows_fused.EAGER_VERIFY),
        (32, 16, "float32", 4, 4, gdn_rows_fused.COMPILED),
        (32, 16, "float32", 16, 4, gdn_rows_fused.COMPILED),
        (48, 16, "elem", 2, 1, gdn_rows_fused.EAGER_VERIFY),
        (48, 16, "elem", 4, 3, gdn_rows_fused.COMPILED),
        (48, 16, "elem", 8, 4, gdn_rows_fused.COMPILED),
    ],
)
def test_gpu_gdn_rows_batched_kernel_vs_stock_batched_bit_exact(
    dtype, hv: int, hk: int, a_log_mode: str, batch: int, rows: int, context: str
) -> None:
    """Compare batched rows_step(stock_conv=True) bit-for-bit against stock_batched_rows."""

    hd = 128
    _hv, _hk, _hd, _qk, v_dim, c = gdn_rows_fused._dims(hv, hk, hd)
    z_end = c + v_dim
    a_log_dt = mx.float32 if a_log_mode == "float32" else dtype
    gdn_rows_fused._build_tables(dtype)
    norm = q4.SigmoidRMSNormGated(hd)
    norm.weight = (1.0 + 0.15 * mx.random.normal((hd,), key=mx.random.key(99))).astype(dtype)
    mx.eval(norm.weight)

    slot_cases = [
        gdn_rows_fused._random_case(
            rows, dtype,
            20261213 + b_idx * 101 + rows * 17 + batch * 7 + hv,
            b_idx * rows * v_dim, a_log_dt, hv=hv, hk=hk, hd=hd,
        )
        for b_idx in range(batch)
    ]
    conv_w, A_log, dt_bias = slot_cases[0][2], slot_cases[0][3], slot_cases[0][4]
    wide_b = mx.stack([sc[0] for sc in slot_cases], axis=0)
    conv_b = mx.stack([sc[1] for sc in slot_cases], axis=0)
    delta_b = mx.stack([sc[5] for sc in slot_cases], axis=0)
    mx.eval(wide_b, conv_b, delta_b)

    def stock_batched(w_in, c_in, d_in):
        qkv, z, b_t, a_t = mx.split(w_in, [c, z_end, z_end + hv], axis=-1)
        return gdn_rows_fused.stock_batched_rows(
            qkv, z, a_t, b_t, c_in, conv_w, A_log, dt_bias, d_in, norm
        )

    def fused_batched(w_in, c_in, d_in):
        qkv, z, b_t, a_t = mx.split(w_in, [c, z_end, z_end + hv], axis=-1)
        return gdn_rows_fused.rows_step(
            qkv, z, a_t, b_t, c_in, conv_w, A_log, dt_bias, d_in,
            norm.weight, eps=float(norm.eps), context=context, stock_conv=True,
        )

    want_b = gdn_rows_fused._in_context(context, stock_batched, wide_b, conv_b, delta_b)
    got_b = gdn_rows_fused._in_context(context, fused_batched, wide_b, conv_b, delta_b)
    diff = gdn_rows_fused._first_difference(want_b, got_b)
    assert diff is None, (
        f"{diff} mismatch vs stock_batched_rows at hv={hv} B={batch} S={rows} "
        f"{dtype} A_log={a_log_dt} {context}"
    )


@_GPU_ONLY
@pytest.mark.parametrize(
    "label,hidden_size,hv,hk,a_log_mode",
    [
        ("qwen4_35b", 2048, 32, 16, "float32"),
        ("flash_next", 2560, 48, 16, "elem"),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("context", [gdn_rows_fused.COMPILED, gdn_rows_fused.EAGER_VERIFY])
def test_gpu_gdn_batched_layer_commit_and_fresh_prefix_bit_exact(
    monkeypatch, label: str, hidden_size: int, hv: int, hk: int, a_log_mode: str, dtype, context: str
) -> None:
    """Real batched GatedDeltaNet layer parity: base vs candidate, Metal commit, and fresh prefix."""

    monkeypatch.setenv(launch_cuts.ENV, f"a,+{gdn_rows_fused.CUT}")
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    launch_cuts.reset_for_tests()
    gdn_rows_fused.reset_for_tests()
    try:
        hd = 128
        a_log_dt = mx.float32 if a_log_mode == "float32" else dtype
        layer = _make_shipping_gdn_layer(hidden_size, hv, hk, hd, dtype, a_log_dt, seed=41 + hv)
        model = SimpleNamespace(named_modules=lambda: [("layer", layer)])
        rep = gdn_rows_fused.install(model)
        assert rep["batched_bound"] == 1, rep
        assert context in (getattr(layer, "_mtplx_gdn_rows_batched", None) or ()), rep

        batch, rows = 4, 4
        c = int(layer.conv_dim)
        keys = mx.random.split(mx.random.key(30001 + hv + (0 if dtype == mx.bfloat16 else 7)), 3)
        x = (mx.random.normal((batch, rows, hidden_size), key=keys[0]) * 0.5).astype(dtype)
        conv_pre = mx.random.normal((batch, 3, c), key=keys[1]).astype(dtype)
        ssm_pre = (mx.random.normal((batch, hv, hd, hd), key=keys[2]) * 0.3).astype(mx.float32)
        mx.eval(x, conv_pre, ssm_pre)

        def run_layer(x_in, c_in, s_in):
            cache = gdn_rows_fused._Cache(c_in, s_in)
            with q4.verify_capture_scope():
                out = layer(x_in, cache=cache)
            qkv_c, q_c, k_c, v_c, a_c, b_c = cache._mtplx_verify_rows
            return out, cache[0], cache[1], q_c, k_c, v_c, qkv_c, a_c, b_c

        # 1. Base multi-stream layer (gdn_rows_fused off) vs installed candidate on independent states.
        gdn_rows_fused._PROBING[0] = True
        try:
            base_res = gdn_rows_fused._in_context(
                context, run_layer, x, mx.array(conv_pre), mx.array(ssm_pre)
            )
        finally:
            gdn_rows_fused._PROBING[0] = False

        before_eng = launch_cuts.report()[gdn_rows_fused.CUT]["engaged"]
        cand_res = gdn_rows_fused._in_context(
            context, run_layer, x, mx.array(conv_pre), mx.array(ssm_pre)
        )
        assert launch_cuts.report()[gdn_rows_fused.CUT]["engaged"] > before_eng

        names = ("output", "conv_post", "ssm_post", "q_cap", "k_cap", "v_cap", "qkv_cap", "a_cap", "b_cap")
        for name, left, right in zip(names, base_res, cand_res):
            assert launch_cuts.bits_equal(left, right), (
                f"{label} {dtype} {context} {name} differs vs base batched layer: "
                f"{_first_mismatch_slot(left, right)}"
            )

        # 2. Feed each arm's own captures to production Metal gdn_batched_commit.
        keeps = mx.array([1, 2, 3, 4], dtype=mx.int32)
        conv_c_base, ssm_c_base = gdn_batched_commit.gdn_batched_commit(
            base_res[4], base_res[5], base_res[7], base_res[8],
            layer.A_log, layer.dt_bias, base_res[6],
            mx.array(conv_pre), mx.array(ssm_pre), keeps,
            conv_post=base_res[1], ssm_post=base_res[2], n_keep=3, force_kernel=True,
        )
        conv_c_cand, ssm_c_cand = gdn_batched_commit.gdn_batched_commit(
            cand_res[4], cand_res[5], cand_res[7], cand_res[8],
            layer.A_log, layer.dt_bias, cand_res[6],
            mx.array(conv_pre), mx.array(ssm_pre), keeps,
            conv_post=cand_res[1], ssm_post=cand_res[2], n_keep=3, force_kernel=True,
        )
        mx.eval(conv_c_base, ssm_c_base, conv_c_cand, ssm_c_cand)
        assert launch_cuts.bits_equal(conv_c_base, conv_c_cand), (
            f"{label} {dtype} {context} commit conv_c arm mismatch: "
            f"{_first_mismatch_slot(conv_c_base, conv_c_cand)}"
        )
        assert launch_cuts.bits_equal(ssm_c_base, ssm_c_cand), (
            f"{label} {dtype} {context} commit ssm_c arm mismatch: "
            f"{_first_mismatch_slot(ssm_c_base, ssm_c_cand)}"
        )

        # 3. Fresh same-layer prefix check for every slot (including all-kept slot 3, keep=4),
        # keeping full-width projection outputs fixed to isolate recurrence from GEMM/GEMV tiling.
        _qkv_e, z_full, _b_e, _a_e = layer.in_proj_fused(x)
        qkv_full, a_full, b_full = cand_res[6], cand_res[7], cand_res[8]
        mx.eval(qkv_full, z_full, b_full, a_full)
        real_in_proj = layer.in_proj_fused
        monkeypatch.setenv("MTPLX_FUSED_GDN_STEP", "0")
        monkeypatch.setenv("MTPLX_FUSED_GDN_CONVNORM", "0")
        monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "0")
        monkeypatch.setenv("MTPLX_FUSED_GDN_OUT", "0")
        try:
            proj_box: list[tuple[mx.array, ...] | None] = [None]
            layer.in_proj_fused = lambda _inp: proj_box[0]

            def run_fresh(x_in, c_in, s_in, qkv_in, z_in, b_in, a_in):
                proj_box[0] = (qkv_in, z_in, b_in, a_in)
                cache = gdn_rows_fused._Cache(c_in, s_in)
                _out = layer(x_in, cache=cache)
                return cache[0], cache[1]

            for slot_b, keep in enumerate((1, 2, 3, 4)):
                qkv_s = mx.contiguous(qkv_full[slot_b : slot_b + 1, :keep])
                z_s = mx.contiguous(z_full[slot_b : slot_b + 1, :keep])
                b_s = mx.contiguous(b_full[slot_b : slot_b + 1, :keep])
                a_s = mx.contiguous(a_full[slot_b : slot_b + 1, :keep])
                mx.eval(qkv_s, z_s, b_s, a_s)

                gdn_rows_fused._PROBING[0] = True
                try:
                    fresh_conv, fresh_ssm = gdn_rows_fused._in_context(
                        context,
                        run_fresh,
                        x[slot_b : slot_b + 1, :keep],
                        mx.array(conv_pre[slot_b : slot_b + 1]),
                        mx.array(ssm_pre[slot_b : slot_b + 1]),
                        qkv_s,
                        z_s,
                        b_s,
                        a_s,
                    )
                finally:
                    gdn_rows_fused._PROBING[0] = False

                assert launch_cuts.bits_equal(fresh_conv, conv_c_cand[slot_b : slot_b + 1]), (
                    f"{label} {dtype} {context} fresh-prefix conv mismatch at slot={slot_b} keep={keep}: "
                    f"{_first_mismatch_slot(fresh_conv, conv_c_cand[slot_b : slot_b + 1])}"
                )
                assert launch_cuts.bits_equal(fresh_ssm, ssm_c_cand[slot_b : slot_b + 1]), (
                    f"{label} {dtype} {context} fresh-prefix ssm mismatch at slot={slot_b} keep={keep}: "
                    f"{_first_mismatch_slot(fresh_ssm, ssm_c_cand[slot_b : slot_b + 1])}"
                )
        finally:
            layer.in_proj_fused = real_in_proj
    finally:
        gdn_rows_fused.reset_for_tests()
        launch_cuts.reset_for_tests()
