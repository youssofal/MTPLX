"""Focused CPU, offline Metal compile, and Lead-only GPU parity tests for wide
shared Qwen4 kernels.

CPU-only tests run safely under ``MLX_DEFAULT_DEVICE=cpu`` without touching the
GPU or loading any model.  GPU parity tests are gated on ``mx.default_device()
== mx.gpu`` so Lead can run them during exclusive GPU verification.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
    mx.set_default_device(mx.cpu)

from mtplx.backends.fences import M1_MAX_THREADS_PER_THREADGROUP
from mtplx.batching.qwen4_mtp_graph import _GraphCache
from mtplx.compile_state import compiled_step_body
from mtplx.kernels import launch_cuts, qsa_pooled_row
from mtplx.models import qwen4_exp as q4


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
        full = f"{hdr}\nkernel void k_pool(\n{',\n'.join(params)}\n) {{\n{qsa_pooled_row._BATCHED_SOURCE}\n}}\n"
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
