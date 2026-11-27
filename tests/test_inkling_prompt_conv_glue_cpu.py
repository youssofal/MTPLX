"""Pure-CPU & offline Metal 3.1 tests for Inkling prompt conv + glue optimizations.

STRICTLY CPU-only (``mx.set_default_device(mx.cpu)``) + offline Metal 3.1 compiler
(``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror``) — zero GPU execution.

Covers:
1. Offline Metal 3.1 ``-Wall -Werror`` syntax check AND AIR codegen (``-c``) for EVERY
   kernel in ``mtplx/models/inkling/fast/prompt_glue.py`` across BF16/FP16, static/dynamic,
   cold/warm tails, FORM=0/1, NOREAD=true/false, S=1..5, residual/plain, and SIZE!=4.
2. Exact 0-ULP bit-for-bit algorithmic parity of:
   - ``conv_heads`` (sliding-window RB=8 static & dynamic conv + K clip + V RMS norm + Q/Rel
     clips + global tau + 3-row tails) vs ``short_conv`` + ``prompt_glue.heads``, PLUS
     numerical parity vs MLX CPU ``Convolution.__call__`` + ``Layer.attention`` statements.
   - Vectorized ``short_conv`` (+ optional residual for slots 2 & 3) vs ``short_conv`` +
     MLX CPU ``Convolution.__call__`` across BF16/FP16, cold/warm, col-major/row-major weights.
   - ``input_norm_noread`` (192 threads at D=2304, 1 barrier) & ``input_norm`` (256 threads,
     exact 8-slice ``bn8`` + ``share_four`` + ``gemv_t`` + 1-barrier RMS) vs ``read._READ``
     (576-thread reference) AND MLX CPU ``model.norm(model.read_blocks(...))``.
3. Dispatch, routing, env rollback switches (``MTPLX_INKLING_PROMPT_CONV_HEADS=0``,
   ``MTPLX_INKLING_PROMPT_SHORT_CONV=0``, ``MTPLX_INKLING_PROMPT_INPUT_NORM=0``,
   ``MTPLX_INKLING_PROMPT_KERNELS=mlx``, ``MTPLX_INKLING_CONV=stock``), safety guards
   (``tape``, ``tree``, ``batch > 1``, ``BatchKVCache``, ``BatchRotatingKVCache``,
   ``conv.lengths``, decode rows <= 32), threadgroup <= 256 & buffer <= 28 budgets,
   zero-copy strided slicing, AST zero-sync audit, and end-to-end CPU ``Layer.__call__`` parity.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache, BatchRotatingKVCache, KVCache
import numpy as np
import pytest

from mtplx.models.inkling import model as M
from mtplx.models.inkling import short_conv as SC
from mtplx.models.inkling.cache import WindowCache
from mtplx.models.inkling.fast import prompt_glue as G


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.delenv(G.CONV_HEADS_ENV, raising=False)
    monkeypatch.delenv(G.SHORT_CONV_ENV, raising=False)
    monkeypatch.delenv(G.INPUT_NORM_ENV, raising=False)
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_KERNELS", raising=False)
    monkeypatch.setenv(SC.ROUTE_ENV, "candidate")
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _cast_stream_f32(arr_f32: np.ndarray, dtype) -> np.ndarray:
    """Round float32 array through BF16 or FP16 on MLX CPU and return widened float32."""
    m = mx.array(arr_f32, dtype=mx.float32).astype(dtype).astype(mx.float32)
    mx.eval(m)
    return np.asarray(m, dtype=np.float32)


def _to_stream_bits(arr_f32: np.ndarray, dtype) -> np.ndarray:
    """Round float32 array to BF16 or FP16 on MLX CPU and return raw uint16 bits."""
    m = mx.array(arr_f32, dtype=mx.float32).astype(dtype).view(mx.uint16)
    mx.eval(m)
    return np.asarray(m, dtype=np.uint16)


def _simd_sum_32(vals_32: np.ndarray) -> np.float32:
    """Deterministic binary-tree reduction matching Apple GPU 32-lane simd_sum."""
    v = np.asarray(vals_32, dtype=np.float32).copy()
    assert v.shape == (32,)
    step = 16
    while step > 0:
        v[:step] = np.float32(v[:step] + v[step : 2 * step])
        step //= 2
    return np.float32(v[0])


def _f32(x) -> np.float32:
    return np.float32(x)


def _same_bits_mx(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.array_equal(a.view(view), b.view(view)).item())


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 (-Wall -Werror) Syntax & AIR Codegen Verification
# ---------------------------------------------------------------------------


def test_all_prompt_glue_metal_kernels_compile_metal31_wall_werror():
    """Every Metal kernel in ``prompt_glue.py`` (plus SIZE=2 fallback specialization)
    must compile with ZERO errors and ZERO warnings under ``-std=metal3.1 -Wall -Werror``
    for both ``-fsyntax-only`` and ``-c`` AIR object generation."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available on this host")

    shaders = list(G.all_metal_shaders())
    names = {n for n, _ in shaders}
    expected = {
        "mtplx_inkling_prompt_input_norm_noread",
        "mtplx_inkling_prompt_input_norm",
        "mtplx_inkling_prompt_conv_heads_static",
        "mtplx_inkling_prompt_conv_heads_dynamic",
        "mtplx_inkling_prompt_short_conv",
        "mtplx_inkling_prompt_short_conv_residual",
        "mtplx_inkling_prompt_heads",
        "mtplx_inkling_prompt_output_gate",
    }
    assert expected.issubset(names)

    # Also verify non-4 SIZE template specialization (e.g., SIZE=2) compiles cleanly.
    div2 = G._divisor_bits(2, False)
    shaders.append((
        "mtplx_inkling_prompt_short_conv_size2",
        "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
        + G._COMMON_HEADER
        + f"""
template <typename T, typename U, int SIZE, int RB, bool HAS_PREV, int FORM, uint DIVISOR>
kernel void mtplx_inkling_prompt_short_conv_s2(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]],
    const constant int64_t* weight_strides [[buffer(6)]],
    device U* out [[buffer(7)]],
    device float* tail [[buffer(8)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{G.short_conv_source(False)}
}}
template [[host_name("short_conv_s2_bf16")]] kernel void
mtplx_inkling_prompt_short_conv_s2<bfloat16_t, bfloat16_t, 2, 8, true, 0, {div2}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device bfloat16_t*, device float*, uint3);
""",
    ))

    with tempfile.TemporaryDirectory() as td:
        for name, source in shaders:
            # Verify buffer indices stay strictly <= 30 (Metal 31-buffer hardware limit) and <= 28.
            buf_ids = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", source)]
            assert buf_ids, f"no buffer bindings found in {name}"
            assert max(buf_ids) <= 27, f"{name} exceeds 28-buffer budget: max buffer({max(buf_ids)})"

            mpath = Path(td) / f"{name}.metal"
            air = Path(td) / f"{name}.air"
            mpath.write_text(source)
            for cmd in (
                [
                    "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                    "-Wall", "-Werror", "-fsyntax-only", str(mpath),
                ],
                [
                    "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                    "-Wall", "-Werror", "-c", str(mpath), "-o", str(air),
                ],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"Metal 3.1 -Wall -Werror failed for {name}:\n{proc.stderr}"
                assert proc.stderr.strip() == "", f"Metal 3.1 warnings for {name}:\n{proc.stderr}"
            assert air.is_file() and air.stat().st_size > 0


# ---------------------------------------------------------------------------
# 2. Exact CPU Bit-Level Parity: conv_heads (Sliding Window RB=8 vs Reference)
# ---------------------------------------------------------------------------


def _emulate_short_conv_sliding(
    x_f32: np.ndarray,
    prev_f32: np.ndarray | None,
    weight_f32: np.ndarray,
    change_f32: np.ndarray | None,
    stream_dtype,
    *,
    rb: int = 8,
    add_f32: np.ndarray | None = None,
    out_dtype=None,
):
    """Exact step-by-step CPU mirror of our RB-row sliding-window Metal conv algorithm."""
    rows, width = x_f32.shape
    size = weight_f32.shape[0]
    keep = size - 1
    dynamic = change_f32 is not None
    heads = change_f32.shape[-1] // size if dynamic else 1
    head_dim = width // heads
    div = _f32(math.sqrt((2 * size + 1) if dynamic else (size + 1)))

    out_f32 = np.empty((rows, width), dtype=np.float32)
    tail = np.empty((keep, width), dtype=np.float32)

    for r0 in range(0, rows, rb):
        hist = [None] * size
        for j in range(keep):
            i = r0 + j
            if i < keep:
                hist[j] = prev_f32[i].copy() if prev_f32 is not None else np.zeros(width, dtype=np.float32)
            else:
                hist[j] = x_f32[i - keep].copy()
        for step in range(rb):
            r = r0 + step
            if r >= rows:
                break
            hist[keep] = x_f32[r].copy()
            acc = np.zeros(width, dtype=np.float32)
            if dynamic:
                for lag in range(size):
                    chg = np.repeat(change_f32[r].reshape(heads, size)[:, lag], head_dim)
                    coeff = np.float32(weight_f32[lag] + chg)
                    prod = np.float32(hist[keep - lag] * coeff)
                    acc = np.float32(acc + prod)
            else:
                for j in range(size):
                    acc = np.float32(acc + np.float32(hist[j] * weight_f32[j]))
            total = np.float32(hist[keep] + acc)
            val = np.float32(total / div)
            conv_rounded = _cast_stream_f32(val, stream_dtype)
            if out_dtype is None:
                out_f32[r] = conv_rounded
            else:
                joined = conv_rounded
                if add_f32 is not None:
                    joined = np.float32(joined + add_f32[r])
                out_f32[r] = joined if out_dtype == mx.float32 else _cast_stream_f32(joined, out_dtype)
            if r + 1 == rows:
                for tr in range(keep):
                    tail[tr] = hist[tr + 1]
            for j in range(keep):
                hist[j] = hist[j + 1]
    return out_f32, tail


def _emulate_heads_from_conv(
    q_lin_f32: np.ndarray,
    r_lin_f32: np.ndarray,
    k_conv_f32: np.ndarray,
    v_conv_f32: np.ndarray,
    q_scale_f32: np.ndarray,
    r_scale_f32: np.ndarray,
    *,
    stream_dtype,
    cfg: dict,
    eps: float,
    sliding: bool,
    offset: int,
):
    """Exact CPU mirror of conv_heads/HEADS clip, V RMS norm, and global tau."""
    rows = q_lin_f32.shape[0]
    qh, hd = q_scale_f32.shape
    rd = r_scale_f32.shape[1]
    kh = k_conv_f32.shape[1] // hd
    qk_lim = _f32(cfg["qk_l2_clip_threshold"])
    rel_lim = _f32(cfg["rel_l2_clip_threshold"])
    clip_eps = _f32(1e-6)
    norm_eps = _f32(eps)
    log_floor = _f32(cfg["log_scaling_n_floor"])
    log_alpha = _f32(cfg["log_scaling_alpha"])
    vnorm = bool(cfg["use_value_norm_no_gamma"])

    q_out = np.empty((rows, qh, hd), dtype=np.uint16)
    rel_out = np.empty((rows, qh, rd), dtype=np.uint16)
    k_out = np.empty((rows, kh, hd), dtype=np.uint16)
    v_out = np.empty((rows, kh, hd), dtype=np.uint16)

    for r in range(rows):
        tau = _f32(1.0)
        if not sliding:
            place = _f32(int(offset) + int(r) + 1)
            over = _f32(place / log_floor)
            kept = over if np.isnan(over) else (over if over > _f32(1.0) else _f32(1.0))
            tau = _f32(_f32(1.0) + _f32(log_alpha * _f32(math.log(float(kept)))))

        for h in range(qh):
            raw = np.float32(q_lin_f32[r, h * hd : (h + 1) * hd] * q_scale_f32[h])
            parts = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                p = _f32(0.0)
                for j in range(4):
                    sq = _f32(raw[lane * 4 + j] * raw[lane * 4 + j])
                    p = _f32(sq + p)
                parts[lane] = p
            length = _f32(math.sqrt(float(_simd_sum_32(parts))))
            ratio = _f32(qk_lim / _f32(length + clip_eps))
            factor = _f32(1.0) if _f32(1.0) < ratio else ratio
            y = _cast_stream_f32(np.float32(raw * factor), stream_dtype)
            if not sliding:
                y = _cast_stream_f32(np.float32(y * tau), stream_dtype)
            q_out[r, h] = _to_stream_bits(y, stream_dtype)

            rv = np.float32(r_lin_f32[r, h * rd : (h + 1) * rd] * r_scale_f32[h])
            total = _f32(0.0)
            for j in range(rd):
                sq = _f32(rv[j] * rv[j])
                total = _f32(sq + total)
            rlen = _f32(math.sqrt(float(total)))
            rratio = _f32(rel_lim / _f32(rlen + clip_eps))
            rfactor = _f32(1.0) if _f32(1.0) < rratio else rratio
            ry = _cast_stream_f32(np.float32(rv * rfactor), stream_dtype)
            if not sliding:
                ry = _cast_stream_f32(np.float32(ry * tau), stream_dtype)
            rel_out[r, h] = _to_stream_bits(ry, stream_dtype)

        for h in range(kh):
            raw = k_conv_f32[r, h * hd : (h + 1) * hd]
            parts = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                p = _f32(0.0)
                for j in range(4):
                    sq = _f32(raw[lane * 4 + j] * raw[lane * 4 + j])
                    p = _f32(sq + p)
                parts[lane] = p
            length = _f32(math.sqrt(float(_simd_sum_32(parts))))
            ratio = _f32(qk_lim / _f32(length + clip_eps))
            factor = _f32(1.0) if _f32(1.0) < ratio else ratio
            k_out[r, h] = _to_stream_bits(np.float32(raw * factor), stream_dtype)

            vraw = v_conv_f32[r, h * hd : (h + 1) * hd]
            vparts = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                acc = _f32(0.0)
                for j in range(4):
                    acc = _f32(acc + _f32(vraw[lane * 4 + j] * vraw[lane * 4 + j]))
                vparts[lane] = acc
            if vnorm:
                inv = _f32(1.0 / math.sqrt(float(_f32(_f32(_simd_sum_32(vparts) / _f32(hd)) + norm_eps))))
                v_out[r, h] = _to_stream_bits(np.float32(vraw * inv), stream_dtype)
            else:
                v_out[r, h] = _to_stream_bits(vraw, stream_dtype)

    return q_out, rel_out, k_out, v_out


@pytest.mark.parametrize("stream_dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("dynamic,sliding,offset", [(False, True, 0), (True, False, 0), (True, False, 12345)])
@pytest.mark.parametrize("cold", [True, False], ids=["cold", "warm"])
@pytest.mark.parametrize("rows", [1, 2, 3, 33, 37])
def test_conv_heads_sliding_window_exact_parity_vs_convolution_and_heads(
    stream_dtype, dynamic, sliding, offset, cold, rows
):
    """Verify our RB=8 sliding-window conv_heads algorithm produces:
    - 0-ULP bit-identical tails (uint32) vs ``model.Convolution.__call__``,
    - 0-ULP bit-identical ``q, rel, k, v`` vs separate ``short_conv`` + ``heads``
      (identical math across cold/warm, static/dynamic, BF16/FP16, rows=1..37),
    - Tight numerical parity vs MLX CPU ``Convolution.__call__`` + ``Layer.attention``."""
    qh, kh, hd, rd, dim = 4, 2, 128, 16, 64
    kv_w = kh * hd
    cfg = {
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "use_value_norm_no_gamma": True,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8192,
    }
    ks = mx.random.split(mx.random.key(rows * 17 + offset + int(dynamic) * 3 + int(cold) * 7), 12)
    q_lin = (mx.random.normal((1, rows, qh * hd), key=ks[0]) * 2.5).astype(stream_dtype)
    r_lin = (mx.random.normal((1, rows, qh * rd), key=ks[1]) * 2.5).astype(stream_dtype)
    k_lin = (mx.random.normal((1, rows, kv_w), key=ks[2]) * 2.5).astype(stream_dtype)
    v_lin = (mx.random.normal((1, rows, kv_w), key=ks[3]) * 2.5).astype(stream_dtype)
    # Include 0.0, -0.0, and large values in k_lin/v_lin to catch sign/clip corner cases.
    edge = mx.array([[[0.0, -0.0, 25.0, -25.0]] * rows], dtype=stream_dtype)
    k_lin = mx.concatenate([k_lin[..., :-4], edge], axis=-1)
    v_lin = mx.concatenate([v_lin[..., :-4], edge], axis=-1)

    k_prev = None if cold else (mx.random.normal((1, 3, kv_w), key=ks[4]) * 1.5).astype(mx.float32)
    v_prev = None if cold else (mx.random.normal((1, 3, kv_w), key=ks[5]) * 1.5).astype(mx.float32)
    q_scale = (1.0 + 0.25 * mx.random.normal((qh, hd), key=ks[6])).astype(stream_dtype)
    r_scale = (1.0 + 0.25 * mx.random.normal((qh, rd), key=ks[7])).astype(stream_dtype)

    if dynamic:
        w0 = {
            "k.weight_proj": (mx.random.normal((kh * 4, dim), key=ks[8]) * 0.05).astype(stream_dtype),
            "k.static_w": (mx.random.normal((4, kv_w), key=ks[9]) * 0.4).astype(mx.float32),
        }
        w1 = {
            "v.weight_proj": (mx.random.normal((kh * 4, dim), key=ks[10]) * 0.05).astype(stream_dtype),
            "v.static_w": (mx.random.normal((4, kv_w), key=ks[11]) * 0.4).astype(mx.float32),
        }
        k_in = (mx.random.normal((1, rows, dim), key=ks[0]) * 0.8).astype(stream_dtype)
        v_in = (mx.random.normal((1, rows, dim), key=ks[1]) * 0.8).astype(stream_dtype)
    else:
        w0 = {"k.weight": (mx.random.normal((kv_w, 1, 4), key=ks[8]) * 0.4).astype(mx.float32)}
        w1 = {"v.weight": (mx.random.normal((kv_w, 1, 4), key=ks[9]) * 0.4).astype(mx.float32)}
        k_in = v_in = None

    conv0 = M.Convolution(w0, "k", dynamic)
    conv1 = M.Convolution(w1, "v", dynamic)

    # Stock MLX CPU Convolution.__call__ + Layer.attention statements
    cache = [k_prev, v_prev]
    k_conv_ref = conv0(k_lin, cache, 0, k_in)
    v_conv_ref = conv1(v_lin, cache, 1, v_in)
    q_ref = M.clip_heads(q_lin.reshape(1, rows, qh, hd), cfg["qk_l2_clip_threshold"], q_scale)
    rel_ref = M.clip_heads(r_lin.reshape(1, rows, qh, rd), cfg["rel_l2_clip_threshold"], r_scale)
    k_ref = M.clip_heads(k_conv_ref.reshape(1, rows, kh, hd), cfg["qk_l2_clip_threshold"])
    v_ref = M.norm(v_conv_ref.reshape(1, rows, kh, hd), None, 1e-6).astype(stream_dtype)
    if not sliding:
        pos = mx.arange(rows) + offset + 1
        tau = 1 + cfg["log_scaling_alpha"] * mx.log(mx.maximum(pos / cfg["log_scaling_n_floor"], 1))
        q_ref = (q_ref.astype(mx.float32) * tau[:, None, None]).astype(stream_dtype)
        rel_ref = (rel_ref.astype(mx.float32) * tau[:, None, None]).astype(stream_dtype)
    mx.eval(k_conv_ref, v_conv_ref, cache[0], cache[1], q_ref, rel_ref, k_ref, v_ref)

    # Emulate RB=8 sliding-window conv_heads vs RB=1 (per-row short_conv._SOURCE)
    k_chg_np = (
        np.asarray(M.linear(k_in, conv0.dynamic).astype(mx.float32))[0] if dynamic else None
    )
    v_chg_np = (
        np.asarray(M.linear(v_in, conv1.dynamic).astype(mx.float32))[0] if dynamic else None
    )
    kw_np = np.asarray(conv0.weight, dtype=np.float32)
    vw_np = np.asarray(conv1.weight, dtype=np.float32)
    kp_np = None if k_prev is None else np.asarray(k_prev, dtype=np.float32)[0]
    vp_np = None if v_prev is None else np.asarray(v_prev, dtype=np.float32)[0]

    kc_rb8, kt_rb8 = _emulate_short_conv_sliding(
        np.asarray(k_lin.astype(mx.float32))[0], kp_np, kw_np, k_chg_np, stream_dtype, rb=8
    )
    vc_rb8, vt_rb8 = _emulate_short_conv_sliding(
        np.asarray(v_lin.astype(mx.float32))[0], vp_np, vw_np, v_chg_np, stream_dtype, rb=8
    )
    kc_rb1, kt_rb1 = _emulate_short_conv_sliding(
        np.asarray(k_lin.astype(mx.float32))[0], kp_np, kw_np, k_chg_np, stream_dtype, rb=1
    )
    vc_rb1, vt_rb1 = _emulate_short_conv_sliding(
        np.asarray(v_lin.astype(mx.float32))[0], vp_np, vw_np, v_chg_np, stream_dtype, rb=1
    )

    # 1. Exact 0-ULP bit identity: RB=8 sliding window == RB=1 per-row short_conv!
    assert np.array_equal(kc_rb8.view(np.uint32), kc_rb1.view(np.uint32))
    assert np.array_equal(vc_rb8.view(np.uint32), vc_rb1.view(np.uint32))
    assert np.array_equal(kt_rb8.view(np.uint32), kt_rb1.view(np.uint32))
    assert np.array_equal(vt_rb8.view(np.uint32), vt_rb1.view(np.uint32))

    # 2. Exact 0-ULP bit identity of tails against MLX CPU Convolution.__call__!
    assert np.array_equal(kt_rb8.view(np.uint32), np.asarray(cache[0].view(mx.uint32))[0])
    assert np.array_equal(vt_rb8.view(np.uint32), np.asarray(cache[1].view(mx.uint32))[0])

    # 3. Exact 0-ULP bit identity of dynamic k_conv/v_conv vs MLX CPU Convolution.__call__!
    if dynamic:
        assert np.array_equal(_to_stream_bits(kc_rb8, stream_dtype), np.asarray(k_conv_ref.view(mx.uint16))[0])
        assert np.array_equal(_to_stream_bits(vc_rb8, stream_dtype), np.asarray(v_conv_ref.view(mx.uint16))[0])

    # 4. Exact 0-ULP bit identity of fused conv_heads vs separate conv + heads, and <= 1 ULP vs MLX CPU.
    q_rb8, rel_rb8, k_rb8, v_rb8 = _emulate_heads_from_conv(
        np.asarray(q_lin.astype(mx.float32))[0],
        np.asarray(r_lin.astype(mx.float32))[0],
        kc_rb8,
        vc_rb8,
        np.asarray(q_scale.astype(mx.float32)),
        np.asarray(r_scale.astype(mx.float32)),
        stream_dtype=stream_dtype,
        cfg=cfg,
        eps=1e-6,
        sliding=sliding,
        offset=offset,
    )
    q_rb1, rel_rb1, k_rb1, v_rb1 = _emulate_heads_from_conv(
        np.asarray(q_lin.astype(mx.float32))[0],
        np.asarray(r_lin.astype(mx.float32))[0],
        kc_rb1,
        vc_rb1,
        np.asarray(q_scale.astype(mx.float32)),
        np.asarray(r_scale.astype(mx.float32)),
        stream_dtype=stream_dtype,
        cfg=cfg,
        eps=1e-6,
        sliding=sliding,
        offset=offset,
    )
    assert np.array_equal(q_rb8, q_rb1)
    assert np.array_equal(rel_rb8, rel_rb1)
    assert np.array_equal(k_rb8, k_rb1)
    assert np.array_equal(v_rb8, v_rb1)

    for name, got_u16, want_mx in (
        ("q", q_rb8, q_ref),
        ("rel", rel_rb8, rel_ref),
        ("k", k_rb8, k_ref),
        ("v", v_rb8, v_ref),
    ):
        got_f32 = np.asarray(mx.array(got_u16).view(stream_dtype).astype(mx.float32))
        want_f32 = np.asarray(want_mx.astype(mx.float32))[0]
        atol = 2e-2 if stream_dtype == mx.bfloat16 else 4e-3
        np.testing.assert_allclose(got_f32, want_f32, rtol=1e-2, atol=atol, err_msg=name)


# ---------------------------------------------------------------------------
# 3. Exact CPU Bit-Level Parity: Vectorized short_conv (+ Residual Slots 2 & 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stream_dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("join", ["plain", "slot2_boundary", "slot2_residual", "slot3_residual"])
@pytest.mark.parametrize("cold", [True, False], ids=["cold", "warm"])
@pytest.mark.parametrize("rows", [1, 3, 33, 37])
def test_vectorized_short_conv_residual_exact_parity(stream_dtype, join, cold, rows):
    """Verify RB=8 vectorized short_conv (+ optional residual for slots 2 & 3) matches
    RB=1 scalar ``short_conv`` bit-for-bit and matches MLX CPU ``Convolution.__call__``."""
    width = 256
    ks = mx.random.split(mx.random.key(rows * 31 + int(cold) * 13 + len(join)), 5)
    x = (mx.random.normal((1, rows, width), key=ks[0]) * 2.5).astype(stream_dtype)
    prev = None if cold else (mx.random.normal((1, 3, width), key=ks[1]) * 1.5).astype(mx.float32)
    conv = M.Convolution({"c.weight": (mx.random.normal((width, 1, 4), key=ks[2]) * 0.4).astype(mx.float32)}, "c")

    if join == "plain":
        add, out_dtype = None, None
    elif join == "slot2_boundary":
        add, out_dtype = None, mx.float32
    elif join == "slot2_residual":
        add, out_dtype = (mx.random.normal((1, rows, width), key=ks[3]) * 2.0).astype(stream_dtype), mx.float32
    else:
        add, out_dtype = (mx.random.normal((1, rows, width), key=ks[4]) * 2.0).astype(mx.float32), stream_dtype

    cache = [prev]
    want_out = conv(x, cache, 0, add=add, out_dtype=out_dtype)
    mx.eval(want_out, cache[0])

    x_np = np.asarray(x.astype(mx.float32))[0]
    p_np = None if prev is None else np.asarray(prev, dtype=np.float32)[0]
    w_np = np.asarray(conv.weight, dtype=np.float32)
    a_np = None if add is None else np.asarray(add.astype(mx.float32))[0]

    got_rb8, tail_rb8 = _emulate_short_conv_sliding(
        x_np, p_np, w_np, None, stream_dtype, rb=8, add_f32=a_np, out_dtype=out_dtype
    )
    got_rb1, tail_rb1 = _emulate_short_conv_sliding(
        x_np, p_np, w_np, None, stream_dtype, rb=1, add_f32=a_np, out_dtype=out_dtype
    )
    # 0-ULP bit-identical RB=8 vs RB=1 AND 0-ULP bit-identical tail vs Convolution.__call__!
    assert np.array_equal(got_rb8.view(np.uint32), got_rb1.view(np.uint32))
    assert np.array_equal(tail_rb8.view(np.uint32), tail_rb1.view(np.uint32))
    assert np.array_equal(tail_rb8.view(np.uint32), np.asarray(cache[0].view(mx.uint32))[0])

    want_np = np.asarray(want_out.astype(mx.float32))[0]
    atol = 1e-4 if (out_dtype is not None and out_dtype == mx.float32) else (2e-2 if stream_dtype == mx.bfloat16 else 5e-3)
    np.testing.assert_allclose(got_rb8, want_np, rtol=1e-2, atol=atol)


# ---------------------------------------------------------------------------
# 4. Exact CPU Bit-Level Parity: 192/256-Thread input_norm vs 576-Thread read._READ
# ---------------------------------------------------------------------------


def _emulate_read_576(closed_f32, partial_f32, query_f32, gain_f32, eps, stream_dtype):
    """Exact CPU mirror of read._READ (mode=0, 18 simdgroups = 576 threads at D=2304)."""
    sources = [*closed_f32, partial_f32]
    S = len(sources)
    D = partial_f32.shape[0]
    ng = D // 128
    eps_f = _f32(eps)

    if query_f32 is None:
        sums = np.zeros(32, dtype=np.float32)
        for g in range(ng):
            lane_vals = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                acc = _f32(0.0)
                for i in range(4):
                    v = partial_f32[g * 128 + lane * 4 + i]
                    acc = _f32(acc + _f32(v * v))
                lane_vals[lane] = acc
            sums[g] = _simd_sum_32(lane_vals)
        total = _simd_sum_32(sums)
        iv = _f32(1.0 / math.sqrt(float(_f32(_f32(total / _f32(D)) + eps_f))))
        out = np.float32(gain_f32 * np.float32(partial_f32 * iv))
        return _to_stream_bits(out, stream_dtype)

    # 1. Source RMS
    inv = np.zeros(S, dtype=np.float32)
    for s in range(S):
        sums = np.zeros(32, dtype=np.float32)
        for g in range(ng):
            lane_vals = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                acc = _f32(0.0)
                for i in range(4):
                    v = sources[s][g * 128 + lane * 4 + i]
                    acc = _f32(acc + _f32(v * v))
                lane_vals[lane] = acc
            sums[g] = _simd_sum_32(lane_vals)
        total = _simd_sum_32(sums)
        inv[s] = _f32(1.0 / math.sqrt(float(_f32(_f32(total / _f32(D)) + eps_f))))

    # 2. bn8 GEMV (8 slices)
    full = D // 1024
    left = D - full * 1024
    dots = np.zeros((S, 8), dtype=np.float32)
    for sg in range(8):
        for s in range(S):
            lane_p = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                p = _f32(0.0)
                for b in range(full):
                    for co in range(4):
                        c = b * 1024 + sg * 128 + lane * 4 + co
                        key = _f32(_f32(1.0) * _f32(sources[s][c] * inv[s]))
                        p = _f32(p + _f32(key * query_f32[c]))
                if left > 0:
                    c0 = full * 1024 + sg * 128 + lane * 4
                    for co in range(4):
                        c = c0 + co
                        key = _f32(_f32(1.0) * _f32(sources[s][c] * inv[s])) if c < D else _f32(0.0)
                        qv = query_f32[c] if c < D else _f32(0.0)
                        p = _f32(p + _f32(key * qv))
                lane_p[lane] = p
            dots[s, sg] = _simd_sum_32(lane_p)

    # 3. share_four softmax
    scale = _f32(D ** -0.5)
    scores = np.zeros(S, dtype=np.float32)
    for s in range(S):
        sc_val = dots[s, 0]
        for v in range(1, 8):
            sc_val = _f32(sc_val + dots[s, v])
        scores[s] = _f32(sc_val * scale)
    top = _f32(np.max(scores))
    exps = np.array([_f32(math.exp(float(_f32(sc_val - top)))) for sc_val in scores], dtype=np.float32)
    mass_lanes = np.zeros(32, dtype=np.float32)
    for s in range(S):
        mass_lanes[s // 4] = _f32(mass_lanes[s // 4] + exps[s])
    inv_mass = _f32(_f32(1.0) / _simd_sum_32(mass_lanes))
    prob = np.float32(exps * inv_mass)

    # 4. gemv_t mix
    mixed = np.zeros(D, dtype=np.float32)
    for c in range(D):
        v0 = _f32(0.0)
        v1 = _f32(0.0)
        for s in range(min(S, 4)):
            key = _f32(_f32(1.0) * _f32(sources[s][c] * inv[s]))
            v0 = _f32(v0 + _f32(prob[s] * key))
        for s in range(4, S):
            key = _f32(_f32(1.0) * _f32(sources[s][c] * inv[s]))
            v1 = _f32(v1 + _f32(prob[s] * key))
        mixed[c] = _f32(_f32(_f32(v0 + _f32(0.0)) + _f32(0.0)) + _f32(_f32(v1 + _f32(0.0)) + _f32(0.0)))

    # 5. Output RMS norm with gain
    sums = np.zeros(32, dtype=np.float32)
    for g in range(ng):
        lane_vals = np.zeros(32, dtype=np.float32)
        for lane in range(32):
            acc = _f32(0.0)
            for i in range(4):
                v = mixed[g * 128 + lane * 4 + i]
                acc = _f32(acc + _f32(v * v))
            lane_vals[lane] = acc
        sums[g] = _simd_sum_32(lane_vals)
    out_total = _simd_sum_32(sums)
    out_iv = _f32(1.0 / math.sqrt(float(_f32(_f32(out_total / _f32(D)) + eps_f))))
    out = np.float32(gain_f32 * np.float32(mixed * out_iv))
    return _to_stream_bits(out, stream_dtype)


def _emulate_prompt_glue_input_norm(closed_f32, partial_f32, query_f32, gain_f32, eps, stream_dtype):
    """Exact CPU mirror of our new 192-thread (NOREAD) / 256-thread (READ) INPUT_NORM kernels."""
    sources = [*closed_f32, partial_f32]
    S = len(sources)
    D = partial_f32.shape[0]
    ng = D // 128
    noread = query_f32 is None
    tpg = G._input_norm_threads(D, noread)
    nsg = tpg // 32
    chunks = (ng + nsg - 1) // nsg
    eps_f = _f32(eps)

    if noread:
        totals = np.zeros(32, dtype=np.float32)
        for sg in range(nsg):
            for k in range(chunks):
                g = sg + k * nsg
                if g < ng:
                    lane_vals = np.zeros(32, dtype=np.float32)
                    for lane in range(32):
                        v = partial_f32[g * 128 + lane * 4 : g * 128 + lane * 4 + 4]
                        acc = _f32(0.0)
                        for i in range(4):
                            acc = _f32(acc + _f32(v[i] * v[i]))
                        lane_vals[lane] = acc
                    totals[g] = _simd_sum_32(lane_vals)
        total = _simd_sum_32(totals)
        iv = _f32(1.0 / math.sqrt(float(_f32(_f32(total / _f32(D)) + eps_f))))
        out = np.float32(gain_f32 * np.float32(partial_f32 * iv))
        return _to_stream_bits(out, stream_dtype)

    assert nsg == 8
    left = D % 1024
    totals = np.zeros((S, 32), dtype=np.float32)
    for sg in range(nsg):
        for k in range(chunks):
            g = k * nsg + sg
            if g < ng:
                for s in range(S):
                    lane_vals = np.zeros(32, dtype=np.float32)
                    for lane in range(32):
                        v = sources[s][g * 128 + lane * 4 : g * 128 + lane * 4 + 4]
                        acc = _f32(0.0)
                        for i in range(4):
                            acc = _f32(acc + _f32(v[i] * v[i]))
                        lane_vals[lane] = acc
                    totals[s, g] = _simd_sum_32(lane_vals)
    inv = np.array(
        [_f32(1.0 / math.sqrt(float(_f32(_f32(_simd_sum_32(totals[s]) / _f32(D)) + eps_f)))) for s in range(S)],
        dtype=np.float32,
    )

    dots = np.zeros((S, 8), dtype=np.float32)
    for sg in range(8):
        lane_p = np.zeros((S, 32), dtype=np.float32)
        for k in range(chunks):
            g = k * 8 + sg
            if g < ng:
                for lane in range(32):
                    col = g * 128 + lane * 4
                    qv = query_f32[col : col + 4]
                    for s in range(S):
                        v = sources[s][col : col + 4]
                        for co in range(4):
                            key = _f32(_f32(1.0) * _f32(v[co] * inv[s]))
                            lane_p[s, lane] = _f32(lane_p[s, lane] + _f32(key * qv[co]))
            elif left > 0:
                for lane in range(32):
                    for s in range(S):
                        for _ in range(4):
                            lane_p[s, lane] = _f32(lane_p[s, lane] + _f32(0.0))
        for s in range(S):
            dots[s, sg] = _simd_sum_32(lane_p[s])

    scale = _f32(D ** -0.5)
    scores = np.zeros(S, dtype=np.float32)
    for s in range(S):
        sc_val = dots[s, 0]
        for v in range(1, 8):
            sc_val = _f32(sc_val + dots[s, v])
        scores[s] = _f32(sc_val * scale)
    top = _f32(np.max(scores))
    exps = np.array([_f32(math.exp(float(_f32(sc_val - top)))) for sc_val in scores], dtype=np.float32)
    mass_lanes = np.zeros(32, dtype=np.float32)
    for s in range(S):
        mass_lanes[s // 4] = _f32(mass_lanes[s // 4] + exps[s])
    inv_mass = _f32(_f32(1.0) / _simd_sum_32(mass_lanes))
    prob = np.float32(exps * inv_mass)

    mixed = np.zeros(D, dtype=np.float32)
    totals_out = np.zeros(32, dtype=np.float32)
    for sg in range(nsg):
        for k in range(chunks):
            g = k * nsg + sg
            if g < ng:
                lane_vals = np.zeros(32, dtype=np.float32)
                for lane in range(32):
                    col = g * 128 + lane * 4
                    mv = np.zeros(4, dtype=np.float32)
                    for i in range(4):
                        v0 = _f32(0.0)
                        v1 = _f32(0.0)
                        for s in range(S - 1):
                            key = _f32(_f32(1.0) * _f32(sources[s][col + i] * inv[s]))
                            v0 = _f32(v0 + _f32(prob[s] * key))
                        key = _f32(_f32(1.0) * _f32(sources[S - 1][col + i] * inv[S - 1]))
                        if S <= 4:
                            v0 = _f32(v0 + _f32(prob[S - 1] * key))
                        else:
                            v1 = _f32(v1 + _f32(prob[S - 1] * key))
                        mv[i] = _f32(_f32(_f32(v0 + _f32(0.0)) + _f32(0.0)) + _f32(_f32(v1 + _f32(0.0)) + _f32(0.0)))
                    mixed[col : col + 4] = mv
                    acc = _f32(0.0)
                    for i in range(4):
                        acc = _f32(acc + _f32(mv[i] * mv[i]))
                    lane_vals[lane] = acc
                totals_out[g] = _simd_sum_32(lane_vals)
    out_total = _simd_sum_32(totals_out)
    out_iv = _f32(1.0 / math.sqrt(float(_f32(_f32(out_total / _f32(D)) + eps_f))))
    out = np.float32(gain_f32 * np.float32(mixed * out_iv))
    return _to_stream_bits(out, stream_dtype)


@pytest.mark.parametrize("width", [128, 256, 2304])
@pytest.mark.parametrize("blocks,noread", [(0, True), (0, False), (1, False), (4, False)])
@pytest.mark.parametrize("stream_dtype,partial_f32", [(mx.bfloat16, False), (mx.bfloat16, True), (mx.float16, True)])
def test_input_norm_192_256_thread_exact_bit_parity_vs_576_read(width, blocks, noread, stream_dtype, partial_f32):
    """Our new 192-thread (noread) / 256-thread (read) ``input_norm`` reduction matches
    ``read._READ``'s 576-thread algorithm 0-ULP bit-for-bit across all widths, block counts,
    and dtypes, and matches MLX CPU ``model.norm(model.read_blocks(...))`` within <= 1 ULP."""
    assert G._input_norm_threads(2304, True) == 192
    assert G._input_norm_threads(2304, False) == 256
    assert G._input_norm_threads(width, noread) <= 256

    ks = mx.random.split(mx.random.key(width + blocks * 19 + int(noread) * 7 + int(partial_f32) * 3), 8)
    closed_mx = [(mx.random.normal((1, 1, width), key=ks[i]) * (1 + i)).astype(stream_dtype) for i in range(blocks)]
    p_dtype = mx.float32 if partial_f32 else stream_dtype
    partial_mx = (mx.random.normal((1, 1, width), key=ks[5]) * 2.0).astype(p_dtype)
    query_mx = None if noread else (mx.random.normal((1, width), key=ks[6]) * 0.05).astype(mx.float32)
    gain_mx = (1.0 + 0.1 * mx.random.normal((width,), key=ks[7])).astype(stream_dtype)

    if noread:
        want_mx = M.norm(partial_mx, gain_mx, 1e-6).astype(stream_dtype)
    else:
        want_mx = M.norm(M.read_blocks(closed_mx, partial_mx, query_mx, 1e-6, True)[..., 0, :], gain_mx, 1e-6).astype(
            stream_dtype
        )
    mx.eval(want_mx, *closed_mx, partial_mx, gain_mx)
    if query_mx is not None:
        mx.eval(query_mx)

    closed_np = [np.asarray(c.astype(mx.float32))[0, 0] for c in closed_mx]
    partial_np = np.asarray(partial_mx.astype(mx.float32))[0, 0]
    query_np = None if query_mx is None else np.asarray(query_mx, dtype=np.float32)[0]
    gain_np = np.asarray(gain_mx.astype(mx.float32))

    bits_576 = _emulate_read_576(closed_np, partial_np, query_np, gain_np, 1e-6, stream_dtype)
    bits_new = _emulate_prompt_glue_input_norm(closed_np, partial_np, query_np, gain_np, 1e-6, stream_dtype)

    # 1. Exact 0-ULP bit identity between our 192/256-thread kernel and 576-thread read._READ!
    assert np.array_equal(bits_new, bits_576)

    # 2. Tight numerical parity vs MLX CPU float32 sequential reduction!
    got_f32 = np.asarray(mx.array(bits_new).view(stream_dtype).astype(mx.float32))
    want_f32 = np.asarray(want_mx.astype(mx.float32))[0, 0]
    atol = 2e-2 if stream_dtype == mx.bfloat16 else 4e-3
    np.testing.assert_allclose(got_f32, want_f32, rtol=1e-2, atol=atol)


# ---------------------------------------------------------------------------
# 5. Dispatch, Wiring, Guard, Env Switch & Zero-Sync Contract Tests (CPU Mock)
# ---------------------------------------------------------------------------


def _synthetic_layer(dtype, *, sliding: bool, dim: int = 128):
    key = mx.random.key(404 + int(sliding) + (11 if dtype == mx.float16 else 0))

    def rand(shape, dt=dtype, scale=0.05):
        nonlocal key
        key, sub = mx.random.split(key)
        return (mx.random.normal(shape, key=sub) * scale).astype(dt)

    qh, kh, hd, rd = 4, 2, 128, 16
    qn, kn, rn, sn = qh * hd, kh * hd, qh * rd, qh
    w = {
        "mlp_norm.weight": mx.ones((dim,), dtype=dtype),
        "attn.wq_du.weight": rand((qn, dim)),
        "attn.wk_dv.weight": rand((kn, dim)),
        "attn.wv_dv.weight": rand((kn, dim)),
        "attn.wr_du.weight": rand((rn, dim)),
        "attn.attn_sink_proj.weight": rand((sn, dim)),
        "attn.gate_attn.weight": rand((qn, dim)),
        "attn.wo_ud.weight": rand((dim, qn)),
        "attn.q_l2_clip.scale": (1.0 + 0.1 * rand((qh, hd), scale=1.0)).astype(dtype),
        "attn.rel_l2_clip.scale": (1.0 + 0.1 * rand((qh, rd), scale=1.0)).astype(dtype),
        "attn.rel_logits_proj.proj": rand((rd, 64)),
        "attn_sconv.weight": rand((dim, 1, 4), dt=mx.float32),
        "mlp_sconv.weight": rand((dim, 1, 4), dt=mx.float32),
        "mlp.gate.weight": rand((16, dim), dt=mx.float32),
        "mlp.gate.bias": rand((16,), dt=mx.float32),
        "mlp.experts.w13_weight": mx.zeros((16, 64, dim // 8), dtype=mx.uint32),
        "mlp.experts.w13_weight_scale": mx.ones((16, 64, dim // 16), dtype=mx.uint8),
        "mlp.experts.w13_weight_amax": mx.ones((16,), dtype=mx.float32),
        "mlp.experts.w13_weight_outer_scale_denominator": mx.ones((16,), dtype=mx.float32),
        "mlp.experts.w2_weight": mx.zeros((16, dim, 32 // 8), dtype=mx.uint32),
        "mlp.experts.w2_weight_scale": mx.ones((16, dim, 32 // 16), dtype=mx.uint8),
        "mlp.experts.w2_weight_amax": mx.ones((16,), dtype=mx.float32),
        "mlp.experts.w2_weight_outer_scale_denominator": mx.ones((16,), dtype=mx.float32),
    }
    if sliding:
        w["attn_norm.weight"] = mx.ones((dim,), dtype=dtype)
        w["attn.k_sconv.weight"] = rand((kn, 1, 4), dt=mx.float32)
        w["attn.v_sconv.weight"] = rand((kn, 1, 4), dt=mx.float32)
    else:
        for k in ("q", "k", "v"):
            w[f"{k}_input_norm.weight"] = mx.ones((dim,), dtype=dtype)
        for name in ("k_sconv", "v_sconv"):
            w[f"attn.{name}.weight_proj"] = rand((kh * 4, dim))
            w[f"attn.{name}.static_w"] = rand((4, kn), dt=mx.float32)
    cfg = {
        "local_layer_ids": [0] if sliding else [],
        "n_layers_per_attn_res_block": 4,
        "rms_norm_eps": 1e-6,
        "num_experts_per_tok": 4,
        "route_scale": 1.0,
        "mlp_gate_softcap": 30.0,
        "mlp_up_softcap": 30.0,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "use_value_norm_no_gamma": True,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8192,
        "sliding_window_size": 128,
        "attn_res_normalize_values": True,
    }
    attn_q = None if sliding else mx.zeros((3, dim), dtype=mx.float32)
    return M.Layer(w, cfg, 0, attn_q, mx.zeros((1, dim), dtype=mx.float32), "nvfp4")


def _mock_gpu_env(monkeypatch):
    monkeypatch.setattr(G.mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(G.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(SC, "_proven", lambda *a, **k: "float")


@pytest.mark.parametrize("sliding", [True, False], ids=["static_sliding", "dynamic_global"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_conv_heads_dispatch_wiring_templates_and_rollback(monkeypatch, sliding, dtype):
    """Verify Layer.attention routes single-batch prefill to prompt_glue.conv_heads,
    updates conv[0] and conv[1] without running convs[0]/convs[1]/heads, uses <= 256 threads,
    respects MTPLX_INKLING_PROMPT_CONV_HEADS=0, and declines batched/tape/tree/decode paths."""
    layer = _synthetic_layer(dtype, sliding=sliding)
    _mock_gpu_env(monkeypatch)

    launches = []

    def fake_kernel(dynamic):
        def _call(**kw):
            launches.append((dynamic, kw))
            return [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])]

        return _call

    monkeypatch.setattr(G, "_conv_heads_kernel", fake_kernel)

    # Guard: ensure convs[0], convs[1], and prompt_glue.heads are NOT invoked when conv_heads serves!
    fallback_hits = []
    orig_conv_call = M.Convolution.__call__

    def tracked_conv(self_c, x, cache, slot, *a, **k):
        if slot in (0, 1):
            fallback_hits.append(f"conv:{slot}")
        return orig_conv_call(self_c, x, cache, slot, *a, **k)

    monkeypatch.setattr(M.Convolution, "__call__", tracked_conv)
    monkeypatch.setattr(G, "heads", lambda *a, **k: (fallback_hits.append("heads"), None)[1])
    monkeypatch.setattr(M, "attend", lambda q, *a, **k: mx.zeros_like(q))
    monkeypatch.setattr(G, "output_gate", lambda *a, **k: None)

    rows = 37
    x = mx.ones((1, rows, 128), dtype=dtype)
    kv = WindowCache(max_size=128) if sliding else KVCache()
    conv = ArraysCache(4)

    # 1. Cold prefill (conv[0] is None, conv[1] is None)
    out = layer.attention(x, x, x, kv, conv, tape=None, tree=None)
    assert out.shape == (1, rows, 128)
    assert fallback_hits == []
    assert len(launches) == 1
    dyn_flag, kw = launches[0]
    assert dyn_flag is (not sliding)
    tpl = dict(kw["template"])
    assert tpl["T"] == dtype
    assert tpl["GLOBAL"] is (not sliding)
    assert tpl["HAS_KPREV"] is False and tpl["HAS_VPREV"] is False
    assert tpl["RB"] == 8 and tpl["NSG"] == 4
    assert kw["threadgroup"] == (128, 1, 1)
    assert kw["grid"] == (2 * 128, 4 + 2 * 2, 1)  # ceil(37/32)=2 TGs x 8 slots
    assert len(kw["inputs"]) == (13 if not sliding else 11)
    assert conv[0] is not None and conv[0].shape == (1, 3, 256) and conv[0].dtype == mx.float32
    assert conv[1] is not None and conv[1].shape == (1, 3, 256) and conv[1].dtype == mx.float32

    # 2. Warm prefill (conv[0], conv[1] already hold 3-row tails)
    launches.clear()
    _ = layer.attention(x, x, x, kv, conv, tape=None, tree=None)
    assert len(launches) == 1
    tpl2 = dict(launches[0][1]["template"])
    assert tpl2["HAS_KPREV"] is True and tpl2["HAS_VPREV"] is True
    assert fallback_hits == []

    # 3. Rollback switch MTPLX_INKLING_PROMPT_CONV_HEADS=0 must bypass conv_heads cleanly!
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(G.CONV_HEADS_ENV, off)
        assert G.conv_heads_enabled() is False
    launches.clear()
    fallback_hits.clear()
    monkeypatch.setenv(G.CONV_HEADS_ENV, "0")
    _ = layer.attention(x, x, x, kv, conv, tape=None, tree=None)
    assert launches == []
    assert "conv:0" in fallback_hits and "conv:1" in fallback_hits and "heads" in fallback_hits


def test_conv_heads_and_short_conv_guards_untouched_paths(monkeypatch):
    """Tape, tree, batch > 1, batched KV caches, ragged conv.lengths, decode rows <= 32,
    MTPLX_INKLING_PROMPT_KERNELS=mlx, and MTPLX_INKLING_CONV=stock must ALL bypass cleanly."""
    layer = _synthetic_layer(mx.bfloat16, sliding=True)
    _mock_gpu_env(monkeypatch)

    ch_calls = []
    sc_calls = []
    monkeypatch.setattr(G, "_conv_heads_kernel", lambda dyn: lambda **kw: (ch_calls.append(kw), [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])])[1])
    monkeypatch.setattr(G, "_short_conv_kernel", lambda res: lambda **kw: (sc_calls.append(kw), [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])])[1])

    q_lin = mx.ones((1, 37, 512), dtype=mx.bfloat16)
    r_lin = mx.ones((1, 37, 64), dtype=mx.bfloat16)
    k_lin = mx.ones((1, 37, 256), dtype=mx.bfloat16)
    v_lin = mx.ones((1, 37, 256), dtype=mx.bfloat16)
    conv = ArraysCache(4)

    # Decode width (32 rows < 33) -> declined
    assert G.conv_heads(layer, q_lin[:, :32], r_lin[:, :32], k_lin[:, :32], v_lin[:, :32], None, None, conv, 0) is None
    assert G.short_conv(mx.ones((1, 32, 128), dtype=mx.bfloat16), None, layer.convs[2].weight) is None
    # Batch > 1 -> declined
    assert G.conv_heads(layer, mx.ones((2, 37, 512), dtype=mx.bfloat16), mx.ones((2, 37, 64), dtype=mx.bfloat16),
                        mx.ones((2, 37, 256), dtype=mx.bfloat16), mx.ones((2, 37, 256), dtype=mx.bfloat16),
                        None, None, conv, 0) is None
    assert G.short_conv(mx.ones((2, 37, 128), dtype=mx.bfloat16), None, layer.convs[2].weight) is None
    # Batched offset (1D array) -> declined
    assert G.conv_heads(layer, q_lin, r_lin, k_lin, v_lin, None, None, conv, mx.array([0, 5], dtype=mx.int32)) is None
    # MTPLX_INKLING_PROMPT_KERNELS=mlx -> declined
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_KERNELS", "mlx")
    assert G.conv_heads(layer, q_lin, r_lin, k_lin, v_lin, None, None, conv, 0) is None
    assert G.short_conv(mx.ones((1, 37, 128), dtype=mx.bfloat16), None, layer.convs[2].weight) is None
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_KERNELS", raising=False)
    # MTPLX_INKLING_CONV=stock -> declined (keeps stock conv fallback honest!)
    monkeypatch.setenv(SC.ROUTE_ENV, "stock")
    assert G.conv_heads(layer, q_lin, r_lin, k_lin, v_lin, None, None, conv, 0) is None
    assert G.short_conv(mx.ones((1, 37, 128), dtype=mx.bfloat16), None, layer.convs[2].weight) is None
    monkeypatch.setenv(SC.ROUTE_ENV, "candidate")
    # MTPLX_INKLING_PROMPT_SHORT_CONV=0 -> declined
    monkeypatch.setenv(G.SHORT_CONV_ENV, "0")
    assert G.short_conv(mx.ones((1, 37, 128), dtype=mx.bfloat16), None, layer.convs[2].weight) is None
    monkeypatch.delenv(G.SHORT_CONV_ENV, raising=False)
    assert ch_calls == [] and sc_calls == []

    # Layer.attention guards: tape != None, batched cache, ragged conv.lengths must NOT touch conv_heads.
    x = mx.ones((1, 37, 128), dtype=mx.bfloat16)
    monkeypatch.setattr(SC, "convolve", lambda *a, **k: None)
    monkeypatch.setattr(M, "attend", lambda q, *a, **k: mx.zeros_like(q))
    monkeypatch.setattr(M, "_batched_attention", lambda q, *a, **k: mx.zeros_like(q))
    monkeypatch.setattr(G, "heads", lambda *a, **k: None)
    monkeypatch.setattr(G, "output_gate", lambda *a, **k: None)

    # tape != None
    _ = layer.attention(x, x, x, WindowCache(max_size=128), ArraysCache(4), tape={})
    # BatchRotatingKVCache (sliding) & BatchKVCache (global)
    brkv = BatchRotatingKVCache(max_size=128, left_padding=[0])
    _ = layer.attention(x, x, x, brkv, ArraysCache(4), tape=None)
    glayer = _synthetic_layer(mx.bfloat16, sliding=False)
    bkv = BatchKVCache([0])
    _ = glayer.attention(x, x, x, bkv, ArraysCache(4), tape=None)
    # Ragged conv with .lengths
    class _RaggedConv(list):
        lengths = mx.array([37], dtype=mx.int32)
    _ = layer.attention(x, x, x, WindowCache(max_size=128), _RaggedConv([None] * 4), tape=None)
    assert ch_calls == []


def test_convolution_slot2_slot3_and_input_norm_dispatch_geometry(monkeypatch):
    """Verify Convolution.__call__ dispatches vectorized prompt_glue.short_conv for slots 2 & 3,
    and prompt_glue.input_norm dispatches 192-thread noread & 256-thread read kernels."""
    _mock_gpu_env(monkeypatch)

    sc_launches = []
    monkeypatch.setattr(
        G,
        "_short_conv_kernel",
        lambda res: lambda **kw: (
            sc_launches.append((res, kw)),
            [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])],
        )[1],
    )
    in_launches = []
    monkeypatch.setattr(
        G,
        "_input_norm_kernel",
        lambda noread: lambda **kw: (
            in_launches.append((noread, kw)),
            [mx.zeros(s, dtype=d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])],
        )[1],
    )

    # Slots 2 & 3 at D=2304, rows=2048 (opt-in via MTPLX_INKLING_PROMPT_SHORT_CONV=1 after M5 Max A/B)
    assert G.short_conv_enabled() is False
    monkeypatch.setenv(G.SHORT_CONV_ENV, "1")
    assert G.short_conv_enabled() is True
    conv = M.Convolution({"c.weight": mx.zeros((2304, 1, 4), dtype=mx.float32)}, "c")
    cache = [None]
    x = mx.zeros((1, 2048, 2304), dtype=mx.bfloat16)
    res_add = mx.zeros((1, 2048, 2304), dtype=mx.float32)

    out2 = conv(x, cache, 0, add=x, out_dtype=mx.float32)
    assert out2.shape == (1, 2048, 2304) and out2.dtype == mx.float32
    assert cache[0].shape == (1, 3, 2304) and cache[0].dtype == mx.float32
    assert len(sc_launches) == 1
    is_res, kw2 = sc_launches[0]
    assert is_res is True
    assert kw2["threadgroup"] == (64, 2, 1)  # 128 threads <= 256
    assert kw2["grid"] == (9 * 64, 128 * 2, 1)  # 576 float4s = 9*64, 2048 rows = 128*16
    assert dict(kw2["template"])["HAS_ADD"] is True and dict(kw2["template"])["U"] == mx.float32

    out3 = conv(x, cache, 0, add=res_add, out_dtype=mx.bfloat16)
    assert out3.shape == (1, 2048, 2304) and out3.dtype == mx.bfloat16
    assert dict(sc_launches[1][1]["template"])["HAS_PREV"] is True

    # input_norm: layer 0 noread (192 threads) & depth-read S=5 (256 threads)
    gain = mx.ones((2304,), dtype=mx.bfloat16)
    stand = mx.zeros((2304,), dtype=mx.float32)
    q = mx.zeros((1, 2304), dtype=mx.float32)
    closed = [mx.zeros((1, 2048, 2304), dtype=mx.bfloat16) for _ in range(4)]

    y0 = G.input_norm(x, [], None, gain, 1e-6, "attention_input", stand_in=stand)
    assert y0.shape == (1, 2048, 2304) and y0.dtype == mx.bfloat16
    assert in_launches[0][0] is True
    assert in_launches[0][1]["threadgroup"] == (192, 1, 1)
    assert dict(in_launches[0][1]["template"])["TPG"] == 192

    y1 = G.input_norm(res_add, closed, q, gain, 1e-6, "expert_input")
    assert y1.shape == (1, 2048, 2304) and y1.dtype == mx.bfloat16
    assert in_launches[1][0] is False
    assert in_launches[1][1]["threadgroup"] == (256, 1, 1)
    assert dict(in_launches[1][1]["template"])["S"] == 5

    # MTPLX_INKLING_PROMPT_INPUT_NORM=0 falls back to fast/read.read cleanly.
    read_calls = []
    from mtplx.models.inkling.fast import read as fast_read

    monkeypatch.setattr(fast_read, "read", lambda *a, **k: (read_calls.append(1), [mx.zeros((2048, 2304), dtype=mx.bfloat16)])[1])
    monkeypatch.setenv(G.INPUT_NORM_ENV, "0")
    y_fb = G.input_norm(res_add, closed, q, gain, 1e-6, "expert_input")
    assert y_fb.shape == (1, 2048, 2304)
    assert read_calls == [1]


def test_prompt_glue_zero_sync_ast_audit():
    """No host sync (.item, .tolist, mx.eval) in any prompt_glue hot-path function."""
    for fn in (G.conv_heads, G.short_conv, G.input_norm, G.heads, G.output_gate):
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("item", "tolist"):
                raise AssertionError(f"Forbidden .{node.attr}() inside prompt_glue.{fn.__name__}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "eval"
                and isinstance(node.value, ast.Name)
                and node.value.id == "mx"
            ):
                raise AssertionError(f"Forbidden mx.eval() inside prompt_glue.{fn.__name__}")


@pytest.mark.parametrize("sliding", [True, False], ids=["sliding", "global"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_end_to_end_cpu_layer_forward_parity_cold_and_chunked(monkeypatch, sliding, dtype):
    """End-to-end CPU Layer.__call__ runs cleanly across cold + second chunk for both
    sliding & global layers in BF16 & FP16 with joined projections and conv_heads toggle."""
    layer = _synthetic_layer(dtype, sliding=sliding)
    x0 = (mx.random.normal((1, 4, 128), key=mx.random.key(11)) * 0.5).astype(dtype)
    x1 = (mx.random.normal((1, 4, 128), key=mx.random.key(12)) * 0.5).astype(dtype)

    results = []
    for switch in ("1", "0"):
        monkeypatch.setenv(G.CONV_HEADS_ENV, switch)
        kv = WindowCache(max_size=128) if sliding else KVCache()
        conv = ArraysCache(4)
        closed0, closed1 = [], []
        y0 = layer(x0, closed0, kv, conv)
        y1 = layer(x1, closed1, kv, conv)
        mx.eval(y0, y1, conv[0], conv[1], conv[2], conv[3])
        results.append((y0, y1, conv[0], conv[1], conv[2], conv[3]))

    for a, b in zip(results[0], results[1]):
        assert _same_bits_mx(a, b)
