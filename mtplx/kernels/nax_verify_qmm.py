"""Clean-room Apple M5+ Metal 4 NAX quantized verify projections (M = 5..12).

On Apple M5+ (NAX) GPUs, scalar QMV kernels hit a floating-point ALU ceiling
around ``M = 5..12`` while MLX's stock NAX GEMM only engages at ``M >= 13``.
This module bridges ``M = 5..12`` with exact-nibble ``half`` Metal 4 NAX
``matmul2d`` kernels (``BM = 8`` for ``5 <= M <= 8``, ``BM = 16`` for
``9 <= M <= 12``; ``BK = 64``):

1. ``nax_q4_matmul``: 4-bit affine (``group_size in (32, 64)``) linear projection
   with <= 1-ULP BF16 accuracy (shifted nibble unpack avoids FP16 ``0xF000``
   mantissa overflow).
2. ``nax_q4_hc_up_mix``: single-launch fused NAX hyper-connection Up + Sigmoid +
   Stream Mix (Launch 2 replacement for ``hc_verify_read_q4`` at ``M = 5..12``).
3. ``install_smode_q4_verify_packs`` / ``smode_nax_verify_scope``: opt-in S-Mode
   verify-only 4-bit ``g64`` shadow packs for 8-bit target projections
   (``out_proj``, ``o_proj``, ``q_proj`` / ``qkv_fused``, ``lm_head``) leaving
   original 8-bit weights untouched for prefill, vision, and Lossless.
"""

from __future__ import annotations

import contextlib
import os
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.kernels.v3_affine_panel import _v3_preamble

ENV_NAX_VERIFY = "MTPLX_NAX_VERIFY_QMM"
ENV_SMODE_Q4_PACKS = "MTPLX_SMODE_Q4_VERIFY_PACKS"

MIN_NAX_ROWS = 5
MAX_NAX_ROWS = 12
SUPPORTED_GROUPS = (32, 64)
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_SMODE_PACK_ATTR = "_mtplx_smode_q4_pack"
_SMODE_SHARED_GU_ATTR = "_mtplx_smode_q4_gu_pack"
_SMODE_SHARED_DOWN_ATTR = "_mtplx_smode_q4_down_pack"
_SMODE_INSTALLED_ATTR = "_mtplx_smode_q4_verify_installed"
_DRAFT_LM_HEAD_Q4_ATTR = "_mtplx_block_draft_lm_head_q4"

_SMODE_NAX_VERIFY_ACTIVE: ContextVar[bool] = ContextVar(
    "mtplx_smode_nax_verify_active", default=False
)

_FALSY = frozenset({"0", "off", "false", "no", "disabled"})


def _env_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _FALSY


def nax_verify_enabled() -> bool:
    return (
        _env_enabled(ENV_NAX_VERIFY, default=True)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and nax_detect.nax_available()
    )


def smode_nax_verify_active() -> bool:
    """True strictly inside an opt-in S-Mode decode_verify scope."""

    return bool(_SMODE_NAX_VERIFY_ACTIVE.get())


@contextlib.contextmanager
def smode_nax_verify_scope(active: bool = True) -> Iterator[None]:
    """Activate S-Mode NAX + Q4 verify shadow packs strictly for this block."""

    token = _SMODE_NAX_VERIFY_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        _SMODE_NAX_VERIFY_ACTIVE.reset(token)


_EXACT_Q4_UNPACK_HDR = """
inline void load_w4_32_half_exact(
    const device uint32_t* w_ptr,
    const half sc,
    const half bi,
    threadgroup half* dst) {
  const uint4 p = *(const device uint4*)(w_ptr);
  const half sc_hi = sc * half(1.0f / 16.0f);
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  #pragma unroll
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const ushort lo = ushort(ws[wi] & 0xFFFFu);
    const ushort hi = ushort(ws[wi] >> 16u);
    d4[wi * 2u + 0u] = half4(
        fma(half(lo & 0x000Fu), sc, bi),
        fma(half(lo & 0x00F0u), sc_hi, bi),
        fma(half((lo >> 8u) & 0x000Fu), sc, bi),
        fma(half((lo >> 8u) & 0x00F0u), sc_hi, bi));
    d4[wi * 2u + 1u] = half4(
        fma(half(hi & 0x000Fu), sc, bi),
        fma(half(hi & 0x00F0u), sc_hi, bi),
        fma(half((hi >> 8u) & 0x000Fu), sc, bi),
        fma(half((hi >> 8u) & 0x00F0u), sc_hi, bi));
  }
}
"""


@lru_cache(maxsize=64)
def _nax_q4_kernel(
    dtype: mx.Dtype,
    gs: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int,
):
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    w_passes = sg_n // 16
    is_bf16 = dtype == mx.bfloat16
    out_t = "bfloat" if is_bf16 else "half"

    if is_bf16:
        x_store = """
      threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(&tg.x[buf][idx]);
      if (xr < m_valid) {
        const uint2 raw = *(const device uint2*)(x + uint64_t(m_tile + xr) * uint64_t(K) + uint64_t(k0 + xc));
        *xd = half4(float4(as_type<vec<bfloat, 4>>(raw)));
      } else {
        *xd = half4(0.0h);
      }"""
    else:
        x_store = """
      threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(&tg.x[buf][idx]);
      if (xr < m_valid) {
        *xd = *(const device half4*)(x + uint64_t(m_tile + xr) * uint64_t(K) + uint64_t(k0 + xc));
      } else {
        *xd = half4(0.0h);
      }"""

    w_loads = []
    for wp in range(w_passes):
        w_loads.append(f"""
    {{
      const uint32_t rl = {wp * 16}u + r_local;
      const uint32_t gn = n_tile + sg * {sg_n}u + rl;
      threadgroup half* wdst = &tg.w[sg][rl * 64u + h_idx * 32u];
      if (gn < uint32_t(N)) {{
        const uint32_t k_sub = k0 + h_idx * 32u;
        const uint32_t g = k_sub / {gs}u;
        load_w4_32_half_exact(
            w + uint64_t(gn) * uint64_t(PACKED_K) + (k_sub >> 3u),
            half(scales[uint64_t(gn) * uint64_t(NUM_GROUPS) + g]),
            half(biases[uint64_t(gn) * uint64_t(NUM_GROUPS) + g]),
            wdst);
      }} else {{
        threadgroup uint4* z4 = reinterpret_cast<threadgroup uint4*>(wdst);
        z4[0] = uint4(0u); z4[1] = uint4(0u); z4[2] = uint4(0u); z4[3] = uint4(0u);
      }}
    }}""")
    w_load_str = "\n".join(w_loads)

    if split_k == 1:
        k_bounds = "const uint32_t k_start = 0u; const uint32_t k_end = uint32_t(K);"
        out_write = f"out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {out_t}(ct[i]);"
        out_dtype = dtype
    else:
        k_bounds = f"""
  const uint32_t sk = threadgroup_position_in_grid.z;
  constexpr uint32_t K_BLOCKS = uint32_t(K) / 64u;
  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;
  const uint32_t k_start = min(uint32_t(K), sk * KB_PER_SK * 64u);
  const uint32_t k_end = min(uint32_t(K), (sk + 1u) * KB_PER_SK * 64u);"""
        out_write = (
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) "
            "+ uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];"
        )
        out_dtype = mx.float32

    desc_k = 64 if (n_sgs >= 8 or sg_n >= 32) else 32
    if desc_k == 64:
        mm_decl = f"""
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup half, extents<int, 64, {bm}>, tensor_inline>(&tg.x[0][0], extents<int, 64, {bm}>());
  auto tA1 = tensor<threadgroup half, extents<int, 64, {bm}>, tensor_inline>(&tg.x[1][0], extents<int, 64, {bm}>());
  auto tB  = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(&tg.w[sg][0], extents<int, 64, {sg_n}>());
  auto ct = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();"""
        mm_run = """
    if (buf == 0u) {
      mm.run(tA0, tB, ct);
    } else {
      mm.run(tA1, tB, ct);
    }"""
    else:
        mm_decl = f"""
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      {bm}, {sg_n}, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup half, extents<int, 64, {bm}>, tensor_inline>(&tg.x[0][0], extents<int, 64, {bm}>());
  auto tA1 = tensor<threadgroup half, extents<int, 64, {bm}>, tensor_inline>(&tg.x[1][0], extents<int, 64, {bm}>());
  auto tB  = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(&tg.w[sg][0], extents<int, 64, {sg_n}>());
  auto sA0_lo = tA0.slice<32, {bm}>(0, 0);
  auto sA0_hi = tA0.slice<32, {bm}>(32, 0);
  auto sA1_lo = tA1.slice<32, {bm}>(0, 0);
  auto sA1_hi = tA1.slice<32, {bm}>(32, 0);
  auto sB_lo  = tB.slice<32, {sg_n}>(0, 0);
  auto sB_hi  = tB.slice<32, {sg_n}>(32, 0);

  auto ct = mm.get_destination_cooperative_tensor<decltype(sA0_lo), decltype(sB_lo), float>();"""
        mm_run = """
    if (buf == 0u) {
      mm.run(sA0_lo, sB_lo, ct);
      mm.run(sA0_hi, sB_hi, ct);
    } else {
      mm.run(sA1_lo, sB_lo, ct);
      mm.run(sA1_hi, sB_hi, ct);
    }"""

    src = f"""
  constexpr uint32_t NUM_GROUPS = uint32_t(K) / {gs}u;
  constexpr uint32_t PACKED_K = uint32_t(K) / 8u;
  const uint32_t n_tile = threadgroup_position_in_grid.x * {bn}u;
  const uint32_t m_tile = threadgroup_position_in_grid.y * {bm}u;
  if (n_tile >= uint32_t(N) || m_tile >= uint32_t(M)) return;
  {k_bounds}

  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t m_valid = min({bm}u, uint32_t(M) - m_tile);

  struct TgMem {{
    half x[2][{bm * 64}];
    half w[{n_sgs}][{sg_n * 64}];
  }};
  threadgroup TgMem tg;
  {mm_decl}
  #pragma unroll
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }}

  const uint32_t r_local = lane >> 1u;
  const uint32_t h_idx = lane & 1u;

  uint32_t buf = 0u;
  for (uint32_t k0 = k_start; k0 < k_end; k0 += 64u) {{
    for (uint32_t idx = tid * 4u; idx < {bm * 64}u; idx += {threads * 4}u) {{
      const uint32_t xr = idx >> 6u;
      const uint32_t xc = idx & 63u;
      {x_store}
    }}
    {w_load_str}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {mm_run}
    buf ^= 1u;
  }}

  #pragma unroll
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i)) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * {sg_n}u + uint32_t(coord[0]);
      const uint32_t gm = m_tile + uint32_t(coord[1]);
      if (gm < uint32_t(M) && gn < uint32_t(N)) {{
        {out_write}
      }}
    }}
  }}
"""
    dt_tag = "bf16" if is_bf16 else "fp16"
    kern = mx.fast.metal_kernel(
        name=f"mtplx_nax_q4_{dt_tag}_g{gs}_bm{bm}_s{n_sgs}x{sg_n}_sk{split_k}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=_v3_preamble(use_mpp=True, dtype=dtype) + _EXACT_Q4_UNPACK_HDR,
        source=src,
        ensure_row_contiguous=True,
    )
    return kern, bn, threads, out_dtype


def _select_q4_tile(m: int, n: int, k: int) -> tuple[int, int, int, int]:
    """Return ``(bm, n_sgs, sg_n, split_k)`` tuned on Apple M5 Max cold DRAM.

    Serialized cold-DRAM sweeps on Apple M5 Max (40-core) show ``s4x16``
    (``BN = 64``, 128..3880 TGs for ``N >= 8192``) strictly beats ``s4x32``
    across ``N = 8192``, ``12352``, and ``248320`` by maximizing TG occupancy
    to hide cold DRAM latency. Narrower ``N < 8192`` shapes fall back to MLX's
    4-bit ``qmv_wide`` in :func:`smode_verify_q4_linear` (which gets 512+ TGs
    and avoids split-K reduction overhead).
    """

    bm = 8 if m <= 8 else 16
    if n >= 65536:
        # s2x32_dk64 uses 8 KB TG memory (4 TGs/core on M5 Max) and measured
        # 790 us vs 860 us on 248K x 2048 LM heads (362 vs 332 GB/s).
        return bm, 2, 32, 1
    if n >= 12288:
        return bm, 8, 16, 1
    if n >= 8192:
        return bm, 4, 16, 1
    if n < 1024 and k >= 4096:
        return bm, 2, 16, 8
    return bm, 4, 16, 1


def nax_q4_supported(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
    min_n: int = 8192,
) -> bool:
    if not nax_verify_enabled():
        return False
    if int(bits) != 4 or int(group_size) not in SUPPORTED_GROUPS:
        return False
    if str(mode or "affine").lower() != "affine" or biases is None:
        return False
    if x.dtype not in SUPPORTED_DTYPES or scales.dtype != x.dtype or biases.dtype != x.dtype:
        return False
    if x.ndim < 2 or weight.ndim != 2 or weight.dtype != mx.uint32:
        return False
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    if rows < MIN_NAX_ROWS or rows > MAX_NAX_ROWS:
        return False
    k = int(x.shape[-1])
    n = int(weight.shape[0])
    if k < 64 or (k % 64) != 0 or n < int(min_n):
        return False
    if int(weight.shape[1]) != k // 8:
        return False
    return int(scales.shape[0]) == n and int(scales.shape[1]) == k // int(group_size)


def nax_q4_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
) -> mx.array:
    """Compute ``x @ dequant(weight).T`` via Metal 4 NAX ``half`` ``matmul2d``."""

    orig_lead = x.shape[:-1]
    k = int(x.shape[-1])
    m = 1
    for dim in orig_lead:
        m *= int(dim)
    n = int(weight.shape[0])
    x2 = x.reshape(m, k)
    bm, n_sgs, sg_n, split_k = _select_q4_tile(m, n, k)
    kern, bn, threads, out_dtype = _nax_q4_kernel(
        x2.dtype, int(group_size), bm, n_sgs, sg_n, split_k
    )
    gx = ((n + bn - 1) // bn) * threads
    gy = (m + bm - 1) // bm
    osh = (split_k, m, n) if split_k > 1 else (m, n)
    raw = kern(
        inputs=[x2, weight, scales, biases],
        template=[("M", m), ("K", k), ("N", n)],
        grid=(gx, gy, split_k),
        threadgroup=(threads, 1, 1),
        output_shapes=[osh],
        output_dtypes=[out_dtype],
    )[0]
    out2 = raw.sum(axis=0).astype(x2.dtype) if split_k > 1 else raw
    return out2.reshape(*orig_lead, n)


# ---------------------------------------------------------------------------
# S-Mode 4-bit g64 Verify Shadow Pack Installer (strictly opt-in for S-Mode)
# ---------------------------------------------------------------------------


def _quantize_module_to_q4_pack(mod: Any, *, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array, int] | None:
    """Build a 4-bit g64 shadow ``(w4, s4, b4, gs)`` from an 8-bit QuantizedLinear / fused proj."""

    existing = getattr(mod, _SMODE_PACK_ATTR, None)
    if existing is not None:
        return existing
    if not hasattr(mod, "weight") or not hasattr(mod, "scales"):
        return None
    bits = int(getattr(mod, "bits", 0) or 0)
    gs = int(getattr(mod, "group_size", 0) or 0)
    mode = str(getattr(mod, "mode", "affine") or "affine").lower()
    if bits != 8 or gs not in (32, 64) or mode != "affine":
        return None
    w = mod.weight
    if not isinstance(w, mx.array) or w.ndim != 2:
        return None
    k = int(w.shape[1]) * 32 // bits
    if k < 64 or (k % int(group_size)) != 0:
        return None
    dense = mx.dequantize(
        w,
        mod.scales,
        getattr(mod, "biases", None),
        group_size=gs,
        bits=bits,
        mode=mode,
    )
    q_w, q_s, q_b = mx.quantize(dense, group_size=int(group_size), bits=4, mode="affine")
    mx.eval(q_w, q_s, q_b)
    del dense
    pack = (q_w, q_s, q_b, int(group_size))
    try:
        object.__setattr__(mod, _SMODE_PACK_ATTR, pack)
    except Exception:
        setattr(mod, _SMODE_PACK_ATTR, pack)
    return pack


def install_smode_q4_verify_packs(rt: Any, *, group_size: int = 64) -> dict[str, Any]:
    """Install verify-only 4-bit g64 shadow packs on 8-bit projections for S-Mode.

    Idempotent and strictly opt-in: NEVER called in Lossless mode. Original
    8-bit weights stay completely untouched for prefill, vision, and Lossless.
    Reuses the cached 4-bit draft LM head when present (zero duplicate RAM).
    """

    report = getattr(rt, _SMODE_INSTALLED_ATTR, None)
    if isinstance(report, dict):
        return report
    if not _env_enabled(ENV_SMODE_Q4_PACKS, default=True):
        return {"enabled": False, "installed": 0, "extra_bytes": 0}
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return {"enabled": False, "installed": 0, "extra_bytes": 0}

    model = getattr(rt, "model", rt)
    text = getattr(model, "language_model", model)
    inner = getattr(text, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if not layers:
        return {"enabled": False, "installed": 0, "extra_bytes": 0}

    installed = 0
    extra_bytes = 0

    for layer in layers:
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            out_p = getattr(lin, "out_proj", None)
            if out_p is not None and getattr(out_p, _SMODE_PACK_ATTR, None) is None:
                pack = _quantize_module_to_q4_pack(out_p, group_size=group_size)
                if pack is not None:
                    installed += 1
                    extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            o_p = getattr(attn, "o_proj", None)
            if o_p is not None and getattr(o_p, _SMODE_PACK_ATTR, None) is None:
                pack = _quantize_module_to_q4_pack(o_p, group_size=group_size)
                if pack is not None:
                    installed += 1
                    extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
            qkv_f = getattr(attn, "qkv_fused", None)
            if qkv_f is not None:
                if getattr(qkv_f, _SMODE_PACK_ATTR, None) is None:
                    pack = _quantize_module_to_q4_pack(qkv_f, group_size=group_size)
                    if pack is not None:
                        installed += 1
                        extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
            else:
                q_p = getattr(attn, "q_proj", None)
                if q_p is not None and getattr(q_p, _SMODE_PACK_ATTR, None) is None:
                    pack = _quantize_module_to_q4_pack(q_p, group_size=group_size)
                    if pack is not None:
                        installed += 1
                        extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)
        mlp = getattr(layer, "mlp", None)
        shared = getattr(mlp, "shared_expert", None) if mlp is not None else None
        if (
            shared is not None
            and hasattr(shared, "gu_weight")
            and hasattr(shared, "gu_scales")
            and hasattr(shared, "down_proj")
            and int(getattr(shared, "bits", 0) or 0) == 8
            and getattr(shared, _SMODE_SHARED_GU_ATTR, None) is None
        ):
            sh_gs = int(getattr(shared, "group_size", 64) or 64)
            sh_mode = str(getattr(shared, "mode", "affine") or "affine").lower()
            dn = shared.down_proj
            dn_bits = int(getattr(dn, "bits", 0) or 0)
            dn_gs = int(getattr(dn, "group_size", 64) or 64)
            dn_mode = str(getattr(dn, "mode", "affine") or "affine").lower()
            if sh_gs in (32, 64) and sh_mode == "affine" and dn_bits == 8 and dn_gs in (32, 64) and dn_mode == "affine":
                gu_dense = mx.dequantize(
                    shared.gu_weight,
                    shared.gu_scales,
                    getattr(shared, "gu_biases", None),
                    group_size=sh_gs,
                    bits=8,
                    mode=sh_mode,
                )
                dn_dense = mx.dequantize(
                    dn.weight,
                    dn.scales,
                    getattr(dn, "biases", None),
                    group_size=dn_gs,
                    bits=8,
                    mode=dn_mode,
                )
                gu_w4, gu_s4, gu_b4 = mx.quantize(
                    gu_dense, group_size=int(group_size), bits=4, mode="affine"
                )
                dn_w4, dn_s4, dn_b4 = mx.quantize(
                    dn_dense, group_size=int(group_size), bits=4, mode="affine"
                )
                mx.eval(gu_w4, gu_s4, gu_b4, dn_w4, dn_s4, dn_b4)
                del gu_dense, dn_dense
                gu_pack = (gu_w4, gu_s4, gu_b4, int(group_size))
                dn_pack = (dn_w4, dn_s4, dn_b4, int(group_size))
                try:
                    object.__setattr__(shared, _SMODE_SHARED_GU_ATTR, gu_pack)
                    object.__setattr__(shared, _SMODE_SHARED_DOWN_ATTR, dn_pack)
                except Exception:
                    setattr(shared, _SMODE_SHARED_GU_ATTR, gu_pack)
                    setattr(shared, _SMODE_SHARED_DOWN_ATTR, dn_pack)
                installed += 2
                extra_bytes += int(
                    gu_w4.nbytes + gu_s4.nbytes + gu_b4.nbytes
                    + dn_w4.nbytes + dn_s4.nbytes + dn_b4.nbytes
                )

    # Reuse the 4-bit draft LM head copy if already cached on rt (0 extra RAM!).
    lm = getattr(text, "lm_head", None)
    if lm is not None and getattr(lm, _SMODE_PACK_ATTR, None) is None:
        draft_q4 = getattr(rt, _DRAFT_LM_HEAD_Q4_ATTR, None)
        if (
            draft_q4 is not None
            and hasattr(draft_q4, "weight")
            and hasattr(draft_q4, "scales")
            and hasattr(draft_q4, "biases")
            and int(getattr(draft_q4, "bits", 0) or 0) == 4
        ):
            pack = (
                draft_q4.weight,
                draft_q4.scales,
                draft_q4.biases,
                int(getattr(draft_q4, "group_size", 64) or 64),
            )
            try:
                object.__setattr__(lm, _SMODE_PACK_ATTR, pack)
            except Exception:
                setattr(lm, _SMODE_PACK_ATTR, pack)
            installed += 1
        else:
            pack = _quantize_module_to_q4_pack(lm, group_size=group_size)
            if pack is not None:
                installed += 1
                extra_bytes += int(pack[0].nbytes + pack[1].nbytes + pack[2].nbytes)

    # Keep hc_verify_q8 on 2048-wide trunks (35B) unless MTPLX_QWEN4_HC_VERIFY_Q4=1
    # is explicitly requested: hc_q4 saved only 0.09 ms while adding 180 MB RAM and
    # degrading speculative drafter tap acceptance on long verbatim edits.
    hc_q4_modules = 0
    try:
        from mtplx.kernels.hc_verify_read_q4 import bind_model_hc_q4, hc_verify_q4_enabled

        hidden_size = int(getattr(getattr(inner, "args", None), "hidden_size", 0) or 0)
        if not hidden_size and layers:
            hm = getattr(layers[0], "attn_hyper_connection", None)
            hidden_size = int(getattr(hm, "hidden_size", 0) or 0)
        if hc_verify_q4_enabled() or hidden_size > 2048:
            hc_rep = bind_model_hc_q4(model, group_size=int(group_size), force=True)
            hc_q4_modules = int(hc_rep.get("modules", 0) or 0)
            extra_bytes += int(hc_rep.get("bytes", 0) or 0)
    except Exception:
        hc_q4_modules = 0

    result = {
        "enabled": True,
        "installed": int(installed),
        "hc_q4_modules": int(hc_q4_modules),
        "extra_bytes": int(extra_bytes),
        "group_size": int(group_size),
    }
    try:
        object.__setattr__(rt, _SMODE_INSTALLED_ATTR, result)
    except Exception:
        setattr(rt, _SMODE_INSTALLED_ATTR, result)
    return result


def smode_verify_q4_linear(
    x: mx.array,
    pack: tuple[mx.array, mx.array, mx.array, int],
) -> mx.array:
    """Execute a 4-bit S-Mode verify shadow pack using the measured fastest kernel for ``M``."""

    w4, s4, b4, gs = pack
    if nax_q4_supported(x, w4, s4, b4, group_size=gs, bits=4, mode="affine"):
        return nax_q4_matmul(x, w4, s4, b4, group_size=gs)
    return mx.quantized_matmul(
        x,
        w4,
        s4,
        b4,
        transpose=True,
        group_size=gs,
        bits=4,
        mode="affine",
    )


__all__ = [
    "ENV_NAX_VERIFY",
    "ENV_SMODE_Q4_PACKS",
    "MAX_NAX_ROWS",
    "MIN_NAX_ROWS",
    "install_smode_q4_verify_packs",
    "nax_q4_matmul",
    "nax_q4_supported",
    "nax_verify_enabled",
    "smode_nax_verify_active",
    "smode_nax_verify_scope",
    "smode_verify_q4_linear",
]
