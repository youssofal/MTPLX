"""Pure-CPU contract, offline Metal compile, and Stage-3D GPU canary tests for W2-D lut4_lm kernels.

Covers Seam 4B bit-exact contracts across:
  - ``mtplx.kernels.moe_grouped_verify`` (M = 1..16, inline H32 + simd_shuffle LM4)
  - ``mtplx.kernels.prefill_moe_tiles`` (M > 16 & M_routed < min_rows tail, NAX + SIMD tg256 LUT)
  - ``mtplx.kernels.moe_sorted_gather_nax`` (clean bypass to prefill_moe_tiles)
  - ``mtplx.kernels.expert_block.geometry`` (explicit Unfit refusal on lut4_lm / biases=None)
  - ``mtplx.models.qwen4_exp`` (``Lut4SwitchLinear``, fused gate+up shared-sign assertion, mixed packs)
  - ``mtplx.qwen4_m4_stage3`` (clean compatibility & affine-only stage3 guard)

Run pure-CPU + offline ``xcrun metal`` suite (no GPU touch):
    pytest -rs -m "not gpu" tests/test_w2d_lut4_lm_kernels.py

Run Stage-3D GPU parity canary (requires exclusive GPU lock):
    python tests/test_w2d_lut4_lm_kernels.py --gpu-parity
    pytest -rs -m gpu tests/test_w2d_lut4_lm_kernels.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx.kernels import expert_block as _eb_pkg  # noqa: F401
from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.kernels import moe_sorted_gather_nax as msgn
from mtplx.kernels import prefill_moe_tiles as pmt
from mtplx.kernels.expert_block import geometry as eb_geom
from mtplx.models import qwen4_exp as q4
from mtplx import qwen4_m4_stage3 as s3
from mtplx.turboquant import value_centroids


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    """Hold the CPU default device for this module's tests only.

    Set at import it outlived collection: every other file of a combined
    session then ran with a CPU default device, where no launch cut serves.
    """
    if "--gpu-parity" in sys.argv:
        yield
        return
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)

LM4_MAG_EXACT: tuple[float, ...] = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)
LM4_MAG_HEX: tuple[int, ...] = (
    0x301C, 0x3635, 0x3941, 0x3B8A, 0x3D06, 0x3E79, 0x4023, 0x4177,
)
INV_SQRT32_F32 = np.float32(1.0 / math.sqrt(32.0))


# ---------------------------------------------------------------------------
# Pure-CPU reference helpers (identical to Seam 4B / forge_lm4.py)
# ---------------------------------------------------------------------------


def _sylvester_h32_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 32:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(32.0)).astype(np.float32)


_H32_NP = _sylvester_h32_np()


def _fwht32_ref_np(
    x: np.ndarray, signs: np.ndarray | None = None, *, sign_mode: str = "pre"
) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)
    if signs is not None and sign_mode == "pre":
        y = y * signs.astype(np.float32)
    lead = y.shape[:-1]
    dim = int(y.shape[-1])
    y = (y.reshape(*lead, dim // 32, 32) @ _H32_NP).reshape(x.shape)
    if signs is not None and sign_mode == "post":
        y = y * signs.astype(np.float32)
    return y


def _pack_u4_np(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.uint32)
    lead = c.shape[:-1]
    k = int(c.shape[-1])
    u = c.reshape(*lead, k // 8, 8)
    out = np.zeros((*lead, k // 8), dtype=np.uint32)
    for j in range(8):
        out |= (u[..., j] & np.uint32(0xF)) << np.uint32(4 * j)
    return out


def _lm4_lut_f32_np() -> np.ndarray:
    mag = np.array(LM4_MAG_EXACT, dtype=np.float16)
    return np.concatenate([mag, -mag]).astype(np.float32)


def _dequant_lm4_ref_np(
    lut4_w: np.ndarray,
    scales: np.ndarray,
    signs: np.ndarray | None,
    group_size: int,
    *,
    unrotate: bool = True,
) -> np.ndarray:
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    codes = ((lut4_w[..., None] >> shifts) & np.uint32(0xF)).astype(np.int32)
    lead = lut4_w.shape[:-1]
    k = int(lut4_w.shape[-1]) * 8
    lut = _lm4_lut_f32_np()
    w_rot = (
        lut[codes.reshape(*lead, k)].reshape(*lead, k // group_size, group_size)
        * scales.astype(np.float32)[..., None]
    ).reshape(*lead, k)
    return _fwht32_ref_np(w_rot, signs, sign_mode="post") if unrotate else w_rot


def _encode_random_lm4_np(
    rng: np.random.Generator,
    shape: tuple[int, int, int],
    group_size: int,
    *,
    scale_dtype: Any = np.float16,
    scale_std: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    e, out_d, in_d = shape
    codes = rng.integers(0, 16, size=(e, out_d, in_d), dtype=np.uint8)
    packed = _pack_u4_np(codes)
    scales = np.abs(rng.normal(scale_std, scale_std * 0.3, size=(e, out_d, in_d // group_size)))
    scales = np.clip(scales, 1e-3, 1.0).astype(scale_dtype)
    return packed, scales


def _random_signs_np(rng: np.random.Generator, dim: int) -> np.ndarray:
    return np.where(rng.integers(0, 2, size=(dim,)) == 0, np.int8(-1), np.int8(1))


def _compile_metal_offline(source: str, *, std: str = "metal3.1", label: str = "") -> None:
    """Invoke Apple's offline Metal compiler (CPU only; zero GPU execution)."""
    proc = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-x", "metal", "-c", "-", "-o", "/dev/null"],
        input=source.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise AssertionError(
            f"xcrun metal ({std}) failed for {label or 'shader'} (rc={proc.returncode}):\n{err}"
        )


class _CallableAffineLinear(nn.Module):
    def __init__(self, w: mx.array, s: mx.array, b: mx.array, bits: int, group_size: int):
        super().__init__()
        self.weight = w
        self.scales = s
        self.biases = b
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = "affine"

    def __call__(self, x: mx.array, indices: mx.array | None = None, sorted_indices: bool = False) -> mx.array:
        if self.weight.ndim == 3:
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.biases,
                rhs_indices=indices,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode="affine",
                sorted_indices=sorted_indices,
            )
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )


def _make_affine_proj(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
) -> _CallableAffineLinear:
    k = shape[-1]
    lead = shape[:-1]
    vpw = 32 // bits
    w_u32 = rng.integers(0, 1 << 32, size=(*lead, k // vpw), dtype=np.uint32)
    s_np = np.abs(rng.normal(0.004, 0.001, size=(*lead, k // group_size))).astype(np.float32)
    b_np = (-0.5 * ((1 << bits) - 1) * s_np).astype(np.float32)
    with mx.stream(mx.cpu):
        return _CallableAffineLinear(
            mx.array(w_u32, dtype=mx.uint32),
            mx.array(s_np).astype(dtype),
            mx.array(b_np).astype(dtype),
            bits=bits,
            group_size=group_size,
        )


def _make_synthetic_moe_block_cpu(
    *,
    hidden: int = 2048,
    inter: int = 512,
    shared_inter: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    routed_group: int = 32,
    routed_mode: str = "lut4_lm",
    down_mode: str = "lut4_lm",
    down_bits: int = 4,
    down_group: int = 32,
    stream_dtype: mx.Dtype = mx.bfloat16,
    lut4_scale_dtype: mx.Dtype = mx.float16,
    with_signs: bool = True,
    hadamard_block: int = 32,
    seed: int = 123,
) -> Any:
    rng = np.random.default_rng(seed)
    with mx.stream(mx.cpu):
        gate = _make_affine_proj(rng, (num_experts, hidden), 8, 64, stream_dtype)
        s_gate = _make_affine_proj(rng, (1, hidden), 8, 64, stream_dtype)
        s_gu = _make_affine_proj(rng, (2 * shared_inter, hidden), 8, 64, stream_dtype)
        s_dn = _make_affine_proj(rng, (hidden, shared_inter), 8, 64, stream_dtype)
        shared = q4._FusedGateUpMLP(
            s_dn,
            s_gu.weight,
            s_gu.scales,
            s_gu.biases,
            64,
            8,
            "affine",
        )
        if down_mode == "lut4_lm":
            dn_w, dn_s = _encode_random_lm4_np(rng, (num_experts, hidden, inter), down_group)
            dn_signs = (
                mx.array(_random_signs_np(rng, inter), dtype=mx.int8)
                if (with_signs and hadamard_block == 32)
                else None
            )
            down_proj: Any = q4.Lut4SwitchLinear(
                inter,
                hidden,
                num_experts,
                group_size=down_group,
                scale_dtype=lut4_scale_dtype,
                hadamard_block=hadamard_block,
                sign_mode="pre",
                has_signs=(dn_signs is not None),
                lut4_weight=mx.array(dn_w, dtype=mx.uint32),
                scales=mx.array(dn_s).astype(lut4_scale_dtype),
                hadamard_in_signs=dn_signs,
            )
        else:
            dn_aff = _make_affine_proj(
                rng, (num_experts, hidden, inter), down_bits, down_group, stream_dtype
            )
            down_proj = dn_aff

        if routed_mode == "lut4_lm":
            gu_w, gu_s = _encode_random_lm4_np(rng, (num_experts, 2 * inter, hidden), routed_group)
            gu_signs = (
                mx.array(_random_signs_np(rng, hidden), dtype=mx.int8)
                if (with_signs and hadamard_block == 32)
                else None
            )
            switch_mlp = q4._FusedGateUpSwitchGLU(
                down_proj,
                mx.array(gu_w, dtype=mx.uint32),
                mx.array(gu_s).astype(lut4_scale_dtype),
                None,
                routed_group,
                4,
                "lut4_lm",
                gu_hadamard_in_signs=gu_signs,
                hadamard_block=hadamard_block,
                sign_mode="pre",
            )
        else:
            gu_aff = _make_affine_proj(
                rng, (num_experts, 2 * inter, hidden), 4, routed_group, stream_dtype
            )
            switch_mlp = q4._FusedGateUpSwitchGLU(
                down_proj,
                gu_aff.weight,
                gu_aff.scales,
                gu_aff.biases,
                routed_group,
                4,
                "affine",
            )
        return SimpleNamespace(
            gate=gate,
            shared_expert_gate=s_gate,
            shared_expert=shared,
            switch_mlp=switch_mlp,
            num_experts=num_experts,
            top_k=top_k,
            norm_topk_prob=True,
            sharding_group=None,
        )


def _tiny_qwen4_model(
    *,
    num_layers: int = 2,
    hidden: int = 64,
    inter: int = 64,
    num_experts: int = 4,
    top_k: int = 2,
    quantization: dict[str, Any] | None = None,
    hadamard: dict[str, Any] | None = None,
) -> q4.Model:
    cfg: dict[str, Any] = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp",
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": inter,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": inter,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "vocab_size": 128,
            "hc_count": 4,
            "hc_lowrank": 16,
            "layer_types": ["full_attention"] * num_layers,
            "full_attention_interval": 1,
            "index_n_heads": 2,
            "index_head_dim": 16,
            "index_topk": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "ple_layer_ids": [],
        },
    }
    if quantization is not None:
        cfg["quantization"] = quantization
    if hadamard is not None:
        cfg["hadamard"] = hadamard
    with mx.stream(mx.cpu):
        return q4.Model(q4.ModelArgs.from_dict(cfg))


def _make_tiny_layer_weights(
    rng: np.random.Generator,
    layer_idx: int,
    *,
    hidden: int = 64,
    inter: int = 64,
    num_experts: int = 4,
    routed_group: int = 32,
    down_mode: str = "lut4_lm",
    down_group: int = 32,
    include_signs: bool = True,
    mismatched_gu_signs: bool = False,
    scale_dtype: mx.Dtype = mx.float16,
    stream_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    pref = f"language_model.model.layers.{layer_idx}.mlp"
    sw = f"{pref}.switch_mlp"
    sh = f"{pref}.shared_expert"
    wdict: dict[str, mx.array] = {}
    qcfg: dict[str, Any] = {}
    with mx.stream(mx.cpu):
        g_w, g_s = _encode_random_lm4_np(rng, (num_experts, inter, hidden), routed_group)
        u_w, u_s = _encode_random_lm4_np(rng, (num_experts, inter, hidden), routed_group)
        wdict[f"{sw}.gate_proj.lut4_weight"] = mx.array(g_w, dtype=mx.uint32)
        wdict[f"{sw}.gate_proj.scales"] = mx.array(g_s).astype(scale_dtype)
        wdict[f"{sw}.up_proj.lut4_weight"] = mx.array(u_w, dtype=mx.uint32)
        wdict[f"{sw}.up_proj.scales"] = mx.array(u_s).astype(scale_dtype)
        if include_signs:
            sg = _random_signs_np(rng, hidden)
            su = sg.copy()
            if mismatched_gu_signs:
                su[0] = np.int8(-su[0])
            wdict[f"{sw}.gate_proj.hadamard_in_signs"] = mx.array(sg, dtype=mx.int8)
            wdict[f"{sw}.up_proj.hadamard_in_signs"] = mx.array(su, dtype=mx.int8)
        for sub in ("gate_proj", "up_proj"):
            qcfg[f"{sw}.{sub}"] = {
                "bits": 4,
                "group_size": routed_group,
                "mode": "lut4_lm",
                "hadamard_block": 32,
                "sign_mode": "pre",
                "weight_key": "lut4_weight",
            }
        if down_mode == "lut4_lm":
            d_w, d_s = _encode_random_lm4_np(rng, (num_experts, hidden, inter), down_group)
            wdict[f"{sw}.down_proj.lut4_weight"] = mx.array(d_w, dtype=mx.uint32)
            wdict[f"{sw}.down_proj.scales"] = mx.array(d_s).astype(scale_dtype)
            if include_signs:
                wdict[f"{sw}.down_proj.hadamard_in_signs"] = mx.array(
                    _random_signs_np(rng, inter), dtype=mx.int8
                )
            qcfg[f"{sw}.down_proj"] = {
                "bits": 4,
                "group_size": down_group,
                "mode": "lut4_lm",
                "hadamard_block": 32,
                "sign_mode": "pre",
                "weight_key": "lut4_weight",
            }
        else:
            dn_aff = _make_affine_proj(rng, (num_experts, hidden, inter), 8, 64, stream_dtype)
            wdict[f"{sw}.down_proj.weight"] = dn_aff.weight
            wdict[f"{sw}.down_proj.scales"] = dn_aff.scales
            wdict[f"{sw}.down_proj.biases"] = dn_aff.biases
            qcfg[f"{sw}.down_proj"] = {"bits": 8, "group_size": 64, "mode": "affine"}

        # Shared expert + routers stay 8b/g64 affine
        for mod_path, shp in (
            (f"{pref}.gate", (num_experts, hidden)),
            (f"{pref}.shared_expert_gate", (1, hidden)),
            (f"{sh}.gate_proj", (inter, hidden)),
            (f"{sh}.up_proj", (inter, hidden)),
            (f"{sh}.down_proj", (hidden, inter)),
        ):
            p = _make_affine_proj(rng, shp, 8, 64, stream_dtype)
            wdict[f"{mod_path}.weight"] = p.weight
            wdict[f"{mod_path}.scales"] = p.scales
            wdict[f"{mod_path}.biases"] = p.biases
            qcfg[mod_path] = {"bits": 8, "group_size": 64, "mode": "affine"}
    return wdict, qcfg


# ---------------------------------------------------------------------------
# 1. Seam 4B Codebook & Nibble / Byte-LUT Bit-Exactness (CPU)
# ---------------------------------------------------------------------------


def test_seam4b_codebook_bit_identical():
    mag_f16 = np.array(LM4_MAG_EXACT, dtype=np.float16)
    assert tuple(int(u) for u in mag_f16.view(np.uint16)) == LM4_MAG_HEX
    assert mgv.LM4_MAG_EXACT == LM4_MAG_EXACT
    assert pmt.LM4_MAG_EXACT == LM4_MAG_EXACT
    assert q4._LM4_MAG_EXACT == LM4_MAG_EXACT

    c4 = value_centroids(4)
    pos = np.array(c4[8:], dtype=np.float16)
    neg = np.array(c4[:8][::-1], dtype=np.float16)
    assert np.array_equal(pos.view(np.uint16), mag_f16.view(np.uint16))
    assert np.array_equal((-neg).view(np.uint16), mag_f16.view(np.uint16))

    # Sign-bit OR decode matches -mag bit-for-bit across all 16 nibble codes.
    lut_ref = np.concatenate([mag_f16, -mag_f16])
    for q in range(16):
        m_bits = int(mag_f16[q & 7].view(np.uint16))
        dec_bits = np.uint16(m_bits | ((q & 8) << 12))
        assert dec_bits == lut_ref[q].view(np.uint16)

    # Verify tg256 half2 byte LUT for all 256 byte patterns (little-endian nibble order).
    for byte_val in range(256):
        lo_q = byte_val & 0xF
        hi_q = (byte_val >> 4) & 0xF
        lo_bits = np.uint16(int(mag_f16[lo_q & 7].view(np.uint16)) | ((lo_q & 8) << 12))
        hi_bits = np.uint16(int(mag_f16[hi_q & 7].view(np.uint16)) | ((hi_q & 8) << 12))
        assert lo_bits == lut_ref[lo_q].view(np.uint16)
        assert hi_bits == lut_ref[hi_q].view(np.uint16)


# ---------------------------------------------------------------------------
# 2. Exact Lane-to-H32 Butterfly Mapping Proof (VPT=16 fast & VPT=8 plain)
# ---------------------------------------------------------------------------


def _sim_metal_h32_vpt16(x: np.ndarray, signs: np.ndarray | None) -> np.ndarray:
    """Bit-for-bit scalar/simd_shuffle_xor model of _stream_lut4_helpers(fast=True)."""
    dim = x.shape[-1]
    assert dim % 512 == 0
    out = np.empty_like(x, dtype=np.float32)
    for k in range(0, dim, 512):
        # 32 lanes x 16 contiguous elements
        xt = x[k : k + 512].astype(np.float32).reshape(32, 16).copy()
        if signs is not None:
            xt *= signs[k : k + 512].astype(np.float32).reshape(32, 16)
        # Stage 1: stride 1
        for i in range(0, 16, 2):
            a, b = xt[:, i].copy(), xt[:, i + 1].copy()
            xt[:, i] = a + b
            xt[:, i + 1] = a - b
        # Stage 2: stride 2
        for base in range(0, 16, 4):
            for j in range(2):
                a, b = xt[:, base + j].copy(), xt[:, base + j + 2].copy()
                xt[:, base + j] = a + b
                xt[:, base + j + 2] = a - b
        # Stage 3: stride 4
        for base in range(0, 16, 8):
            for j in range(4):
                a, b = xt[:, base + j].copy(), xt[:, base + j + 4].copy()
                xt[:, base + j] = a + b
                xt[:, base + j + 4] = a - b
        # Stage 4: stride 8
        for j in range(8):
            a, b = xt[:, j].copy(), xt[:, j + 8].copy()
            xt[:, j] = a + b
            xt[:, j + 8] = a - b
        # Stage 5: stride 16 across lane ^ 1
        peers = xt[np.arange(32) ^ 1, :].copy()
        is_hi = (np.arange(32) & 1) != 0
        xt = np.where(is_hi[:, None], peers - xt, xt + peers) * INV_SQRT32_F32
        out[k : k + 512] = xt.reshape(512)
    return out


def _sim_metal_h32_vpt8(x: np.ndarray, signs: np.ndarray | None) -> np.ndarray:
    """Bit-for-bit model of _stream_lut4_helpers(fast=False), incl. masked tail."""
    dim = x.shape[-1]
    assert dim % 32 == 0
    out = np.empty_like(x, dtype=np.float32)
    for k in range(0, dim, 256):
        xt = np.zeros((32, 8), dtype=np.float32)
        live = np.zeros((32,), dtype=bool)
        for lane in range(32):
            off = k + lane * 8
            if off < dim:
                live[lane] = True
                seg = x[off : off + 8].astype(np.float32)
                if signs is not None:
                    seg = seg * signs[off : off + 8].astype(np.float32)
                xt[lane] = seg
        # Stage 1..3 in-register
        for i in range(0, 8, 2):
            a, b = xt[:, i].copy(), xt[:, i + 1].copy()
            xt[:, i] = a + b
            xt[:, i + 1] = a - b
        for base in range(0, 8, 4):
            for j in range(2):
                a, b = xt[:, base + j].copy(), xt[:, base + j + 2].copy()
                xt[:, base + j] = a + b
                xt[:, base + j + 2] = a - b
        for j in range(4):
            a, b = xt[:, j].copy(), xt[:, j + 4].copy()
            xt[:, j] = a + b
            xt[:, j + 4] = a - b
        # Stage 4: stride 8 across lane ^ 1
        p8 = xt[np.arange(32) ^ 1, :].copy()
        hi8 = (np.arange(32) & 1) != 0
        xt = np.where(hi8[:, None], p8 - xt, xt + p8)
        # Stage 5: stride 16 across lane ^ 2
        p16 = xt[np.arange(32) ^ 2, :].copy()
        hi16 = (np.arange(32) & 2) != 0
        xt = np.where(hi16[:, None], p16 - xt, xt + p16) * INV_SQRT32_F32
        for lane in range(32):
            if live[lane]:
                out[k + lane * 8 : k + (lane + 1) * 8] = xt[lane]
    return out


@pytest.mark.parametrize("dim", [512, 2048])
@pytest.mark.parametrize("signed", [True, False])
def test_lane_to_h32_mapping_vpt16_exact(dim: int, signed: bool):
    rng = np.random.default_rng(100 + dim + int(signed))
    x = rng.normal(0.0, 1.5, size=(dim,)).astype(np.float32)
    w = rng.normal(0.0, 0.5, size=(dim,)).astype(np.float32)
    signs = _random_signs_np(rng, dim) if signed else None
    got = _sim_metal_h32_vpt16(x, signs)
    want = _fwht32_ref_np(x, signs, sign_mode="pre")
    assert float(np.max(np.abs(got - want))) < 2e-6
    # Verify (W Q^T)(Q x) == W x
    w_rot = _fwht32_ref_np(w, signs, sign_mode="pre")
    assert abs(float(w_rot @ got) - float(w @ x)) < 2e-4


@pytest.mark.parametrize("dim", [32, 64, 128, 256, 288, 640])
@pytest.mark.parametrize("signed", [True, False])
def test_lane_to_h32_mapping_vpt8_exact_with_tail(dim: int, signed: bool):
    rng = np.random.default_rng(200 + dim + int(signed))
    x = rng.normal(0.0, 1.5, size=(dim,)).astype(np.float32)
    w = rng.normal(0.0, 0.5, size=(dim,)).astype(np.float32)
    signs = _random_signs_np(rng, dim) if signed else None
    got = _sim_metal_h32_vpt8(x, signs)
    want = _fwht32_ref_np(x, signs, sign_mode="pre")
    assert float(np.max(np.abs(got - want))) < 2e-6
    w_rot = _fwht32_ref_np(w, signs, sign_mode="pre")
    assert abs(float(w_rot @ got) - float(w @ x)) < 2e-4


# ---------------------------------------------------------------------------
# 3. Module, Loader, Sanitize Fusion & Affine-Refusal Contracts (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("scale_dt", [mx.float16, mx.bfloat16])
def test_lut4_switch_linear_contract_and_dequant(group_size: int, signed: bool, scale_dt: mx.Dtype):
    rng = np.random.default_rng(300 + group_size + int(signed))
    e, out_d, in_d = 4, 32, 64
    w_np, s_np = _encode_random_lm4_np(rng, (e, out_d, in_d), group_size)
    sg_np = _random_signs_np(rng, in_d) if signed else None
    with mx.stream(mx.cpu):
        s_mx = mx.array(s_np).astype(scale_dt)
        s_ref = np.asarray(s_mx.astype(mx.float32), dtype=np.float32)
        mod = q4.Lut4SwitchLinear(
            in_d,
            out_d,
            e,
            group_size=group_size,
            scale_dtype=scale_dt,
            hadamard_block=32,
            sign_mode="pre",
            has_signs=signed,
            lut4_weight=mx.array(w_np, dtype=mx.uint32),
            scales=s_mx,
            hadamard_in_signs=(mx.array(sg_np, dtype=mx.int8) if signed else None),
        )
        # Distinct key contract: NO .weight attribute, biases is None.
        assert not hasattr(mod, "weight")
        with pytest.raises(AttributeError):
            _ = mod.weight
        assert mod.biases is None
        assert mod.mode == "lut4_lm"
        assert mod.bits == 4
        assert mod.group_size == group_size
        assert mod.hadamard_block == 32
        assert mod.sign_mode == "pre"
        expected_params = {"lut4_weight", "scales"} | ({"hadamard_in_signs"} if signed else set())
        assert set(mod.parameters().keys()) == expected_params

        # Idempotent to_quantized matches forge_lm4.py config entry; refuses affine/mismatch.
        assert (
            mod.to_quantized(
                bits=4,
                group_size=group_size,
                mode="lut4_lm",
                hadamard_block=32,
                sign_mode="pre",
                weight_key="lut4_weight",
            )
            is mod
        )
        with pytest.raises(ValueError):
            mod.to_quantized(bits=4, group_size=group_size, mode="affine")
        with pytest.raises(ValueError):
            mod.to_quantized(bits=8, group_size=group_size, mode="lut4_lm")
        with pytest.raises(ValueError):
            mod.to_quantized(bits=4, group_size=128, mode="lut4_lm")
        with pytest.raises(ValueError):
            mod.to_quantized(bits=4, group_size=group_size, mode="lut4_lm", weight_key="weight")

        # Affine helper refusals.
        with pytest.raises(eb_geom.Unfit, match="lut4_lm"):
            eb_geom._product(mod, "routed down", experts=e)
        with pytest.raises(eb_geom.Unfit, match="lut4_lm"):
            eb_geom.pack(mod)

        # Bit/float32-exact dequant vs offline reference (both rotated and unrotated).
        dq_rot = np.asarray(mod.dequantize_experts(unrotate=False), dtype=np.float32)
        ref_rot = _dequant_lm4_ref_np(w_np, s_ref, sg_np, group_size, unrotate=False)
        assert float(np.max(np.abs(dq_rot - ref_rot))) == 0.0

        dq_unrot = np.asarray(mod.dequantize_experts(unrotate=True), dtype=np.float32)
        ref_unrot = _dequant_lm4_ref_np(w_np, s_ref, sg_np, group_size, unrotate=True)
        assert float(np.max(np.abs(dq_unrot - ref_unrot))) < 2e-6


def test_moe_sorted_gather_nax_bypasses_lut4_to_prefill_tiles(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_gu(tokens, row_map, w, scales, biases, idx, **kw):
        calls.append(("gate_up", {"biases": biases, **kw}))
        return mx.ones((int(idx.shape[0]), 1, int(w.shape[1]) // 2), dtype=tokens.dtype)

    def fake_dn(tokens, w, scales, biases, idx, **kw):
        calls.append(("down", {"biases": biases, **kw}))
        return mx.ones((int(idx.shape[0]), 1, int(w.shape[1])), dtype=tokens.dtype)

    monkeypatch.setattr(pmt, "gate_up", fake_gu)
    monkeypatch.setattr(pmt, "down", fake_dn)
    with mx.stream(mx.cpu):
        tok = mx.zeros((4, 1, 64), dtype=mx.bfloat16)
        rm = mx.arange(4, dtype=mx.uint32)
        w = mx.zeros((2, 128, 8), dtype=mx.uint32)
        s = mx.ones((2, 128, 2), dtype=mx.float16)
        idx = mx.zeros((4,), dtype=mx.uint32)
        sg = mx.ones((64,), dtype=mx.int8)
        rw = mx.full((4,), 0.5, dtype=mx.float32)

        y_gu = msgn.gather_rows_qmm(
            tok, rm, w, s, None, idx,
            group_size=32, bits=4, mode="lut4_lm", swiglu=True,
            row_weights=rw, signs=sg, hadamard_block=32, sign_mode="pre",
        )
        assert y_gu is not None and tuple(y_gu.shape) == (4, 1, 64)
        assert calls[-1][0] == "gate_up"
        assert calls[-1][1]["biases"] is None
        assert calls[-1][1]["mode"] == "lut4_lm"
        assert calls[-1][1]["hadamard_block"] == 32

        y_dn = msgn.gather_rows_qmm(
            tok, rm, w, s, None, idx,
            group_size=32, bits=4, mode="lut4_lm", swiglu=False,
            signs=sg, hadamard_block=32, sign_mode="pre",
        )
        assert y_dn is not None and tuple(y_dn.shape) == (4, 1, 128)
        assert calls[-1][0] == "down"
        assert calls[-1][1]["biases"] is None
        assert calls[-1][1]["row_map"] is rm


def test_affine_helpers_refuse_lut4_and_none_biases():
    rng = np.random.default_rng(404)
    with mx.stream(mx.cpu):
        # Scale-only fake dict pretending to be affine with biases=None
        fake_no_bias = {
            "weight": mx.zeros((2, 64, 8), dtype=mx.uint32),
            "scales": mx.ones((2, 64, 2), dtype=mx.float16),
            "biases": None,
        }
        with pytest.raises(eb_geom.Unfit, match="biases=None"):
            eb_geom._product(fake_no_bias, "test", experts=2)
        with pytest.raises(eb_geom.Unfit, match="biases"):
            eb_geom.pack(fake_no_bias)

        tokens = mx.zeros((4, 1, 64), dtype=mx.bfloat16)
        row_map = mx.arange(4, dtype=mx.uint32)
        w = mx.zeros((2, 128, 8), dtype=mx.uint32)
        s = mx.ones((2, 128, 2), dtype=mx.float16)
        idx = mx.zeros((4,), dtype=mx.uint32)
        assert msgn.applies(tokens, row_map, w, s, None, idx, group_size=32, bits=4, mode="lut4_lm") is False
        assert pmt.gate_up_a8_applies(tokens, row_map, w, s, None, idx, group_size=32, bits=4, mode="lut4_lm") is False

        # _FusedGateUpSwitchGLU refuses _gu() and exposes no gu_weight.
        blk = _make_synthetic_moe_block_cpu(
            hidden=64, inter=64, shared_inter=64, num_experts=4, top_k=2, seed=405
        )
        assert not hasattr(blk.switch_mlp, "gu_weight")
        assert hasattr(blk.switch_mlp, "gu_lut4_weight")
        with pytest.raises(RuntimeError, match="lut4_lm"):
            blk.switch_mlp._gu(tokens, idx)

        # Uniform-4b affine stage-3 validator declines cleanly with ValueError (not AttributeError).
        with pytest.raises(ValueError):
            s3._validate_block_contract(blk, index=0)

        # Verify prefill_moe_tiles forces ON + min_rows=1 for lut4_lm even under M1-M4 fallback.
        old_fb = os.environ.get("MTPLX_FORCE_GPU_FAMILY_FALLBACK")
        old_gu = os.environ.pop(pmt.ENV_GATE_UP, None)
        old_dn = os.environ.pop(pmt.ENV_DOWN, None)
        try:
            os.environ["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = "1"
            assert pmt.gate_up_enabled(mode="lut4_lm") is True
            assert pmt.down_enabled(mode="lut4_lm") is True
            assert pmt.min_rows(mode="lut4_lm") == 1
            assert pmt.gate_up_enabled(mode="affine") is False
            assert pmt.down_enabled(mode="affine") is False
        finally:
            if old_fb is None:
                os.environ.pop("MTPLX_FORCE_GPU_FAMILY_FALLBACK", None)
            else:
                os.environ["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = old_fb
            if old_gu is not None:
                os.environ[pmt.ENV_GATE_UP] = old_gu
            if old_dn is not None:
                os.environ[pmt.ENV_DOWN] = old_dn
    _ = rng


@pytest.mark.parametrize(
    "label,routed_gs,down_mode,down_bits,down_gs,stream_dt,scale_dt,with_signs",
    [
        ("b1_g64_bf16_sf16", 64, "lut4_lm", 4, 64, mx.bfloat16, mx.float16, True),
        ("b1_g64_signless", 64, "lut4_lm", 4, 64, mx.bfloat16, mx.float16, False),
        ("b4_g32_bf16_sf16", 32, "lut4_lm", 4, 32, mx.bfloat16, mx.float16, True),
        ("b4_g32_fp16_sf16", 32, "lut4_lm", 4, 32, mx.float16, mx.float16, True),
        ("b4_g32_bf16_sbf16", 32, "lut4_lm", 4, 32, mx.bfloat16, mx.bfloat16, True),
        ("b4_plus_dn8_mixed", 32, "affine", 8, 64, mx.bfloat16, mx.float16, True),
        ("b8_g64_dn8_mixed", 64, "affine", 8, 64, mx.float16, mx.float16, True),
        ("affine_4b_g32_ctrl", 32, "affine", 4, 32, mx.bfloat16, mx.bfloat16, False),
    ],
)
def test_packing_and_contract_descriptors_pure_and_mixed(
    label: str,
    routed_gs: int,
    down_mode: str,
    down_bits: int,
    down_gs: int,
    stream_dt: mx.Dtype,
    scale_dt: mx.Dtype,
    with_signs: bool,
):
    routed_mode = "affine" if label.startswith("affine_") else "lut4_lm"
    blk = _make_synthetic_moe_block_cpu(
        hidden=256,
        inter=128,
        shared_inter=128,
        num_experts=8,
        top_k=4,
        routed_group=routed_gs,
        routed_mode=routed_mode,
        down_mode=down_mode,
        down_bits=down_bits,
        down_group=down_gs,
        stream_dtype=stream_dt,
        lut4_scale_dtype=scale_dt,
        with_signs=with_signs,
        hadamard_block=32 if routed_mode == "lut4_lm" else 0,
    )
    pk = mgv.packing_of(blk)
    assert pk.routed_mode == routed_mode
    assert pk.routed_down_mode == down_mode
    assert pk.eff_routed_down_mode == down_mode
    assert pk.routed_h32 == (routed_mode == "lut4_lm")
    assert pk.routed_down_h32 == (down_mode == "lut4_lm")
    assert pk.eff_routed_down_bits == down_bits
    assert pk.eff_routed_down_group == down_gs
    assert pk.has_shared is True

    for m in (1, 2, 3, 4, 8, 11, 16):
        reason = mgv._block_contract_reason(blk, rows=m)
        assert reason is None, f"{label} M={m} unexpectedly rejected: {reason}"
        ok, why = s3.moe_grouped_verify_compatible(blk, rows=m, dtype=stream_dt)
        assert ok is True and why is None, f"{label} M={m} stage3 compat failed: {why}"


@pytest.mark.parametrize("recipe", ["pure_g32", "pure_g64_signless", "mixed_b4_plus_dn8", "mixed_b8_dn8"])
def test_tiny_model_sanitize_quantize_strict_load(recipe: str):
    rng = np.random.default_rng(500 + hash(recipe) % 1000)
    routed_gs = 32 if recipe in ("pure_g32", "mixed_b4_plus_dn8") else 64
    include_signs = recipe != "pure_g64_signless"
    is_mixed = recipe.startswith("mixed_")

    qcfg_all: dict[str, Any] = {"bits": 4, "group_size": routed_gs, "mode": "affine"}
    had_cfg = {
        "enabled": True,
        "block_size": 32,
        "sign_mode": "pre",
        "signless": not include_signs,
        "signs_dtype": "int8",
        "signs_suffix": "hadamard_in_signs",
        "shared_gate_up_signs": True,
        "mode": "lut4_lm",
        "weight_key": "lut4_weight",
    }
    raw_weights: dict[str, mx.array] = {}
    for li in range(2):
        dm = "affine" if (is_mixed and li == 1) else "lut4_lm"
        lw, lq = _make_tiny_layer_weights(
            rng,
            li,
            routed_group=routed_gs,
            down_mode=dm,
            down_group=routed_gs,
            include_signs=include_signs,
            scale_dtype=mx.float16,
            stream_dtype=mx.bfloat16,
        )
        raw_weights.update(lw)
        qcfg_all.update(lq)

    model = _tiny_qwen4_model(num_layers=2, quantization=qcfg_all, hadamard=had_cfg)
    with mx.stream(mx.cpu):
        # Populate remaining non-MLP weights from the freshly initialized model.
        base_params = dict(nn.utils.tree_flatten(model.parameters()))
        for k, v in base_params.items():
            if ".mlp." not in k:
                raw_weights[k] = v.astype(mx.bfloat16)

        sanitized = model.sanitize(raw_weights)

        # Mirror mlx_lm.utils.load_model's nn.quantize predicate exactly.
        def class_predicate(p, m):
            if p in qcfg_all:
                return qcfg_all[p]
            if not hasattr(m, "to_quantized"):
                return False
            return f"{p}.scales" in sanitized

        nn.quantize(
            model,
            group_size=qcfg_all["group_size"],
            bits=qcfg_all["bits"],
            mode=qcfg_all["mode"],
            class_predicate=class_predicate,
        )
        model.load_weights(list(sanitized.items()), strict=True)

        # Verify both layers fused gate+up with distinct gu_lut4_weight and valid contracts.
        for li in range(2):
            blk = model.layers[li].mlp
            sw = blk.switch_mlp
            assert isinstance(sw, q4._FusedGateUpSwitchGLU)
            assert sw.mode == "lut4_lm"
            assert not hasattr(sw, "gu_weight")
            assert hasattr(sw, "gu_lut4_weight")
            assert sw.gu_biases is None
            assert (sw.gu_hadamard_in_signs is not None) == include_signs
            if is_mixed and li == 1:
                assert not isinstance(sw.down_proj, q4.Lut4SwitchLinear)
                assert sw.down_proj.mode == "affine"
                assert sw.down_proj.bits == 8
                assert sw.down_proj.group_size == 64
            else:
                assert isinstance(sw.down_proj, q4.Lut4SwitchLinear)
                assert not hasattr(sw.down_proj, "weight")
                assert sw.down_proj.biases is None
            assert mgv._block_contract_reason(blk, layer=model.layers[li], rows=4) is None
            assert mgv._block_contract_reason(blk, layer=model.layers[li], rows=1) is None
            assert mgv._block_contract_reason(blk, layer=model.layers[li], rows=16) is None


def test_sanitize_rejects_mismatched_signs_and_forbidden_keys():
    rng = np.random.default_rng(601)
    # 1. Mismatched gate_proj vs up_proj hadamard_in_signs -> ValueError
    lw_bad, lq_bad = _make_tiny_layer_weights(rng, 0, mismatched_gu_signs=True)
    model = _tiny_qwen4_model(num_layers=1, quantization=lq_bad)
    with pytest.raises(ValueError, match="byte-identical"):
        model.sanitize(lw_bad)

    # 2. Forbidden .weight coexisting with .lut4_weight on gate_proj -> ValueError
    lw_dup, lq_dup = _make_tiny_layer_weights(rng, 0)
    sw_pref = "language_model.model.layers.0.mlp.switch_mlp"
    lw_dup[f"{sw_pref}.gate_proj.weight"] = lw_dup[f"{sw_pref}.gate_proj.lut4_weight"]
    model2 = _tiny_qwen4_model(num_layers=1, quantization=lq_dup)
    with pytest.raises(ValueError, match="forbidden .weight"):
        model2.sanitize(lw_dup)

    # 3. Forbidden .biases on lut4_lm down_proj -> ValueError
    lw_bias, lq_bias = _make_tiny_layer_weights(rng, 0)
    lw_bias[f"{sw_pref}.down_proj.biases"] = lw_bias[f"{sw_pref}.down_proj.scales"]
    model3 = _tiny_qwen4_model(num_layers=1, quantization=lq_bias)
    with pytest.raises(ValueError, match="Forbidden .biases"):
        model3.sanitize(lw_bias)

    # 4. Invalid sign values (0 instead of {-1, +1}) -> ValueError
    lw_sg, lq_sg = _make_tiny_layer_weights(rng, 0)
    bad_sg = np.ones((64,), dtype=np.int8)
    bad_sg[3] = 0
    lw_sg[f"{sw_pref}.down_proj.hadamard_in_signs"] = mx.array(bad_sg, dtype=mx.int8)
    model4 = _tiny_qwen4_model(num_layers=1, quantization=lq_sg)
    with pytest.raises(ValueError, match=r"\{-1, \+1\}"):
        model4.sanitize(lw_sg)


def test_unfused_and_direct_load_weights_install_lut4_switch_linear(monkeypatch):
    rng = np.random.default_rng(701)
    lw, lq = _make_tiny_layer_weights(rng, 0)
    qcfg = {"bits": 4, "group_size": 32, "mode": "affine", **lq}
    model = _tiny_qwen4_model(num_layers=1, quantization=qcfg)
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "0")
    with mx.stream(mx.cpu):
        base_params = dict(nn.utils.tree_flatten(model.parameters()))
        for k, v in base_params.items():
            if ".mlp." not in k:
                lw[k] = v.astype(mx.bfloat16)
        sanitized = model.sanitize(lw)
        sw = model.layers[0].mlp.switch_mlp
        assert isinstance(sw.gate_proj, q4.Lut4SwitchLinear)
        assert isinstance(sw.up_proj, q4.Lut4SwitchLinear)
        assert isinstance(sw.down_proj, q4.Lut4SwitchLinear)

        def pred(p, m):
            if p in qcfg:
                return qcfg[p]
            return hasattr(m, "to_quantized") and f"{p}.scales" in sanitized

        nn.quantize(model, group_size=32, bits=4, mode="affine", class_predicate=pred)
        model.load_weights(list(sanitized.items()), strict=True)

    # Direct load_weights without sanitize also swaps SwitchLinear -> Lut4SwitchLinear.
    model_direct = _tiny_qwen4_model(num_layers=1, quantization=qcfg)
    with mx.stream(mx.cpu):
        sw_only = {k: v for k, v in lw.items() if ".switch_mlp." in k}
        model_direct.load_weights(list(sw_only.items()), strict=False)
        sw2 = model_direct.layers[0].mlp.switch_mlp
        assert isinstance(sw2.gate_proj, q4.Lut4SwitchLinear)
        assert isinstance(sw2.up_proj, q4.Lut4SwitchLinear)
        assert isinstance(sw2.down_proj, q4.Lut4SwitchLinear)


def test_cpu_forward_parity_vs_offline_dequant():
    rng = np.random.default_rng(801)
    hidden, inter, n_exp, top_k, rows = 64, 64, 4, 2, 5
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        blk = _make_synthetic_moe_block_cpu(
            hidden=hidden,
            inter=inter,
            shared_inter=inter,
            num_experts=n_exp,
            top_k=top_k,
            routed_group=32,
            routed_mode="lut4_lm",
            down_mode="lut4_lm",
            down_group=32,
            stream_dtype=mx.float16,
            lut4_scale_dtype=mx.float16,
            with_signs=True,
            seed=802,
        )
        x_np = rng.normal(0.0, 0.5, size=(1, rows, hidden)).astype(np.float16)
        inds_np = rng.integers(0, n_exp, size=(1, rows, top_k), dtype=np.int32)
        got = blk.switch_mlp(mx.array(x_np), mx.array(inds_np))
        mx.eval(got)
        got_np = np.asarray(got, dtype=np.float32)

        sw = blk.switch_mlp
        dn = sw.down_proj
        w_gu = _dequant_lm4_ref_np(
            np.asarray(sw.gu_lut4_weight),
            np.asarray(sw.gu_scales),
            np.asarray(sw.gu_hadamard_in_signs),
            32,
            unrotate=True,
        )
        w_dn = _dequant_lm4_ref_np(
            np.asarray(dn.lut4_weight),
            np.asarray(dn.scales),
            np.asarray(dn.hadamard_in_signs),
            32,
            unrotate=True,
        )
        want_np = np.zeros_like(got_np)
        for r in range(rows):
            xv = x_np[0, r].astype(np.float32)
            for s in range(top_k):
                e = int(inds_np[0, r, s])
                gu = (xv @ w_gu[e].T).astype(np.float16).astype(np.float32)
                g, u = gu[:inter], gu[inter:]
                h = ((g / (1.0 + np.exp(-g))) * u).astype(np.float16).astype(np.float32)
                want_np[0, r, s] = (h @ w_dn[e].T).astype(np.float16).astype(np.float32)

        diff = float(np.max(np.abs(got_np - want_np)))
        assert diff < 1e-2, f"CPU switch_mlp max_abs={diff}"
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 4. Offline Metal Compiler Checks (xcrun metal, CPU only) & TG <= 256
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows,hidden,inter,gs,sp,has_shared,stream_dt,scale_dt,h32,has_signs",
    [
        # Fast path (VPT=16, BLK=512) - Qwen4 shapes
        (4, 2048, 512, 32, True, True, mx.bfloat16, mx.float16, True, True),
        (4, 2048, 512, 64, True, True, mx.float16, mx.float16, True, True),
        (8, 2048, 512, 32, False, True, mx.bfloat16, mx.float16, True, True),
        (16, 2048, 512, 64, False, False, mx.bfloat16, mx.bfloat16, True, False),
        (4, 2048, 512, 32, True, False, mx.float16, mx.bfloat16, False, False),
        # Plain path (VPT=8, BLK=256, masked tail)
        (4, 256, 64, 32, True, True, mx.bfloat16, mx.float16, True, True),
        (4, 320, 64, 64, False, False, mx.float16, mx.float16, True, False),
    ],
)
def test_xcrun_metal_grouped_routed_glu_lut4(
    rows, hidden, inter, gs, sp, has_shared, stream_dt, scale_dt, h32, has_signs
):
    src = mgv.grouped_routed_glu_standalone_metal(
        rows,
        hidden,
        inter,
        8,
        4,
        gs,
        has_shared=has_shared,
        shared_inter=min(inter, 512),
        single_pass_gu=sp,
        stream_hint=True,
        dtype=stream_dt,
        routed_mode="lut4_lm",
        routed_h32=h32,
        has_signs=has_signs,
        scale_dtype=scale_dt,
    )
    assert "max_total_threads_per_threadgroup(128)" in src
    assert "kLm4Mag" in src
    assert "biases" not in src
    _compile_metal_offline(src, std="metal3.1", label=f"grouped_glu_m{rows}_h{hidden}_g{gs}_sp{int(sp)}")


@pytest.mark.parametrize(
    "rows,hidden,inter,gs,sp,stream_dt,scale_dt,has_signs",
    [
        (1, 2048, 512, 32, True, mx.bfloat16, mx.float16, True),
        (1, 2048, 512, 64, False, mx.float16, mx.float16, False),
        (3, 2048, 512, 32, True, mx.bfloat16, mx.float16, True),
        (2, 320, 64, 64, True, mx.bfloat16, mx.float16, True),
        (1, 256, 64, 32, False, mx.float16, mx.float16, False),
    ],
)
def test_xcrun_metal_folded_route_glu_shared_lut4(
    rows, hidden, inter, gs, sp, stream_dt, scale_dt, has_signs
):
    src = mgv.folded_route_glu_shared_standalone_metal(
        rows,
        hidden,
        inter,
        256,
        8,
        4,
        gs,
        has_shared=True,
        shared_inter=min(inter, 512),
        single_pass_gu=sp,
        dtype=stream_dt,
        routed_mode="lut4_lm",
        routed_h32=True,
        has_signs=has_signs,
        scale_dtype=scale_dt,
    )
    assert "max_total_threads_per_threadgroup(128)" in src
    assert "kLm4Mag" in src
    assert "const device bfloat* biases" not in src
    assert "const device half* biases" not in src
    _compile_metal_offline(src, std="metal3.1", label=f"folded_glu_m{rows}_h{hidden}_g{gs}_sp{int(sp)}")


@pytest.mark.parametrize(
    "rows,hidden,inter,top_k,gs,has_res,stream_dt,scale_dt,has_signs",
    [
        # Fast path (I=512, Qwen4) -> TG = (4+1)*32 = 160 <= 256
        (1, 2048, 512, 8, 32, True, mx.bfloat16, mx.float16, True),
        (4, 2048, 512, 8, 64, True, mx.float16, mx.float16, False),
        (8, 2048, 512, 8, 32, False, mx.bfloat16, mx.bfloat16, True),
        # Plain path (I=640, top_k=10 -> TG = (5+1)*32 = 192 <= 256; I=64 tail)
        (4, 2560, 640, 10, 64, True, mx.bfloat16, mx.float16, True),
        (1, 256, 64, 4, 32, False, mx.float16, mx.float16, False),
    ],
)
def test_xcrun_metal_fused_routed_down_shared_lut4(
    rows, hidden, inter, top_k, gs, has_res, stream_dt, scale_dt, has_signs
):
    src = mgv.fused_routed_down_shared_standalone_metal(
        rows,
        hidden,
        inter,
        top_k,
        4,
        gs,
        has_shared=True,
        shared_inter=inter,
        has_residual=has_res,
        dtype=stream_dt,
        routed_mode="lut4_lm",
        routed_h32=True,
        has_signs=has_signs,
        scale_dtype=scale_dt,
    )
    routed_sgs = 5 if top_k == 10 else min(top_k, 4)
    tg = (routed_sgs + 1) * 32
    assert tg <= 256
    assert f"max_total_threads_per_threadgroup({tg})" in src
    assert "kLm4Mag" in src
    _compile_metal_offline(src, std="metal3.1", label=f"fused_down_m{rows}_i{inter}_g{gs}")


@pytest.mark.parametrize(
    "hidden,inter,gs,stream_dt,scale_dt,has_signs",
    [
        (2048, 512, 32, mx.bfloat16, mx.float16, True),
        (2048, 512, 64, mx.float16, mx.float16, False),
        (2560, 640, 64, mx.bfloat16, mx.float16, True),
        (256, 64, 32, mx.float16, mx.bfloat16, False),
    ],
)
def test_xcrun_metal_grouped_routed_down_lut4(
    hidden, inter, gs, stream_dt, scale_dt, has_signs
):
    src = mgv.grouped_routed_down_standalone_metal(
        hidden,
        inter,
        4,
        gs,
        dtype=stream_dt,
        routed_mode="lut4_lm",
        routed_h32=True,
        has_signs=has_signs,
        scale_dtype=scale_dt,
    )
    assert "max_total_threads_per_threadgroup(64)" in src
    assert "kLm4Mag" in src
    _compile_metal_offline(src, std="metal3.1", label=f"grouped_down_i{inter}_g{gs}")


def test_xcrun_metal_affine_controls_compile_cleanly():
    _compile_metal_offline(
        mgv.grouped_routed_glu_standalone_metal(4, 2048, 512, 8, 4, 32, has_shared=True),
        std="metal3.1",
        label="affine_grouped_glu",
    )
    _compile_metal_offline(
        mgv.folded_route_glu_shared_standalone_metal(1, 2048, 512, 256, 8, 4, 32),
        std="metal3.1",
        label="affine_folded_glu",
    )
    _compile_metal_offline(
        mgv.fused_routed_down_shared_standalone_metal(4, 2048, 512, 8, 8, 64),
        std="metal3.1",
        label="affine_fused_down_8b",
    )
    _compile_metal_offline(
        mgv.grouped_routed_down_standalone_metal(2048, 512, 8, 64),
        std="metal3.1",
        label="affine_grouped_down_8b",
    )


@pytest.mark.parametrize(
    "dtype,scale_dtype,gs,kd,nd,paired,mapped,rg,lut4",
    [
        # Qwen4 gate_up (fused) & down across RG=1,2,3,4 (TG <= 256, SRAM <= 18 KiB)
        (mx.bfloat16, mx.float16, 32, 2048, 1024, True, True, 2, True),
        (mx.bfloat16, mx.float16, 64, 2048, 1024, True, True, 4, True),
        (mx.float16, mx.float16, 32, 512, 2048, False, False, 1, True),
        (mx.float16, mx.float16, 64, 512, 2048, False, True, 3, True),
        (mx.bfloat16, mx.bfloat16, 32, 512, 2048, False, False, 4, True),
        # Affine 8b/g64 down control (mixed packs)
        (mx.bfloat16, mx.bfloat16, 64, 512, 2048, False, False, 2, False),
    ],
)
def test_xcrun_metal_prefill_moe_tiles_simd(
    dtype, scale_dtype, gs, kd, nd, paired, mapped, rg, lut4
):
    bits = 4 if lut4 else 8
    src = pmt.prefill_moe_tiles_simd_standalone_metal(
        dtype=dtype,
        scale_dtype=scale_dtype,
        group_size=gs,
        bits=bits,
        kd=kd,
        nd=nd,
        ed=256,
        mapped=mapped,
        paired=paired,
        lut4=lut4,
        rg=rg,
        wn=2,
    )
    assert 32 * rg * 2 <= 256
    _compile_metal_offline(
        src,
        std="metal3.1",
        label=f"prefill_simd_lut4{int(lut4)}_p{int(paired)}_g{gs}_rg{rg}",
    )


def test_xcrun_metal_prefill_moe_tiles_simd_separate_up():
    src = pmt.prefill_moe_tiles_simd_standalone_metal(
        dtype=mx.bfloat16,
        scale_dtype=mx.float16,
        group_size=32,
        bits=4,
        kd=2048,
        nd=512,
        ud=512,
        uoff=0,
        outc=512,
        ed=256,
        mapped=True,
        paired=True,
        lut4=True,
        rg=2,
        wn=2,
    )
    _compile_metal_offline(src, std="metal3.1", label="prefill_simd_lut4_sep_up")


@pytest.mark.parametrize(
    "dtype,scale_dtype,gs,kd,nd,paired,mapped,tiling,lut4",
    [
        (mx.bfloat16, mx.float16, 32, 2048, 1024, True, True, pmt.Plan(2, 2, 2, True, 32), True),
        (mx.bfloat16, mx.float16, 64, 2048, 1024, True, True, pmt.Plan(2, 2, 3, True, 0), True),
        (mx.float16, mx.float16, 32, 512, 2048, False, False, pmt.Plan(2, 4, 4, True, 32), True),
        (mx.float16, mx.float16, 64, 512, 2048, False, True, pmt.Plan(2, 2, 2, False, 0), True),
        (mx.bfloat16, mx.bfloat16, 64, 512, 2048, False, False, pmt.Plan(2, 4, 4, True, 32), False),
    ],
)
def test_xcrun_metal_prefill_moe_tiles_nax_metal4(
    dtype, scale_dtype, gs, kd, nd, paired, mapped, tiling, lut4
):
    bits = 4 if lut4 else 8
    src = pmt.prefill_moe_tiles_nax_standalone_metal(
        dtype=dtype,
        scale_dtype=scale_dtype,
        group_size=gs,
        bits=bits,
        kd=kd,
        nd=nd,
        ed=256,
        mapped=mapped,
        paired=paired,
        lut4=lut4,
        tiling=tiling,
    )
    assert tiling.threads <= 256
    _compile_metal_offline(
        src,
        std="metal4.0",
        label=f"prefill_nax_lut4{int(lut4)}_p{int(paired)}_g{gs}_db{int(tiling.db)}",
    )


def _promote_dummy_biases_to_constant(source: str, metal_type: str) -> str:
    """Match MLX 0.32.2 ``mx.fast.metal_kernel`` instantiation when 2-byte dummy biases
    are promoted to the ``constant`` address space inside ``template <typename T, bool LUT4>``."""
    import re

    old_b = f"const device {metal_type}* biases [[buffer(3)]]"
    new_b = f"const constant {metal_type}* biases [[buffer(3)]]"
    old_bu = f"const device {metal_type}* biases_u [[buffer(6)]]"
    new_bu = f"const constant {metal_type}* biases_u [[buffer(6)]]"
    assert old_b in source, f"missing expected biases declaration ({old_b})"
    assert old_bu in source, f"missing expected biases_u declaration ({old_bu})"
    out = source.replace(old_b, new_b, 1).replace(old_bu, new_bu, 1)

    t_decl = f"using T = {metal_type};\n"
    lut4_decl = "constant constexpr bool LUT4 = true;\n"
    assert t_decl in out and lut4_decl in out
    out = out.replace(t_decl, "", 1).replace(lut4_decl, "", 1)

    m_kern = re.search(
        r"(\[\[kernel,\s*max_total_threads_per_threadgroup\(\d+\)\]\]\nvoid\s+(\w+)\s*\((.*?)\)\s*\{)",
        out,
        re.S,
    )
    assert m_kern is not None, "missing standalone kernel signature"
    fn_name = m_kern.group(2)
    raw_params = m_kern.group(3)
    param_types = [
        re.sub(r"\s+\w+\s*(?:\[\[.*?\]\])?\s*$", "", p.strip())
        for p in raw_params.split(",")
        if p.strip()
    ]
    out = out.replace(m_kern.group(1), f"template <typename T, bool LUT4>\n{m_kern.group(1)}", 1)
    out += (
        f'\ntemplate [[host_name("{fn_name}_const_bias_inst")]] [[kernel]] '
        f"void {fn_name}<{metal_type}, true>({', '.join(param_types)});\n"
    )
    return out


@pytest.mark.parametrize(
    "dtype,metal_type,paired,mapped",
    [
        (mx.bfloat16, "bfloat", True, True),
        (mx.bfloat16, "bfloat", False, False),
        (mx.float16, "half", True, True),
        (mx.float16, "half", False, False),
    ],
)
def test_xcrun_metal_prefill_moe_tiles_constant_dummy_biases_lut4(
    dtype, metal_type, paired, mapped
):
    """P0-1 regression guard: NAX and SIMD LUT4=true compile when biases/biases_u are constant."""
    kd, nd = (2048, 1024) if paired else (512, 2048)
    simd_src = pmt.prefill_moe_tiles_simd_standalone_metal(
        dtype=dtype,
        scale_dtype=mx.float16,
        group_size=32,
        bits=4,
        kd=kd,
        nd=nd,
        ed=256,
        mapped=mapped,
        paired=paired,
        lut4=True,
        rg=2,
        wn=2,
    )
    _compile_metal_offline(
        _promote_dummy_biases_to_constant(simd_src, metal_type),
        std="metal3.1",
        label=f"prefill_simd_const_bias_{metal_type}_p{int(paired)}",
    )

    nax_src = pmt.prefill_moe_tiles_nax_standalone_metal(
        dtype=dtype,
        scale_dtype=mx.float16,
        group_size=32,
        bits=4,
        kd=kd,
        nd=nd,
        ed=256,
        mapped=mapped,
        paired=paired,
        lut4=True,
        tiling=pmt.Plan(2, 2, 2, True, 32),
    )
    _compile_metal_offline(
        _promote_dummy_biases_to_constant(nax_src, metal_type),
        std="metal4.0",
        label=f"prefill_nax_const_bias_{metal_type}_p{int(paired)}",
    )


# ---------------------------------------------------------------------------
# 5. Stage-3D GPU Parity Canary (marked @pytest.mark.gpu; NOT run during S2 Q1)
# ---------------------------------------------------------------------------


def _fixture_seed(name: str) -> int:
    """Deterministic cross-interpreter seed independent of PYTHONHASHSEED."""
    return int(zlib.crc32(name.encode("utf-8")) % 100_000)


def _current_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=False,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else "unknown"
    except OSError:
        return "unknown"


_PARITY_TOLERANCE_CONTRACT: dict[str, Any] = {
    "decode_fp16_max_abs": "max(1e-2, 2 * fp16_ulp(w_peak))",
    "decode_fp16_rationale": (
        "ULP-aware FP16 bound: at peak |w| around 39.38 (e.g. pure_g32_fp16_signed), "
        "fp16_ulp(39.38) = 0.03125 so max_abs = 0.015625 is 0.5 ULP (kl ~ 8.5e-9)."
    ),
    "decode_bf16_max_abs": 2e-2,
    "prefill_fp16_max_abs": 1e-2,
    "fp16_min_cos": 0.9999,
    "bf16_min_cos": 0.9995,
    "max_kl": 1e-3,
}


def _mean_softmax_kl(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    a = ref_logits.astype(np.float64)
    b = cand_logits.astype(np.float64)
    a = a - np.max(a, axis=-1, keepdims=True)
    b = b - np.max(b, axis=-1, keepdims=True)
    la = a - np.log(np.sum(np.exp(a), axis=-1, keepdims=True))
    lb = b - np.log(np.sum(np.exp(b), axis=-1, keepdims=True))
    pa = np.exp(la)
    return float(np.mean(np.sum(pa * (la - lb), axis=-1)))


def run_gpu_parity_canary(*, verbose: bool = True) -> dict[str, Any]:
    """Run 64-position + M={1,4,8,16,17,64} GPU numeric parity across NAX & forced SIMD."""
    if not mx.metal.is_available():
        raise RuntimeError("Metal GPU unavailable for GPU parity canary")

    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(20261207)
    results: list[dict[str, Any]] = []
    # Fixed linear readout for KL divergence check across hidden -> 256 pseudo-vocab.
    head_w = rng.normal(0.0, 0.25, size=(512, 256)).astype(np.float32)

    configs = [
        ("pure_g32_fp16_signed", 512, 512, 16, 4, 32, "lut4_lm", 4, 32, mx.float16, mx.float16, True),
        ("pure_g64_fp16_signless", 512, 512, 16, 4, 64, "lut4_lm", 4, 64, mx.float16, mx.float16, False),
        ("pure_g32_bf16_sf16", 512, 512, 16, 4, 32, "lut4_lm", 4, 32, mx.bfloat16, mx.float16, True),
        ("mixed_dn8_fp16", 512, 512, 16, 4, 32, "affine", 8, 64, mx.float16, mx.float16, True),
        ("plain_vpt8_fp16", 256, 128, 8, 4, 32, "lut4_lm", 4, 32, mx.float16, mx.float16, True),
    ]

    for name, h, inter, n_exp, tk, r_gs, dn_mode, dn_bits, dn_gs, s_dt, sc_dt, signed in configs:
        # Use num_experts=128 when testing folded route M=1 on fast path.
        e_cnt = 128 if (name == "pure_g32_fp16_signed") else n_exp
        seed = _fixture_seed(name)
        blk = _make_synthetic_moe_block_cpu(
            hidden=h,
            inter=inter,
            shared_inter=inter,
            num_experts=e_cnt,
            top_k=tk,
            routed_group=r_gs,
            routed_mode="lut4_lm",
            down_mode=dn_mode,
            down_bits=dn_bits,
            down_group=dn_gs,
            stream_dtype=s_dt,
            lut4_scale_dtype=sc_dt,
            with_signs=signed,
            seed=seed,
        )
        proj_head = head_w[:h, :]

        # A) Decode / verify widths M = 1, 4, 8, 16 via moe_grouped_verify
        for m in (1, 4, 8, 16):
            x = mx.array(rng.normal(0.0, 0.25, size=(1, m, h)).astype(np.float32)).astype(s_dt)
            want = mgv._lut4_block_reference(blk, x)
            got = mgv.forward(blk, x, down_mode="auto")
            mx.eval(want, got)
            wf = np.asarray(want.astype(mx.float32)).reshape(m, h)
            gf = np.asarray(got.astype(mx.float32)).reshape(m, h)
            max_abs = float(np.max(np.abs(gf - wf)))
            cos = float(np.sum(wf * gf) / max(np.linalg.norm(wf) * np.linalg.norm(gf), 1e-12))
            kl = _mean_softmax_kl(wf @ proj_head, gf @ proj_head)
            w_peak = max(1.0, float(np.max(np.abs(wf))))
            fp16_ulp = float(np.spacing(np.float16(min(w_peak, 65000.0))))
            max_tol = 2e-2 if s_dt == mx.bfloat16 else max(1e-2, 2.0 * fp16_ulp)
            min_cos = 0.9995 if s_dt == mx.bfloat16 else 0.9999
            assert cos > min_cos, f"{name} M={m} cos={cos}"
            assert kl < 1e-3, f"{name} M={m} kl={kl}"
            if s_dt == mx.float16:
                assert max_abs < max_tol, f"{name} M={m} max_abs={max_abs}"
            results.append(
                {
                    "config": name,
                    "seed": seed,
                    "lane": "moe_grouped_verify",
                    "M": m,
                    "max_abs": max_abs,
                    "max_tol": max_tol,
                    "w_peak": w_peak,
                    "fp16_ulp": fp16_ulp,
                    "cos": cos,
                    "kl": kl,
                }
            )

        # B) Prefill M = 64 & tail M = 17 under both NAX and forced non-NAX SIMD
        old_fb = os.environ.get("MTPLX_FORCE_GPU_FAMILY_FALLBACK")
        try:
            for fb_val, backend_tag in (("0", "nax_or_native"), ("1", "forced_simd")):
                os.environ["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = fb_val
                for m in (17, 64):
                    x = mx.array(rng.normal(0.0, 0.25, size=(1, m, h)).astype(np.float32)).astype(s_dt)
                    gates = mx.softmax(blk.gate(x), axis=-1, precise=True)
                    inds = mx.argpartition(gates, kth=-tk, axis=-1)[..., -tk:]
                    got = blk.switch_mlp(x, inds)
                    mx.eval(got, inds)
                    # Independent offline reference on all rows (small synthetic dims)
                    scores = mx.ones((1, m, tk), dtype=s_dt) / float(tk)
                    got_comb = (got * scores[..., None]).sum(axis=-2)
                    mx.eval(got_comb)
                    x_np = np.asarray(x.astype(mx.float32)).reshape(m, h)
                    inds_np = np.asarray(inds).reshape(m, tk)
                    w_gu = _dequant_lm4_ref_np(
                        np.asarray(blk.switch_mlp.gu_lut4_weight),
                        np.asarray(blk.switch_mlp.gu_scales.astype(mx.float32)),
                        None if blk.switch_mlp.gu_hadamard_in_signs is None else np.asarray(blk.switch_mlp.gu_hadamard_in_signs),
                        r_gs,
                        unrotate=True,
                    )
                    if dn_mode == "lut4_lm":
                        w_dn = _dequant_lm4_ref_np(
                            np.asarray(blk.switch_mlp.down_proj.lut4_weight),
                            np.asarray(blk.switch_mlp.down_proj.scales.astype(mx.float32)),
                            None if blk.switch_mlp.down_proj.hadamard_in_signs is None else np.asarray(blk.switch_mlp.down_proj.hadamard_in_signs),
                            dn_gs,
                            unrotate=True,
                        )
                    else:
                        dn_p = blk.switch_mlp.down_proj
                        w_dn = np.asarray(
                            mx.dequantize(dn_p.weight, dn_p.scales, dn_p.biases, group_size=dn_gs, bits=dn_bits).astype(mx.float32)
                        )
                    ref_comb = np.zeros((m, h), dtype=np.float32)
                    for r in range(m):
                        acc_r = np.zeros((h,), dtype=np.float32)
                        for s_i in range(tk):
                            e_i = int(inds_np[r, s_i])
                            gu_v = x_np[r] @ w_gu[e_i].T
                            gv, uv = gu_v[:inter], gu_v[inter:]
                            hv = (gv / (1.0 + np.exp(-gv))) * uv
                            acc_r += (hv @ w_dn[e_i].T) / float(tk)
                        ref_comb[r] = acc_r
                    gf = np.asarray(got_comb.astype(mx.float32)).reshape(m, h)
                    max_abs = float(np.max(np.abs(gf - ref_comb)))
                    cos = float(np.sum(ref_comb * gf) / max(np.linalg.norm(ref_comb) * np.linalg.norm(gf), 1e-12))
                    kl = _mean_softmax_kl(ref_comb @ proj_head, gf @ proj_head)
                    min_cos = 0.9995 if s_dt == mx.bfloat16 else 0.9999
                    assert cos > min_cos, f"{name} {backend_tag} M={m} cos={cos}"
                    assert kl < 1e-3, f"{name} {backend_tag} M={m} kl={kl}"
                    if s_dt == mx.float16:
                        assert max_abs < 1e-2, f"{name} {backend_tag} M={m} max_abs={max_abs}"
                    results.append(
                        {
                            "config": name,
                            "seed": seed,
                            "lane": f"prefill_{backend_tag}",
                            "M": m,
                            "max_abs": max_abs,
                            "cos": cos,
                            "kl": kl,
                        }
                    )
        finally:
            if old_fb is None:
                os.environ.pop("MTPLX_FORCE_GPU_FAMILY_FALLBACK", None)
            else:
                os.environ["MTPLX_FORCE_GPU_FAMILY_FALLBACK"] = old_fb

    summary = {
        "ok": True,
        "git_sha": _current_git_sha(),
        "seed_scheme": "zlib.crc32(name.encode('utf-8')) % 100_000",
        "tolerance_contract": dict(_PARITY_TOLERANCE_CONTRACT),
        "cases": len(results),
        "results": results,
    }
    if verbose:
        print(json.dumps(summary, indent=2))
    return summary


@pytest.mark.gpu
def test_gpu_parity_canary_stage3d():
    summary = run_gpu_parity_canary(verbose=False)
    assert summary["ok"] is True
    assert summary["cases"] > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="W2-D lut4_lm Stage-3D GPU parity canary")
    parser.add_argument("--gpu-parity", action="store_true", help="Run GPU parity canary (requires GPU lock)")
    args = parser.parse_args()
    if args.gpu_parity:
        run_gpu_parity_canary(verbose=True)
    else:
        raise SystemExit(pytest.main(["-rs", "-m", "not gpu", __file__]))
