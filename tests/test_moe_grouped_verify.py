"""Class-A bit-exact tests for ``mtplx.kernels.moe_grouped_verify``.

Covers synthetic tensors ONLY (no real model loads):
- Capability gate & geometry/packing validation
- Metal CSR expert-grouping pre-pass (identical, disjoint, single-expert, mixed, compiled)
- Coalesced routed gate/up + SwiGLU and coalesced routed down across:
  * Qwen4-35B-A3B (H=2048, I=512, E=256, K=8): Bare Speed, Optimized Speed, Optimized Quality
  * Flash-Next (H=2560, I=640, E=512, K=10): Optimized Speed & Optimized Quality (plain qmv_impl down)
  * General (H=768, I=384, E=128, K=4) & (H=640, I=192, E=96, K=6) (plain qmv_impl gate/up & down)
  * Widths M in (2, 3, 4, 8, 9, 13, 16), bfloat16 and float16, sharp cancelling rows & -0.0
- Coalesced stride-8 weighted reduction + inline shared down + hyper residual tail
- Fused route_logits_shared + route_tail_grouped (1-TG fused, 2-launch split, and general fallback)
- End-to-end ``SparseMoeBlock`` + ``_hyper_residual_write`` in grouped, hybrid, and auto modes,
  both ``mx.compile`` and eager, plus ``install`` / ``serves`` / ``launch_cuts`` probe.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx.attention_context import attention_phase
from mtplx.compile_state import compiled_step_body
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.models.qwen4_exp import (
    DecoderLayer,
    SparseMoeBlock,
    _FusedGateUpMLP,
    _FusedGateUpSwitchGLU,
    _hyper_residual_write,
)

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels require GPU")


# ---------------------------------------------------------------------------
# Synthetic helpers (pure synthetic tensors, zero real weights)
# ---------------------------------------------------------------------------


def _fast_qpack(
    key,
    shape_prefix: tuple[int, ...],
    cols: int,
    *,
    bits: int,
    group: int,
    spread: float = 0.05,
    dtype=mx.bfloat16,
):
    k1, k2, k3 = mx.random.split(key, 3)
    words_per_row = cols * bits // 32
    groups_per_row = cols // group
    weights = mx.random.randint(
        -(2**31), 2**31 - 1, (*shape_prefix, words_per_row), dtype=mx.int32, key=k1
    ).view(mx.uint32)
    span = spread * (0.7 + 0.6 * mx.random.uniform(shape=(*shape_prefix, groups_per_row), key=k2))
    scales = (2.0 * span / float((1 << bits) - 1)).astype(dtype)
    biases = (-span * (0.9 + 0.2 * mx.random.uniform(shape=(*shape_prefix, groups_per_row), key=k3))).astype(dtype)
    mx.eval(weights, scales, biases)
    return weights, scales, biases


def _qlinear(key, out_dims: int, in_dims: int, *, bits: int, group: int, spread: float = 0.05, dtype=mx.bfloat16):
    w, s, b = _fast_qpack(key, (out_dims,), in_dims, bits=bits, group=group, spread=spread, dtype=dtype)
    proj = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(proj)
    proj.weight = w
    proj.scales = s
    proj.biases = b
    proj.group_size = int(group)
    proj.bits = int(bits)
    proj.mode = "affine"
    return proj


def _qswitch_linear(
    key, num_experts: int, out_dims: int, in_dims: int, *, bits: int, group: int, spread: float = 0.05, dtype=mx.bfloat16
):
    w, s, b = _fast_qpack(key, (num_experts, out_dims), in_dims, bits=bits, group=group, spread=spread, dtype=dtype)
    proj = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(proj)
    proj.weight = w
    proj.scales = s
    proj.biases = b
    proj.group_size = int(group)
    proj.bits = int(bits)
    proj.mode = "affine"
    return proj


def _synthetic_layer(
    packing: mgv.GroupedMoePacking,
    seed: int,
    *,
    hidden: int = 2048,
    num_experts: int = 256,
    top_k: int = 8,
    inter: int = 512,
    shared_inter: int = 512,
    hc_count: int = 4,
    norm_topk_prob: bool = True,
    dtype=mx.bfloat16,
) -> DecoderLayer:
    keys = mx.random.split(mx.random.key(seed), 6)

    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts = int(num_experts)
    block.top_k = int(top_k)
    block.norm_topk_prob = bool(norm_topk_prob)
    block.sharding_group = None

    block.gate = _qlinear(
        keys[0], num_experts, hidden, bits=packing.router_bits, group=packing.router_group, spread=0.05, dtype=dtype
    )
    block.shared_expert_gate = _qlinear(
        keys[1], 1, hidden, bits=packing.shared_bits, group=packing.shared_group, spread=0.05, dtype=dtype
    )

    rgu_w, rgu_s, rgu_b = _fast_qpack(
        keys[2], (num_experts, 2 * inter), hidden, bits=packing.routed_bits, group=packing.routed_group, spread=0.04, dtype=dtype
    )
    rdown = _qswitch_linear(
        keys[3], num_experts, hidden, inter, bits=packing.routed_bits, group=packing.routed_group, spread=0.05, dtype=dtype
    )
    block.switch_mlp = _FusedGateUpSwitchGLU(
        rdown, rgu_w, rgu_s, rgu_b, group_size=packing.routed_group, bits=packing.routed_bits, mode="affine"
    )

    sgu_w, sgu_s, sgu_b = _fast_qpack(
        keys[4], (2 * shared_inter,), hidden, bits=packing.shared_bits, group=packing.shared_group, spread=0.03, dtype=dtype
    )
    sdown = _qlinear(
        keys[5], hidden, shared_inter, bits=packing.shared_bits, group=packing.shared_group, spread=0.05, dtype=dtype
    )
    block.shared_expert = _FusedGateUpMLP(
        sdown, sgu_w, sgu_s, sgu_b, group_size=packing.shared_group, bits=packing.shared_bits, mode="affine"
    )

    layer = DecoderLayer.__new__(DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_linear = False
    layer.mlp = block
    layer._hc = int(hc_count)
    layer.mlp_hyper_connection = SimpleNamespace(
        hc_count=int(hc_count),
        hidden_size=int(hidden),
        hc_norm=SimpleNamespace(weight=mx.ones((hc_count * hidden,), dtype=dtype)),
        block_inject_weight=SimpleNamespace(weight=mx.zeros((hc_count, hc_count * hidden), dtype=dtype)),
    )
    return layer


def _sharp_matrix(key, rows: int, cols: int, dtype=mx.bfloat16) -> mx.array:
    """Build sharp inputs with large cancelling terms, zeros, -0.0, and SiLU boundary values."""

    base = (mx.random.normal((rows, cols), key=key) * 2.5).astype(dtype)
    if rows >= 2:
        # Row 0: alternating +20 / -20 cancellation stress + -6.84375 SiLU boundary
        idx = mx.arange(cols)
        cancel = mx.where((idx % 2) == 0, mx.array(20.0, dtype=dtype), mx.array(-20.0, dtype=dtype))
        r0 = mx.where(idx == 0, mx.array(-6.84375, dtype=dtype), cancel)
        # Row 1: mix of -0.0, +0.0, and sharp peaks
        r1 = mx.where((idx % 4) == 0, mx.array(-0.0, dtype=dtype), base[1])
        parts = [r0[None, :], r1[None, :]]
        if rows > 2:
            parts.append(base[2:])
        out = mx.concatenate(parts, axis=0)
    else:
        out = base
    mx.eval(out)
    return out


def _make_overlap_ids(m: int, k: int, e: int, target_unique: int, seed: int) -> mx.array:
    rng = random.Random(seed)
    pool = rng.sample(range(e), target_unique)
    rows = [set() for _ in range(m)]
    for idx, exp in enumerate(pool):
        rows[idx % m].add(exp)
    for r in range(m):
        avail = [exp for exp in pool if exp not in rows[r]]
        rows[r].update(rng.sample(avail, k - len(rows[r])))
    mat = [list(s) for s in rows]
    for row in mat:
        rng.shuffle(row)
    arr = mx.array(mat, dtype=mx.uint32)
    mx.eval(arr)
    return arr


def _assert_bit_exact(want: mx.array, got: mx.array, label: str = "") -> None:
    mx.eval(want, got)
    assert want.shape == got.shape, f"{label}: shape {got.shape} != {want.shape}"
    assert want.dtype == got.dtype, f"{label}: dtype {got.dtype} != {want.dtype}"
    assert launch_cuts.bits_equal(want, got), (
        f"{label}: bit mismatch (max_abs_diff={float(mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32))).item())})"
    )
    assert bool(mx.array_equal(want, got).item()), f"{label}: mx.array_equal False"
    max_diff = float(mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32))).item())
    assert max_diff == 0.0, f"{label}: max_abs_diff={max_diff}"


def _run_compiled(fn, *args):
    with attention_phase("decode_verify"), compiled_step_body():
        out = mx.compile(fn)(*args)
        mx.eval(out)
    return out


def _run_eager(fn, *args):
    with attention_phase("decode_verify"):
        out = fn(*args)
        mx.eval(out)
    return out


# ---------------------------------------------------------------------------
# 1. Capability gates, dispatch helpers, and launch_cuts registration
# ---------------------------------------------------------------------------


def test_supported_capability_gate():
    # Qwen4-35B-A3B across all 3 packings, M=2..16, bf16 & fp16
    for packing in (mgv.BARE_SPEED, mgv.OPTIMIZED_SPEED, mgv.OPTIMIZED_QUALITY):
        for dtype in (mx.bfloat16, mx.float16):
            for m in (2, 3, 4, 8, 9, 13, 16):
                assert mgv.supported(
                    2048, 512, 256, 8, rows=m,
                    routed_bits=packing.routed_bits, routed_group=packing.routed_group,
                    shared_bits=packing.shared_bits, shared_group=packing.shared_group,
                    dtype=dtype,
                )

    # Flash-Next across M=2..16
    for m in (2, 4, 8, 9, 13, 16):
        assert mgv.supported(2560, 640, 512, 10, rows=m, routed_bits=4, routed_group=32, shared_bits=8, shared_group=64)
        assert mgv.supported(2560, 640, 512, 10, rows=m, routed_bits=8, routed_group=64, shared_bits=8, shared_group=64)

    # General (H % 64 == 0, I % 8 == 0, 1 <= K <= 16)
    assert mgv.supported(768, 384, 128, 4, rows=4, routed_bits=4, routed_group=32, shared_bits=8, shared_group=64)
    assert mgv.supported(640, 192, 64, 1, rows=16, routed_bits=4, routed_group=64, shared_bits=4, shared_group=64)
    assert mgv.supported(1024, 256, 32, 16, rows=16, routed_bits=8, routed_group=64, shared_bits=8, shared_group=64)

    # Rejected cases
    assert not mgv.supported(2048, 512, 256, 8, rows=1)
    assert not mgv.supported(2048, 512, 256, 8, rows=17)
    assert not mgv.supported(2048, 512, 256, 0, rows=4)
    assert not mgv.supported(2048, 512, 256, 17, rows=4)
    assert not mgv.supported(2000, 512, 256, 8, rows=4)  # H % 64 != 0
    assert not mgv.supported(2048, 510, 256, 8, rows=4)  # I % 8 != 0
    assert not mgv.supported(2048, 512, 256, 8, rows=4, routed_bits=2)
    assert not mgv.supported(2048, 512, 256, 8, rows=4, routed_group=128)
    assert not mgv.supported(2048, 512, 256, 8, rows=4, dtype=mx.float32)
    assert not mgv.supported(2048, 512, 4, 8, rows=4)  # K > E


def test_routed_uses_fast_rules():
    # Qwen4-35B-A3B: fast for both gate/up and down in 4-bit and 8-bit
    assert mgv.routed_uses_fast(2048, 1024, 4) is True
    assert mgv.routed_uses_fast(512, 2048, 4) is True
    assert mgv.routed_uses_fast(2048, 1024, 8) is True
    assert mgv.routed_uses_fast(512, 2048, 8) is True
    # Flash-Next: fast for gate/up (2560 % 512 == 0), plain for down (640 % 512 != 0 and 640 % 256 != 0)
    assert mgv.routed_uses_fast(2560, 1280, 4) is True
    assert mgv.routed_uses_fast(2560, 1280, 8) is True
    assert mgv.routed_uses_fast(640, 2560, 4) is False
    assert mgv.routed_uses_fast(640, 2560, 8) is False
    # General non-multiple-of-512
    assert mgv.routed_uses_fast(768, 768, 4) is False
    assert mgv.routed_uses_fast(768, 768, 8) is True


def test_resolve_down_mode_policy():
    g35 = mgv.GroupedMoeGeometry(hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512)
    gfn = mgv.GroupedMoeGeometry(hidden=2560, num_experts=512, top_k=10, inter=640, shared_inter=640)
    # 35B Q4 BF16 with residual: hybrid at M <= 10, grouped at M >= 11
    assert mgv._resolve_down_mode("auto", 4, mgv.OPTIMIZED_SPEED, g35, mx.bfloat16, True) == "hybrid"
    assert mgv._resolve_down_mode("auto", 8, mgv.BARE_SPEED, g35, mx.bfloat16, True) == "hybrid"
    assert mgv._resolve_down_mode("auto", 16, mgv.OPTIMIZED_SPEED, g35, mx.bfloat16, True) == "grouped"
    # Q8 routed, Flash-Next plain-down, FP16, or no residual -> grouped
    assert mgv._resolve_down_mode("auto", 4, mgv.OPTIMIZED_QUALITY, g35, mx.bfloat16, True) == "grouped"
    assert mgv._resolve_down_mode("auto", 4, mgv.OPTIMIZED_SPEED, gfn, mx.bfloat16, True) == "grouped"
    assert mgv._resolve_down_mode("auto", 4, mgv.OPTIMIZED_SPEED, g35, mx.float16, True) == "grouped"
    assert mgv._resolve_down_mode("auto", 4, mgv.OPTIMIZED_SPEED, g35, mx.bfloat16, False) == "grouped"


@gpu
def test_launch_cut_probe_serves(monkeypatch):
    assert mgv._probe() is None
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{mgv.CUT}")
    launch_cuts._VERDICT.pop(mgv.CUT, None)
    assert launch_cuts.serves(mgv.CUT) is True


# ---------------------------------------------------------------------------
# 2. Kernel 1: Metal CSR Expert-Grouping Pre-pass
# ---------------------------------------------------------------------------


def _assert_valid_csr(expert_ids: mx.array, groups: mgv.ExpertGroups, expected_unique: int):
    mx.eval(groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique)
    m, k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    p = m * k
    assert groups.unique_experts.shape == (p,)
    assert groups.pair_offsets.shape == (p + 1,)
    assert groups.pair_indices.shape == (p,)
    assert groups.num_unique.shape == (1,)

    nu = int(groups.num_unique.item())
    assert nu == expected_unique, f"num_unique={nu} != expected {expected_unique}"

    flat_ids = [int(v) for v in expert_ids.reshape(-1).tolist()]
    uexp = groups.unique_experts.tolist()
    poff = groups.pair_offsets.tolist()
    pidx = groups.pair_indices.tolist()

    assert poff[0] == 0
    assert poff[nu] == p
    assert poff[p] == p
    seen_experts = set()
    seen_pairs = set()
    for g in range(nu):
        exp = uexp[g]
        assert exp not in seen_experts, f"duplicate unique expert {exp}"
        seen_experts.add(exp)
        s, e = poff[g], poff[g + 1]
        assert s < e, f"empty group {g}: [{s}, {e})"
        for pos in range(s, e):
            pair = pidx[pos]
            assert 0 <= pair < p
            assert pair not in seen_pairs, f"duplicate pair {pair}"
            seen_pairs.add(pair)
            assert flat_ids[pair] == exp, f"pair {pair} has expert {flat_ids[pair]} != group expert {exp}"
    assert len(seen_pairs) == p


@gpu
@pytest.mark.parametrize("m,k,e", [(2, 8, 256), (3, 8, 256), (4, 8, 256), (8, 8, 256), (9, 10, 512), (13, 8, 256), (16, 8, 256), (16, 16, 256), (4, 1, 64)])
def test_group_expert_pairs_patterns(m: int, k: int, e: int):
    # 1. All rows pick IDENTICAL experts -> num_unique == k
    base_row = mx.arange(k, dtype=mx.uint32)
    identical = mx.broadcast_to(base_row[None, :], (m, k))
    _assert_valid_csr(identical, mgv.group_expert_pairs(identical, e), expected_unique=k)

    # 2. All rows pick DISJOINT experts (when m * k <= e) -> num_unique == m * k
    if m * k <= e:
        disjoint = mx.arange(m * k, dtype=mx.uint32).reshape(m, k)
        _assert_valid_csr(disjoint, mgv.group_expert_pairs(disjoint, e), expected_unique=m * k)

    # 3. Single repeated expert across every pair -> num_unique == 1
    single = mx.full((m, k), 7, dtype=mx.int32)  # also tests int32 input!
    _assert_valid_csr(single, mgv.group_expert_pairs(single, e), expected_unique=1)

    # 4. Realistic partial overlap inside mx.compile
    target_u = min(e, max(k, (m * k * 5) // 9))
    mixed = _make_overlap_ids(m, k, e, target_u, seed=900 + m * 31 + k)
    compiled_fn = mx.compile(lambda ids: mgv.group_expert_pairs(ids, e))
    groups = compiled_fn(mixed)
    _assert_valid_csr(mixed, groups, expected_unique=target_u)


# ---------------------------------------------------------------------------
# 3. Kernel 3 & 4: grouped_routed_glu & grouped_routed_down bit-exactness
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "label,h,inter,e,k,m,bits,gs,dtype,pattern",
    [
        # Qwen4-35B-A3B (fast path for both GLU & Down)
        ("35b_bare_m4_bf16_mix", 2048, 512, 32, 8, 4, 4, 64, mx.bfloat16, "mix"),
        ("35b_opt_m4_bf16_mix", 2048, 512, 32, 8, 4, 4, 32, mx.bfloat16, "mix"),
        ("35b_opt_m4_bf16_ident", 2048, 512, 32, 8, 4, 4, 32, mx.bfloat16, "identical"),
        ("35b_opt_m4_bf16_disj", 2048, 512, 32, 8, 4, 4, 32, mx.bfloat16, "disjoint"),
        ("35b_opt_m4_bf16_single", 2048, 512, 32, 8, 4, 4, 32, mx.bfloat16, "single"),
        ("35b_qual_m4_bf16_mix", 2048, 512, 32, 8, 4, 8, 64, mx.bfloat16, "mix"),
        ("35b_qual_m4_bf16_g32", 2048, 512, 32, 8, 4, 8, 32, mx.bfloat16, "mix"),
        ("35b_opt_m4_fp16_mix", 2048, 512, 32, 8, 4, 4, 32, mx.float16, "mix"),
        ("35b_bare_m4_fp16_mix", 2048, 512, 32, 8, 4, 4, 64, mx.float16, "mix"),
        ("35b_qual_m4_fp16_mix", 2048, 512, 32, 8, 4, 8, 64, mx.float16, "mix"),
        ("35b_opt_m16_bf16_mix", 2048, 512, 64, 8, 16, 4, 32, mx.bfloat16, "mix"),
        ("35b_opt_m16_bf16_ident", 2048, 512, 32, 8, 16, 4, 32, mx.bfloat16, "identical"),
        ("35b_qual_m13_bf16_mix", 2048, 512, 64, 8, 13, 8, 64, mx.bfloat16, "mix"),
        # Flash-Next (fast GLU, plain qmv_impl Down for BOTH 4-bit and 8-bit!)
        ("fn_opt_m4_bf16_mix", 2560, 640, 32, 10, 4, 4, 32, mx.bfloat16, "mix"),
        ("fn_qual_m4_bf16_mix", 2560, 640, 32, 10, 4, 8, 64, mx.bfloat16, "mix"),
        ("fn_opt_m9_bf16_mix", 2560, 640, 48, 10, 9, 4, 32, mx.bfloat16, "mix"),
        ("fn_opt_m4_fp16_mix", 2560, 640, 32, 10, 4, 4, 32, mx.float16, "mix"),
        ("fn_qual_m4_fp16_mix", 2560, 640, 32, 10, 4, 8, 64, mx.float16, "mix"),
        # General non-multiple-of-512 (plain qmv_impl for GLU & Down, incl. I < BLK!)
        ("gen_plain_q4_bf16", 768, 384, 24, 4, 4, 4, 32, mx.bfloat16, "mix"),
        ("gen_plain_q4_smallI", 640, 192, 24, 6, 4, 4, 64, mx.bfloat16, "mix"),
        ("gen_plain_q8_bf16", 640, 192, 24, 6, 4, 8, 64, mx.bfloat16, "mix"),
        ("gen_plain_q4_fp16", 768, 384, 24, 4, 4, 4, 32, mx.float16, "mix"),
        ("gen_plain_q8_fp16", 640, 192, 24, 6, 4, 8, 32, mx.float16, "mix"),
    ],
)
def test_grouped_glu_and_down_bit_exact(label, h, inter, e, k, m, bits, gs, dtype, pattern):
    keys = mx.random.split(mx.random.key(1000 + abs(hash(label)) % 50000), 4)
    x = _sharp_matrix(keys[0], m, h, dtype=dtype)
    gu_w, gu_s, gu_b = _fast_qpack(keys[1], (e, 2 * inter), h, bits=bits, group=gs, spread=0.04, dtype=dtype)
    dn_w, dn_s, dn_b = _fast_qpack(keys[2], (e, h), inter, bits=bits, group=gs, spread=0.05, dtype=dtype)

    if pattern == "identical":
        eids = mx.broadcast_to(mx.arange(k, dtype=mx.uint32)[None, :], (m, k))
    elif pattern == "disjoint":
        eids = mx.arange(m * k, dtype=mx.uint32).reshape(m, k)
    elif pattern == "single":
        eids = mx.full((m, k), 3, dtype=mx.uint32)
    else:
        target_u = min(e, max(k, (m * k * 5) // 9))
        eids = _make_overlap_ids(m, k, e, target_u, seed=2000 + m * 17 + k)

    # Stock compiled reference (sorted_indices=False preserves qmv_fast/qmv order)
    def stock_fn(inp):
        gu = mx.gather_qmm(
            inp[:, None, None, :], gu_w, gu_s, gu_b,
            rhs_indices=eids, transpose=True, group_size=gs, bits=bits, mode="affine", sorted_indices=False,
        )
        g, u = mx.split(gu, 2, axis=-1)
        rh = (nn.silu(g) * u).reshape(m, k, inter)
        dn = mx.gather_qmm(
            rh[:, :, None, :], dn_w, dn_s, dn_b,
            rhs_indices=eids, transpose=True, group_size=gs, bits=bits, mode="affine", sorted_indices=False,
        ).reshape(m, k, h)
        return rh, dn

    silu_tbl = mgv.silu_table(dtype, compiled=True)

    def grouped_fn(inp):
        groups = mgv.group_expert_pairs(eids, e)
        rh = mgv.grouped_routed_glu(inp, gu_w, gu_s, gu_b, groups, top_k=k, bits=bits, group_size=gs, silu_tbl=silu_tbl)
        dn = mgv.grouped_routed_down(rh, dn_w, dn_s, dn_b, groups, bits=bits, group_size=gs)
        return rh, dn

    want_rh, want_dn = mx.compile(stock_fn)(x)
    got_rh, got_dn = mx.compile(grouped_fn)(x)
    _assert_bit_exact(want_rh, got_rh, f"{label} GLU")
    _assert_bit_exact(want_dn, got_dn, f"{label} Down")


# ---------------------------------------------------------------------------
# 4. Kernel 5: reduce_shared_residual bit-exactness (incl. -0.0 & splitY)
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "m,h,k,si,sb,sg,hc,has_res,use_gt,dtype",
    [
        (4, 2048, 8, 512, 8, 64, 4, True, False, mx.bfloat16),
        (4, 2048, 8, 512, 4, 64, 4, True, False, mx.bfloat16),
        (4, 2048, 8, 512, 8, 64, 4, False, False, mx.bfloat16),
        (4, 2048, 8, 512, 8, 64, 4, True, True, mx.bfloat16),
        (4, 2048, 8, 512, 8, 64, 4, True, False, mx.float16),
        (4, 2048, 8, 512, 4, 32, 4, True, False, mx.float16),
        (2, 2048, 1, 512, 8, 64, 1, True, False, mx.bfloat16),
        (8, 2560, 10, 640, 8, 64, 4, True, False, mx.bfloat16),
        # M > 8 exercises splitY (y_tiles = ceil(M / 4))!
        (9, 2560, 10, 640, 8, 64, 4, True, False, mx.bfloat16),
        (13, 2048, 8, 512, 4, 64, 4, True, False, mx.bfloat16),
        (16, 2048, 16, 512, 8, 64, 4, True, False, mx.bfloat16),
        (16, 2048, 8, 512, 8, 64, 4, False, False, mx.float16),
    ],
)
def test_reduce_shared_residual_bit_exact(m, h, k, si, sb, sg, hc, has_res, use_gt, dtype):
    keys = mx.random.split(mx.random.key(3000 + m * 41 + k * 7 + sb), 7)
    down_buf = (mx.random.normal((m, k, h), key=keys[0]) * 2.0).astype(dtype)
    scores = mx.softmax(mx.random.normal((m, k), key=keys[1]), axis=-1).astype(dtype)
    shared_h = _sharp_matrix(keys[2], m, si, dtype=dtype)
    sdn = _fast_qpack(keys[3], (h,), si, bits=sb, group=sg, spread=0.05, dtype=dtype)
    raw_slogits = (mx.random.normal((m,), key=keys[4]) * 3.0).astype(dtype)
    gt = mgv.gate_table(dtype, fused=True)
    sf = gt[raw_slogits.view(mx.uint16)]
    hyper = mx.random.normal((1, m, hc * h), key=keys[5]).astype(dtype) if has_res else None
    inject = mx.random.normal((1, m, hc), key=keys[6]).astype(dtype) if has_res else None
    mx.eval(down_buf, scores, shared_h, raw_slogits, sf)
    if has_res:
        mx.eval(hyper, inject)

    def stock_reduce(db, sc, sh, slog, hyp, inj):
        routed_out = (db * sc[..., None]).sum(axis=-2)
        sd = mx.quantized_matmul(sh, *sdn, transpose=True, group_size=sg, bits=sb, mode="affine")
        s_gate = mx.sigmoid(slog) if use_gt else sf
        blk = routed_out + s_gate[:, None] * sd
        if has_res:
            return _hyper_residual_write(hyp, blk[None, :, :], inj)
        return blk

    want = mx.compile(stock_reduce)(down_buf, scores, shared_h, raw_slogits, hyper, inject)
    got = mgv.reduce_shared_residual(
        down_buf, scores, shared_h, sdn,
        raw_slogits if use_gt else sf,
        hyper, inject,
        shared_bits=sb, shared_group=sg,
        gate_tbl=gt if use_gt else None,
    )
    _assert_bit_exact(want, got, f"reduce m={m} k={k} sb={sb} res={has_res} gt={use_gt} {dtype}")


@gpu
@pytest.mark.parametrize("k", [1, 8, 10, 16])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_reduce_negative_zero_sign_exact(k: int, dtype):
    """Pin exact -0.0 sign-bit behavior matching MLX col_reduce_small (+0.0 init)."""

    m, h, si = 4, 256, 64
    down_buf = mx.full((m, k, h), -0.0, dtype=dtype)
    scores = mx.ones((m, k), dtype=dtype)
    shared_h = mx.full((m, si), -0.0, dtype=dtype)
    sdn_w = mx.zeros((h, si // 4), dtype=mx.uint32)
    sdn_s = mx.zeros((h, si // 64), dtype=dtype)
    sdn_b = mx.full((h, si // 64), -0.0, dtype=dtype)
    sf = mx.ones((m,), dtype=dtype)
    mx.eval(down_buf, scores, shared_h, sdn_w, sdn_s, sdn_b, sf)

    want = (down_buf * scores[..., None]).sum(axis=-2) + sf[:, None] * mx.quantized_matmul(
        shared_h, sdn_w, sdn_s, sdn_b, transpose=True, group_size=64, bits=8, mode="affine"
    )
    got = mgv.reduce_shared_residual(
        down_buf, scores, shared_h, (sdn_w, sdn_s, sdn_b), sf, shared_bits=8, shared_group=64
    )
    _assert_bit_exact(want, got, f"neg_zero k={k} {dtype}")


# ---------------------------------------------------------------------------
# 5. Kernel 2a & 2b: route_logits_shared + route_tail_grouped
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "h,e,k,si,m,sb,norm_topk,dtype",
    [
        # Fused 1-TG route_tail_grouped (35B M=2..16, Flash-Next M=2..8)
        (2048, 256, 8, 512, 4, 8, True, mx.bfloat16),
        (2048, 256, 8, 512, 4, 4, True, mx.bfloat16),
        (2048, 256, 8, 512, 4, 8, False, mx.bfloat16),
        (2048, 256, 8, 512, 16, 8, True, mx.bfloat16),
        (2048, 256, 8, 512, 3, 8, True, mx.float16),
        (2560, 512, 10, 640, 4, 8, True, mx.bfloat16),
        (2560, 512, 10, 640, 8, 8, True, mx.bfloat16),
        # Split 2-launch path (M * (E // 4) > 1024 -> Flash-Next M=9, 13, 16)
        (2560, 512, 10, 640, 9, 8, True, mx.bfloat16),
        (2560, 512, 10, 640, 16, 8, True, mx.float16),
        # General fallback path (E % 128 != 0)
        (768, 96, 4, 384, 4, 8, True, mx.bfloat16),
    ],
)
def test_route_logits_shared_and_tail_grouped_bit_exact(h, e, k, si, m, sb, norm_topk, dtype):
    keys = mx.random.split(mx.random.key(4000 + m * 23 + e + k + sb), 5)
    x = _sharp_matrix(keys[0], m, h, dtype=dtype)
    router = _fast_qpack(keys[1], (e,), h, bits=8, group=64, spread=0.05, dtype=dtype)
    sgate = _fast_qpack(keys[2], (1,), h, bits=sb, group=64, spread=0.05, dtype=dtype)
    sgu = _fast_qpack(keys[3], (2 * si,), h, bits=sb, group=64, spread=0.03, dtype=dtype)

    packing = mgv.GroupedMoePacking(shared_bits=sb, shared_group=64, router_bits=8, router_group=64)
    geom = mgv.GroupedMoeGeometry(hidden=h, num_experts=e, top_k=k, inter=si, shared_inter=si, norm_topk_prob=norm_topk)
    silu_tbl = mgv.silu_table(dtype, compiled=True)
    gate_tbl = mgv.gate_table(dtype, fused=True)

    def stock_route_shared(inp):
        lg = mx.quantized_matmul(inp, *router, transpose=True, group_size=64, bits=8, mode="affine")
        slg = mx.quantized_matmul(inp, *sgate, transpose=True, group_size=64, bits=sb, mode="affine").reshape(m)
        gu = mx.quantized_matmul(inp, *sgu, transpose=True, group_size=64, bits=sb, mode="affine")
        g, u = mx.split(gu, 2, axis=-1)
        sh = nn.silu(g) * u
        gates = mx.softmax(lg, axis=-1, precise=True)
        eids = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        sc = mx.take_along_axis(gates, eids, axis=-1)
        if norm_topk:
            sc = sc / sc.sum(axis=-1, keepdims=True)
        sf = mx.sigmoid(slg)
        return lg, slg, sh, eids.astype(mx.uint32), sc, sf

    w_lg, w_slg, w_sh, w_ids, w_sc, w_sf = mx.compile(stock_route_shared)(x)
    g_lg, g_slg, g_sh = mgv.route_logits_shared(x, router, sgate, sgu, silu_tbl, packing=packing, geom=geom)
    g_ids, g_sc, g_sf, groups = mgv.route_tail_grouped(g_lg, g_slg, gate_tbl, top_k=k, norm_topk_prob=norm_topk)

    _assert_bit_exact(w_lg, g_lg, "logits")
    _assert_bit_exact(w_slg, g_slg, "shared_logits")
    _assert_bit_exact(w_sh, g_sh, "shared_h")
    _assert_bit_exact(w_sf, g_sf, "shared_factor")
    # For E % 128 == 0, verify exact top-K set + exact scores + valid CSR grouping
    if e % 128 == 0:
        _assert_bit_exact(w_ids, g_ids, "expert_ids")
        _assert_bit_exact(w_sc, g_sc, "route_scores")
    expected_u = len(set(int(v) for v in g_ids.reshape(-1).tolist()))
    _assert_valid_csr(g_ids, groups, expected_unique=expected_u)


# ---------------------------------------------------------------------------
# 6. End-to-End SparseMoeBlock + _hyper_residual_write (compiled & eager)
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize(
    "label,packing,geom_kw,rows_list,modes,dtype",
    [
        # Qwen4-35B-A3B: Bare Speed, Optimized Speed, Optimized Quality
        (
            "35b_bare_bf16",
            mgv.BARE_SPEED,
            dict(hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512),
            (2, 4, 8, 16),
            ("auto", "grouped", "hybrid"),
            mx.bfloat16,
        ),
        (
            "35b_opt_bf16",
            mgv.OPTIMIZED_SPEED,
            dict(hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512),
            (2, 3, 4, 8, 9, 13, 16),
            ("auto", "grouped", "hybrid"),
            mx.bfloat16,
        ),
        (
            "35b_qual_bf16",
            mgv.OPTIMIZED_QUALITY,
            dict(hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512),
            (2, 4, 8, 16),
            ("auto",),
            mx.bfloat16,
        ),
        (
            "35b_opt_fp16",
            mgv.OPTIMIZED_SPEED,
            dict(hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512),
            (4, 9),
            ("auto",),
            mx.float16,
        ),
        (
            "35b_qual_fp16",
            mgv.OPTIMIZED_QUALITY,
            dict(hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512),
            (4,),
            ("auto",),
            mx.float16,
        ),
        # Flash-Next (H=2560, I=640, E=512, K=10)
        (
            "fn_opt_bf16",
            mgv.OPTIMIZED_SPEED,
            dict(hidden=2560, num_experts=512, top_k=10, inter=640, shared_inter=640),
            (2, 4, 8, 9, 13, 16),
            ("auto", "grouped"),
            mx.bfloat16,
        ),
        (
            "fn_qual_bf16",
            mgv.OPTIMIZED_QUALITY,
            dict(hidden=2560, num_experts=512, top_k=10, inter=640, shared_inter=640),
            (4, 9),
            ("auto",),
            mx.bfloat16,
        ),
        # General non-multiple-of-512 geometry (H=768, I=384, E=128, K=4)
        (
            "gen_q4_bf16",
            mgv.OPTIMIZED_SPEED,
            dict(hidden=768, num_experts=128, top_k=4, inter=384, shared_inter=384),
            (4, 9),
            ("grouped",),
            mx.bfloat16,
        ),
        (
            "gen_q8_bf16",
            mgv.OPTIMIZED_QUALITY,
            dict(hidden=768, num_experts=128, top_k=4, inter=384, shared_inter=384),
            (4,),
            ("auto",),
            mx.bfloat16,
        ),
    ],
)
def test_e2e_sparse_moe_block_bit_exact(label, packing, geom_kw, rows_list, modes, dtype):
    layer = _synthetic_layer(packing, seed=5000 + abs(hash(label)) % 50000, dtype=dtype, **geom_kw)
    block = layer.mlp
    h = geom_kw["hidden"]
    hc = 4

    for m in rows_list:
        keys = mx.random.split(mx.random.key(6000 + m * 19), 3)
        x = _sharp_matrix(keys[0], m, h, dtype=dtype).reshape(1, m, h)
        hyper = mx.random.normal((1, m, hc * h), key=keys[1]).astype(dtype)
        inject = mx.random.normal((1, m, hc), key=keys[2]).astype(dtype)
        mx.eval(x, hyper, inject)

        want_comp = _run_compiled(lambda a, b, c: mgv._stock_block_forward(block, a, b, c), x, hyper, inject)
        for mode in modes:
            got_comp = _run_compiled(
                lambda a, b, c, _m=mode: mgv.forward(block, a, b, c, context=launch_cuts.COMPILED, down_mode=_m),
                x, hyper, inject,
            )
            _assert_bit_exact(want_comp, got_comp, f"{label} compiled M={m} mode={mode}")

    # Also verify eager + no-residual at M=4
    m = 4
    keys = mx.random.split(mx.random.key(6999), 3)
    x = _sharp_matrix(keys[0], m, h, dtype=dtype).reshape(1, m, h)
    hyper = mx.random.normal((1, m, hc * h), key=keys[1]).astype(dtype)
    inject = mx.random.normal((1, m, hc), key=keys[2]).astype(dtype)
    mx.eval(x, hyper, inject)

    want_eager = _run_eager(lambda a, b, c: mgv._stock_block_forward(block, a, b, c), x, hyper, inject)
    got_eager = _run_eager(
        lambda a, b, c: mgv.forward(block, a, b, c, context=launch_cuts.EAGER_VERIFY, down_mode="grouped"),
        x, hyper, inject,
    )
    _assert_bit_exact(want_eager, got_eager, f"{label} eager M=4")

    want_nores = _run_compiled(lambda a: SparseMoeBlock.__call__(block, a), x)
    got_nores = _run_compiled(
        lambda a: mgv.forward(block, a, context=launch_cuts.COMPILED, down_mode="auto"), x
    )
    _assert_bit_exact(want_nores, got_nores, f"{label} compiled no-residual M=4")


@gpu
def test_e2e_identical_rows_and_install_serves():
    """Verify 100% identical-row routing (max expert coalescing) and install/serves lifecycle."""

    layer = _synthetic_layer(mgv.OPTIMIZED_SPEED, seed=7777, hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512)
    block = layer.mlp

    # All 8 rows are IDENTICAL -> 100% expert sharing (num_unique == K == 8 out of 64 pairs!)
    row0 = _sharp_matrix(mx.random.key(7778), 1, 2048, dtype=mx.bfloat16)
    x = mx.broadcast_to(row0[None, :, :], (1, 8, 2048))
    hyper = mx.random.normal((1, 8, 4 * 2048), key=mx.random.key(7779)).astype(mx.bfloat16)
    inject = mx.random.normal((1, 8, 4), key=mx.random.key(7780)).astype(mx.bfloat16)
    mx.eval(x, hyper, inject)

    want = _run_compiled(lambda a, b, c: mgv._stock_block_forward(block, a, b, c), x, hyper, inject)
    got_grp = _run_compiled(
        lambda a, b, c: mgv.forward(block, a, b, c, context=launch_cuts.COMPILED, down_mode="grouped"),
        x, hyper, inject,
    )
    got_hyb = _run_compiled(
        lambda a, b, c: mgv.forward(block, a, b, c, context=launch_cuts.COMPILED, down_mode="hybrid"),
        x, hyper, inject,
    )
    _assert_bit_exact(want, got_grp, "identical-8 grouped")
    _assert_bit_exact(want, got_hyb, "identical-8 hybrid")

    # Test install + serves
    report = mgv.install([layer], rows=(4, 8), down_mode="auto")
    assert report["bound"] == 1
    assert report["declined"] == {}
    assert mgv.serves(block, rows=4, dtype=mx.bfloat16) is True
    assert mgv.serves(block, rows=8, dtype=mx.bfloat16) is True
    assert mgv.serves(block, rows=16, dtype=mx.bfloat16) is False
    assert mgv.serves(block, rows=4, dtype=mx.float16) is False

    # Contract rejection: sharded block declines cleanly
    bad_layer = _synthetic_layer(mgv.OPTIMIZED_SPEED, seed=7781, hidden=2048, num_experts=256, top_k=8, inter=512, shared_inter=512)
    bad_layer.mlp.sharding_group = object()
    bad_report = mgv.install([bad_layer], rows=(4,))
    assert bad_report["bound"] == 0
    assert mgv.serves(bad_layer.mlp, rows=4) is False
    assert len(bad_report["declined"]) == 1
