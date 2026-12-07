"""Sanitize-time fusions vs the unfused modules at the real Qwen4-35B-A3B shape.

The three sanitize-time fusions in ``mtplx/models/qwen4_exp.py``
(``_fuse_gate_up_sanitize``, ``_fuse_gdn_in_proj_sanitize`` and
``_fuse_qsa_qkv_sanitize``) concatenate quantized packs along the output-rows
axis.  ``test_quantized_tiny_model_sanitize_fusions_non_2560`` in
``tests/test_qwen4_moe_kernel_gates.py`` proves them bit-exact at hidden 512.
This file runs the real code path at the shipped geometry and packing of
``Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16``, with synthetic weights:

* hidden 2048, float16 activations;
* routed experts 256 x top-8, moe_intermediate 512, 4-bit group 32;
* shared expert 512, router and shared gate, 8-bit group 64;
* GDN in_proj (qkv 8192, z 4096, b 32, a 32) 4-bit group 32, out_proj 8-bit
  group 64;
* QSA q_proj 8192 (16 heads x 256 x 2 for the output gate), k_proj 512,
  v_proj 512, indexer index_qk_proj 640, all 8-bit group 64.

Decode and verify widths (1 and 3 rows) must be bit-exact: on MLX 0.32.2 the
fused and split projections run the same vector kernel (``qmv_fast`` /
``gather_qmv_fast``) and each output row is one independent dot product.
Prefill-size inputs (12 and 64 rows) take MLX's ``qmm`` path, whose tiling
and split-k choice depend on the output width, so the fused (wider) matmul is
not bit-exact there.  Those cases are strict xfails that record the measured
difference.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx.models import qwen4_exp

HIDDEN = 2048
Q4_G32 = {"bits": 4, "group_size": 32}
Q8_G64 = {"bits": 8, "group_size": 64}

_KERNEL_FLAGS_OFF = (
    "MTPLX_FUSED_HC_V3",
    "MTPLX_FUSED_GDN_STEP",
    "MTPLX_FUSED_GDN_CONVNORM",
    "MTPLX_FUSED_CONVNORM_VERIFY",
    "MTPLX_QWEN4_GDN_PREFILL_PREWORK",
    "MTPLX_QWEN4_HC_PREFILL_READ",
    "MTPLX_QWEN4_PREFILL_DQ_GEMM",
    "MTPLX_QWEN4_MOE_PREFILL_COMBINE",
)
_FLASH_NEXT_ONLY_FLAGS = (
    "MTPLX_FUSED_MOE_DECODE",
    "MTPLX_FUSED_MOE_VERIFY",
    "MTPLX_FUSED_HC",
    "MTPLX_FUSED_GDN_OUT",
)


def _prefill_xfail(reason: str):
    return pytest.mark.xfail(strict=True, reason=reason)


@pytest.fixture(autouse=True)
def _fusion_env(monkeypatch):
    for name in _KERNEL_FLAGS_OFF:
        monkeypatch.setenv(name, "0")
    for name in _FLASH_NEXT_ONLY_FLAGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "1")
    monkeypatch.setenv("MTPLX_FUSED_GDN_INPROJ", "1")
    monkeypatch.setenv("MTPLX_FUSED_QSA_QKV", "1")


def _real_args() -> qwen4_exp.TextArgs:
    return qwen4_exp.TextArgs(
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=256,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hc_count=4,
        hc_lowrank=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        ple_layer_ids=[],
        ngram_vocab_size_base=128,
    )


class _Root(nn.Module):
    """The smallest owner the sanitize helpers accept: ``args.hidden_size``
    plus ``layers[0].<attr>`` behind the ``model.layers.0.<attr>`` key."""

    def __init__(self, args, attr: str, module: nn.Module):
        super().__init__()
        self.args = SimpleNamespace(hidden_size=args.hidden_size)
        layer = nn.Module()
        setattr(layer, attr, module)
        self.model = nn.Module()
        self.model.layers = [layer]

    @property
    def layers(self):
        return self.model.layers


def _quantize(module: nn.Module, packing) -> None:
    def _predicate(path, m):
        if not hasattr(m, "to_quantized"):
            return False
        return packing(path)

    nn.quantize(module, class_predicate=_predicate)


def _random_words(shape: tuple[int, ...], key: mx.array) -> mx.array:
    """Uniform uint32 pack words (every quantized level equally likely)."""

    k_hi, k_lo = mx.random.split(key, 2)
    hi = mx.random.randint(0, 1 << 16, shape, dtype=mx.uint32, key=k_hi)
    lo = mx.random.randint(0, 1 << 16, shape, dtype=mx.uint32, key=k_lo)
    return (hi << 16) | lo


def _randomize_packs(module: nn.Module, seed: int) -> None:
    """Random affine packs whose dequantized weights have std ~0.02."""

    key = mx.random.key(seed)
    for _, m in module.named_modules():
        if not isinstance(m, (nn.QuantizedLinear, QuantizedSwitchLinear)):
            continue
        key, kw, ks, kb = mx.random.split(key, 4)
        levels = 2**m.bits - 1
        scale0 = 0.02 * (12**0.5) / levels
        m.weight = _random_words(m.weight.shape, kw)
        scales = scale0 * mx.random.uniform(0.5, 1.5, m.scales.shape, key=ks)
        biases = (
            -(levels / 2) * scales * mx.random.uniform(0.9, 1.1, m.biases.shape, key=kb)
        )
        m.scales = scales.astype(mx.float16)
        m.biases = biases.astype(mx.float16)
    mx.eval(module.parameters())


def _build_pair(build, attr: str, packing, fuse, seed: int):
    """``(unfused, fused)``: the fused copy is built from the unfused weights
    through the real sanitize helper and a strict ``load_weights``."""

    args = _real_args()
    ref = build(args)
    ref.set_dtype(mx.float16)
    ref.eval()
    _quantize(ref, packing)
    _randomize_packs(ref, seed)
    ref_root = _Root(args, attr, ref)
    raw = dict(tree_flatten(ref_root.parameters()))

    got = build(args)
    got.set_dtype(mx.float16)
    got.eval()
    _quantize(got, packing)
    got_root = _Root(args, attr, got)
    weights = fuse(got_root, dict(raw))
    got_root.load_weights(list(weights.items()), strict=True)
    mx.eval(got_root.parameters())
    return ref, got


def _diff(got: mx.array, ref: mx.array) -> tuple[bool, float]:
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert got.dtype == ref.dtype, (got.dtype, ref.dtype)
    equal = mx.array_equal(got, ref, equal_nan=True).item()
    err = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()
    return bool(equal), float(err)


def _assert_all_equal(rows: int, pairs: dict) -> None:
    mx.eval(*[t for pair in pairs.values() for t in pair])
    report = {name: _diff(got, ref) for name, (got, ref) in pairs.items()}
    bad = {name: err for name, (equal, err) in report.items() if not equal}
    summary = ", ".join(
        f"{name}={'equal' if equal else f'max_abs {err:.6g}'}"
        for name, (equal, err) in report.items()
    )
    print(f"\nR={rows}: {summary}")
    assert not bad, f"R={rows} fused != unfused: " + ", ".join(
        f"{name} max_abs={err:.6g}" for name, err in bad.items()
    )


def _input(rows: int, seed: int) -> mx.array:
    x = mx.random.normal((1, rows, HIDDEN), key=mx.random.key(seed))
    return x.astype(mx.float16)


# --- 1. MoE gate+up fusion (routed SwitchGLU and shared-expert MLP) --------


def _moe_packing(path: str):
    return Q4_G32 if ".switch_mlp." in f".{path}." else Q8_G64


_MOE_PREFILL = _prefill_xfail(
    "fused gate+up takes a different qmm split for the 2x output width "
    "(prefill-size rows); see the measured max abs diffs in the test output"
)


@pytest.fixture(scope="module")
def moe_pair():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MTPLX_FUSED_GATE_UP", "1")
        return _build_pair(
            qwen4_exp.SparseMoeBlock,
            "mlp",
            _moe_packing,
            qwen4_exp._fuse_gate_up_sanitize,
            seed=11,
        )


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="R1"),
        pytest.param(3, id="R3"),
        # Measured: R12 is bit-equal (routed and shared); R64 differs only in
        # the dense shared-expert gate/up (max abs 0.0059, moe_block 0.0020).
        pytest.param(12, id="R12"),
        pytest.param(64, id="R64", marks=_MOE_PREFILL),
    ],
)
def test_gate_up_fusion_bitexact_real_shape(moe_pair, rows):
    ref, got = moe_pair
    assert isinstance(got.switch_mlp, qwen4_exp._FusedGateUpSwitchGLU)
    assert isinstance(got.shared_expert, qwen4_exp._FusedGateUpMLP)
    assert (got.switch_mlp.bits, got.switch_mlp.group_size) == (4, 32)
    assert (got.shared_expert.bits, got.shared_expert.group_size) == (8, 64)

    x = _input(rows, 100 + rows)
    gates = mx.softmax(ref.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-ref.top_k, axis=-1)[..., -ref.top_k :]
    mx.eval(inds)

    # Routed projections at the unsorted gather (decode/verify layout).
    xe = mx.expand_dims(x, (-2, -3))
    g_gate, g_up = got.switch_mlp._gu(xe, inds, sorted_indices=False)
    ref_gate = ref.switch_mlp.gate_proj(xe, inds, sorted_indices=False)
    ref_up = ref.switch_mlp.up_proj(xe, inds, sorted_indices=False)

    sh = got.shared_expert
    sh_gu = qwen4_exp._projection(
        x,
        sh.gu_weight,
        sh.gu_scales,
        sh.gu_biases,
        group_size=sh.group_size,
        bits=sh.bits,
        mode=sh.mode,
    )
    sh_gate, sh_up = mx.split(sh_gu, 2, axis=-1)

    _assert_all_equal(
        rows,
        {
            "routed_gate": (g_gate, ref_gate),
            "routed_up": (g_up, ref_up),
            "switch_glu": (got.switch_mlp(x, inds), ref.switch_mlp(x, inds)),
            "shared_gate": (sh_gate, ref.shared_expert.gate_proj(x)),
            "shared_up": (sh_up, ref.shared_expert.up_proj(x)),
            "shared_mlp": (got.shared_expert(x), ref.shared_expert(x)),
            "moe_block": (got(x), ref(x)),
        },
    )


# --- 2. GDN in_proj fusion ---------------------------------------------------


def _gdn_packing(path: str):
    return Q4_G32 if ".in_proj_" in f".{path}" else Q8_G64


_GDN_PREFILL = _prefill_xfail(
    "fused GDN in_proj (8192+4096+32+32 rows) takes a different qmm split "
    "than the four split projections at prefill-size rows"
)


@pytest.fixture(scope="module")
def gdn_pair():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MTPLX_FUSED_GDN_INPROJ", "1")
        return _build_pair(
            qwen4_exp.GatedDeltaNet,
            "linear_attn",
            _gdn_packing,
            qwen4_exp._fuse_gdn_in_proj_sanitize,
            seed=22,
        )


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="R1"),
        pytest.param(3, id="R3"),
        pytest.param(12, id="R12", marks=_GDN_PREFILL),
        pytest.param(64, id="R64", marks=_GDN_PREFILL),
    ],
)
def test_gdn_in_proj_fusion_bitexact_real_shape(gdn_pair, rows):
    ref, got = gdn_pair
    fused = getattr(got, "in_proj_fused", None)
    assert isinstance(fused, qwen4_exp._FusedGDNInProj)
    assert (fused.bits, fused.group_size) == (4, 32)
    assert fused._splits == [8192, 12288, 12320]

    x = _input(rows, 200 + rows)
    qkv, z, b, a = fused(x)

    ref_cache, got_cache = ArraysCache(size=2), ArraysCache(size=2)
    ref_out = ref(x, None, ref_cache)
    got_out = got(x, None, got_cache)

    _assert_all_equal(
        rows,
        {
            "in_proj_qkv": (qkv, ref.in_proj_qkv(x)),
            "in_proj_z": (z, ref.in_proj_z(x)),
            "in_proj_b": (b, ref.in_proj_b(x)),
            "in_proj_a": (a, ref.in_proj_a(x)),
            "gdn_out": (got_out, ref_out),
            "conv_state": (got_cache[0], ref_cache[0]),
            "delta_state": (got_cache[1], ref_cache[1]),
        },
    )


# --- 3. QSA q/k/v (+ indexer qk) fusion ------------------------------------


def _qsa_packing(_path: str):
    return Q8_G64


_QSA_PREFILL = _prefill_xfail(
    "fused QSA q/k/v/index_qk (8192+512+512+640 rows) takes a different qmm "
    "split than the split projections at prefill-size rows"
)


@pytest.fixture(scope="module")
def qsa_pair():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MTPLX_FUSED_QSA_QKV", "1")
        return _build_pair(
            qwen4_exp.Attention,
            "self_attn",
            _qsa_packing,
            qwen4_exp._fuse_qsa_qkv_sanitize,
            seed=33,
        )


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="R1"),
        pytest.param(3, id="R3"),
        pytest.param(12, id="R12", marks=_QSA_PREFILL),
        pytest.param(64, id="R64", marks=_QSA_PREFILL),
    ],
)
def test_qsa_qkv_fusion_bitexact_real_shape(qsa_pair, rows):
    ref, got = qsa_pair
    fused = getattr(got, "qkv_fused", None)
    assert isinstance(fused, qwen4_exp._FusedGDNInProj)
    assert (fused.bits, fused.group_size) == (8, 64)
    assert fused._splits == [8192, 8704, 9216]

    x = _input(rows, 300 + rows)
    q, k, v, qk = fused(x)

    ref_out = ref(x, qwen4_exp.QSACache(4))
    got_out = got(x, qwen4_exp.QSACache(4))

    _assert_all_equal(
        rows,
        {
            "q_proj": (q, ref.q_proj(x)),
            "k_proj": (k, ref.k_proj(x)),
            "v_proj": (v, ref.v_proj(x)),
            "index_qk_proj": (qk, ref.indexer.index_qk_proj(x)),
            "attn_out": (got_out, ref_out),
        },
    )


# --- 4. The MLX matmul itself: one concatenated pack vs the split packs -----


def _random_pack(shape_out: tuple[int, ...], bits: int, group_size: int, seed: int):
    key = mx.random.key(seed)
    kw, ks, kb = mx.random.split(key, 3)
    levels = 2**bits - 1
    scale0 = 0.02 * (12**0.5) / levels
    w = _random_words((*shape_out, HIDDEN * bits // 32), kw)
    scales = scale0 * mx.random.uniform(
        0.5, 1.5, (*shape_out, HIDDEN // group_size), key=ks
    )
    biases = -(levels / 2) * scales * mx.random.uniform(0.9, 1.1, scales.shape, key=kb)
    return w, scales.astype(mx.float16), biases.astype(mx.float16)


_DENSE_CASES = {
    # name: (bits, group_size, split output widths)
    "shared_gate_up": (8, 64, (512, 512)),
    "gdn_in_proj": (4, 32, (8192, 4096, 32, 32)),
    "qsa_qkv_idx": (8, 64, (8192, 512, 512, 640)),
}


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="R1"),
        pytest.param(3, id="R3"),
        pytest.param(
            12,
            id="R12",
            marks=_prefill_xfail("qmm split for the concatenated width differs"),
        ),
        pytest.param(
            64,
            id="R64",
            marks=_prefill_xfail("qmm split for the concatenated width differs"),
        ),
    ],
)
def test_raw_quantized_matmul_concat_vs_split(rows):
    x = _input(rows, 400 + rows)
    pairs = {}
    for case_idx, (name, (bits, gs, widths)) in enumerate(_DENSE_CASES.items()):
        packs = [
            _random_pack((n,), bits, gs, seed=1000 * case_idx + i)
            for i, n in enumerate(widths)
        ]
        cat = [mx.concatenate([p[j] for p in packs], axis=0) for j in range(3)]
        kw = {"transpose": True, "group_size": gs, "bits": bits}
        fused = mx.quantized_matmul(x, *cat, **kw)
        offsets = []
        acc = 0
        for n in widths[:-1]:
            acc += n
            offsets.append(acc)
        for i, (part, pack) in enumerate(zip(mx.split(fused, offsets, axis=-1), packs)):
            pairs[f"{name}[{i}]"] = (part, mx.quantized_matmul(x, *pack, **kw))
    _assert_all_equal(rows, pairs)


@pytest.mark.parametrize(
    ("rows", "sorted_rows"),
    [
        pytest.param(1, False, id="R1"),
        pytest.param(3, False, id="R3"),
        # Measured: the routed-expert gather_qmm is bit-equal at every width,
        # sorted or not.
        pytest.param(12, True, id="R12_sorted"),
        pytest.param(64, True, id="R64_sorted"),
    ],
)
def test_raw_gather_qmm_concat_vs_split(rows, sorted_rows):
    experts, top_k, inter = 256, 8, 512
    gate = _random_pack((experts, inter), 4, 32, seed=5001)
    up = _random_pack((experts, inter), 4, 32, seed=5002)
    cat = [mx.concatenate([gate[j], up[j]], axis=1) for j in range(3)]
    x = _input(rows, 500 + rows)
    logits = mx.random.normal((1, rows, experts), key=mx.random.key(600 + rows))
    inds = mx.argpartition(logits, kth=-top_k, axis=-1)[..., -top_k:].astype(mx.uint32)
    kw = {"transpose": True, "group_size": 32, "bits": 4}
    if sorted_rows:
        flat = inds.flatten()
        order = mx.argsort(flat)
        xs = x.reshape(-1, 1, HIDDEN)[order // top_k]
        idx = flat[order]
        kw["sorted_indices"] = True
    else:
        xs = mx.expand_dims(x, (-2, -3))
        idx = inds
    fused = mx.gather_qmm(xs, *cat, rhs_indices=idx, **kw)
    f_gate, f_up = mx.split(fused, 2, axis=-1)
    _assert_all_equal(
        rows,
        {
            "gather_gate": (f_gate, mx.gather_qmm(xs, *gate, rhs_indices=idx, **kw)),
            "gather_up": (f_up, mx.gather_qmm(xs, *up, rhs_indices=idx, **kw)),
        },
    )
