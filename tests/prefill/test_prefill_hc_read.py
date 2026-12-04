"""The prefill hyper-connection read with fewer passes (mtplx/kernels/prefill_hc_read.py).

Class A: with any switch set, ``GatedResidual.__call__`` must return the
same bits as with all unset, for all three outputs (the mixed input, the
written stream, the inject gate), with and without a pending write, at chunk
widths the product uses, on both sides of the row count where MLX changes its
product's summation order, for a ragged last tile, a batch of two and the
mixer that has no combine.  And it must do what it is for: the fused mix
removes one stream-sized temporary from every read, the read without
``normed`` removes both.

Off by default: with the switches unset the call site gets None.  It declines
outside the prefill phase and for any other geometry or dtype; without tensor
units the tensor-unit levers decline and the write fold (plain SIMD) still
serves; a failed first-use check falls back to the shipped stage and is
counted.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import hc_prefill
from mtplx.kernels import moe_sorted_gather_nax as nax_gather
from mtplx.kernels import prefill_hc_read as hcr
from mtplx.models import qwen4_exp

needs_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal backend")
needs_tensor_units = pytest.mark.skipif(
    not nax_detect.nax_available() or nax_gather._mlx_headers() is None,
    reason="the fused mix runs only on tensor-unit GPUs with MLX's kernel headers installed",
)


class _Args:
    hc_count = 4
    hidden_size = 2560
    hc_lowrank = 320
    rms_norm_eps = 1e-6


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    return np.array(a.view(mx.uint16))


@pytest.fixture(scope="module")
def owner():
    mx.random.seed(0)
    module = qwen4_exp.GatedResidual(_Args())
    module.set_dtype(mx.bfloat16)
    mx.eval(module.parameters())
    return module


@pytest.fixture(scope="module")
def mixer():
    mx.random.seed(1)
    module = qwen4_exp.GatedResidual(_Args(), use_combine=False)
    module.set_dtype(mx.bfloat16)
    mx.eval(module.parameters())
    return module


def _case(shape_lead, seed, scale=0.5):
    mx.random.seed(seed)
    hyper = (mx.random.normal((*shape_lead, 10240)) * scale).astype(mx.bfloat16)
    block_out = (mx.random.normal((*shape_lead, 2560)) * scale).astype(mx.bfloat16)
    inject = mx.random.uniform(0.0, 2.0, (*shape_lead, 4)).astype(mx.bfloat16)
    mx.eval(hyper, block_out, inject)
    return hyper, (block_out, inject)


def _read(module, hyper, pending, phase="prefill"):
    with attention_phase(phase):
        out = module(hyper, pending=pending)
    out = out if isinstance(out, tuple) else (out,)
    return [_bits(part) for part in out]


#: What ships on with the switches unset (the fixture below empties it).
_SHIPPED_DEFAULTS = dict(hcr._DEFAULT_ON)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(hcr.ENV_MIX, raising=False)
    monkeypatch.delenv(hcr.ENV_WRITE, raising=False)
    monkeypatch.delenv(hcr.ENV_ON_LOAD, raising=False)
    monkeypatch.delenv(hcr.ENV_REDUCE, raising=False)
    monkeypatch.delenv(hcr.ENV_ONE_PASS, raising=False)
    monkeypatch.delenv(hcr.ENV_DOWN_TN, raising=False)
    monkeypatch.setattr(hcr, "_CHECKED", {})
    # These cases drive the levers by their switches; what ships on with the
    # switches unset has its own test.
    monkeypatch.setattr(hcr, "_DEFAULT_ON", {"tensor_units": frozenset(), "simd": frozenset()})
    monkeypatch.setattr(hcr, "_STATS", {key: 0 for key in hcr._STATS})


ARMS = {
    "mix_fused": (hcr.ENV_MIX,),
    "write_fold": (hcr.ENV_WRITE,),
    "both": (hcr.ENV_MIX, hcr.ENV_WRITE),
    "norm_on_load": (hcr.ENV_ON_LOAD,),
    "norm_on_load_and_fold": (hcr.ENV_ON_LOAD, hcr.ENV_WRITE),
    "all": (hcr.ENV_ON_LOAD, hcr.ENV_MIX, hcr.ENV_WRITE),
    "reduce_in_product": (hcr.ENV_REDUCE,),
    "reduce_in_product_and_fold": (hcr.ENV_REDUCE, hcr.ENV_WRITE),
    "one_pass": (hcr.ENV_ONE_PASS,),
    "one_pass_and_fold": (hcr.ENV_ONE_PASS, hcr.ENV_WRITE),
    "everything": (hcr.ENV_ONE_PASS, hcr.ENV_REDUCE, hcr.ENV_ON_LOAD, hcr.ENV_MIX, hcr.ENV_WRITE),
}


LEAN_SWITCHES = [
    (hcr.ENV_ON_LOAD, "norm_on_load"),
    (hcr.ENV_REDUCE, "reduce_in_product"),
    (hcr.ENV_ONE_PASS, "one_pass"),
]


def _lean(arm):
    """The counter of the read without ``normed`` that serves this arm, if one does."""

    if hcr.ENV_ONE_PASS in ARMS[arm]:
        return "one_pass"
    if hcr.ENV_REDUCE in ARMS[arm]:
        return "reduce_in_product"
    return "norm_on_load" if hcr.ENV_ON_LOAD in ARMS[arm] else None


@needs_tensor_units
@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize(
    "lead",
    [(1, 4096), (1, 2048), (1, 8192), (1, 1237), (1, 33), (2, 517), (1, 3413), (1, 3414), (2, 1707)],
    ids=[
        "chunk_4096", "chunk_2048", "chunk_8192", "ragged_tail", "shortest", "batch_of_two",
        "last_split_k_row_count", "first_one_accumulation_row_count", "batch_of_two_past_the_split",
    ],
)
@pytest.mark.parametrize("with_write", [False, True], ids=["read", "write_then_read"])
def test_every_output_is_bit_identical_to_the_shipped_read(owner, monkeypatch, arm, lead, with_write):
    hyper, pending = _case(lead, seed=sum(lead))
    pending = pending if with_write else None
    shipped = _read(owner, hyper, pending)
    assert all(value == 0 for value in hcr.stats().values())
    for name in ARMS[arm]:
        monkeypatch.setenv(name, "1")
    first = _read(owner, hyper, pending)  # includes the first-use checks
    again = _read(owner, hyper, pending)
    assert len(first) == len(shipped) == 3
    for got in (first, again):
        for ours, theirs in zip(got, shipped):
            assert np.array_equal(ours, theirs)
    stats = hcr.stats()
    assert stats["check_failures"] == 0 and stats["fallbacks"] == 0
    if _lean(arm):
        assert stats[_lean(arm)] == 2 and stats["mix_fused"] == 0 and stats["checks"] == 1
        assert stats["norm_on_load"] + stats["reduce_in_product"] + stats["one_pass"] == 2
    elif hcr.ENV_MIX in ARMS[arm]:
        assert stats["mix_fused"] == 2
    if hcr.ENV_WRITE in ARMS[arm] and with_write:
        assert stats["write_folded"] == 2
    if arm == "write_fold" and not with_write:
        assert stats["reads"] == 0, "nothing to fold: the shipped read runs"


@needs_tensor_units
@pytest.mark.parametrize("arm", ["both", "norm_on_load", "all", "reduce_in_product", "one_pass", "one_pass_and_fold", "everything"])
@pytest.mark.parametrize("rows", [300, 3500], ids=["split_k", "one_accumulation"])
def test_extreme_values_keep_the_bits(owner, monkeypatch, arm, rows):
    """Large and tiny magnitudes, zeros and a zero gate: saturated sigmoids,
    signed zeros and a write that changes nothing."""

    hyper, (block_out, inject) = _case((1, rows), seed=7, scale=40.0)
    hyper = mx.where(mx.arange(10240) % 7 == 0, mx.array(0.0, dtype=mx.bfloat16), hyper)
    hyper = mx.where(mx.arange(10240) % 11 == 0, hyper * 1e-6, hyper).astype(mx.bfloat16)
    inject = mx.where(mx.arange(4) == 2, mx.array(0.0, dtype=mx.bfloat16), inject).astype(mx.bfloat16)
    block_out = mx.where(mx.arange(2560) % 5 == 0, -block_out, block_out).astype(mx.bfloat16)
    mx.eval(hyper, block_out, inject)
    shipped = _read(owner, hyper, (block_out, inject))
    shipped_read = _read(owner, hyper, None)
    for name in ARMS[arm]:
        monkeypatch.setenv(name, "1")
    for ours, theirs in zip(_read(owner, hyper, (block_out, inject)), shipped):
        assert np.array_equal(ours, theirs)
    for ours, theirs in zip(_read(owner, hyper, None), shipped_read):
        assert np.array_equal(ours, theirs)
    assert hcr.stats()["check_failures"] == 0 and hcr.stats()["fallbacks"] == 0


@needs_tensor_units
@pytest.mark.parametrize("switch,counter", LEAN_SWITCHES)
def test_rows_that_are_all_zero_keep_the_bits(owner, monkeypatch, switch, counter):
    """A zero row has the largest inverse RMS the normalize can produce and
    products that are signed zeros; a split product adds its partitions from
    +0, so the sign of a zero is part of the contract."""

    hyper, (block_out, inject) = _case((1, 100), seed=21)
    keep = (mx.arange(100) % 3 != 0).reshape(1, 100, 1)
    hyper = mx.where(keep, hyper, mx.array(0.0, dtype=mx.bfloat16)).astype(mx.bfloat16)
    negative = mx.where(keep, hyper, mx.array(-0.0, dtype=mx.bfloat16)).astype(mx.bfloat16)
    mx.eval(hyper, negative)
    for stream in (hyper, negative):
        shipped = _read(owner, stream, None)
        monkeypatch.setenv(switch, "1")
        for ours, theirs in zip(_read(owner, stream, None), shipped):
            assert np.array_equal(ours, theirs)
        monkeypatch.delenv(switch)
    assert hcr.stats()["check_failures"] == 0 and hcr.stats()[counter] == 2


@needs_tensor_units
@pytest.mark.parametrize("switch,counter", [(hcr.ENV_MIX, "mix_fused"), *LEAN_SWITCHES])
@pytest.mark.parametrize("rows", [700, 4096])
def test_the_mixer_without_a_combine_returns_the_mixed_input_alone(mixer, monkeypatch, switch, counter, rows):
    hyper, _ = _case((1, rows), seed=8)
    shipped = _read(mixer, hyper, None)
    monkeypatch.setenv(switch, "1")
    ours = _read(mixer, hyper, None)
    assert len(ours) == len(shipped) == 1 and np.array_equal(ours[0], shipped[0])
    assert hcr.stats()[counter] == 1 and hcr.stats()["check_failures"] == 0


@needs_tensor_units
def test_the_fused_mix_removes_one_stream_sized_temporary(owner, monkeypatch):
    hyper, _ = _case((1, 4096), seed=9)

    def peak():
        with attention_phase("prefill"):
            mx.eval(*owner(hyper))
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            mx.eval(*owner(hyper))
            mx.synchronize()
        return mx.get_peak_memory() - base

    shipped = peak()
    monkeypatch.setenv(hcr.ENV_MIX, "1")
    fused = peak()
    stream = hyper.nbytes
    assert shipped - fused > 0.9 * stream, (shipped, fused, stream)
    # and the read without ``normed`` keeps no stream-sized temporary at all
    monkeypatch.delenv(hcr.ENV_MIX)
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    lean = peak()
    assert shipped - lean > 1.8 * stream, (shipped, lean, stream)
    assert lean < 0.5 * stream, (lean, stream)
    monkeypatch.delenv(hcr.ENV_ON_LOAD)
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    inline = peak()
    assert inline < 0.5 * stream, (inline, stream)
    monkeypatch.delenv(hcr.ENV_REDUCE)
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    one = peak()
    assert one < 0.5 * stream, (one, stream)


@needs_tensor_units
@pytest.mark.parametrize("switch,counter", LEAN_SWITCHES)
def test_the_read_without_normed_is_proven_once_per_row_count_write_and_inject(owner, mixer, monkeypatch, switch, counter):
    """MLX picks the product's summation order by the row count, so a row
    count never seen before is checked before it is served."""

    monkeypatch.setenv(switch, "1")
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    wide, wide_pending = _case((1, 3500), seed=30)
    tail, tail_pending = _case((1, 1000), seed=31)
    for _ in range(2):
        _read(owner, wide, None)
        _read(owner, wide, wide_pending)
        _read(owner, tail, None)
        _read(owner, tail, tail_pending)
        _read(mixer, wide, None)
    stats = hcr.stats()
    assert stats["checks"] == 5 and stats["check_failures"] == 0
    assert stats[counter] == 10 and stats["write_folded"] == 4


def test_the_split_rule_is_the_installed_mlx_rule():
    assert [hcr._split_k(rows) for rows in (32, 320, 1024, 2048, 3413)] == [4096] * 5
    assert [hcr._split_k(rows) for rows in (3414, 4096, 8192)] == [0, 0, 0]


def test_unset_switches_return_none_and_count_nothing(owner):
    hyper, pending = _case((1, 300), seed=10)
    with attention_phase("prefill"):
        assert hcr.switch_read(owner, hyper, pending) is None
        assert hcr.switch_read(owner, hyper) is None
    assert all(value == 0 for value in hcr.stats().values())


@needs_gpu
def test_other_phases_shapes_and_dtypes_decline(owner, monkeypatch):
    monkeypatch.setenv(hcr.ENV_MIX, "1")
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    hyper, (block_out, inject) = _case((1, 300), seed=11)
    for phase in ("decode", "decode_verify"):
        with attention_phase(phase):
            assert hcr.switch_read(owner, hyper, (block_out, inject)) is None
    with attention_phase("prefill"):
        assert hcr.switch_read(owner, hyper.astype(mx.float32), None) is None
        assert hcr.switch_read(owner, hyper[:, :16], None) is None, "under the shipped read's 32-row floor"
        assert hcr.switch_read(owner, hyper, (block_out.astype(mx.float32), inject)) is None
        assert hcr.switch_read(owner, hyper, (block_out[..., :1280], inject)) is None
        assert hcr.switch_read(owner, hyper.reshape(300, 10240), None) is None

        class Other(_Args):
            hc_count = 3
            hidden_size = 1280

        other = qwen4_exp.GatedResidual(Other())
        other.set_dtype(mx.bfloat16)
        assert hcr.switch_read(other, hyper[..., :3840], None) is None
    assert hcr.stats()["checks"] == 0 and hcr.stats()["reads"] == 0


@needs_gpu
def test_the_shipped_reads_own_switch_turns_this_off_too(owner, monkeypatch):
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    monkeypatch.setenv(hc_prefill.ENV, "0")
    hyper, pending = _case((1, 300), seed=12)
    with attention_phase("prefill"):
        assert hcr.switch_read(owner, hyper, pending) is None


@needs_gpu
def test_without_tensor_units_the_fold_still_serves_and_the_mix_declines(owner, monkeypatch):
    """The M1 to M4 rehearsal: the write fold is plain SIMD and runs; the fused
    mix and the read without ``normed`` need tensor units and leave the shipped
    stages in place."""

    hyper, pending = _case((1, 700), seed=13)
    shipped = _read(owner, hyper, pending)
    shipped_read = _read(owner, hyper, None)
    monkeypatch.setenv(hcr.ENV_MIX, "1")
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MLX_METAL_GPU_ARCH", "applegpu_g16s")
    assert not nax_detect.nax_available()
    for ours, theirs in zip(_read(owner, hyper, pending), shipped):
        assert np.array_equal(ours, theirs)
    stats = hcr.stats()
    assert stats["write_folded"] == 1 and stats["mix_fused"] == 0 and stats["check_failures"] == 0
    assert stats["norm_on_load"] == 0 and stats["reduce_in_product"] == 0 and stats["one_pass"] == 0
    # nothing to fold and no tensor units: the shipped read runs untouched
    with attention_phase("prefill"):
        assert hcr.switch_read(owner, hyper, None) is None
    for ours, theirs in zip(_read(owner, hyper, None), shipped_read):
        assert np.array_equal(ours, theirs)


@needs_tensor_units
@pytest.mark.parametrize("lever,stage", [("mix_fused", "_fused_mix"), ("write_fold", "_folded_write_norm")])
def test_a_failed_first_use_check_falls_back_and_is_counted(owner, monkeypatch, capsys, lever, stage):
    hyper, pending = _case((1, 700), seed=14)
    shipped = _read(owner, hyper, pending)
    monkeypatch.setenv(hcr.ENV_MIX, "1")
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    real = getattr(hcr, stage)

    def one_bit_off(*args, **kwargs):
        out = real(*args, **kwargs)
        parts = list(out) if isinstance(out, tuple) else [out]
        flat = parts[-1].reshape(-1).view(mx.uint16)
        parts[-1] = mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(mx.bfloat16).reshape(parts[-1].shape)
        return tuple(parts) if isinstance(out, tuple) else parts[0]

    monkeypatch.setattr(hcr, stage, one_bit_off)
    for ours, theirs in zip(_read(owner, hyper, pending), shipped):
        assert np.array_equal(ours, theirs), "the failed lever's stage must be the shipped one"
    assert f"{lever} off" in capsys.readouterr().err
    stats = hcr.stats()
    assert stats["check_failures"] == 1 and stats["fallbacks"] == 1
    # it stays off; the other lever keeps serving and the outputs stay right
    monkeypatch.setattr(hcr, stage, lambda *a, **k: pytest.fail("ran after a failed check"))
    for ours, theirs in zip(_read(owner, hyper, pending), shipped):
        assert np.array_equal(ours, theirs)
    assert hcr.stats()["check_failures"] == 1


@needs_gpu
def test_a_changed_normalize_source_makes_the_fold_decline(owner, monkeypatch):
    """The fold is built from the shipped normalize's source at build time; if
    that source no longer has the statement it replaces, there is no kernel."""

    monkeypatch.setattr(hc_prefill, "_NORM_SOURCE", hc_prefill._NORM_SOURCE.replace("values[i] = float(", "values[i] = (float)("))
    hcr._write_norm_kernel.cache_clear()
    try:
        assert hcr._write_norm_kernel() is None
        monkeypatch.setenv(hcr.ENV_WRITE, "1")
        hyper, pending = _case((1, 300), seed=15)
        with attention_phase("prefill"):
            assert hcr.switch_read(owner, hyper, pending) is None
    finally:
        hcr._write_norm_kernel.cache_clear()


@needs_tensor_units
@pytest.mark.parametrize("switch,lever", LEAN_SWITCHES)
@pytest.mark.parametrize("others", [(), (hcr.ENV_MIX, hcr.ENV_WRITE)], ids=["alone", "with_the_other_levers"])
def test_a_failed_check_of_the_read_without_normed_falls_back_and_is_counted(
    owner, monkeypatch, capsys, switch, lever, others
):
    hyper, pending = _case((1, 700), seed=16)
    shipped = _read(owner, hyper, pending)
    monkeypatch.setenv(switch, "1")
    for name in others:
        monkeypatch.setenv(name, "1")
    stage = "_one_pass_read" if lever == "one_pass" else "_on_load_read"
    real = getattr(hcr, stage)

    def one_bit_off(*args, **kwargs):
        mixed, *rest = real(*args, **kwargs)
        flat = mixed.reshape(-1).view(mx.uint16)
        mixed = mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(mx.bfloat16).reshape(mixed.shape)
        return (mixed, *rest)

    monkeypatch.setattr(hcr, stage, one_bit_off)
    for ours, theirs in zip(_read(owner, hyper, pending), shipped):
        assert np.array_equal(ours, theirs), "a failed check must hand back the shipped read"
    assert f"{lever} off" in capsys.readouterr().err
    stats = hcr.stats()
    assert stats["check_failures"] == 1 and stats["fallbacks"] == 1 and stats[lever] == 0
    # it stays off for every row count; the other levers, when set, keep serving
    monkeypatch.setattr(hcr, stage, lambda *a, **k: pytest.fail("ran after a failed check"))
    other, other_pending = _case((1, 900), seed=17)
    with monkeypatch.context() as unset:
        for name in (switch, *others):
            unset.delenv(name)
        other_shipped = _read(owner, other, other_pending)
    for ours, theirs in zip(_read(owner, other, other_pending), other_shipped):
        assert np.array_equal(ours, theirs)
    stats = hcr.stats()
    assert stats["check_failures"] == 1 and stats[lever] == 0
    if others:
        assert stats["mix_fused"] == 1 and stats["write_folded"] == 1
    else:
        with attention_phase("prefill"):
            assert hcr.switch_read(owner, other, other_pending) is None


@needs_tensor_units
def test_when_the_reducing_product_fails_its_check_the_separate_reduction_serves(owner, monkeypatch, capsys):
    hyper, pending = _case((1, 700), seed=19)
    shipped = _read(owner, hyper, pending)
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    real = hcr._on_load_read

    def reducing_form_is_wrong(owner_, hyper_, pending_, fold, inline=False):
        mixed, *rest = real(owner_, hyper_, pending_, fold, inline)
        if inline:
            flat = mixed.reshape(-1).view(mx.uint16)
            mixed = mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(mx.bfloat16).reshape(mixed.shape)
        return (mixed, *rest)

    monkeypatch.setattr(hcr, "_on_load_read", reducing_form_is_wrong)
    for _ in range(2):
        for ours, theirs in zip(_read(owner, hyper, pending), shipped):
            assert np.array_equal(ours, theirs)
    assert "reduce_in_product off" in capsys.readouterr().err
    stats = hcr.stats()
    assert stats["check_failures"] == 1 and stats["fallbacks"] == 1
    assert stats["reduce_in_product"] == 0 and stats["norm_on_load"] == 1


@needs_gpu
def test_a_changed_normalize_source_makes_the_read_without_normed_decline(owner, monkeypatch):
    """Its reduction is the shipped normalize's, taken at build time; without
    the statement it replaces there is no kernel and the shipped read runs."""

    monkeypatch.setattr(hc_prefill, "_NORM_SOURCE", hc_prefill._NORM_SOURCE.replace("float(normalized) *", "(float)(normalized) *"))
    hcr._scale_kernel.cache_clear()
    hcr._on_load_kernels.cache_clear()
    try:
        assert hcr._scale_kernel(False) is None and hcr._on_load_kernels() is None
        monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
        monkeypatch.setenv(hcr.ENV_REDUCE, "1")
        monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
        hyper, pending = _case((1, 300), seed=18)
        with attention_phase("prefill"):
            assert hcr.switch_read(owner, hyper, pending) is None
        assert hcr.stats()["checks"] == 0
    finally:
        hcr._scale_kernel.cache_clear()
        hcr._on_load_kernels.cache_clear()


@needs_tensor_units
def test_when_the_one_kernel_read_fails_its_check_the_next_form_serves(owner, monkeypatch, capsys):
    hyper, pending = _case((1, 700), seed=22)
    shipped = _read(owner, hyper, pending)
    monkeypatch.setenv(hcr.ENV_ONE_PASS, "1")
    monkeypatch.setenv(hcr.ENV_REDUCE, "1")
    real = hcr._one_pass_read

    def wrong(*args, **kwargs):
        mixed, *rest = real(*args, **kwargs)
        flat = mixed.reshape(-1).view(mx.uint16)
        return (mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(mx.bfloat16).reshape(mixed.shape), *rest)

    monkeypatch.setattr(hcr, "_one_pass_read", wrong)
    for _ in range(2):
        for ours, theirs in zip(_read(owner, hyper, pending), shipped):
            assert np.array_equal(ours, theirs)
    assert "one_pass off" in capsys.readouterr().err
    stats = hcr.stats()
    assert stats["check_failures"] == 1 and stats["one_pass"] == 0 and stats["reduce_in_product"] == 1


@needs_tensor_units
@pytest.mark.parametrize("arm", ["norm_on_load", "reduce_in_product_and_fold", "one_pass_and_fold"])
@pytest.mark.parametrize("lead", [(1, 4096), (1, 1237), (2, 517)], ids=["chunk_4096", "ragged_tail", "batch_of_two"])
def test_the_wider_simdgroup_shape_keeps_the_bits(owner, monkeypatch, arm, lead):
    """The product kernel with four column fragments a simdgroup (six simdgroups
    a threadgroup instead of eleven): the same bits."""

    hyper, pending = _case(lead, seed=sum(lead) + 3)
    shipped = _read(owner, hyper, pending)
    shipped_read = _read(owner, hyper, None)
    monkeypatch.setenv(hcr.ENV_DOWN_TN, "4")
    for name in ARMS[arm]:
        monkeypatch.setenv(name, "1")
    for ours, theirs in zip(_read(owner, hyper, pending), shipped):
        assert np.array_equal(ours, theirs)
    for ours, theirs in zip(_read(owner, hyper, None), shipped_read):
        assert np.array_equal(ours, theirs)
    stats = hcr.stats()
    assert stats["check_failures"] == 0 and stats["fallbacks"] == 0 and stats[_lean(arm)] == 2


def test_a_lever_in_the_default_set_is_on_until_its_switch_says_no(monkeypatch):
    """How a measured lever ships: named in the set of its kernel path, on with
    the switch unset, off with the switch at 0; the other path's set does not
    turn it on."""

    path = "tensor_units" if nax_detect.nax_available() else "simd"
    other = "simd" if path == "tensor_units" else "tensor_units"
    assert not hcr.write_fold_enabled() and not hcr.norm_on_load_enabled()
    monkeypatch.setattr(hcr, "_DEFAULT_ON", {path: frozenset({hcr.ENV_WRITE}), other: frozenset({hcr.ENV_ON_LOAD})})
    assert hcr.write_fold_enabled() and not hcr.norm_on_load_enabled() and not hcr.mix_fused_enabled()
    monkeypatch.setenv(hcr.ENV_WRITE, "0")
    assert not hcr.write_fold_enabled()
    monkeypatch.setenv(hcr.ENV_ON_LOAD, "1")
    assert hcr.norm_on_load_enabled()


def test_what_ships_on_with_the_switches_unset(owner, monkeypatch):
    """On tensor units: the read with no stream-sized temporary, the fused mix
    behind it and the folded write, each turned off by its switch at 0.  On an
    M1 to M4 Mac: nothing yet.  The two diagnostic forms are never on unasked."""

    assert _SHIPPED_DEFAULTS == {
        "tensor_units": frozenset({hcr.ENV_ON_LOAD, hcr.ENV_MIX, hcr.ENV_WRITE}),
        "simd": frozenset(),
    }
    monkeypatch.setattr(hcr, "_DEFAULT_ON", _SHIPPED_DEFAULTS)
    on = nax_detect.nax_available()
    assert hcr.norm_on_load_enabled() == on and hcr.mix_fused_enabled() == on and hcr.write_fold_enabled() == on
    assert not hcr.reduce_in_product_enabled() and not hcr.one_pass_enabled()
    hyper, pending = _case((1, 300), seed=77)
    for name in (hcr.ENV_ON_LOAD, hcr.ENV_MIX, hcr.ENV_WRITE):
        monkeypatch.setenv(name, "0")
    shipped = _read(owner, hyper, pending)
    assert all(value == 0 for value in hcr.stats().values())
    for name in (hcr.ENV_ON_LOAD, hcr.ENV_MIX, hcr.ENV_WRITE):
        monkeypatch.delenv(name)
    ours = _read(owner, hyper, pending)
    for got, want in zip(ours, shipped, strict=True):
        assert np.array_equal(got, want)
    stats = hcr.stats()
    assert stats["check_failures"] == 0 and stats["fallbacks"] == 0
    assert (stats["norm_on_load"] == 1 and stats["write_folded"] == 1) if on else stats["reads"] == 0
