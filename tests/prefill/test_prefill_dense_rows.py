"""Dense prefill attention in query-row slices (mtplx/kernels/prefill_dense_rows.py).

Class A: the sliced call must be bit-identical to the single call it replaces,
whichever lane that call is (MLX's own attention, or the mask-in-GEMM spelling
of ``mtplx.kernels.qsa_dense_band_sdpa``), at the family's real geometry (24
query heads, 2 KV heads, head dim 256, 4,096 query rows) with a mask shaped
like the selector's (causal edge, visible tail, 4-token blocks of history), for
ragged last slices and a fully masked row.  And it must do what it is for: the
score plane alive at once is a slice, not the forward.

Off by default: with the switch unset nothing applies and the memory bill is
the unsliced one.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation
from mtplx.kernels import prefill_dense_rows as pdr
from mtplx.kernels.qsa_dense_band_sdpa import dense_band_eligible, dense_band_sdpa

ENV = "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE"
ENV_MIN = "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE_MIN_MB"
SCALE = 256**-0.5

needs_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal backend")
# The slices engage on the GPU only where MLX has one implementation of this
# call at every row count: head dim 256 on an MLX before 0.32.3.
needs_the_fallback = pytest.mark.skipif(
    not mx.metal.is_available() or not pdr.mlx_before_fused_masked_256(),
    reason="this MLX serves the call with a fused kernel above a row count: the slices decline",
)


def _bits(a: mx.array) -> np.ndarray:
    mx.eval(a)
    return np.array(a.view(mx.uint16))


def _stock(q, k, v, *, scale, mask):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def _case(rows, keys, seed, hq=24, hkv=2, d=256, density=0.4, dead_row=None):
    """Queries as the model hands them over (a transposed view), keys and values
    as the cache holds them, and a selector-shaped boolean mask."""

    mx.random.seed(seed)
    q = (mx.random.normal((1, rows, hq, d)) * 0.3).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    k = (mx.random.normal((1, hkv, keys, d)) * 0.3).astype(mx.bfloat16)
    v = (mx.random.normal((1, hkv, keys, d)) * 0.3).astype(mx.bfloat16)
    qpos = (keys - rows) + mx.arange(rows)
    tpos = mx.arange(keys)
    causal = tpos[None, :] <= qpos[:, None]
    tail = tpos[None, :] > qpos[:, None] - 96
    blocks = mx.repeat(mx.random.uniform(shape=(rows, (keys + 3) // 4)) < density, 4, axis=1)[:, :keys]
    mask = causal & (tail | blocks)
    if dead_row is not None:
        mask = mx.where(mx.arange(rows)[:, None] == dead_row, mx.array(False), mask)
    mask = mask[None, None]
    mx.eval(q, k, v, mask)
    return q, k, v, mask


@pytest.fixture
def sliced(monkeypatch):
    def arm(height, min_mb=0):
        monkeypatch.setenv(ENV, str(height))
        monkeypatch.setenv(ENV_MIN, str(min_mb))

    monkeypatch.setattr(pdr, "_STATS", {"calls": 0, "slices": 0})
    return arm


def test_unset_it_is_off_on_a_mac_with_memory_to_spare(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(pdr, "memory_left", lambda: pdr.AUTO_MEMORY_LEFT_BYTES)
    q, k, v, mask = _case(128, 512, seed=1, hq=4)
    assert pdr.slice_rows() == 0
    assert not pdr.applies(q, k, mask)
    assert pdr.billed_rows(4096) == 4096


def test_unset_it_is_on_where_memory_is_short_and_zero_turns_it_off(monkeypatch):
    """A 128 GB Mac holding this model has about 47 GiB beside it: the slices
    are on and the bill charges two of them.  The switch at 0 is the A/B arm."""

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(pdr, "memory_left", lambda: pdr.AUTO_MEMORY_LEFT_BYTES - 1)
    assert pdr.slice_rows() == pdr.AUTO_SLICE_ROWS == 1024
    assert pdr.billed_rows(4096) == 2048
    monkeypatch.setenv(ENV, "0")
    assert pdr.slice_rows() == 0
    assert pdr.billed_rows(4096) == 4096
    monkeypatch.setenv(ENV, "2048")
    assert pdr.slice_rows() == 2048


@pytest.mark.parametrize("tables", [1, 2], ids=["tensor units", "M1 to M4"])
def test_over_a_long_history_no_slice_holds_more_than_half_a_gib(monkeypatch, tables):
    """The 35B (16 heads) reads every length this way on an M1 to M4, a prompt
    in full pieces and new text on a long chat in a piece of any size.  In
    3.2.0 a piece under 2,048 rows was never cut: 2,000 rows at 65,536 keys
    held 7.8 GiB."""

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(pdr, "memory_left", lambda: 10 << 30)
    monkeypatch.setattr(pdr, "tables", lambda: tables)
    for heads in (16, 24):
        for keys in (*range(8704, 262_145, 1536), 262_144):
            one_row = tables * pdr.score_plane_bytes(heads, 1, keys)
            for rows in (*range(40, 2048, 97), 300, 1000, 2000, 2048, 3072, 4096):
                height = pdr.slice_rows(heads, rows, keys)
                alive = max(b - a for a, b in pdr.slice_bounds(rows, height)) if rows >= 2 * height else rows
                assert height % pdr.ROW_STEP == 0 and pdr.LEAST_ROWS <= height <= pdr.AUTO_SLICE_ROWS
                most = pdr.AUTO_TABLE_BYTES * (2 if height == pdr.AUTO_SLICE_ROWS else 1)  # those are cut from 2,048 rows on
                assert alive * one_row <= most or alive < 2 * pdr.LEAST_ROWS, (rows, keys)
                assert pdr.billed_bytes(heads, rows, keys) >= alive * one_row
    assert [pdr.slice_rows(16, rows, 65_536) for rows in (300, 1000, 2000, 2048)] == {1: [144, 248, 200, 256], 2: [96, 88, 104, 128]}[tables]


def test_up_to_the_sparse_lanes_the_35b_keeps_the_slices_it_had(monkeypatch):
    """8,192 keys are all an M5 ever reads this way."""

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(pdr, "memory_left", lambda: 10 << 30)
    for tables in (1, 2):
        monkeypatch.setattr(pdr, "tables", lambda: tables)
        assert {pdr.slice_rows(16, rows, keys) for rows in (300, 2048, 3000, 4096) for keys in range(256, 8193, 256)} == {1024}
    monkeypatch.setattr(pdr, "tables", lambda: 1)  # Flash-Next on an M5
    assert {pdr.slice_rows(24, rows, keys) for rows in (300, 2048, 3000, 4096) for keys in range(256, 8193, 256)} == {1024}


def test_a_mac_with_memory_to_spare_cuts_only_what_passes_its_four_gib(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(pdr, "memory_left", lambda: pdr.AUTO_MEMORY_LEFT_BYTES)
    monkeypatch.setattr(pdr, "tables", lambda: 2)
    assert pdr.slice_rows(24, 4096, 8192) == 0  # Flash-Next up to its sparse lane: the single call, as before
    height = pdr.slice_rows(16, 4096, 200_000)  # the 35B on an M4 Max: 4,096 rows would hold 49 GiB
    assert 2 * pdr.score_plane_bytes(16, height + 4096 % height, 200_000) <= pdr.AUTO_TABLE_BYTES_SPARE
    assert height >= 256


def test_a_mac_with_tensor_units_holds_one_table_a_slice(monkeypatch):
    monkeypatch.setattr(pdr.nax_detect, "nax_available", lambda: True)
    assert pdr.tables() == 1
    monkeypatch.setattr(pdr.nax_detect, "nax_available", lambda: False)
    assert pdr.tables() == 2


def test_memory_left_is_ram_beside_what_mlx_holds():
    left = pdr.memory_left()
    assert 0 < left <= int(mx.device_info()["memory_size"])


def test_the_ram_is_read_on_the_cpu_backend_too():
    """MLX's CPU device report has no memory size (the tiny model's tests run
    there): the system gives the same figure, so the unset switch never fails
    a forward for want of a key."""

    on_gpu = pdr.ram_bytes()
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert "memory_size" not in mx.device_info()
        assert pdr.ram_bytes() == on_gpu
        assert pdr.memory_left() <= on_gpu
        assert pdr.slice_rows() in (0, pdr.AUTO_SLICE_ROWS)
    finally:
        mx.set_default_device(previous)


@pytest.mark.parametrize("raw", ["0", "63", "-5", "many"])
def test_an_unusable_height_is_off(monkeypatch, raw):
    monkeypatch.setattr(pdr, "memory_left", lambda: 0)
    monkeypatch.setenv(ENV, raw)
    assert pdr.slice_rows() == 0
    assert pdr.billed_rows(4096) == 4096


def test_applies_only_to_boolean_masked_forwards_of_two_slices_or_more(sliced, monkeypatch):
    sliced(64)
    monkeypatch.setattr(pdr, "one_implementation", lambda q: True)
    q, k, v, mask = _case(128, 512, seed=2, hq=4)
    assert pdr.applies(q, k, mask)
    assert not pdr.applies(q, k, None)
    assert not pdr.applies(q, k, "causal")
    assert not pdr.applies(q[:, :, :127], k, mask[:, :, :127])  # under two slices: nothing to cut
    assert not pdr.applies(q, k, mask.astype(mx.bfloat16))  # an additive mask is another lane
    assert not pdr.applies(q, k, mask[:, :, :, :500])  # a mask that is not [1, 1, rows, keys]


def test_small_planes_keep_the_single_call(sliced, monkeypatch):
    sliced(64, min_mb=256)
    monkeypatch.setattr(pdr, "one_implementation", lambda q: True)
    q, k, v, mask = _case(128, 512, seed=3, hq=4)
    assert pdr.score_plane_bytes(4, 128, 512) < 256 * 2**20
    assert not pdr.applies(q, k, mask)


def test_slices_are_never_shorter_than_the_height():
    assert pdr.slice_bounds(4096, 1024) == [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)]
    assert pdr.slice_bounds(1500, 512) == [(0, 512), (512, 1500)]  # the 476-row tail is merged
    assert pdr.slice_bounds(4097, 1024)[-1] == (3072, 4097)
    assert pdr.slice_bounds(300, 64) == [(0, 64), (64, 128), (128, 192), (192, 300)]
    for rows, height in ((4096, 1024), (1500, 512), (4097, 1024), (8191, 2048)):
        bounds = pdr.slice_bounds(rows, height)
        assert bounds[0][0] == 0 and bounds[-1][1] == rows
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
        assert all(height <= stop - start < 2 * height for start, stop in bounds)


@pytest.mark.parametrize(
    "version,before",
    [("0.32.2", True), ("0.32.0", True), ("0.31.3", True), ("0.32.3", False), ("0.32.4", False),
     ("0.32.5.dev20261110+fc344c98", False), ("0.33.0", False), ("1.0.0", False), ("unknown", False)],
)
def test_the_mlx_release_gate(version, before):
    assert pdr.mlx_before_fused_masked_256(version) is before


def test_one_implementation_means_cpu_or_head_dim_256_on_an_old_mlx(monkeypatch):
    """From MLX 0.32.3 a tall head-dim-256 masked call is a fused kernel and a
    short slice of it is the fallback, so the slices must decline there."""

    q256 = mx.zeros((1, 24, 4, 256), dtype=mx.bfloat16)
    q128 = mx.zeros((1, 24, 4, 128), dtype=mx.bfloat16)
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert pdr.one_implementation(q256) and pdr.one_implementation(q128)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(pdr, "mlx_before_fused_masked_256", lambda version=None: True)
    assert pdr.one_implementation(q256)
    assert not pdr.one_implementation(q128)  # MLX has fused kernels at other head dims
    monkeypatch.setattr(pdr, "mlx_before_fused_masked_256", lambda version=None: False)
    assert not pdr.one_implementation(q256)


@needs_gpu
def test_a_newer_mlx_keeps_the_single_call_at_real_geometry(sliced, monkeypatch):
    sliced(1024)
    monkeypatch.setattr(pdr, "mlx_before_fused_masked_256", lambda version=None: False)
    q, k, v, mask = _case(2048, 2048, seed=5)
    assert not pdr.applies(q, k, mask)


@needs_the_fallback
@pytest.mark.parametrize(
    "rows,keys,height",
    [
        (4096, 8192, 1024),  # the 4K to 8K chunk of a long prompt, four even slices
        (4096, 4096, 2048),  # the first chunk: every key is in the forward
        (1500, 6000, 512),  # a 476-row tail merged into the last slice, a looped softmax
        (300, 3000, 64),  # the one-pass softmax, a 44-row tail merged
    ],
)
def test_bit_identical_to_the_single_call(sliced, rows, keys, height):
    sliced(height)
    q, k, v, mask = _case(rows, keys, seed=rows + keys)
    assert pdr.applies(q, k, mask)
    want = _bits(_stock(q, k, v, scale=SCALE, mask=mask))
    got = _bits(pdr.sdpa(q, k, v, scale=SCALE, mask=mask, inner=_stock))
    assert got.shape == want.shape
    assert np.array_equal(got, want)
    assert pdr.stats() == {"calls": 1, "slices": rows // height}


@needs_the_fallback
def test_bit_identical_on_the_mask_in_gemm_lane(sliced):
    sliced(1024)
    q, k, v, mask = _case(4096, 8192, seed=11)
    assert dense_band_eligible(q, k, mask)
    want = _bits(dense_band_sdpa(q, k, v, scale=SCALE, mask=mask))
    got = _bits(pdr.sdpa(q, k, v, scale=SCALE, mask=mask, inner=dense_band_sdpa))
    assert np.array_equal(got, want)


@needs_the_fallback
def test_a_fully_masked_row_matches_too(sliced):
    sliced(128)
    q, k, v, mask = _case(512, 2048, seed=13, dead_row=300)
    want = _bits(_stock(q, k, v, scale=SCALE, mask=mask))
    got = _bits(pdr.sdpa(q, k, v, scale=SCALE, mask=mask, inner=_stock))
    assert np.array_equal(got, want)


@needs_the_fallback
def test_the_score_plane_alive_at_once_is_a_slice(sliced):
    """4,096 rows x 8,192 keys: the single call's plane is 1.6 GB.  Measured on
    an M5 Max with MLX 0.32.2: 1.71 GB over the inputs for the single call and
    0.52 GB sliced at 1,024 rows."""

    q, k, v, mask = _case(4096, 8192, seed=17)
    plane = pdr.score_plane_bytes(24, 4096, 8192)

    def peak_over_inputs(fn) -> int:
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(fn())
        mx.synchronize()
        return int(mx.get_peak_memory()) - int(base)

    single = peak_over_inputs(lambda: _stock(q, k, v, scale=SCALE, mask=mask))
    sliced(1024)
    cut = peak_over_inputs(lambda: pdr.sdpa(q, k, v, scale=SCALE, mask=mask, inner=_stock))
    # Two slices of plane (what the bill charges) plus the output and its copy.
    assert cut <= 2 * plane // 4 + 2**28, (single, cut)
    assert single > plane // 2, "the single call no longer materializes the plane on this MLX"
    assert cut < single // 2, (single, cut)


def test_the_memory_bill_charges_two_slices(monkeypatch, sliced):
    """The wide-chunk bill's dense term follows the slice height, so a prompt
    that is refused 4,096 rows for its score matrix is granted them."""

    class _Args:
        layer_types = ["linear_attention"] * 36 + ["full_attention"] * 12
        num_attention_heads = 24
        linear_num_key_heads = 16
        linear_key_head_dim = 128
        linear_num_value_heads = 48
        linear_value_head_dim = 128
        hidden_size = 2560
        hc_count = 4
        ple_layer_ids = [2]

    class _Text:
        args = _Args()

    class _Model:
        language_model = _Text()

    class _Runtime:
        model = _Model()
        mtp_enabled = False

    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_WIDE_BILL", raising=False)
    monkeypatch.setattr(generation, "_qwen4_dense_attention_keys", lambda rows, prompt: 16384)
    monkeypatch.setenv(ENV, "0")
    whole = generation._qwen4_wide_prefill_need(
        _Runtime(), rows=4096, prompt_tokens=16385, per_token=24576
    )
    assert whole["dense_attention_bytes"] == 4096 * 16384 * (2 * 24 + 7)
    sliced(1024)
    assert pdr.billed_rows(4096) == 2048
    assert pdr.billed_rows(1500) == 1500  # under two slices: the single call, billed whole
    assert pdr.billed_rows(2500) == 2500  # one merged slice of 1,476 plus one more is the forward
    assert pdr.billed_rows(4500) == 1428 + 1024  # the merged last slice, plus one
    cut = generation._qwen4_wide_prefill_need(
        _Runtime(), rows=4096, prompt_tokens=16385, per_token=24576
    )
    assert cut["dense_attention_bytes"] == 16384 * (2 * 24 * 2048 + 7 * 4096)
    assert whole["dense_attention_bytes"] - cut["dense_attention_bytes"] == 2 * 24 * 2048 * 16384
    assert cut["need_bytes"] < whole["need_bytes"]


def test_a_call_that_finds_the_slices_off_runs_the_single_call(monkeypatch):
    """Unset, the height follows the memory MLX holds, which moves during a
    forward: between the caller's check and the call it can become 0."""

    monkeypatch.setenv(ENV, "0")
    monkeypatch.setattr(pdr, "_STATS", {"calls": 0, "slices": 0})
    q, k, v, mask = _case(256, 512, seed=7, hq=4)
    got = _bits(pdr.sdpa(q, k, v, scale=SCALE, mask=mask, inner=_stock))
    assert np.array_equal(got, _bits(_stock(q, k, v, scale=SCALE, mask=mask)))
    assert pdr.stats() == {"calls": 0, "slices": 0}
