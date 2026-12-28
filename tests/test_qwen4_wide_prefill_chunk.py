"""Flash-Next's own prefill width (2026-09-18).

The family's settings block stamps a 4,096-row prefill chunk and a
16,384-token sparse attention crossover on tensor-unit GPUs only; the wide
chunk is granted per request against live memory and a refusal is the
2,048-row plan that ships today, counted in the demotion ledger.  An
operator's explicit chunk or crossover always wins.
"""

from __future__ import annotations

import argparse
import json

import pytest

from mtplx import generation
from mtplx.attention_context import attention_phase
from mtplx.models import qwen4_exp
from mtplx.server import openai as oa
from tests.test_env_flag_parsing import (
    _FLASH_NEXT_LANE_KEYS,
    _flash_next_fixed_m4_config,
    _flash_next_quantization,
)

PREFILL_KEYS = (
    "MTPLX_QWEN4_PREFILL_WIDE_CHUNK",
    "MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT",
)
GIB = 2**30


@pytest.fixture(autouse=True)
def _mid_rung_offered(monkeypatch):
    # These seats price the 3,072 rung, which is offered only behind its
    # switch (tests/test_wide_prefill_mid_rung_switch.py holds the default).
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MID_RUNG", "1")


def _lane_args(tmp_path, monkeypatch):
    for key in (
        *_FLASH_NEXT_LANE_KEYS,
        *PREFILL_KEYS,
        "MTPLX_QSA_GATHER",
        "MTPLX_FUSED_GATE_UP",
    ):
        monkeypatch.delenv(key, raising=False)
    model = tmp_path / "flash-next"
    model.mkdir()
    config = _flash_next_fixed_m4_config()
    config["quantization"] = _flash_next_quantization(lm_head_bits=8, stage3=True)
    (model / "config.json").write_text(json.dumps(config))
    return argparse.Namespace(
        model=str(model),
        verify_strategy="batched",
        generation_mode="mtp",
        scheduler_mode="serial",
    )


def test_prefill_width_is_stamped_on_tensor_unit_gpus(tmp_path, monkeypatch):
    from mtplx.profiles import normalize_runtime_env_overrides

    args = _lane_args(tmp_path, monkeypatch)
    monkeypatch.setattr(oa, "_qwen4_tensor_unit_gpu", lambda: True)
    overrides = oa._server_runtime_env_overrides(args, {})
    assert overrides["MTPLX_QWEN4_PREFILL_WIDE_CHUNK"] == "4096"
    assert overrides["MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT"] == "4096"
    # The general crossovers are not touched: a warm turn's short suffix
    # keeps the 32,768 its own A/B chose.
    assert "MTPLX_QSA_PREFILL_MIN_CONTEXT" not in overrides
    assert "MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT" not in overrides
    assert normalize_runtime_env_overrides(overrides) == overrides


def test_other_gpus_keep_the_portable_prefill_values(tmp_path, monkeypatch):
    args = _lane_args(tmp_path, monkeypatch)
    monkeypatch.setattr(oa, "_qwen4_tensor_unit_gpu", lambda: False)
    overrides = oa._server_runtime_env_overrides(args, {})
    for key in PREFILL_KEYS:
        assert key not in overrides, key


@pytest.mark.parametrize("key", PREFILL_KEYS)
def test_an_operator_export_wins_over_the_stamp(tmp_path, monkeypatch, key):
    args = _lane_args(tmp_path, monkeypatch)
    monkeypatch.setattr(oa, "_qwen4_tensor_unit_gpu", lambda: True)
    monkeypatch.setenv(key, "0")
    overrides = oa._server_runtime_env_overrides(args, {})
    assert key not in overrides


def test_gpu_detector_follows_the_family_fallback_switch(monkeypatch):
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert oa._qwen4_tensor_unit_gpu() is False


def _memory(monkeypatch, *, limit, live, per_token=28_416, released=0):
    for name in ("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"):
        monkeypatch.delenv(name, raising=False)
    state = {"live": live}

    def release():
        state["live"] -= released
        return released

    monkeypatch.setattr(generation, "_metal_memory_limit_bytes", lambda rt: limit)
    monkeypatch.setattr(generation, "_mlx_live_memory_bytes", lambda: state["live"])
    monkeypatch.setattr(
        generation, "_qwen4_fixed_m4_promotion_bytes_per_token", lambda rt: per_token
    )
    monkeypatch.setattr(generation, "_mlx_release_allocator_cache", release)


def test_the_wide_chunk_is_off_until_the_lane_names_a_width(monkeypatch):
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", raising=False)
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=110 * GIB, live=85 * GIB)
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536) is None


def test_the_wide_chunk_is_granted_while_memory_allows(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=110 * GIB, live=85 * GIB)
    receipt: dict = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(
            None, prompt_tokens=65536, receipt=receipt
        )
        == 4096
    )
    assert receipt["granted"] is True
    assert receipt["need_bytes"] == 65536 * 28_416 + 8 * GIB
    assert receipt["threshold_bytes"] == int(110 * GIB * 0.97)


def test_a_tight_machine_keeps_the_2048_row_plan(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=96 * GIB, live=85 * GIB)
    receipt: dict = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(
            None, prompt_tokens=131072, receipt=receipt
        )
        is None
    )
    assert receipt["granted"] is False


def test_a_refusal_is_counted_and_a_grant_is_not(monkeypatch):
    # Nothing goes slow in silence: /health, the request log and
    # `mtplx doctor --explain` read this ledger.
    from mtplx import demotions

    kind = "qwen4_wide_prefill_chunk_refused"
    assert kind in demotions.KINDS
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=110 * GIB, live=85 * GIB)
    before = demotions.mark()
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536) == 4096
    assert demotions.since(before).get(kind, 0) == 0
    _memory(monkeypatch, limit=96 * GIB, live=85 * GIB)
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=131072) is None
    assert demotions.since(before)[kind] == 1


def test_the_allocator_cache_is_released_before_a_refusal(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=110 * GIB, live=97 * GIB, released=10 * GIB)
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=16384) == 4096


def test_short_prompts_and_pinned_chunks_are_left_alone(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=110 * GIB, live=85 * GIB)
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=2048) is None
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "2048")
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536) is None


def test_the_profile_stamped_chunk_knobs_are_not_an_operator_pin(monkeypatch):
    """Every profile exports auto / 2048 / 2048; only a moved knob is a pin."""

    _memory(monkeypatch, limit=110 * GIB, live=85 * GIB)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "2048")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_REPAGE", "2048")
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536) == 4096
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "1024")
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536) is None


def test_an_unknown_memory_limit_does_not_refuse(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    _memory(monkeypatch, limit=0, live=85 * GIB)
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536) == 4096


def test_the_compiled_selector_accepts_the_canonical_and_the_wide_width(monkeypatch):
    monkeypatch.delenv("MTPLX_QSA_PREFILL_COMPILE_ROWS", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", raising=False)
    assert qwen4_exp._qsa_prefill_compile_row_set() == (2048,)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    # Every rung the admission may grant is a full chunk of real prompts.
    assert qwen4_exp._qsa_prefill_compile_row_set() == (2048, 3072, 4096)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "junk")
    assert qwen4_exp._qsa_prefill_compile_row_set() == (2048,)


def test_the_rungs_offered_for_a_prompt(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    assert generation.qwen4_wide_prefill_rungs(None, prompt_tokens=131072) == [4096, 3072]
    assert generation.qwen4_wide_prefill_rungs(None, prompt_tokens=2049) == [4096, 3072]
    assert generation.qwen4_wide_prefill_rungs(None, prompt_tokens=2048) == []
    # A rung the prompt cannot fill buys nothing over the next one down.
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "8192")
    assert generation.qwen4_wide_prefill_rungs(None, prompt_tokens=3000) == [4096, 3072]


def test_the_live_gate_grants_3072_where_4096_does_not_fit(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    # Flat bill (no geometry on this runtime): KV + 8 GiB at 4,096 rows, 6 GiB
    # at 3,072. The line is 0.97 of 110 GiB; 4,096 is about 1 GiB over it.
    kv = 65536 * 28_416
    line = int(110 * GIB * 0.97)
    live = line - kv - 7 * GIB
    _memory(monkeypatch, limit=110 * GIB, live=live)
    receipt: dict = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65536, receipt=receipt)
        == 3072
    )
    assert receipt["granted"] is True and receipt["granted_chunk_tokens"] == 3072


def test_the_lowered_crossover_applies_to_wide_forwards_only(monkeypatch):
    for key in (
        "MTPLX_QSA_PREFILL_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS",
    ):
        monkeypatch.delenv(key, raising=False)
    assert qwen4_exp._qsa_prefill_crossover(4096, 32768) == 32768
    monkeypatch.setenv("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT", "16384")
    assert qwen4_exp._qsa_prefill_crossover(4096, 32768) == 16384
    assert qwen4_exp._qsa_prefill_crossover(2048, 32768) == 16384
    assert qwen4_exp._qsa_prefill_crossover(2047, 32768) == 32768
    assert qwen4_exp._qsa_prefill_crossover(64, 32768) == 32768
    # The A/B switch (off by default) sends a warm turn's suffix there too.
    monkeypatch.setenv("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS", "64")
    assert qwen4_exp._qsa_prefill_crossover(2047, 32768) == 16384
    assert qwen4_exp._qsa_prefill_crossover(64, 32768) == 16384
    assert qwen4_exp._qsa_prefill_crossover(63, 32768) == 32768
    for junk in ("junk", "0", "-4"):
        monkeypatch.setenv("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS", junk)
        assert qwen4_exp._qsa_prefill_lowered_min_rows() == 2048
    monkeypatch.delenv("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS")
    # It can only lower the crossover, never raise an operator's lower one.
    assert qwen4_exp._qsa_prefill_crossover(4096, 8192) == 8192
    monkeypatch.setenv("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT", "0")
    assert qwen4_exp._qsa_prefill_crossover(4096, 32768) == 32768


def test_a_wide_forward_is_past_the_crossover_when_the_context_it_reaches_is(monkeypatch):
    for key in (
        "MTPLX_QSA_PREFILL_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS",
        "MTPLX_QSA_PREFILL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(qwen4_exp, "_qsa_prefill_enabled", lambda: True)
    reaches = qwen4_exp._qsa_prefill_reaches_wide_crossover

    def sparse(rows, total):
        with attention_phase("prefill"):
            return (
                qwen4_exp._qsa_large_prefill_enabled(rows, total),
                qwen4_exp._qsa_prefill_flash_attention_enabled(rows, total),
            )

    # Unarmed: only the history floors (32,768) admit.
    assert not reaches(4096, 4096) and not reaches(8192, 65536)
    assert sparse(4096, 32768) == (False, False)
    assert sparse(4096, 36864) == (True, True)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT", "4096")
    # The forward that opens a prompt, at either chunk width.
    assert sparse(4096, 4096) == (True, True)
    assert sparse(8192, 8192) == (True, True)
    # Later forwards, and a 2,048-row plan's second forward.
    assert sparse(4096, 8192) == (True, True)
    assert sparse(2048, 4096) == (True, True)
    # A short prompt's only forward stays dense, and so does every forward
    # under 2,048 rows short of the general floor.
    assert sparse(3000, 3000) == (False, False)
    assert sparse(2048, 2048) == (False, False)
    assert sparse(2047, 20000) == (False, False)
    assert sparse(600, 30000) == (False, False)
    assert sparse(600, 33368) == (True, True)
    # With the A/B switch at 64 a suffix is judged by its first row's history
    # against the lowered crossover, down to 64 rows.
    monkeypatch.setenv("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS", "64")
    assert sparse(2047, 20000) == (True, True)
    assert sparse(600, 30000) == (True, True)
    assert sparse(64, 4160) == (True, True)
    assert sparse(600, 4695) == (False, False)
    assert sparse(600, 4696) == (True, True)
    assert sparse(63, 30000) == (False, False)
    assert sparse(63, 32831) == (True, True)
    assert sparse(3000, 3000) == (False, False)
    monkeypatch.delenv("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS")
    # The rule only admits: an operator's lower general floors still serve.
    monkeypatch.setenv("MTPLX_QSA_PREFILL_MIN_CONTEXT", "2049")
    monkeypatch.setenv("MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT", "2049")
    assert sparse(600, 3000) == (True, True)
    # Outside prefill nothing changes.
    assert qwen4_exp._qsa_large_prefill_enabled(4096, 8192) is False


def test_the_measured_128_gb_seat(monkeypatch):
    """96 GiB engine budget, 88.3 GB live: 4,096 rows granted through 64K, not
    at 128K (measured peaks 98.8 and 100.0 GB against a 103.1 GB budget), where
    the 3,072 rung's bill (2 GiB less transient on the flat bill) fits."""

    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_WIDE_PRESSURE", raising=False)
    _memory(monkeypatch, limit=96 * GIB, live=int(88.3e9))
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=4061) == 4096
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=65502) == 4096
    # 88.3 + 3.72 KV + 8.59 = 100.6 GB over the 99.99 GB line; 3,072: 98.5.
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=131039) == 3072
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_PRESSURE", "0.99")
    assert generation.qwen4_wide_prefill_chunk_tokens(None, prompt_tokens=131039) == 4096


# --- The itemized bill (2026-09-20) -----------------------------------------
#
# Friday's flat 8 GiB was three things: pre-conv streams the recurrent layers
# keep alive to the end of a forward (3.1 GB at 4,096 rows; the model's
# mid-loop evals let each one die with its layer), the score matrix stock
# attention materializes below the sparse crossover (3.2 GB at 4,096 rows and
# 16K keys) and the forward's own intermediates (1.8 GB).  None of them grows
# with the prompt, so a flat charge on top of the KV refused the 4,096-row
# chunk exactly where it pays most: 64K after a few earlier cells (live
# 89.9 GB + need 10.5 over the 100.0 GB line) and every 128K prompt.
#
# Measured on that seat with the states named in the chunk eval and ONE eval
# per forward (n3-pfx2-memfix, both prompts forced onto 4,096 rows): process
# peak 8.5 GB over the request's start at 64K and 9.6 GB at 128K, 100.8 GB
# against the 100.0 GB line.  The bill without mid-loop evals is 10.5 and
# 11.0 GB, so it refuses both, as it should.


class _FlashNextArgs:
    indexer_budget = 2048
    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 12
    num_attention_heads = 24
    num_key_value_heads = 2
    head_dim = 256
    hidden_size = 2560
    hc_count = 4
    linear_num_key_heads = 16
    linear_key_head_dim = 128
    linear_num_value_heads = 48
    linear_value_head_dim = 128
    ple_layer_ids = [2]
    indexer_head_dim = 128
    indexer_compress_ratio = 4


class _FlashNextText:
    args = _FlashNextArgs()


class _FlashNextModel:
    language_model = _FlashNextText()


class _FlashNextRuntime:
    model = _FlashNextModel()
    mtp_enabled = True


BILL_KEYS = (
    "MTPLX_QWEN4_PREFILL_WIDE_BILL",
    "MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL",
    "MTPLX_PREFILL_EVAL_RECURRENT_STATE",
    "MTPLX_QSA_PREFILL_MIN_CONTEXT",
    "MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT",
    "MTPLX_QWEN4_PREFILL_WIDE_PRESSURE",
    "MTPLX_PREFILL_CHUNK_SIZE",
)


def _itemized(monkeypatch, *, sparse_lane=True, wide="4096", crossover="16384"):
    from mtplx import nax_detect
    from mtplx.kernels import qsa_indexer_select

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(qsa_indexer_select, "qsa_indexer_select_nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE", "0")
    for key in BILL_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", wide)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT", crossover)
    monkeypatch.setattr(qwen4_exp, "_qsa_prefill_enabled", lambda: sparse_lane)
    return _FlashNextRuntime()


@pytest.mark.parametrize("tokens", [138619, 139103, 139651, 262144])
def test_dense_fallback_prices_both_planes_at_full_history(monkeypatch, tokens):
    from mtplx import nax_detect
    from mtplx.kernels import (
        launch_cuts,
        prefill_dense_rows,
        qsa_indexer_select,
        qsa_prefill_direct,
    )

    rt = _itemized(monkeypatch)
    args = generation._qwen4_text_args(rt)
    monkeypatch.setattr(args, "num_attention_heads", 16)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(qsa_indexer_select, "qsa_indexer_select_nax_available", lambda: False)
    monkeypatch.setattr(qsa_prefill_direct, "qsa_prefill_direct_ready", lambda: True)
    monkeypatch.setattr(prefill_dense_rows, "_one_implementation", lambda dim: True)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_GATHER", "0")
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE", "1024")
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE_MIN_MB", raising=False)
    for rows in (2048, 1887, 83):
        bill = generation._qwen4_wide_prefill_need(
            rt, rows=rows, prompt_tokens=tokens, per_token=28416
        )
        assert bill["dense_attention_keys"] == tokens
        height = 64 if tokens == 262144 else 120
        tallest = max(b - a for a, b in prefill_dense_rows.slice_bounds(rows, height))
        assert bill["dense_attention_bytes"] == (
            ((tokens + 7) // 8 * 8) * 2 * 16 * 2 * tallest + 7 * tokens * rows
        )

    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE", "0")
    whole = generation._qwen4_wide_prefill_need(rt, rows=83, prompt_tokens=tokens, per_token=28416)
    assert whole["dense_attention_bytes"] == ((tokens + 7) // 8 * 8) * 64 * 83 + 7 * tokens * 83
    monkeypatch.setattr(args, "num_attention_heads", 24)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT", "49152")
    assert generation._qwen4_dense_attention_keys(2048, tokens, rt=rt) == 49152 + 2048
    monkeypatch.setattr(args, "num_attention_heads", 16)
    monkeypatch.setenv("MTPLX_QSA_PREFILL_GATHER", "1")
    assert generation._qwen4_dense_attention_keys(2048, tokens, rt=rt) == 16384 + 2048


def test_the_geometry_the_bill_is_made_of():
    geometry = generation._qwen4_prefill_geometry(_FlashNextRuntime())
    assert geometry == {
        "heads": 24,
        "n_qsa": 12,
        "hidden": 2560,
        # 36 GDN layers of a 10,240-wide conv stream and one PLE layer's
        # 4 x 2,560 window, in bf16: 3.1 GB at 4,096 rows.
        "pinned_bytes_per_row": 2 * (36 * 10_240 + 10_240),
    }
    assert round(geometry["pinned_bytes_per_row"] * 4096 / 1e9, 1) == 3.1
    assert generation._qwen4_prefill_geometry(None) is None
    assert generation._qwen4_fixed_m4_promotion_bytes_per_token(_FlashNextRuntime()) == 28_416


def test_the_bill_names_each_term(monkeypatch):
    rt = _itemized(monkeypatch)
    bill = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=131_039, per_token=28_416
    )
    per_token = 28_416 + 28_416 // 12 + 2 * 2560
    assert per_token == 35_904  # measured 33.7 KB a token on the 128K trace
    assert bill["kv_bytes"] == 131_039 * per_token
    assert bill["forward_bytes"] == 4096 * 512 * 1024
    # A dense forward sees fewer than crossover + rows keys.
    assert bill["dense_attention_keys"] == 16_384 + 4096
    assert bill["dense_attention_bytes"] == 4096 * 20_480 * (2 * 24 + 7)
    assert bill["pinned_stream_bytes"] == 0
    # The larger of two moments, never their sum: the last dense forward
    # (short KV, the score matrix, half a forward) against the last forward
    # of the prompt (all the KV, one forward).
    dense_moment = 20_480 * per_token + bill["dense_attention_bytes"] + bill["forward_bytes"] // 2
    last_moment = bill["kv_bytes"] + bill["forward_bytes"]
    assert bill["need_bytes"] == max(dense_moment, last_moment) + GIB
    assert bill["transient_bytes"] == bill["need_bytes"] - bill["kv_bytes"]
    assert 7.5e9 < bill["need_bytes"] < 8.2e9


def test_tonights_refusals_become_grants_and_the_margin_is_stated(monkeypatch):
    """128 GB M5 Max, 2026-09-20, the founder's cell order: 64K met 89.9 GB
    live and 128K 90.8 GB, both refused by the flat charge (need 10.5 and
    12.3 GB against the 100.0 GB line).  With the model's mid-loop evals the
    pre-conv streams are no longer part of the peak."""

    rt = _itemized(monkeypatch)
    _memory(monkeypatch, limit=96 * GIB, live=int(89.9e9))
    receipt: dict = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502, receipt=receipt)
        == 4096
    )
    assert receipt["granted_chunk_tokens"] == 4096
    assert receipt["dense_attention_bytes"] > receipt["kv_bytes"]
    _memory(monkeypatch, limit=96 * GIB, live=int(90.8e9))
    receipt = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=131_039, receipt=receipt)
        == 4096
    )
    # Under the line with 1 to 2 GB to spare, not more: the bill is not slack.
    spare = receipt["threshold_bytes"] - receipt["live_bytes"] - receipt["need_bytes"]
    assert 1.0e9 < spare < 2.0e9
    # 262K on the same seat is still refused: the KV alone is 9.4 GB.
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=262_000) is None


def test_the_flat_bill_is_the_rollback(monkeypatch):
    rt = _itemized(monkeypatch)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_BILL", "flat")
    _memory(monkeypatch, limit=96 * GIB, live=int(90.8e9))
    receipt: dict = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=131_039, receipt=receipt)
        is None
    )
    # Neither rung fits (103.1 and 101.0 GB against 99.99); the receipt names
    # the last one it billed.
    assert receipt["billed_chunk_tokens"] == 3072
    assert receipt["need_bytes"] == 131_039 * 28_416 + 6 * GIB
    assert "dense_attention_bytes" not in receipt


def test_a_mac_without_the_sparse_lane_is_billed_the_whole_score_matrix(monkeypatch):
    rt = _itemized(monkeypatch, sparse_lane=False)
    bill = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=65_502, per_token=28_416
    )
    assert bill["dense_attention_keys"] == 65_502
    assert bill["dense_attention_bytes"] == 4096 * 65_502 * (2 * 24 + 7)
    assert bill["need_bytes"] > 17e9
    _memory(monkeypatch, limit=96 * GIB, live=int(84e9))
    receipt: dict = {}
    # 4,096 rows: 84 + 19.3 GB over the 99.99 GB line. 3,072 rows carry the
    # whole score matrix too, at 3,072 rows (15.3 GB): 99.3, granted.
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502, receipt=receipt) == 3072
    assert receipt["dense_attention_keys"] == 65_502
    assert receipt["dense_attention_bytes"] == 3072 * 65_502 * (2 * 24 + 7)
    _memory(monkeypatch, limit=96 * GIB, live=int(85e9))
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502) is None
    # The same seat with the lane on has 16 GB of room and needs 7.
    _memory(monkeypatch, limit=96 * GIB, live=int(84e9))
    rt = _itemized(monkeypatch, sparse_lane=True)
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502) == 4096


def test_a_lower_crossover_is_billed_less(monkeypatch):
    rt = _itemized(monkeypatch, crossover="8192")
    low = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=65_502, per_token=28_416
    )
    rt = _itemized(monkeypatch, crossover="16384")
    high = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=65_502, per_token=28_416
    )
    assert low["dense_attention_keys"] == 8192 + 4096
    assert low["dense_attention_bytes"] < high["dense_attention_bytes"]
    assert low["need_bytes"] <= high["need_bytes"]


def test_one_eval_per_forward_is_billed_its_pinned_streams(monkeypatch):
    rt = _itemized(monkeypatch)
    free = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=65_502, per_token=28_416
    )
    assert free["pinned_stream_bytes"] == 0
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL", "0")
    pinned = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=65_502, per_token=28_416
    )
    assert pinned["pinned_stream_bytes"] == 4096 * 2 * 37 * 10_240
    assert pinned["need_bytes"] == free["need_bytes"] + pinned["pinned_stream_bytes"]
    # Naming the states in the chunk eval frees them between chunks only, so
    # that switch does not move the bill.
    monkeypatch.setenv("MTPLX_PREFILL_EVAL_RECURRENT_STATE", "0")
    assert (
        generation._qwen4_wide_prefill_need(
            rt, rows=4096, prompt_tokens=65_502, per_token=28_416
        )
        == pinned
    )


def test_the_bill_without_mid_loop_evals_covers_the_measured_peaks(monkeypatch):
    """n3-pfx2-memfix: 8.5 GB over the request's start at 64K, 9.6 GB at 128K,
    on 4,096-row chunks with one eval per forward."""

    rt = _itemized(monkeypatch)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL", "0")
    for prompt, measured in ((65_502, 8.5e9), (131_039, 9.6e9)):
        bill = generation._qwen4_wide_prefill_need(
            rt, rows=4096, prompt_tokens=prompt, per_token=28_416
        )
        assert measured < bill["need_bytes"] < measured + 2.5e9
    # So tonight's two seats are refused 4,096 rows without them, as the peaks
    # say: at 64K the 3,072 rung fits (89.9 + 8.19 = 98.1 GB against 99.99),
    # at 128K neither does (90.8 + 9.72 = 100.5).
    _memory(monkeypatch, limit=96 * GIB, live=int(89.9e9))
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502) == 3072
    _memory(monkeypatch, limit=96 * GIB, live=int(90.8e9))
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=131_039) is None


def test_the_rungs_are_the_stamped_width_then_powers_of_two_down_to_4096_then_3072():
    assert generation._wide_prefill_rungs(4096) == [4096, 3072]
    assert generation._wide_prefill_rungs(8192) == [8192, 4096, 3072]
    assert generation._wide_prefill_rungs(16_384) == [16_384, 8192, 4096, 3072]
    assert generation._wide_prefill_rungs(6000) == [6000, 4096, 3072]
    assert generation._wide_prefill_rungs(3000) == [3000]


def test_a_stamp_of_8192_degrades_to_4096_before_it_degrades_to_a_refusal(monkeypatch):
    rt = _itemized(monkeypatch, wide="8192")
    wide_bill = generation._qwen4_wide_prefill_need(
        rt, rows=8192, prompt_tokens=65_502, per_token=28_416
    )
    narrow_bill = generation._qwen4_wide_prefill_need(
        rt, rows=4096, prompt_tokens=65_502, per_token=28_416
    )
    assert wide_bill["need_bytes"] > narrow_bill["need_bytes"] + 4e9
    line = int(96 * GIB * 0.97)
    # Room for the 8,192-row bill: granted as stamped.
    _memory(monkeypatch, limit=96 * GIB, live=line - wide_bill["need_bytes"] - 1)
    receipt: dict = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502, receipt=receipt)
        == 8192
    )
    assert receipt["wide_chunk_tokens"] == 8192 and receipt["granted_chunk_tokens"] == 8192
    # Room for 4,096 only: the next rung, and no refusal is counted.
    from mtplx import demotions

    before = demotions.mark()
    _memory(monkeypatch, limit=96 * GIB, live=line - narrow_bill["need_bytes"] - 1)
    receipt = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502, receipt=receipt)
        == 4096
    )
    assert receipt["granted"] is True and receipt["granted_chunk_tokens"] == 4096
    assert receipt["need_bytes"] == narrow_bill["need_bytes"]
    assert demotions.since(before).get("qwen4_wide_prefill_chunk_refused", 0) == 0
    # Room for 3,072 only: the last rung, still no refusal.
    mid_bill = generation._qwen4_wide_prefill_need(
        rt, rows=3072, prompt_tokens=65_502, per_token=28_416
    )
    assert mid_bill["need_bytes"] < narrow_bill["need_bytes"]
    _memory(monkeypatch, limit=96 * GIB, live=line - narrow_bill["need_bytes"] + 1)
    receipt = {}
    assert (
        generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502, receipt=receipt)
        == 3072
    )
    assert receipt["granted"] is True and receipt["granted_chunk_tokens"] == 3072
    assert demotions.since(before).get("qwen4_wide_prefill_chunk_refused", 0) == 0
    # Room for none of them: the 2,048-row plan, counted.
    _memory(monkeypatch, limit=96 * GIB, live=line - mid_bill["need_bytes"] + 1)
    receipt = {}
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502, receipt=receipt) is None
    assert receipt["granted"] is False and receipt["granted_chunk_tokens"] == 0
    assert demotions.since(before)["qwen4_wide_prefill_chunk_refused"] == 1


def test_a_rung_the_prompt_cannot_fill_is_not_tried(monkeypatch):
    rt = _itemized(monkeypatch, wide="8192")
    _memory(monkeypatch, limit=110 * GIB, live=85 * GIB)
    # 4,061 tokens are one 4,096-row forward either way; 8,192 buys nothing
    # and would only be billed more.
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=4061) == 4096
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=4097) == 8192
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=2048) is None


def test_the_allocator_cache_is_released_once_across_the_rungs(monkeypatch):
    rt = _itemized(monkeypatch, wide="8192")
    calls = {"n": 0}
    _memory(monkeypatch, limit=96 * GIB, live=int(99e9), released=int(12e9))
    release = generation._mlx_release_allocator_cache

    def counted():
        calls["n"] += 1
        return release()

    monkeypatch.setattr(generation, "_mlx_release_allocator_cache", counted)
    assert generation.qwen4_wide_prefill_chunk_tokens(rt, prompt_tokens=65_502) == 4096
    assert calls["n"] == 1
