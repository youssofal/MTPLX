"""A read, split into its forwards in the request log.

The founder's session of 12 November showed two warm reads at 845 and 868
tok/s where a cold prompt reads at about 2,100, and nothing in the request log
said why. A read is one or two wide forwards: each costs about the same to
start whatever its width, and the first waits for the new tokens' n-gram rows
when they are not in memory. With each forward's rows, wall and wait in the
row, a slow read can be read instead of guessed.

Host only: the records are plain numbers.
"""

from __future__ import annotations

import pytest

from mtplx import generation
from mtplx.server import openai


@pytest.fixture(autouse=True)
def _own_records():
    kept = list(generation._PREFILL_CHUNK_RECORDS)
    generation._PREFILL_CHUNK_RECORDS.clear()
    yield
    generation._PREFILL_CHUNK_RECORDS[:] = kept


def _envelope(stats):
    return openai._metrics_envelope(
        stats=stats,
        prompt_tokens=95_517,
        completion_tokens=4,
        request_elapsed_s=4.3,
        token_times=[4.2, 4.25, 4.3],
        request_started_s=0.0,
        lock_wait_time_s=0.0,
        session_id=None,
        session_cache_hit=True,
        cache_miss_reason=None,
        session_restore_mode="reference_lease",
        mtp_depth=3,
        generation_limits={},
    )


def test_a_read_is_reported_forward_by_forward():
    # The 7,303-token read at 88K of window flashw1 (16 November).
    generation._record_prefill_chunk(
        start=88_214.0, end=92_310.0, wall_s=2.19641, ple_gather_s=0.05338, group_chunks=1.0
    )
    generation._record_prefill_chunk(
        start=92_310.0, end=95_516.0, wall_s=1.87742, ple_gather_s=0.00121, group_chunks=1.0
    )

    assert generation._prefill_forwards() == {
        "rows": [4096, 3206],
        "wall_s": [2.1964, 1.8774],
        "ngram_wait_s": [0.0534, 0.0012],
    }


def test_a_forward_recorded_without_a_wait_reports_none():
    generation._record_prefill_chunk(start=0.0, end=512.0, wall_s=0.4)
    assert generation._prefill_forwards()["ngram_wait_s"] == [0.0]


def test_a_prompt_served_whole_from_the_cache_reports_no_read():
    assert generation._prefill_forwards() == {}


def test_the_request_log_row_carries_the_split():
    forwards = {"rows": [3445], "wall_s": [2.0608], "ngram_wait_s": [0.1735]}
    assert _envelope({"prefill_forwards": forwards})["prefill_forwards"] == forwards
    assert _envelope({})["prefill_forwards"] == {}
    assert "prefill_forwards" in openai.PUBLIC_MTPLX_STATS_KEYS
