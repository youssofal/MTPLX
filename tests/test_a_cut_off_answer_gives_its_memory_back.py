"""An answer that a stop word or its client cuts off gives MLX's pool back at its end, like any other.

Claude Code ends every safety check at "</block>". That left through an exception, past the end of an answer,
so 1.4 GB (up to 5.5) stayed in the pool, and the chat's next turn waited until macOS had taken the pages.
"""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest

from mtplx.server import openai as oa


class _Memory:
    """What an answer's frames hold."""


@pytest.fixture
def cut_off(monkeypatch):
    held, emptied = [], []

    def steps(_state, _prompt_ids, *, raises, **_kwargs):
        memory = _Memory()
        held.append(weakref.ref(memory))
        yield
        raise raises

    def empty(_state, **_kwargs):
        emptied.append(held[-1]() is None)

    monkeypatch.setattr(oa, "_run_generation_steps", steps)
    monkeypatch.setattr(oa, "_auto_clear_mlx_cache_after_completed_request", empty)

    def run(error, **observability):
        with pytest.raises(type(error)) as caught:
            oa._run_generation(SimpleNamespace(), [1, 2], raises=error, request_observability=observability)
        assert caught.value is error
        return emptied

    return run


@pytest.mark.parametrize("error", [oa._StopSequenceHit("</block>"), oa._StreamCancelled("client left")], ids=["stop word", "client"])
def test_the_pool_goes_back_once_the_answers_frames_are_gone(cut_off, error):
    assert cut_off(error) == [True]


def test_a_real_failure_and_a_rehearsal_leave_it_alone(cut_off):
    assert cut_off(RuntimeError("no")) == []
    assert cut_off(oa._StreamCancelled("stopped"), warmup=True) == []
