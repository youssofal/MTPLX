"""#802: a chat its user deletes is gone from the engine too: from memory, from the SSD, and the
text the flight recorder keeps of answers that were stopped."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
import mlx.core as mx
from fastapi.testclient import TestClient

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.engine_session import EngineSessionManager
from mtplx.server import openai
from mtplx.server.flight_recorder import FlightRecorder
from mtplx.server.openai import create_app
from mtplx.session_bank import SessionBank
from tests.test_server_openai import _fake_state

DELETED, KEPT = "11111111-DELETED", "22222222-KEPT"


class _Runtime:
    model_path = Path("models/example")
    mtp_enabled = True

    def make_cache(self):
        return []

    def make_mtp_cache(self):
        return []


@pytest.fixture
def cold(tmp_path):
    tier = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2)
    yield tier
    tier.close()


def _save(bank, session_id, first_token, value):
    bank.put_snapshot(
        runtime=_Runtime(),
        token_ids=list(range(first_token, first_token + 400)),
        cache_snapshot=CacheSnapshot(states=(mx.full((4, 4), value), mx.zeros((4, 4))), meta_states=(None, None)),
        session_id=session_id,
        template_hash="t",
        policy_fingerprint="p",
        nbytes_override=128,
    )


def _on_disk(cold):
    with cold._connect() as conn:
        return [row["session_id"] for row in conn.execute("SELECT session_id FROM entries ORDER BY created_at_s")]


def _files_that_hold(folder, word):
    return [path.name for path in folder.rglob("*") if path.is_file() and word in path.read_bytes()]


def _blobs(cold):
    return {path.name for path in (cold.base_dir / "blobs").rglob("*") if path.is_file()}


def test_nothing_of_a_deleted_chat_can_be_read_from_the_ssd(cold):
    bank = SessionBank(cold_tier=cold)
    _save(bank, KEPT, 5_000_000, 1.0)
    assert cold.flush(timeout_s=10)
    blobs_of_the_other_chat = _blobs(cold)
    _save(bank, DELETED, 7_000_000, 2.0)
    assert cold.flush(timeout_s=10)
    assert _on_disk(cold) == [KEPT, DELETED]
    assert _files_that_hold(cold.base_dir, b"7000123"), "the test must look where the chat is"

    assert cold.forget(DELETED) == 1

    assert _on_disk(cold) == [KEPT]
    assert _files_that_hold(cold.base_dir, b"7000123") == []
    assert _files_that_hold(cold.base_dir, b"5000123")
    assert _blobs(cold) == blobs_of_the_other_chat


def test_a_save_that_is_on_its_way_is_refused_until_the_chat_is_used_again(cold, monkeypatch):
    install, at_the_door, open_the_door = cold._install_entry, threading.Event(), threading.Event()

    def held(**kwargs):
        at_the_door.set()
        assert open_the_door.wait(10)
        return install(**kwargs)

    monkeypatch.setattr(cold, "_install_entry", held)
    sessions = EngineSessionManager(bank=SessionBank(cold_tier=cold))
    sessions.get_or_create(DELETED)
    _save(sessions.bank, DELETED, 7_000_000, 2.0)  # written, about to land
    assert at_the_door.wait(10)
    _save(sessions.bank, DELETED, 7_000_000, 3.0)  # still in the queue
    sessions.clear_session(DELETED)
    cold.forget(DELETED)
    open_the_door.set()
    assert cold.flush(timeout_s=10)
    assert _on_disk(cold) == []
    assert _files_that_hold(cold.base_dir, b"7000123") == []
    assert len(_blobs(cold)) == 2, "only the first save got as far as writing its two tensors"

    sessions.get_or_create(DELETED)
    _save(sessions.bank, DELETED, 7_000_000, 4.0)
    assert cold.flush(timeout_s=10)
    assert _on_disk(cold) == [DELETED]


def test_deleting_does_not_wait_for_a_running_answer(cold):
    bank = SessionBank(cold_tier=cold)
    _save(bank, DELETED, 7_000_000, 2.0)
    assert cold.flush(timeout_s=10)
    cold.foreground_busy = lambda: True
    started = time.monotonic()
    assert cold.forget(DELETED) == 1
    assert time.monotonic() - started < 5
    assert _blobs(cold) == set()


def _stopped_answer(recorder, request_id, session_id, *, end=True):
    recorder.begin(request_id, session_id=session_id, model="m", prompt_tokens=3, stream=True)
    recorder.on_delta(request_id, "content", "SECRET ANSWER")
    if end:
        recorder.end(request_id, {"request_cancelled": True, "cancellation_reason": "user"})


def test_the_text_of_stopped_answers_goes_with_the_chat(tmp_path):
    recorder = FlightRecorder(str(tmp_path / "flight-1.jsonl"))
    _stopped_answer(recorder, "a", DELETED)
    _stopped_answer(recorder, "b", KEPT)
    _stopped_answer(recorder, "c", DELETED, end=False)
    recorder.forget(DELETED)  # the app stops the answer and deletes the chat at once
    recorder.end("c", {"request_cancelled": True, "cancellation_reason": "user"})
    recorder.close(timeout_s=10)
    assert _files_that_hold(tmp_path, b"SECRET ANSWER") == ["b.txt"]


def test_the_routes_the_app_calls(cold, tmp_path):
    state = _fake_state()
    state.sessions, state.session_bank_cold_tier = EngineSessionManager(bank=SessionBank(cold_tier=cold)), cold
    state.flight = FlightRecorder(str(tmp_path / "flight-1.jsonl"))
    client = TestClient(create_app(state))
    for session_id, first_token in ((DELETED, 7_000_000), (KEPT, 5_000_000)):
        _save(state.sessions.bank, session_id, first_token, 1.0)
        _stopped_answer(state.flight, session_id, session_id)
    assert cold.flush(timeout_s=10)

    assert client.post(f"/admin/sessions/{DELETED}/clear").json()["disk_entries_cleared"] == 1
    assert _on_disk(cold) == [KEPT]
    client.post("/admin/cache/clear")
    assert _on_disk(cold) == [KEPT], "giving memory back keeps what is saved on the disk"
    assert client.post("/admin/cache/ssd/clear").json() == {"disk_entries_cleared": 1}
    assert _on_disk(cold) == []
    state.flight.close(timeout_s=10)
    assert _files_that_hold(tmp_path, b"SECRET ANSWER") == [f"{KEPT}.txt"]


@pytest.mark.parametrize("model_loaded", [True, False])
def test_chats_saved_before_the_disk_cache_was_switched_off_can_be_deleted(cold, model_loaded):
    bank = SessionBank(cold_tier=cold)
    for session_id, first_token in ((DELETED, 7_000_000), (KEPT, 5_000_000)):
        _save(bank, session_id, first_token, 1.0)
    assert cold.flush(timeout_s=10)
    cold.close()

    state = _fake_state()
    state.sessions = EngineSessionManager(bank=SessionBank()) if model_loaded else None
    state.session_bank_cold_tier, state.args.ssd_session_cache_dir = None, str(cold.base_dir)
    client = TestClient(create_app(state))
    assert client.post(f"/admin/sessions/{DELETED}/clear").json()["disk_entries_cleared"] == 1
    assert _files_that_hold(cold.base_dir, b"7000123") == [] and _on_disk(cold) == [KEPT]
    assert client.post("/admin/cache/ssd/clear").json() == {"disk_entries_cleared": 1}
    assert _files_that_hold(cold.base_dir, b"5000123") == [] and _blobs(cold) == set()


def test_a_server_that_never_saved_a_chat_makes_no_folder_to_delete_one(tmp_path):
    state = _fake_state()
    state.session_bank_cold_tier, state.args.ssd_session_cache_dir = None, str(tmp_path / "bank")
    assert openai._forget_on_disk(state, DELETED) == 0
    assert not (tmp_path / "bank").exists()
