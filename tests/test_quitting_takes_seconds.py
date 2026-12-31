"""Whoever quits waits for the chats to be saved, and for nothing else.

29 December 2026, the 35B with a chat of 47,000 tokens, an answer under way: 18 seconds until the engine was gone. It gave
that answer five seconds, though nobody read it any more, then practised two rounds for the next day on the thread the
save needed, and when its ten seconds were over one of three chats was not saved.
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from types import SimpleNamespace

import pytest

import mtplx.server.openai as srv
from mtplx.cache_bank import cold_tier
from mtplx.cache_bank.reconcile import reconcile_store
from mtplx.session_bank import SessionBank
from tests.test_a_chat_rests_before_the_ssd_gets_it import IDENTITY, MAIN, desk, saves, turn  # noqa: F401

SERVER = """
import asyncio, sys, time
from types import SimpleNamespace
import uvicorn
from fastapi.responses import StreamingResponse
from mtplx.server import openai as srv
from tests.test_lane_c_server_contracts import _fake_state

def said(what):
    print(f"{time.time():.3f} {what}", flush=True)

state = _fake_state()
state.session_bank_cold_tier = SimpleNamespace(stats=lambda: {}, flush=lambda timeout_s: True)
state.sessions = SimpleNamespace(bank=SimpleNamespace(save_all=lambda: said(f"save, practice gives way: {srv._ForegroundYield(state).is_set()}") or 0, chat_on_its_way=False))
app = srv.create_app(state)

@app.get("/answer")
async def answer():
    async def words():
        try:
            while True:
                yield b"word "
                await asyncio.sleep(0.02)
        finally:
            said("answer closed")
    return StreamingResponse(words())

assert not srv._ForegroundYield(state).is_set()
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="error", timeout_graceful_shutdown=srv.SHUTDOWN_STREAMS_CLOSE_S)
"""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_the_chats_go_to_the_ssd_at_the_signal_and_not_when_the_answer_is_closed(signum):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-c", SERVER, str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    end = time.monotonic() + 120
    while True:
        try:
            answer = urllib.request.urlopen(f"http://127.0.0.1:{port}/answer", timeout=5)
            break
        except OSError:
            assert server.poll() is None and time.monotonic() < end, server.communicate(timeout=5)[1][-2000:]
            time.sleep(0.2)
    assert answer.read(20)
    stopped = time.time()
    server.send_signal(signum)
    out, _err = server.communicate(timeout=60)
    lines = [(float(line.split(" ", 1)[0]) - stopped, line.split(" ", 1)[1]) for line in out.splitlines() if line[:1].isdigit()]
    (saved_at, saved), (closed_at, closed) = lines[0], next(line for line in lines if line[1] == "answer closed")
    assert saved == "save, practice gives way: True"
    assert saved_at < closed_at < saved_at + 3, lines  # it was five seconds, and the save came after it


def test_no_practice_begins_while_the_server_stops():
    plan = srv._BackgroundWarmup.__new__(srv._BackgroundWarmup)
    plan.state = SimpleNamespace(has_foreground=lambda: False)
    assert not plan._foreground_busy()
    plan.state.stopping = True
    assert plan._foreground_busy()


def test_the_longest_chat_goes_first(desk):  # noqa: F811
    lengths = 64, 256, 128
    for n, length in enumerate(lengths, start=1):
        turn(desk, f"chat{n}", [1000 * n + at for at in range(length)])
    desk.bank._server_stops = True
    assert [entry.prefix_len for entry in desk.bank._to_save(set())] == sorted(lengths, reverse=True)


def test_a_chat_the_time_did_not_do_for_leaves_nothing_half(desk, monkeypatch, tmp_path):  # noqa: F811
    """The process ends while a chat is on its way to the SSD. The next one has the longest chat whole, reads the other
    again, and clears its pieces away."""

    short, long = turn(desk, "short", [5000 + at for at in range(256)]), turn(desk, "long", MAIN + [7] * 64)
    pieces, over, write = [], threading.Event(), cold_tier.write_file

    def a_drive_that_gets_slow(path, raw, **how):
        if saves(desk):  # the first chat is there
            pieces.append(path)
            if len(pieces) > 3:
                over.wait(30)
        write(path, raw, **how)

    monkeypatch.setattr(cold_tier, "write_file", a_drive_that_gets_slow)
    monkeypatch.setattr(srv, "_shutdown_flush_timeout_s", lambda: 2.0)
    outcome = srv._shutdown_flush_cold_writes(desk.state)
    assert (outcome["pending_before"], outcome["flushed"], outcome["remained"]) == (2, 1, 1)
    left = shutil.copytree(desk.tier.base_dir, tmp_path / "left")  # what is on the SSD when the process ends here
    over.set()
    assert reconcile_store(left, dry_run=True).orphan_file_count >= 3
    tier = cold_tier.SessionBankColdTier(base_dir=left, mode="on", min_prefix_tokens=8, block_size=64)
    try:
        desk.wait(lambda: tier.stats().get("startup_reconcile"))
        assert reconcile_store(left, dry_run=True).orphan_file_count == 0
        bank = SessionBank(max_entries=8, max_bytes=1 << 30, per_session_max_bytes=1 << 30, cold_tier=tier)
        back = [
            desk.on_the_models_thread(bank.restore, desk.runtime, [*chat.token_ids, 7], mode="reference", session_id=None, require_mtp_history=False, **IDENTITY)
            for chat in (long, short)
        ]
        assert back[0].entry.prefix_len == long.prefix_len and back[1] is None
    finally:
        tier.close()
