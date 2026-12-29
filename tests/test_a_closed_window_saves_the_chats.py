"""Whoever closes the Terminal window in which ``mtplx serve`` runs keeps the chats of the last minutes.

macOS sends SIGHUP then, and nobody listened: the process was gone at once. 3.2.0 had a chat on the SSD half a second after
its turn; now that a chat rests first, everything since its last save was lost.
"""

import gc
import os
import pty
import signal
import subprocess
import sys
import time

import uvicorn

import mtplx.server.openai as srv
from tests.test_lane_c_server_contracts import _fake_state

SERVER = """
import os, signal, sys, time
from mtplx.server import openai as srv

def stop(*_):  # where an ordinary stop leads: it says what it does, then it saves
    print("[mtplx] shutdown: flushing", flush=True)
    open(sys.argv[1], "w").write("saved")
    os._exit(0)

signal.signal(signal.SIGTERM, stop)
srv._stop_when_the_window_closes()
print("READY", flush=True)
time.sleep(60)
"""


def test_a_closed_window_is_a_stop_like_any_other(tmp_path):
    saved, (window, terminal) = tmp_path / "saved", pty.openpty()
    command = [sys.executable, "-c", f"import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n{SERVER}", str(saved)]
    server = subprocess.Popen(command, stdin=terminal, stdout=terminal, stderr=terminal, start_new_session=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    os.close(terminal)
    said, end = b"", time.monotonic() + 120
    while b"READY" not in said and time.monotonic() < end:
        said += os.read(window, 4096)
    os.close(window)
    server.wait(30)
    assert saved.exists() and saved.read_text() == "saved" and server.returncode == 0


def test_the_server_listens_for_it_when_it_starts_but_not_under_nohup(monkeypatch):
    for name, stand_in in {"validate_server_security_args": lambda _: None, "_start_aime_parent_watchdog_from_env": lambda: None, "ServerState": lambda _: _fake_state(), "create_app": lambda _: object(), "_startup_line": lambda *_: None}.items():
        monkeypatch.setattr(srv, name, stand_in)
    listens, before = [], signal.getsignal(signal.SIGHUP)
    monkeypatch.setattr(uvicorn, "run", lambda *_a, **_k: listens.append(signal.getsignal(signal.SIGHUP)))
    try:
        for told in (signal.SIG_DFL, signal.SIG_IGN):
            signal.signal(signal.SIGHUP, told)
            srv.main(["--warmup-tokens", "0"])
    finally:
        signal.signal(signal.SIGHUP, before)
        gc.unfreeze()
    assert callable(listens[0]) and listens[1] == signal.SIG_IGN
