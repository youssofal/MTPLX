"""Several Inkling 2 Mini requests at once, through `mtplx serve`, each commit exactly what they commit alone.

The served end-to-end check of concurrent serving (class A per stream): the same request with the same seed emits the
same output token ids whether it runs alone or beside other requests that start, join late and leave early, and the
request log says the shared round was taken. It needs a real Inkling 2 Mini pack and a Mac with the memory for it, so
it is skipped unless ``INKLING_SERVED_PACK`` names the pack folder. ``INKLING_SERVED_ROUTE`` names the request-log
condition that proves sharing (``FIELD>=VALUE``, dotted keys reach into dicts, for example
``inkling_streams.routes.shared>=1``); without it only exactness is checked. ``INKLING_SERVED_PYTHON`` is the
interpreter that serves (an installed wheel's venv; default: this one) and ``INKLING_SERVED_ENV`` adds
``KEY=VALUE`` pairs (space separated) to the server's environment (the test suite's conftest drops ``MTPLX_*``
variables from this process, so they cannot be inherited).

    INKLING_SERVED_PACK=~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed \
    INKLING_SERVED_ROUTE='inkling_streams.routes.shared>=1' \
        python -m pytest -q tests/test_inkling_concurrent_streams_served.py

The server runs with its own home, session bank and request log under pytest's temporary folder, so nothing touches
the user's own state.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

PACK = os.environ.get("INKLING_SERVED_PACK", "")
ROUTE = os.environ.get("INKLING_SERVED_ROUTE", "")
PYTHON = os.environ.get("INKLING_SERVED_PYTHON", "") or sys.executable
EXTRA_ENV = dict(kv.split("=", 1) for kv in os.environ.get("INKLING_SERVED_ENV", "").split() if "=" in kv)

pytestmark = pytest.mark.skipif(
    not PACK or not Path(PACK).expanduser().is_dir(),
    reason="set INKLING_SERVED_PACK to an Inkling 2 Mini pack folder to run the served concurrency check",
)

SAMPLED = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
CODE = "".join(
    f"def record_{i}(items):\n    latest = max(items, key=lambda item: item.updated_at, default=None)\n"
    f"    return latest.key if latest is not None else None\n\n"
    for i in range(160)
)


def _cases(salt: str) -> dict[str, dict]:
    base = {"stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "medium"}
    return {
        "short-greedy": {**base, **GREEDY, "max_tokens": 96,
                         "messages": [{"role": "user", "content": f"[{salt} a] Why is the sky blue? Answer in a paragraph."}]},
        "short-sampled": {**base, **SAMPLED, "seed": 11, "max_tokens": 96,
                          "messages": [{"role": "user", "content": f"[{salt} b] Write a short poem about a lighthouse."}]},
        "long-sampled": {**base, **SAMPLED, "seed": 12, "max_tokens": 96,
                         "messages": [{"role": "user", "content": f"[{salt} c] Review this code and list its bugs.\n{CODE}"}]},
        "early-end": {**base, **SAMPLED, "seed": 13, "max_tokens": 16,
                      "messages": [{"role": "user", "content": f"[{salt} d] Write a limerick about a cat."}]},
        "late-join": {**base, **SAMPLED, "seed": 14, "max_tokens": 96,
                      "messages": [{"role": "user", "content": f"[{salt} e] Explain how a hash map handles collisions."}]},
    }


def _get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=5) as resp:
        return json.load(resp)


def _stream(base: str, body: dict, session: str, start: threading.Barrier | None = None) -> dict:
    if start is not None:
        start.wait()
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-MTPLX-Session-Id": session})
    finish = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                for choice in json.loads(line[5:]).get("choices", []):
                    finish = choice.get("finish_reason") or finish
    return {"session": session, "finish": finish}


def _rows(reqlog: Path) -> dict[str, dict]:
    if not reqlog.exists():
        return {}
    return {r.get("session_id"): r for r in map(json.loads, reqlog.read_text().splitlines()) if r}


def _route_holds(row: dict, cond: str) -> bool:
    key, want = cond.split(">=", 1)
    value = row
    for part in key.strip().split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value is not None and float(value) >= float(want)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    from mtplx.daemon_client import find_free_port

    work = tmp_path_factory.mktemp("served-inkling")
    port = find_free_port("127.0.0.1", 49700)
    reqlog = work / "requests.jsonl"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(HOME=str(work / "home"), MTPLX_REQUEST_LOG_JSONL=str(reqlog), MTPLX_INKLING_RECEIPT_TOKEN_HASH="1",
               MTPLX_FLIGHT_RECORDER=str(work / "flight.jsonl"), HF_HUB_OFFLINE="1", **EXTRA_ENV)
    (work / "home").mkdir()
    launcher = "import sys; from mtplx.cli import main; sys.argv[0] = 'mtplx'; sys.exit(main())"
    proc = subprocess.Popen(
        [PYTHON, "-P", "-c", launcher, "serve", "--model", str(Path(PACK).expanduser()), "--port", str(port),
         "--no-auth", "--no-stats-footer", "--ssd-session-cache-dir", str(work / "bank")],
        env=env, cwd=str(work), stdout=(work / "server.log").open("w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(900):
            if proc.poll() is not None:
                raise RuntimeError("mtplx serve exited: " + (work / "server.log").read_text()[-800:])
            try:
                model = _get(base, "/v1/models")["data"][0]["id"]
                break
            except OSError:
                time.sleep(0.4)
        else:
            raise TimeoutError("mtplx serve did not come up")
        yield base, model, reqlog
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_every_concurrent_stream_commits_its_solo_tokens(server):
    base, model, reqlog = server
    cases = {name: {**body, "model": model} for name, body in _cases(f"t{int(time.time())}").items()}

    solo = {}
    for name, body in cases.items():
        _stream(base, body, f"solo-{name}")
        solo[name] = _rows(reqlog)[f"solo-{name}"]["inkling_output_ids_sha256"]

    # early-end goes in once the others decode (sent at once it could end before the second prompt is read and share
    # no round); late-join joins rounds already running
    delayed = {"early-end": 0.5, "late-join": 1.0}
    early = [n for n in cases if n not in delayed]
    start = threading.Barrier(len(early) + 1)
    threads = [threading.Thread(target=_stream, args=(base, cases[n], f"together-{n}", start)) for n in early]
    for t in threads:
        t.start()
    start.wait()
    t0 = time.monotonic()
    for name, after in sorted(delayed.items(), key=lambda kv: kv[1]):
        time.sleep(max(0.0, after - (time.monotonic() - t0)))
        threads.append(threading.Thread(target=_stream, args=(base, cases[name], f"together-{name}")))
        threads[-1].start()
    for t in threads:
        t.join(600)
    time.sleep(0.5)
    rows = _rows(reqlog)
    together = {n: rows[f"together-{n}"]["inkling_output_ids_sha256"] for n in cases}

    assert all(solo.values()), "the server did not report output ids (MTPLX_INKLING_RECEIPT_TOKEN_HASH)"
    assert together == solo
    if ROUTE:
        missed = [n for n in cases if not _route_holds(rows[f"together-{n}"], ROUTE)]
        assert not missed, f"the shared round was not taken by {missed} ({ROUTE})"
