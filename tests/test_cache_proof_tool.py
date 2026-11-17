"""The cache proof cell (mtplx/engine/tools/cache_proof.py) against a stand-in server.

The stand-in keeps conversations the way the session bank does, at the level
the tool can see: a request whose messages extend a stored conversation is a
hit (memory first, then the SSD folder it shares with other stand-ins), each
answer is stored in memory and, after the writer's idle wait, on the SSD; a
clear drops memory only. Every answer is a function of the messages and the
seed, as a seeded server's is. Each case must pass on it, fail when the
server does not do its part, and the restart case must find what an earlier
"process" saved, or say that the arms do not share a folder.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mtplx.engine.tools import cache_proof


class FakeSSD:
    def __init__(self, folder: str) -> None:
        self.folder = folder
        self.store: dict[str, int] = {}


class FakeServer:
    """One server process: memory, a shared SSD folder, a request log."""

    def __init__(self, log: Path, ssd: FakeSSD | None, *, engine: bool = True, ssd_writes: bool = True) -> None:
        self.log = log
        self.ssd = ssd
        self.engine = engine
        self.ssd_writes = ssd_writes
        self.memory: dict[str, int] = {}
        self.writes = 0
        self.count = 0
        self.lock = threading.Lock()
        handler = self._handler()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.http.server_address[1]}"

    def close(self) -> None:
        self.http.shutdown()

    @staticmethod
    def _key(messages: list[dict]) -> str:
        return json.dumps(messages, sort_keys=True)

    def _longest(self, store: dict[str, int], messages: list[dict]) -> int:
        best = 0
        for n in range(len(messages), 0, -1):
            key = self._key(messages[:n])
            if key in store:
                best = store[key]
                break
        return best

    def complete(self, request: dict) -> dict:
        messages = request["messages"]
        system = str(messages[0].get("content", ""))
        prompt_tokens = len(self._key(messages)) // 4
        with self.lock:
            self.count += 1
            rid = f"chatcmpl-{self.count}"
            title_fast = system.startswith("You are a title generator")
            ram = self._longest(self.memory, messages)
            ssd = self._longest(self.ssd.store, messages) if self.ssd and not ram else 0
            source = "ram" if ram else ("ssd" if ssd else "none")
            seed_text = json.dumps([messages, request.get("seed")], sort_keys=True)
            content = "answer " + hashlib.sha256(seed_text.encode()).hexdigest()[:12]
            stored = [*messages, {"role": "assistant", "content": content}]
            size = len(self._key(stored)) // 4
            if not title_fast:
                self.memory[self._key(stored)] = size
                if self.ssd is not None and self.ssd_writes:
                    self.ssd.store[self._key(stored)] = size
                    self.writes += 1
            rounds = 0 if title_fast else 12
            row = {
                "request_id": rid,
                "logged_at_s": 0,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": ram or ssd,
                "new_prefill_tokens": prompt_tokens - (ram or ssd),
                "cache_source": source,
                "ssd_cache_hit": source == "ssd",
                "ssd_cached_tokens": ssd,
                "completion_tokens": 32,
                "opencode_title_fast_path": title_fast,
                "verify_calls": rounds,
            }
            if rounds:
                row["native_rounds"] = {
                    "rounds": rounds,
                    "native": rounds - 2 if self.engine else 0,
                    "mlx": 2 if self.engine else rounds,
                    "engine": "on" if self.engine else "off",
                    "mlx_reasons": {"request_start": 2} if self.engine else {"disabled": rounds},
                }
            with self.log.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        return {"id": rid, "choices": [{"message": {"role": "assistant", "content": content}}]}

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _send(self, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                if self.path == "/v1/models":
                    self._send({"data": [{"id": "stand-in"}]})
                elif self.path == "/admin/cache/ssd":
                    if server.ssd is None:
                        self._send({"enabled": False})
                    else:
                        self._send({"enabled": True, "dir": server.ssd.folder, "entries": len(server.ssd.store),
                                    "writes_completed": server.writes, "writes_enqueued": server.writes,
                                    "writer_queue_depth": 0, "writer_backlog_bytes": 0})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                if self.path == "/admin/cache/clear":
                    server.memory.clear()
                    self._send({"cleared": True})
                elif self.path == "/v1/chat/completions":
                    self._send(server.complete(body))

        return Handler


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    # The stand-in writes at once; the tool's two seconds of idle still apply.
    monkeypatch.setattr(cache_proof, "SSD_WAIT_S", 10.0)
    monkeypatch.setattr(cache_proof, "ROW_WAIT_S", 2.0)


def _arm(tmp_path: Path, window: Path, boot: str, fake: FakeServer) -> dict:
    out = window / boot / "x-cache_proof"
    server = cache_proof.Server(fake.base, fake.log)
    return cache_proof.run_arm(server, out, label=boot, window=window, long_sizes=[3000], max_tokens=16)


def test_every_case_passes_on_a_server_that_keeps_its_cache(tmp_path):
    window = tmp_path / "window"
    (window / "01-cand").mkdir(parents=True)
    fake = FakeServer(window / "01-cand" / "requests.jsonl", FakeSSD(str(tmp_path / "ssd")))
    try:
        result = _arm(tmp_path, window, "01-cand", fake)
    finally:
        fake.close()
    failing = {name: case["faults"] for name, case in result["cases"].items() if case["ok"] is False}
    assert failing == {}
    assert result["ok"]
    # Alone in its window, the restart case has nothing to restore and says so.
    assert result["cases"]["restart"]["ok"] is None
    assert result["cases"]["ssd"]["written"]["written"]
    assert (window / "01-cand" / "x-cache_proof" / "saved.json").exists()
    table = (window / "01-cand" / "x-cache_proof" / "cache-proof.md").read_text()
    assert "**PASS**" in table and "ram-3-from-ssd | ssd" in table


def test_a_later_process_restores_what_an_earlier_one_saved(tmp_path):
    window = tmp_path / "window"
    shared = FakeSSD(str(tmp_path / "ssd"))
    results = []
    for boot, engine in (("01-candoff", False), ("02-candon", True)):
        (window / boot).mkdir(parents=True)
        fake = FakeServer(window / boot / "requests.jsonl", shared, engine=engine)
        try:
            results.append(_arm(tmp_path, window, boot, fake))
        finally:
            fake.close()
    restart = results[1]["cases"]["restart"]
    assert restart["ok"], restart["faults"]
    assert restart["restored"] == [
        {"saved_by": "01-candoff", "same_answer": True, "shared_ssd": True, "source": "ssd",
         "cached_tokens": restart["restored"][0]["cached_tokens"]}
    ]
    window_table = cache_proof.render_window(window)
    assert "| 01-candoff | 02-candon | ssd |" in window_table and "| yes | yes |" in window_table


def test_arms_that_do_not_share_an_ssd_folder_are_told_so(tmp_path):
    window = tmp_path / "window"
    for boot in ("01-a", "02-b"):
        (window / boot).mkdir(parents=True)
        fake = FakeServer(window / boot / "requests.jsonl", FakeSSD(str(tmp_path / f"ssd-{boot}")))
        try:
            result = _arm(tmp_path, window, boot, fake)
        finally:
            fake.close()
    faults = " ".join(result["cases"]["restart"]["faults"])
    assert result["cases"]["restart"]["ok"] is False
    assert "MTPLX_SSD_SESSION_CACHE_DIR" in faults and "expected an SSD restore" in faults


def test_a_server_that_never_writes_the_ssd_fails_the_ssd_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_proof, "SSD_WAIT_S", 2.5)
    window = tmp_path / "window"
    (window / "01-cand").mkdir(parents=True)
    fake = FakeServer(window / "01-cand" / "requests.jsonl", FakeSSD(str(tmp_path / "ssd")), ssd_writes=False)
    try:
        result = _arm(tmp_path, window, "01-cand", fake)
    finally:
        fake.close()
    assert result["cases"]["ram"]["ok"]
    assert result["cases"]["ssd"]["ok"] is False
    assert "no finished SSD write" in " ".join(result["cases"]["ssd"]["faults"])
    assert not result["ok"]


def test_rounds_off_the_lane_and_off_the_engine_are_named():
    row = {
        "native_rounds": {"rounds": 20, "native": 10, "engine": "on",
                          "mlx_reasons": {"recording": 2, "copy_round": 3, "verify_memory": 5}},
        "compiled_verify": {"fallback_reasons": {"growth_budget": 1}, "uncompiled_rounds": {}},
    }
    rounds = cache_proof.rounds_of(row)
    assert rounds["lane"] == 16 and rounds["engine"] == 10 and rounds["owed"] == 2
    assert rounds["off_lane"] == {"copy_round": 3, "growth_budget": 1}
    assert rounds["other"] == {"verify_memory": 5}
    step = {"row_found": True, "cache": cache_proof.cache_of({"cache_source": "ram", "cached_tokens": 50, "prompt_tokens": 60}),
            "rounds": rounds}
    verdict = cache_proof.judge(step, "ram", reuse_at_least=40)
    assert not verdict["ok"]
    assert any("off the compiled lane" in f for f in verdict["faults"])
    assert any("did not replay" in f for f in verdict["faults"])
    # A row from a release without the counters is judged on its cache alone.
    plain = {"row_found": True, "cache": step["cache"], "rounds": cache_proof.rounds_of({"verify_calls": 7})}
    assert cache_proof.judge(plain, "ram", reuse_at_least=40)["ok"]


def test_an_answers_last_short_windows_are_shown_and_more_are_a_fault():
    """The fixed-width step runs a window narrower than itself on the family's
    capture route by design: an answer's end makes two of them. They are
    counted and shown, not called off the lane; more than two is a fault."""

    def row(short: int) -> dict:
        return {
            "native_rounds": {"rounds": 14, "native": 0, "engine": "off", "mlx_reasons": {}},
            "compiled_verify": {"fallback_reasons": {}, "uncompiled_rounds": {cache_proof.SHORT_WINDOW: short}},
        }

    cache = cache_proof.cache_of({"cache_source": "ram", "cached_tokens": 50, "prompt_tokens": 60})
    end = cache_proof.rounds_of(row(2))
    assert end["short_windows"] == 2 and end["off_lane"] == {} and end["lane"] == 12
    assert cache_proof.judge({"row_found": True, "cache": cache, "rounds": end}, "ram", reuse_at_least=40)["ok"]
    many = cache_proof.rounds_of(row(5))
    verdict = cache_proof.judge({"row_found": True, "cache": cache, "rounds": many}, "ram", reuse_at_least=40)
    assert not verdict["ok"] and any("narrower than the fixed-width step" in f for f in verdict["faults"])
