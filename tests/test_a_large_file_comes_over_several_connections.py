"""#801: a hub gives one connection only so much, so a large model file is read over several."""

from __future__ import annotations

import hashlib
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from mtplx import hf_loader, range_download

PART = 256 * 1024
FILE = random.Random(801).randbytes(40 * PART + 12345)
CLIENT = httpx.Client()  # one for the whole process, never closed: as the hub's own library does it


class _Hub:
    """The hub answers with an address elsewhere, as Hugging Face does; that server holds the file."""

    def __init__(self, *, seconds_a_part=0.0, ranges=True):
        self.seconds_a_part, self.ranges = seconds_a_part, ranges
        self.asked_hub = self.at_once = self.most_at_once = 0
        self.ranges_asked: list[str | None] = []
        self.tokens_seen_by_storage: list[str | None] = []
        self.address_expires_after = self.refuses_after = 10**9  # requests
        self.cut: list[int] = []  # bytes after which the next answers break off
        self._lock = threading.Lock()
        self._servers = [self._serve(self._send_on), self._serve(self._storage)]
        self.url = f"http://127.0.0.1:{self._servers[0].server_address[1]}/owner/repo/resolve/main/model.safetensors"

    def _serve(self, answer):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                answer(self)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def _send_on(hub, request):  # noqa: N805
        with hub._lock:
            hub.asked_hub += 1
            address = f"http://127.0.0.1:{hub._servers[1].server_address[1]}/file?signed={hub.asked_hub}"
        request.send_response(302)
        request.send_header("Location", address)
        request.send_header("Content-Length", "0")
        request.end_headers()

    def _storage(hub, request):  # noqa: N805
        asked = request.headers.get("Range")
        with hub._lock:
            hub.ranges_asked.append(asked)
            hub.tokens_seen_by_storage.append(request.headers.get("Authorization"))
            expired = len(hub.ranges_asked) > hub.address_expires_after and request.path.endswith("=1")
            cut = hub.cut.pop(0) if hub.cut and asked else None
        if expired or len(hub.ranges_asked) > hub.refuses_after:
            request.send_response(403 if expired else 503)
            request.send_header("Content-Length", "0")
            request.end_headers()
            return
        first, last = 0, len(FILE) - 1
        if asked and hub.ranges:
            low, _, high = asked.removeprefix("bytes=").partition("-")
            first, last = int(low), int(high or last)
        body = FILE[first : last + 1]
        request.send_response(206 if asked and hub.ranges else 200)
        if hub.ranges:
            request.send_header("Accept-Ranges", "bytes")
            if asked:
                request.send_header("Content-Range", f"bytes {first}-{last}/{len(FILE)}")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        with hub._lock:
            hub.at_once += 1
            hub.most_at_once = max(hub.most_at_once, hub.at_once)
        try:
            for start in range(0, len(body), PART // 8):
                if cut is not None and start >= cut:
                    request.close_connection = True
                    request.connection.close()
                    return
                time.sleep(hub.seconds_a_part / 8)
                request.wfile.write(body[start : start + PART // 8])
        except OSError:
            pass  # the client had enough
        finally:
            with hub._lock:
                hub.at_once -= 1


def _download(hub, folder, *, events=None, cancel=None, retries=0):
    record = hf_loader.RepoFile(
        path="model.safetensors", size_bytes=len(FILE), blob_id=None, sha256=hashlib.sha256(FILE).hexdigest()
    )
    hf_loader._download_repo_file(
        record,
        repo_id="owner/repo",
        revision="main",
        destination=folder,
        session=CLIENT,
        hf_hub_url=lambda **_: hub.url,
        build_hf_headers=lambda **_: {"authorization": "Bearer hf_secret"},
        hf_raise_for_status=lambda response: response.raise_for_status(),
        callback=events.append if events is not None else None,
        total_bytes=len(FILE),
        started_at=time.monotonic(),
        progress_interval_s=0,
        last_emit_at=time.monotonic(),
        last_emit_size=0,
        measure=lambda: hf_loader.manifest_bytes_on_disk(folder, [record]),
        token="hf_secret",
        max_retries=retries,
        cancel_event=cancel,
        sleep_fn=lambda _s: None,
    )


@pytest.fixture(autouse=True)
def _small_parts(monkeypatch):
    monkeypatch.setattr(range_download, "PART_BYTES", PART)
    monkeypatch.setattr(hf_loader, "DOWNLOAD_CHUNK_SIZE", PART // 16)


def _landed(folder):
    return (folder / "model.safetensors").read_bytes() == FILE


def test_several_connections_bring_it_several_times_faster(tmp_path):
    hub, events = _Hub(seconds_a_part=0.1), []
    started = time.monotonic()
    _download(hub, tmp_path, events=events)
    seconds = time.monotonic() - started
    assert _landed(tmp_path)
    assert hub.most_at_once >= range_download.CONNECTIONS - 3
    one_connection = 0.1 * len(FILE) / PART
    assert seconds < one_connection / 3, f"{seconds:.1f} s, one connection needs {one_connection:.1f}"
    assert hub.asked_hub == 1, "only the first request goes through the hub"
    assert set(hub.tokens_seen_by_storage) == {None}, "the token stays with the hub"
    sizes = [event["size_bytes"] for event in events if event["event"] == "progress"]
    assert sizes == sorted(sizes) and sizes[-1] == len(FILE)


def test_a_connection_that_breaks_goes_on_where_it_stopped(tmp_path):
    hub, events = _Hub(), []
    hub.cut = [PART // 2, 0, PART // 4]
    _download(hub, tmp_path, events=events)
    assert _landed(tmp_path)
    assert [event for event in events if event["event"] == "retrying"] == []
    middles = [r for r in hub.ranges_asked if r and int(r.removeprefix("bytes=").split("-")[0]) % PART]
    assert middles, "it must not ask for a part again from its start"


def test_an_address_that_expires_is_asked_for_again(tmp_path):
    hub = _Hub()
    hub.address_expires_after = 5
    _download(hub, tmp_path)
    assert _landed(tmp_path)
    assert hub.asked_hub > 1


def test_what_is_on_the_disk_is_always_the_start_of_the_file(tmp_path):
    hub = _Hub()
    hub.refuses_after = 25
    with pytest.raises(hf_loader.PullTransferError):
        _download(hub, tmp_path)
    partial = (tmp_path / "model.safetensors.incomplete").read_bytes()
    assert 0 < len(partial) < len(FILE)
    assert FILE.startswith(partial)

    hub.refuses_after, before = 10**9, len(hub.ranges_asked)
    _download(hub, tmp_path)
    assert _landed(tmp_path)
    firsts = [int(r.removeprefix("bytes=").split("-")[0]) for r in hub.ranges_asked[before:]]
    assert min(firsts) == len(partial), "it goes on where it stopped"


def test_after_an_error_the_rest_comes_over_one_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(range_download, "TRIES", 1)
    hub, events = _Hub(), []
    hub.cut = [0]
    _download(hub, tmp_path, events=events, retries=2)
    assert _landed(tmp_path)
    assert len([event for event in events if event["event"] == "retrying"]) == 1
    # A connection of the first try can still ask while the second runs, so the order says nothing.
    parts = [asked for asked in hub.ranges_asked if asked and not asked.endswith("-")]
    assert len(parts) == len(set(parts)), "no part is asked for a second time: the rest is one request"


def test_a_server_without_ranges_is_read_as_before(tmp_path):
    hub = _Hub(ranges=False)
    _download(hub, tmp_path)
    assert _landed(tmp_path)
    assert hub.ranges_asked == [None]


def test_a_slow_line_shows_progress_and_stops_at_once(tmp_path):
    hub, events, cancel = _Hub(seconds_a_part=4), [], threading.Event()
    threading.Timer(1.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(hf_loader.DownloadCancelledError):
        _download(hub, tmp_path, events=events, cancel=cancel)
    assert time.monotonic() - started < 3
    assert (tmp_path / "model.safetensors.incomplete").stat().st_size == 0, "no part was complete yet"
    assert events and events[-1]["size_bytes"] > 0, "bytes that wait in memory are counted"
    deadline = time.monotonic() + 1.8
    while any(thread.name == "mtplx-download" for thread in threading.enumerate()):
        assert time.monotonic() < deadline, "its connections must end too"
        time.sleep(0.05)
