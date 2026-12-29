"""The dashboard's metrics stream builds its snapshots off the event loop, which serves every other response."""

from __future__ import annotations

import asyncio
import json
import threading

from mtplx.server import openai
from test_server_openai import _fake_state


def test_the_event_loop_runs_while_a_snapshot_is_built(monkeypatch):
    state = _fake_state()
    loops = []

    def snapshot(_state, *, rows=True):
        # Done as soon as the event loop gets to run something else. If it cannot, this gives up and says so.
        ran = threading.Event()
        loops[0].call_soon_threadsafe(ran.set)
        return {"loop_ran": ran.wait(2.0)}

    monkeypatch.setattr(openai, "_mtplx_dashboard_snapshot", snapshot)
    app = openai.create_app(state)
    endpoint = next(
        route.endpoint for route in app.routes if getattr(route, "path", None) == "/v1/mtplx/metrics/stream"
    )

    async def first_two_snapshots():
        loops.append(asyncio.get_running_loop())
        frames = (await endpoint(snapshot_interval_ms=100)).body_iterator
        seen = []
        try:
            while len(seen) < 2:
                event, data = (await anext(frames)).strip().split("\n", 1)
                assert event == "event: snapshot"
                seen.append(json.loads(data.removeprefix("data: "))["loop_ran"])
        finally:
            await frames.aclose()
        return seen

    # The one that opens the stream and one of those that follow.
    assert asyncio.run(first_two_snapshots()) == [True, True]
    # Closing the stream still gives its queue back.
    assert state.dashboard.bus.subscriber_count() == 0
