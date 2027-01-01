"""A summary waiting on its own chat cannot use a second Qwen4 lane."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from mtplx.server import openai as oa
from mtplx.server.dashboard_state import InFlightHandle, InFlightRegistry


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("kind,owner,expected", [
    ("compaction", "chat", False),
    ("compaction", "other", True),
    ("generate", "chat", True),
])
def test_compaction_arrival(monkeypatch, registered, kind, owner, expected):
    monkeypatch.setattr(oa, "_begin_smart_fan_request", lambda *a, **kw: None)
    monkeypatch.setattr(oa, "_end_smart_fan_request", lambda *a: None)
    monkeypatch.setattr(oa, "_qwen4_concurrent_batch_enabled", lambda: True)
    registry = InFlightRegistry()
    state = SimpleNamespace(dashboard=SimpleNamespace(in_flight=registry))
    gate = oa._Qwen4ConcurrencyGate()
    adapter = SimpleNamespace(max_lanes=2)
    registry.register(InFlightHandle("main", threading.Event(), time.time(), "chat"))

    def routed():
        result = gate.enter_if_concurrent(state, adapter, {"session_id": "chat"})
        if result:
            gate.leave_v3()
        return result

    async def app(scope, receive, send):
        if not scope["headers"]:
            headers = [(b"x-mtplx-client", b"opencode"),
                       (b"x-mtplx-session-id", owner.encode()),
                       (b"x-mtplx-request-kind", kind.encode())]
            with pytest.raises(asyncio.CancelledError):
                await middleware(dict(scope, headers=headers), receive, send)
            assert not routed()
            return
        if registered:
            registry.register(InFlightHandle(
                "side", threading.Event(), time.time(), owner,
                opencode_compaction=kind == "compaction",
            ))
            assert registry.count() == 2
        try:
            assert routed() is expected
            # A real third request must still be seen at HTTP arrival.
            state._http_active_generation_requests += 1
            assert routed()
            state._http_active_generation_requests -= 1
            gate.enter_solo()
            assert routed()
            gate.leave_solo()
            if registered:
                registry.get("side").session_id = "anon-fork"
                assert routed()
        finally:
            registry.deregister("side")
        raise asyncio.CancelledError

    middleware = oa._SmartFanArrivalMiddleware(app, state)
    scope = dict(type="http", method="POST", path="/v1/chat/completions", headers=[])
    asyncio.run(middleware(scope, None, None))
    assert state._http_active_generation_requests == 0
    assert not getattr(state, "_http_compactions", {})
