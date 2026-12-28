from fastapi.testclient import TestClient

from mtplx.dashboard.__main__ import AppBridge, create_panel


class StubApp(AppBridge):
    async def exchange(self, action, model):
        if action != "status":
            self.last["state"] = "running" if action == "start" else "stopped"
        return {**self.last, "ok": True}


def panel(key=None):
    return TestClient(
        create_panel(18432, key, StubApp()), base_url="http://127.0.0.1:18431"
    )


def test_web_shell_stays_up_after_stop():
    with panel() as client:
        headers = {"X-MTPLX-Panel": "1"}
        for action in ("start", "stop"):
            assert client.post(
                "/admin/web/" + action, headers=headers, json={}
            ).is_success
        assert client.get("/admin/web/status").json()["state"] == "stopped"
        assert client.get("/").is_success
        assert client.get("/v1/models").status_code == 503


def test_web_auth_cookie_and_control_boundaries():
    with panel("private-test") as client:
        assert client.get("/").is_success
        assert client.get("/admin/web/status").status_code == 401
        assert (
            client.post("/mtplx/browser-auth", json={"api_key": "wrong"}).status_code
            == 401
        )
        login = client.post("/mtplx/browser-auth", json={"api_key": "private-test"})
        assert login.is_success and "HttpOnly" in login.headers["set-cookie"]
        assert client.get("/admin/web/status").is_success
        assert client.post("/admin/web/start", json={}).status_code == 403
        assert (
            client.get(
                "/admin/web/status", headers={"host": "unrelated.invalid"}
            ).status_code
            == 400
        )
        headers = {"X-MTPLX-Panel": "1", "Origin": "https://unrelated.invalid"}
        assert (
            client.post("/admin/web/start", headers=headers, json={}).status_code == 403
        )


def test_forge_rejects_file_paths_and_unknown_operations():
    with panel() as client:
        headers = {"X-MTPLX-Panel": "1"}
        for repo in ("../local", "/tmp/file", "--help", "file:///local", "a/b/c"):
            res = client.post("/admin/web/build", json={"repo": repo}, headers=headers)
            assert res.status_code == 400
        assert (
            client.post("/admin/web/delete", json={}, headers=headers).status_code
            == 404
        )


def test_lan_panel_accepts_non_loopback_host():
    # A LAN-bound panel answers any Host header; the host check is relaxed and
    # the API key (when set) is the gate.
    with TestClient(
        create_panel(18432, None, StubApp(), lan=True),
        base_url="http://127.0.0.1:18431",
    ) as client:
        res = client.get("/admin/web/status", headers={"host": "192.168.1.50:18431"})
        assert res.status_code == 200


def test_loopback_panel_rejects_non_loopback_host():
    # The default loopback panel only answers localhost/127.0.0.1.
    with TestClient(
        create_panel(18432, None, StubApp(), lan=False),
        base_url="http://127.0.0.1:18431",
    ) as client:
        res = client.get("/admin/web/status", headers={"host": "192.168.1.50:18431"})
        assert res.status_code == 400
