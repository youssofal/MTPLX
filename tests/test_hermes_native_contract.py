from mtplx.commands import public
from mtplx.commands.trace import _match_receipt


def test_profile_advertises_current_vision_and_replays_reasoning():
    args = dict(model_id="custom-model", base_url="http://localhost:8000/v1",
                api_key="local", workspace_path="/workspace")
    vision = public._hermes_config_yaml(**args, vision=True)
    assert "supports_vision: true" in vision
    assert "reasoning_echo: true" in vision
    assert "tool_image_retention: until_compaction" in vision
    text = public._hermes_merged_config_yaml(vision, public._hermes_config_yaml(**args, vision=False))
    assert "supports_vision: false" in text
    assert "supports_vision: true" not in text


def test_hermes_trace_rejects_ambiguous_or_unrelated_receipts():
    message = {"_client": "hermes", "_hermes_api_counts": [15688, 22097],
               "time": {"completed": 100000}}
    receipt = {"logged_at_s": 99.8, "prompt_tokens": 15688, "completion_tokens": 22097}
    wrong = {**receipt, "completion_tokens": 30}
    assert _match_receipt(message, [wrong, receipt], set()) is receipt
    assert _match_receipt(message, [receipt, dict(receipt)], set()) is None
    assert _match_receipt(message, [{**receipt, "logged_at_s": 80}], set()) is None


def test_hermes_dotenv_leaves_the_working_directory_to_config_yaml():
    """Hermes v0.21 deprecates TERMINAL_CWD in .env (a warning on every launch);
    terminal.cwd in config.yaml is the canonical setting and both writers emit it."""
    from mtplx.commands import public

    env_text = public._hermes_dotenv(
        model_id="mtplx-flash-next-optimized-speed",
        base_url="http://127.0.0.1:8000/v1",
        api_key="mtplx-local",
        workspace_path="/tmp/work space",
    )
    assert "TERMINAL_CWD" not in env_text
    assert 'HERMES_WORKSPACE="/tmp/work space"' in env_text
    config_text = public._hermes_config_yaml(
        model_id="mtplx-flash-next-optimized-speed",
        base_url="http://127.0.0.1:8000/v1",
        api_key="mtplx-local",
        workspace_path="/tmp/work space",
    )
    terminal = config_text.split("terminal:\n", 1)[1].split("\ncompression:", 1)[0]
    assert "cwd: '/tmp/work space'" in terminal


def test_hermes_profile_sync_reconciles_stale_mtplx_session_models(
    tmp_path, monkeypatch
):
    import json
    import sqlite3

    hermes_home = tmp_path / "hermes-home"
    profile_dir = hermes_home / "profiles" / public.HERMES_PROFILE_NAME
    profile_dir.mkdir(parents=True)
    db_path = profile_dir / "state.db"

    stale_id = "mtplx-qwen4-35b-a3b-b4-lm4-g32"
    served_id = "mtplx-qwen4-35b-a3b-bare-speed"

    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, model TEXT, "
        "billing_provider TEXT, model_config TEXT)"
    )
    con.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?)",
        (
            "20261209_215118_a11781",
            stale_id,
            "custom",
            json.dumps({"reasoning_config": {"enabled": True, "effort": "xhigh"}}),
        ),
    )
    con.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?)",
        (
            "20261117_gpt55",
            "gpt-5.5",
            None,
            json.dumps({"model": "gpt-5.5", "provider": "openai-api"}),
        ),
    )
    con.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?)",
        (
            "20261015_o3",
            "o3",
            "openai-api",
            json.dumps({"model": "o3", "provider": "openai-api"}),
        ),
    )
    con.commit()
    con.close()

    monkeypatch.setattr(public, "_hermes_home", lambda: hermes_home)
    result = public._sync_hermes_profile(
        model_id=served_id,
        base_url="http://127.0.0.1:8000/v1",
        api_key="mtplx-local",
        workspace_path=str(tmp_path),
    )
    assert result["reconciled_sessions"] == 1
    assert result["did_change"] is True

    con = sqlite3.connect(str(db_path))
    assert (
        con.execute(
            "SELECT model FROM sessions WHERE id='20261209_215118_a11781'"
        ).fetchone()[0]
        == served_id
    )
    assert (
        con.execute("SELECT model FROM sessions WHERE id='20261117_gpt55'").fetchone()[
            0
        ]
        == "gpt-5.5"
    )
    assert (
        con.execute("SELECT model FROM sessions WHERE id='20261015_o3'").fetchone()[0]
        == "o3"
    )
    con.close()

    # Second sync is idempotent
    second = public._sync_hermes_profile(
        model_id=served_id,
        base_url="http://127.0.0.1:8000/v1",
        api_key="mtplx-local",
        workspace_path=str(tmp_path),
    )
    assert second["reconciled_sessions"] == 0
    assert second["did_change"] is False
