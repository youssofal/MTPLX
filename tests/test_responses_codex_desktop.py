"""What the Codex desktop app (26.1106) sends to /v1/responses, accepted.

Shapes recorded from a real copy of the app talking to a stand-in server on
12 Nov 2026 (receipts/codex-copy-live-turn): every turn asks for detailed
reasoning summaries, its title request carries reasoning.context and an
additional_tools item whose namespace holds a freeform tool. Before this,
every one of those turns was answered with a 400.
"""

from __future__ import annotations

import pytest

from mtplx.server import openai
from mtplx.server import responses as R


def _translate(body):
    return R.translate_request(R.ResponsesRequest.model_validate(body))


def _user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


@pytest.mark.parametrize("summary", ["auto", "concise", "detailed", "none"])
def test_every_reasoning_summary_style_is_accepted(summary):
    chat = _translate(
        {"model": "m", "input": [_user("hi")], "reasoning": {"effort": "low", "summary": summary}}
    ).chat
    assert chat["reasoning_effort"] == "low"
    assert chat["metadata"]["responses_reasoning_summary"] == summary


def test_reasoning_context_is_accepted_and_recorded():
    chat = _translate(
        {"model": "m", "input": [_user("hi")], "reasoning": {"effort": "low", "context": "all_turns"}}
    ).chat
    assert chat["metadata"]["responses_reasoning_context"] == "all_turns"
    with pytest.raises(R.ResponsesProtocolError, match="reasoning.context must be a string"):
        _translate({"model": "m", "input": [_user("hi")], "reasoning": {"context": 3}})
    with pytest.raises(R.ResponsesProtocolError, match="unsupported key"):
        _translate({"model": "m", "input": [_user("hi")], "reasoning": {"budget": 3}})


def _additional_tools():
    return {
        "type": "additional_tools",
        "id": "at_1",
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": "functions",
                "description": "Tools",
                "tools": [
                    {"type": "custom", "name": "apply", "description": "Freeform input"},
                    {
                        "type": "function",
                        "name": "wait",
                        "description": "Wait",
                        "parameters": {"type": "object", "properties": {}},
                    },
                ],
            }
        ],
    }


def test_additional_tools_join_the_declared_tools_and_render_in_place():
    body = {
        "model": "m",
        "tools": [
            {"type": "function", "name": "exec_command", "description": "Run",
             "parameters": {"type": "object", "properties": {}}}
        ],
        "input": [_additional_tools(), _user("hi")],
    }
    conversion = _translate(body)
    names = [tool["function"]["name"] for tool in conversion.chat["tools"]]
    assert names[0] == "exec_command" and len(names) == 3
    # Additional tools are inlined in-place as a system/developer <tools> block
    # (preserving the leading <tools> prefix cache!) while staying in parser tool_specs.
    assert [message["role"] for message in conversion.chat["messages"]] == ["system", "user"]
    inlined_content = conversion.chat["messages"][0]["content"]
    assert "<tools>" in inlined_content and "</tools>" in inlined_content
    assert conversion.inlined_tool_names == frozenset(names[1:])
    # The freeform tool in the namespace comes back as a custom call with its
    # namespace, the function as a function call with its namespace.
    flat = {identity.name: chat for chat, identity in conversion.namespace_functions.items()}
    assert flat["apply"] in conversion.custom_tool_names
    assert flat["wait"] not in conversion.custom_tool_names
    output = R.output_from_chat(
        {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": flat["apply"], "arguments": '{"input": "x"}'}},
            {"id": "c2", "type": "function", "function": {"name": flat["wait"], "arguments": "{}"}},
        ]}}]},
        custom_tool_names=conversion.custom_tool_names,
        namespace_functions=conversion.namespace_functions,
    )
    calls = [item for item in output if item["type"] in {"custom_tool_call", "function_call"}]
    assert [(c["type"], c["name"], c.get("namespace")) for c in calls] == [
        ("custom_tool_call", "apply", "functions"),
        ("function_call", "wait", "functions"),
    ]
    assert calls[0]["input"] == "x"
    # The same item replayed on the next request declares the same tools in
    # the same order and keeps the exact inlined prefix message.
    again = _translate({**body, "input": [_additional_tools(), _user("hi"), _user("more")]})
    assert [t["function"]["name"] for t in again.chat["tools"]] == names
    assert again.chat["messages"][:2] == conversion.chat["messages"]


def test_additional_tools_must_come_from_the_developer_with_a_tool_list():
    item = _additional_tools()
    with pytest.raises(R.ResponsesProtocolError, match="developer role"):
        _translate({"model": "m", "input": [{**item, "role": "user"}, _user("hi")]})
    with pytest.raises(R.ResponsesProtocolError, match="list of tool objects"):
        _translate({"model": "m", "input": [{**item, "tools": "x"}, _user("hi")]})


def test_nested_grammar_and_structured_custom_tool_formats_are_accepted(monkeypatch):
    """Codex Desktop sends a namespaced custom tool (tools[0].tools[0]) carrying
    a Lark grammar format on every turn; grammar, text, json_schema, and
    json_object formats must be normalized cleanly instead of returning HTTP 400."""
    body = _app_turn("medium", [_developer("Be brief."), _user("hi")])
    body["tools"] = [
        {
            "type": "namespace",
            "name": "functions",
            "description": "Workspace editing tools",
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified patch.",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": "start: /\\*\\*\\* Begin Patch/",
                    },
                },
                {
                    "type": "custom",
                    "name": "emit_json",
                    "description": "Emit structured output.",
                    "format": {
                        "type": "json_schema",
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                        },
                    },
                },
                {
                    "type": "custom",
                    "name": "plain_text",
                    "description": "Plain custom tool.",
                    "format": {"type": "text"},
                },
                {
                    "type": "custom",
                    "name": "raw_obj",
                    "description": "JSON object custom tool.",
                    "format": {"type": "json_object"},
                },
            ],
        }
    ]
    conversion = _translate(body)
    assert len(conversion.chat["tools"]) == 4
    flat = {identity.name: chat for chat, identity in conversion.namespace_functions.items()}
    assert set(flat) == {"apply_patch", "emit_json", "plain_text", "raw_obj"}
    assert set(flat.values()) <= conversion.custom_tool_names
    descriptions = {
        tool["function"]["name"]: tool["function"]["description"]
        for tool in conversion.chat["tools"]
    }
    assert "lark format" in descriptions[flat["apply_patch"]]
    assert '"ok"' in descriptions[flat["emit_json"]]
    assert "JSON object" in descriptions[flat["raw_obj"]]

    # Also accepted in mid-thread additional_tools and through /v1/responses.
    item = _additional_tools()
    item["tools"][0]["tools"][0]["format"] = {
        "type": "grammar",
        "syntax": "lark",
        "definition": "start: /x/",
    }
    additional_conv = _translate({"model": "m", "input": [item, _user("hi")]})
    assert len(additional_conv.chat["tools"]) == 2

    response, _calls = _post(monkeypatch, body)
    assert response.status_code == 200, response.text
    assert "event: response.completed" in response.text

    # Truly invalid / malformed formats still raise a protocol error.
    bad_item = _additional_tools()
    bad_item["tools"][0]["tools"][0]["format"] = {"type": "binary"}
    with pytest.raises(R.ResponsesProtocolError, match="format.type='binary'"):
        _translate({"model": "m", "input": [bad_item, _user("hi")]})
    bad_item["tools"][0]["tools"][0]["format"] = "lark"
    with pytest.raises(R.ResponsesProtocolError, match="format must be an object"):
        _translate({"model": "m", "input": [bad_item, _user("hi")]})


def test_reasoning_effort_max_maps_gracefully_to_xhigh(monkeypatch, caplog):
    """Codex Terminal inherits model_reasoning_effort='max' from ~/.codex/config.toml;
    map 'max' -> 'xhigh' with a clean log note instead of HTTP 400."""
    import logging

    from mtplx.reasoning_effort import normalize_reasoning_effort

    assert normalize_reasoning_effort("max") == "xhigh"

    with caplog.at_level(logging.INFO, logger="mtplx.server"):
        conversion = _translate(
            {
                "model": "m",
                "input": [_user("hi")],
                "reasoning": {"effort": "max", "summary": "detailed"},
            }
        )
    assert conversion.chat["reasoning_effort"] == "xhigh"
    assert conversion.chat["metadata"]["responses_reasoning_effort_requested"] == "xhigh"
    assert any(
        "reasoning.effort='max' to 'xhigh'" in rec.getMessage()
        for rec in caplog.records
    )

    response, calls = _post(
        monkeypatch, _app_turn("max", [_developer("Be brief."), _user("hi")])
    )
    assert response.status_code == 200, response.text
    assert "event: response.completed" in response.text
    _messages, kwargs = calls[-1]
    assert kwargs["reasoning_effort"] == "xhigh"


def test_an_original_detail_image_is_accepted():
    body = {
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "original"},
        ]}],
    }
    content = _translate(body).chat["messages"][0]["content"]
    assert content[0]["image_url"]["detail"] == "original"


# Through the server: the same request shape the app sends on every turn
# (receipts/codex-copy-effort-switch), with our own text and a few tools.

PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+aL1sAAAAASUVORK5CYII="
)


def _function(name):
    return {
        "type": "function",
        "name": name,
        "description": f"{name} tool",
        "strict": False,
        "parameters": {"type": "object", "properties": {"value": {"type": "string"}}},
    }


def _app_turn(effort, inputs):
    return {
        "model": "mtplx-test-model",
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "prompt_cache_key": "thread-1",
        "client_metadata": {"thread_id": "thread-1", "turn_id": "turn-1"},
        "reasoning": {"effort": effort, "summary": "detailed"},
        "tools": [
            _function("exec_command"),
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "description": "Agents",
                "tools": [_function("spawn_agent"), _function("wait_agent")],
            },
        ],
        "input": inputs,
    }


def _developer(text):
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def _assistant(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _post(monkeypatch, body):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from tests.test_server_openai import CaptureTokenizer, _fake_state, _fake_streaming_generation

    state = _fake_state()
    state.args.stats_footer = False
    state.context_window = 262144
    state.runtime.tokenizer = CaptureTokenizer()
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation("ok"))
    response = TestClient(openai.create_app(state)).post(
        "/v1/responses", headers={"x-mtplx-cache-mode": "bypass"}, json=body
    )
    return response, state.runtime.tokenizer.calls


def test_an_app_turn_streams_through_the_server(monkeypatch):
    response, calls = _post(monkeypatch, _app_turn("low", [_developer("Be brief."), _user("hi")]))
    assert response.status_code == 200, response.text
    assert "event: response.completed" in response.text
    _messages, kwargs = calls[-1]
    assert [tool["function"]["name"] for tool in kwargs["tools"]][0] == "exec_command"
    assert len(kwargs["tools"]) == 3
    assert kwargs["reasoning_effort"] == "low"


def test_an_effort_change_mid_thread_arrives_on_the_next_turn(monkeypatch):
    """The app's effort slider sends no item of its own: the next turn simply
    carries the new effort, with the thread's messages unchanged before it.
    The Qwen 3.8 family has no "high", so the app's High is that family's
    next level up, "xhigh"."""
    first = [_developer("Be brief."), _user("First.")]
    response, calls = _post(monkeypatch, _app_turn("medium", first))
    assert response.status_code == 200, response.text
    first_messages, first_kwargs = calls[-1]
    second = [*first, _assistant("ok"), _user("Second.")]
    response, calls = _post(monkeypatch, _app_turn("high", second))
    assert response.status_code == 200, response.text
    second_messages, second_kwargs = calls[-1]
    assert (first_kwargs["reasoning_effort"], second_kwargs["reasoning_effort"]) == ("medium", "xhigh")
    assert second_messages[: len(first_messages)] == first_messages
    assert second_kwargs["tools"] == first_kwargs["tools"]


def test_an_app_image_turn_reaches_the_vision_path(monkeypatch):
    """The app sends a sketch or screenshot as input_image (detail "high")
    after the text. The test runtime has no vision tower, so the request is
    answered by the server's vision check, not by the translator: the image
    was accepted and extracted. On a pack with its tower it is read."""
    image_turn = {"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "What is in this sketch? One word."},
        {"type": "input_image", "image_url": PNG, "detail": "high"},
    ]}
    response, _calls = _post(monkeypatch, _app_turn("medium", [_developer("Be brief."), image_turn]))
    assert response.status_code == 400
    assert "no vision tower" in response.json()["error"]["message"]


# --- GET /v1/models: Codex ModelsResponse vs standard OpenAI list -------------


_CODEX_REQUIRED_MODEL_KEYS = {
    "slug",
    "display_name",
    "description",
    "default_reasoning_level",
    "supported_reasoning_levels",
    "shell_type",
    "visibility",
    "supported_in_api",
    "priority",
    "model_messages",
    "support_verbosity",
    "truncation_policy",
    "experimental_supported_tools",
    "input_modalities",
    "effective_context_window_percent",
    "supports_reasoning_effort_updates",
}


def _models_client(
    *,
    model_id: str = "mtplx-qwen4-35b-a3b-bare-speed",
    context_window: int = 262144,
    vision: bool = True,
    reasoning_effort: str = "xhigh",
    model_path=None,
    args_model: str | None = None,
):
    from fastapi.testclient import TestClient

    from tests.test_server_openai import _fake_state

    state = _fake_state()
    state.model_id = model_id
    state.context_window = context_window
    state.args.reasoning_effort = reasoning_effort
    if model_path is not None:
        state.runtime.model_path = model_path
    if args_model is not None:
        state.args.model = args_model
    state._vision_spec_cache = object() if vision else None
    return TestClient(openai.create_app(state))


def test_models_endpoint_stays_standard_openai_for_non_codex_clients():
    client = _models_client()
    for headers in ({}, {"x-mtplx-client": "opencode"}, {"x-mtplx-client": "pi"}):
        resp = client.get("/v1/models", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {"object", "data"}
        assert body["object"] == "list"
        entry = body["data"][0]
        assert entry["id"] == "mtplx-qwen4-35b-a3b-bare-speed"
        assert entry["display_name"] == "Qwen 4 35B-A3B Bare Speed"
        assert entry["anthropic_family_tier"] == "opus"
        assert entry["is_family_default"] is True
        assert entry["max_input_tokens"] == 262144
        assert entry["supports_vision"] is True


@pytest.mark.parametrize(
    ("headers", "params"),
    [
        ({"x-mtplx-client": "codex"}, {}),
        ({"X-MTPLX-Client": "Codex"}, {}),
        ({}, {"client_version": "0.175.0"}),
        ({"x-mtplx-client": "codex"}, {"client_version": "0.175.0"}),
    ],
)
def test_models_endpoint_returns_codex_models_response_with_vision_and_catalog_name(
    headers, params
):
    client = _models_client(
        model_id="mtplx-qwen4-35b-a3b-bare-speed",
        context_window=262144,
        vision=True,
        reasoning_effort="xhigh",
    )
    resp = client.get("/v1/models", headers=headers, params=params)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    assert "models" in body and len(body["models"]) == 1

    model = body["models"][0]
    assert _CODEX_REQUIRED_MODEL_KEYS <= set(model.keys())
    assert model["slug"] == "mtplx-qwen4-35b-a3b-bare-speed"
    assert model["display_name"] == "Qwen 4 35B-A3B Bare Speed"
    assert model["context_window"] == 262144
    assert model["effective_context_window_percent"] == 95
    assert model["visibility"] == "list"
    assert model["supported_in_api"] is True
    assert model["priority"] == 0
    assert model["shell_type"] == "unified_exec"
    assert model["apply_patch_tool_type"] == "freeform"
    assert model["truncation_policy"] == {"mode": "tokens", "limit": 10000}
    assert model["input_modalities"] == ["text", "image"]
    assert model["supports_image_detail_original"] is True
    assert model["supports_reasoning_effort_updates"] is True
    assert model["default_reasoning_level"] == "xhigh"
    assert [lvl["effort"] for lvl in model["supported_reasoning_levels"]] == [
        "low",
        "medium",
        "high",
        "xhigh",
    ]
    assert isinstance(model["model_messages"]["instructions_template"], str)
    assert model["model_messages"]["instructions_template"].strip()


def test_models_endpoint_codex_text_only_and_display_name_resolution(tmp_path):
    # Text-only custom checkpoint with mtplx-pack.json stamp
    stamped_dir = tmp_path / "custom-pack"
    stamped_dir.mkdir()
    (stamped_dir / "mtplx-pack.json").write_text(
        '{"display_name": "Custom Local Pack"}', encoding="utf-8"
    )
    client = _models_client(
        model_id="mtplx-custom-local",
        context_window=65536,
        vision=False,
        reasoning_effort="low",
        model_path=stamped_dir,
    )
    model = client.get("/v1/models", params={"client_version": "0.175.0"}).json()["models"][0]
    assert model["slug"] == "mtplx-custom-local"
    assert model["display_name"] == "Custom Local Pack"
    assert model["input_modalities"] == ["text"]
    assert model["supports_image_detail_original"] is False
    assert model["default_reasoning_level"] == "low"
    assert model["context_window"] == 65536

    # Symlinked pack under catalog folder name with non-catalog served model_id
    target_dir = tmp_path / "Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-LM4-GPTQ"
    target_dir.mkdir()
    symlink_dir = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    symlink_dir.symlink_to(target_dir)
    sym_client = _models_client(
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32",
        context_window=262144,
        vision=True,
        reasoning_effort="max",
        model_path=target_dir,
        args_model=str(symlink_dir),
    )
    sym_payload = sym_client.get(
        "/v1/models", headers={"x-mtplx-client": "codex"}
    ).json()
    sym_model = sym_payload["models"][0]
    assert sym_model["slug"] == "mtplx-qwen4-35b-a3b-b4-lm4-g32"
    assert sym_model["display_name"] == "Qwen 4 35B-A3B Bare Speed"
    assert sym_model["default_reasoning_level"] == "xhigh"
    assert sym_payload["data"][0]["display_name"] == "Qwen 4 35B-A3B Bare Speed"
    assert sym_payload["data"][0]["anthropic_family_tier"] == "opus"
    assert sym_payload["data"][0]["is_family_default"] is True
    assert sym_payload["data"][0]["max_input_tokens"] == 262144

    # Forged pack served directly from realpath (no symlink ref) still resolves
    # friendly display_name in BOTH Codex `models` and OpenAI `data`.
    direct_client = _models_client(
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32",
        context_window=262144,
        vision=True,
        reasoning_effort="xhigh",
        model_path=target_dir,
        args_model=str(target_dir),
    )
    direct_payload = direct_client.get(
        "/v1/models", headers={"x-mtplx-client": "codex"}
    ).json()
    assert direct_payload["models"][0]["display_name"] == "Qwen 4 35B-A3B Bare Speed"
    assert direct_payload["data"][0]["display_name"] == "Qwen 4 35B-A3B Bare Speed"

    # Forged public_model_id tokens & mtplx_runtime.json recipe mapping across tiers/dtypes
    from mtplx.server.codex_models import resolve_model_catalog_and_display

    assert resolve_model_catalog_and_display(
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32"
    )[0] == "Qwen 4 35B-A3B Bare Speed"
    assert resolve_model_catalog_and_display(
        model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32-fp16"
    )[0] == "Qwen 4 35B-A3B Bare Speed FP16"
    assert resolve_model_catalog_and_display(
        model_id="mtplx-qwen4-35b-a3b-b4-plus-dn8"
    )[0] == "Qwen 4 35B-A3B Optimized Speed"
    assert resolve_model_catalog_and_display(
        model_id="mtplx-qwen4-35b-a3b-b4-plus-dn8-fp16"
    )[0] == "Qwen 4 35B-A3B Optimized Speed FP16"

    # Runtime JSON forge_recipe + base_trunk resolves even under an arbitrary folder & id
    rt_dir = tmp_path / "arbitrary-forged-dir"
    rt_dir.mkdir()
    (rt_dir / "mtplx_runtime.json").write_text(
        '{"base_trunk": "Qwen/Qwen4-35B-A3B", '
        '"forge_provenance": {"forge_recipe": {"name": "b4_plus_dn8", "body_dtype": "fp16"}}}',
        encoding="utf-8",
    )
    assert resolve_model_catalog_and_display(
        model_id="mtplx-local-experiment",
        model_path=rt_dir,
    )[0] == "Qwen 4 35B-A3B Optimized Speed FP16"

    # HF repo id ref alongside realpath folder resolves before realpath()
    hf_ref_dir = tmp_path / "opaque-forged-target"
    hf_ref_dir.mkdir()
    assert resolve_model_catalog_and_display(
        model_id="mtplx-custom-id",
        model_path=hf_ref_dir,
        model_ref="Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
    )[0] == "Qwen 4 35B-A3B Bare Speed"

    # Retrieval filter never exposes embedders in Codex chat models
    emb = sym_client.get(
        "/v1/models",
        params={"capability": "embedding", "client_version": "0.175.0"},
    ).json()
    assert emb["data"] == []
    assert emb["models"] == []


def test_jit_router_models_endpoint_codex_and_openai_parity():
    import http.client
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from mtplx.server import jit_router

    # Stub child serving /v1/models with Codex ModelsResponse support
    class _StubChild(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": "mtplx-qwen4-35b-a3b-b4-lm4-g32",
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "mtplx",
                        "capability": "chat",
                        "supports_vision": True,
                        "context_length": 262144,
                    }
                ],
            }
            if "client_version=" in self.path:
                from mtplx.server.codex_models import build_codex_model_info

                payload["models"] = [
                    build_codex_model_info(
                        slug="mtplx-qwen4-35b-a3b-b4-lm4-g32",
                        display_name="Qwen 4 35B-A3B Bare Speed",
                        context_window=262144,
                        supports_vision=True,
                        default_reasoning_level="xhigh",
                        priority=0,
                    )
                ]
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    child_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubChild)
    child_port = child_srv.server_address[1]
    threading.Thread(target=child_srv.serve_forever, daemon=True).start()
    router_srv = None

    try:
        loaded_model = jit_router.JitModel(
            model_id="mtplx-qwen4-35b-a3b-b4-lm4-g32",
            ref="/models/qwen4-bare",
            peak_memory_gib=24.0,
            names=frozenset({"mtplx-qwen4-35b-a3b-b4-lm4-g32"}),
        )
        unloaded_model = jit_router.JitModel(
            model_id="mtplx-inkling-2-mini-bare-speed",
            ref="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
            peak_memory_gib=15.0,
            names=frozenset({"mtplx-inkling-2-mini-bare-speed"}),
        )

        class _StubSupervisor:
            def snapshot(self):
                return loaded_model, child_port

            def models(self, *, refresh: bool = False):
                return [unloaded_model, loaded_model]

            def retrieval_models(self, capability: str):
                return []

        router_srv = ThreadingHTTPServer(
            ("127.0.0.1", 0), jit_router.make_handler(_StubSupervisor(), api_key=None)
        )
        router_port = router_srv.server_address[1]
        threading.Thread(target=router_srv.serve_forever, daemon=True).start()

        def _get(path: str, headers: dict[str, str] | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", router_port, timeout=5.0)
            try:
                conn.request("GET", path, headers=headers or {})
                res = conn.getresponse()
                return res.status, json.loads(res.read())
            finally:
                conn.close()

        # Standard OpenAI client stays {"object": "list", "data": [...]}
        status, std = _get("/v1/models")
        assert status == 200
        assert set(std.keys()) == {"object", "data"}
        assert len(std["data"]) == 2
        by_id = {row["id"]: row for row in std["data"]}
        loaded_row = by_id["mtplx-qwen4-35b-a3b-b4-lm4-g32"]
        unloaded_row = by_id["mtplx-inkling-2-mini-bare-speed"]
        assert loaded_row["display_name"] == "Qwen 4 35B-A3B Bare Speed"
        assert loaded_row["anthropic_family_tier"] == "opus"
        assert loaded_row["is_family_default"] is True
        assert loaded_row["max_input_tokens"] == 262144
        assert unloaded_row["display_name"] == "Inkling 2 Mini Bare Speed"
        assert unloaded_row["anthropic_family_tier"] == "opus"
        assert unloaded_row["is_family_default"] is False

        # Codex client gets ModelsResponse with loaded model prioritized at priority=0
        for path, hdrs in (
            ("/v1/models?client_version=0.175.0", {}),
            ("/v1/models", {"x-mtplx-client": "codex"}),
        ):
            status, body = _get(path, hdrs)
            assert status == 200
            assert body["object"] == "list"
            assert "models" in body and len(body["models"]) == 2
            first, second = body["models"]
            assert first["slug"] == "mtplx-qwen4-35b-a3b-b4-lm4-g32"
            assert first["display_name"] == "Qwen 4 35B-A3B Bare Speed"
            assert first["priority"] == 0
            assert first["default_reasoning_level"] == "xhigh"
            assert first["input_modalities"] == ["text", "image"]
            assert first["context_window"] == 262144
            assert second["slug"] == "mtplx-inkling-2-mini-bare-speed"
            assert second["display_name"] == "Inkling 2 Mini Bare Speed"
            assert second["priority"] == 1
            assert second["visibility"] == "list"
            assert second["supported_in_api"] is True
    finally:
        if router_srv is not None:
            router_srv.shutdown()
            router_srv.server_close()
        child_srv.shutdown()
        child_srv.server_close()
