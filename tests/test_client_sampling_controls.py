"""logit_bias, min_p and repetition_penalty reach the sampler and are applied.

Until 2.13 the request models accepted these fields (``extra="allow"``) and the server then
built a sampler that could not carry them, so a client suppressing a token could still
receive it. They now travel in ``SamplerConfig``; a malformed value is a 400 naming the
field, a neutral value changes nothing, and the draws that serve them apply them
(``ClientControlledDraw``: the shared AR loop and Inkling's host decision).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.generation import ClientControlledDraw
from mtplx.sampling import SamplerConfig, SparseDistribution, client_controls, min_p_filter, parse_client_controls
from mtplx.server import openai
from mtplx.server.openai import _generation_params, create_app
from tests.test_penalty_request_wiring import _params_state
from tests.test_server_openai import _fake_state

ALLOW = {"x-mtplx-cache-mode": "bypass", "x-mtplx-allow-client-controls": "1"}


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _capture(captured):
    def fake_run_generation(_state, prompt_ids, **kwargs):
        captured["client_controls"] = kwargs.get("client_controls")
        captured["sent"] = {name: kwargs.get(name) for name in ("seed", "presence_penalty", "frequency_penalty")}
        captured["observability"] = kwargs["request_observability"]
        return {"text": "ok", "tokens": [4], "stats": {"completion_tokens": 1},
                "prompt_tokens": len(prompt_ids), "completion_tokens": 1, "finish_reason": "stop"}

    return fake_run_generation


def _post(monkeypatch, path, body, headers=ALLOW):
    captured: dict = {}
    client = TestClient(create_app(_fake_state()))
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(openai, "_encode_prompt", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _capture(captured))
    return client.post(path, headers=headers, json=body), captured


def test_chat_controls_reach_the_generation_call(monkeypatch):
    response, captured = _post(monkeypatch, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
        "logit_bias": {"5": -100, "07": 3.5}, "min_p": 0.1, "repetition_penalty": 1.2,
    })
    assert response.status_code == 200, response.text
    assert captured["client_controls"] == {
        "logit_bias": ((5, -100.0), (7, 3.5)), "min_p": 0.1, "repetition_penalty": 1.2}


def test_completion_controls_reach_the_generation_call(monkeypatch):
    response, captured = _post(monkeypatch, "/v1/completions",
                               {"prompt": "x", "max_tokens": 4, "repetition_penalty": 1.3})
    assert response.status_code == 200, response.text
    assert captured["client_controls"] == {"repetition_penalty": 1.3}


@pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", {"prompt": "hi"}),
])
def test_neutral_controls_preserve_batch_eligibility(monkeypatch, path, body):
    response, captured = _post(monkeypatch, path, {
        **body, "max_tokens": 4, "logit_bias": {"7": 0}, "min_p": 0, "repetition_penalty": 1,
    })
    assert response.status_code == 200, response.text
    assert captured["client_controls"] == {}
    assert captured["observability"]["request_client_controls"] == {
        "logit_bias": 0, "min_p": 0, "repetition_penalty": 1}


def test_mixed_and_ignored_controls(monkeypatch):
    body = {"prompt": "hi", "max_tokens": 4, "logit_bias": {}, "min_p": 0.1,
            "repetition_penalty": 1}
    response, captured = _post(monkeypatch, "/v1/completions", body)
    assert response.status_code == 200, response.text
    assert captured["client_controls"] == {"min_p": 0.1}
    response, captured = _post(monkeypatch, "/v1/completions", body, {"x-mtplx-client": "chat"})
    assert response.status_code == 200, response.text
    assert captured["client_controls"] == {}
    assert "min_p" in captured["observability"]["client_sampler_fields_ignored"]


PATHS = pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
    ("/v1/completions", {"prompt": "hi", "max_tokens": 4}),
    ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
    ("/v1/responses", {"input": "hi", "max_output_tokens": 4}),
])


@PATHS
def test_every_setting_reaches_the_answer_on_every_route(monkeypatch, path, body):
    sent = {"seed": 11, "presence_penalty": 0.5, "frequency_penalty": 0.25}
    response, captured = _post(monkeypatch, path, {**body, **sent, "min_p": 0.1, "repetition_penalty": 1.3, "logit_bias": {"5": -7}})
    assert response.status_code == 200, response.text
    assert captured["sent"] == sent
    assert captured["client_controls"] == {"min_p": 0.1, "repetition_penalty": 1.3, "logit_bias": ((5, -7.0),)}


@PATHS
def test_a_seed_below_zero_is_no_chosen_one(monkeypatch, path, body):
    """An empty or broken answer is asked for again, but never where the client has chosen the seed."""
    for sent, kept in ((-1, None), (0, 0)):
        response, captured = _post(monkeypatch, path, {**body, "seed": sent})
        assert response.status_code == 200, response.text
        assert captured["sent"]["seed"] == kept


def test_a_seed_below_zero_means_any_and_no_seed_is_too_large():
    state = _fake_state()
    seed, chosen = openai._resolve_seed(state, -1)
    assert seed >= 0 and not chosen
    assert openai._resolve_seed(state, 0) == (0, True)
    assert openai._resolve_seed(state, 2**64 + 5) == (5, True)
    state.args.seed = 7
    assert openai._resolve_seed(state, -1) == openai._resolve_seed(state, None) == (7, True)


@PATHS
def test_a_setting_under_another_servers_name_is_honoured_or_named(monkeypatch, path, body):
    response, captured = _post(monkeypatch, path, {**body, "repeat_penalty": 1.2, "typical_p": 0.9, "tfs_z": 1.0, "mirostat": 2})
    assert response.status_code == 200, response.text
    assert captured["client_controls"] == {"repetition_penalty": 1.2}
    assert captured["observability"]["client_sampler_fields_ignored"] == ["typical_p", "mirostat"]
    _, captured = _post(monkeypatch, path, {**body, "repeat_penalty": 1.2, "repetition_penalty": 1.4})
    assert captured["client_controls"] == {"repetition_penalty": 1.4}
    assert "client_sampler_fields_ignored" not in captured["observability"]


@PATHS
def test_a_top_p_of_0_keeps_the_likeliest_word_alone(monkeypatch, path, body):
    _, captured = _post(monkeypatch, path, {**body, "temperature": 1.0, "top_p": 0, "top_k": 40})
    assert (captured["observability"]["effective_top_p"], captured["observability"]["effective_top_k"]) == (1.0, 1)


@PATHS
def test_more_than_one_answer_is_refused_and_one_is_not(monkeypatch, path, body):
    response, _ = _post(monkeypatch, path, {**body, "n": 3})
    assert response.status_code == 400 and "n must be 1" in response.text
    assert _post(monkeypatch, path, {**body, "n": 1, "best_of": 1})[0].status_code == 200


@pytest.mark.parametrize("field,value", [
    ("logit_bias", {"abc": 1}), ("logit_bias", {"5": 101}), ("logit_bias", [5]),
    ("min_p", 1.5), ("min_p", "x"), ("repetition_penalty", 0), ("repetition_penalty", -1.0),
])
def test_malformed_control_is_a_400_naming_the_field(monkeypatch, field, value):
    response, captured = _post(monkeypatch, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, field: value})
    assert response.status_code == 400 and field in response.text
    assert "client_controls" not in captured


def test_generation_params_build_the_sampler_with_the_controls():
    controls = {"logit_bias": ((5, -100.0),), "min_p": 0.1, "repetition_penalty": 1.2}
    _max, sampler, _limits = _generation_params(_params_state(), prompt_token_count=10, max_tokens=None,
                                                temperature=None, top_p=None, top_k=None,
                                                client_controls=controls)
    assert (sampler.logit_bias, sampler.min_p, sampler.repetition_penalty) == ((((5, -100.0),)), 0.1, 1.2)
    assert client_controls(sampler) == ("logit_bias", "min_p", "repetition_penalty")


def test_neutral_values_change_nothing():
    fields = parse_client_controls(logit_bias={"3": 0}, min_p=0, repetition_penalty=1.0)
    assert client_controls(SamplerConfig(**fields)) == ()


def _row(values):
    return mx.array(np.asarray(values, dtype=np.float32))


def test_logit_bias_forces_and_suppresses_tokens():
    greedy = SamplerConfig(temperature=0.0, logit_bias=((3, 100.0),))
    assert ClientControlledDraw(greedy, []).draw(_row([5.0, 1.0, 0.0, 0.0]), np.random.default_rng(0)) == 3
    sampled = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, logit_bias=((0, -100.0),))
    draw = ClientControlledDraw(sampled, [])
    rng = np.random.default_rng(1)
    assert all(draw.draw(_row([5.0, 4.0, 3.0, 0.0]), rng) != 0 for _ in range(200))


def test_repetition_penalty_covers_the_prompt_and_the_completion():
    config = SamplerConfig(temperature=0.0, repetition_penalty=2.0)
    draw = ClientControlledDraw(config, [0])
    row = _row([2.0, 1.9, -1.0, 1.5])
    # token 0 (in the prompt): 2.0 / 2 = 1.0 < 1.9, so the argmax moves to token 1
    assert draw.draw(row, np.random.default_rng(0)) == 1
    # token 1 is now in the completion: 1.9 / 2 = 0.95 < 1.5 (token 3)
    assert draw.draw(row, np.random.default_rng(0)) == 3
    logits = np.asarray(draw.logits(row))
    np.testing.assert_allclose(logits, [1.0, 0.95, -1.0, 0.75])


def test_min_p_drops_tokens_below_the_relative_floor():
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    out = min_p_filter(probs, 0.2)  # floor 0.1: the 0.05 token goes
    np.testing.assert_allclose(out, np.array([0.5, 0.3, 0.15, 0.0]) / 0.95)
    sparse = min_p_filter(SparseDistribution(np.array([4, 9, 2]), np.array([0.6, 0.35, 0.05]), 10), 0.1)
    assert sparse.token_ids.tolist() == [4, 9] and abs(sparse.probs.sum() - 1.0) < 1e-12
    config = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.2)
    draw = ClientControlledDraw(config, [])
    rng = np.random.default_rng(2)
    row = _row(np.log([0.5, 0.3, 0.15, 0.05]))
    assert {draw.draw(row, rng) for _ in range(400)} == {0, 1, 2}
