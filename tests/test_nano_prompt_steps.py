"""Mistral 5 Nano reads a prompt in whole steps and keeps the positions a saved chat resumes from inside them."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation, nax_detect, profiles
from mtplx.attention_context import attention_phase
from mtplx.backends import family_settings as fs
from mtplx.kernels import nemochonk_dsa as dsa
from mtplx.kernels import nemochonk_gdp as gdp
from mtplx.models import nemochonk as nano
from tests.test_v33_n11_nemochonk_cell4_fixes import _make_random_nano, _tiny_nano_args

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Mac's GPU")

HEADS, KEYS, VALUES = 24, 128, 64
QKV = HEADS * (KEYS + 3 * KEYS + 3 * VALUES)
WIDTH = QKV + HEADS * VALUES + 4 * HEADS


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16) if a.dtype in (mx.bfloat16, mx.float16) else a.view(mx.uint32))


@pytest.fixture(scope="module", params=[mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def layer(request) -> SimpleNamespace:
    """The weights and memory of one recurrent layer at Nano's sizes."""
    mx.random.seed(5)
    dtype = request.param
    return SimpleNamespace(
        dtype=dtype,
        proj=(mx.random.normal((1, 110, WIDTH)) * 0.7).astype(dtype),
        conv=(mx.random.normal((1, 3, QKV)) * 0.7).astype(dtype),
        state=mx.random.normal((1, HEADS, VALUES, KEYS)) * 0.05,
        weights=(
            (mx.random.normal((QKV, 4)) * 0.4).astype(dtype),
            mx.log(mx.random.uniform(0.5, 4.0, (HEADS,))),
            mx.random.normal((HEADS,)) - 3,
            mx.ones((HEADS * VALUES,), dtype=dtype),
        ),
    )


def _step(layer, proj, conv, state, rows=()):
    return gdp.gdp_fused_step(proj, conv, state, *layer.weights, boundary_rows=rows)


def test_a_state_kept_inside_a_step_is_the_state_of_a_step_that_ends_there(layer) -> None:
    whole = _step(layer, layer.proj, layer.conv, layer.state, (33, 70))
    conv, state, reads = layer.conv, layer.state, []
    for start, end in ((0, 33), (33, 70), (70, 110)):
        part = _step(layer, layer.proj[:, start:end], conv, state)
        conv, state = part["conv_state_out"], part["s_out"]
        reads.append(part["out"])
        if end < 110:
            kept_state, kept_conv = whole["boundaries"][end]
            assert np.array_equal(_bits(kept_state), _bits(state))
            assert np.array_equal(_bits(kept_conv), _bits(conv))
    assert np.array_equal(_bits(whole["s_out"]), _bits(state))
    assert np.array_equal(_bits(whole["conv_state_out"]), _bits(conv))
    assert np.array_equal(_bits(whole["out"]), _bits(mx.concatenate(reads, axis=1)))


def test_a_state_after_one_or_two_tokens_reaches_into_the_memory_before_the_step(layer) -> None:
    whole = _step(layer, layer.proj[:, :5], layer.conv, layer.state, (1, 2, 4))
    stream = mx.concatenate([layer.conv, layer.proj[:, :5, :QKV]], axis=1)
    for rows in (1, 2, 4):
        assert np.array_equal(_bits(whole["boundaries"][rows][1]), _bits(mx.contiguous(stream[:, rows : rows + 3])))


def test_the_prompt_recurrence_is_as_exact_as_the_decode_kernel(layer) -> None:
    """Against the recurrence written out in 64-bit arithmetic."""
    rng = np.random.default_rng(3)
    draw = lambda *shape: mx.array((rng.standard_normal(shape) * 0.8).astype(np.float32)).astype(layer.dtype)
    T = 96
    q, k, v = draw(1, T, HEADS, KEYS), draw(1, T, HEADS, 3, KEYS), draw(1, T, HEADS, 3, VALUES)
    decay = mx.array(np.exp(-0.05 * rng.random((1, T, HEADS))).astype(np.float32))
    beta = mx.array(rng.random((1, T, HEADS, 3)).astype(np.float32))
    gdp.reset_route_counters()
    wide = gdp.gdp_householder_h3(layer.state, q, k, v, decay, beta)
    assert gdp.route_counters()["gdp_recurrence"] == 1
    state, reads = layer.state, []
    for t in range(0, T, 8):
        y, state, _ = gdp.gdp_householder_h3(state, *(a[:, t : t + 8] for a in (q, k, v, decay, beta)))
        reads.append(y)
    assert gdp.route_counters()["gdp_recurrence"] == 1

    exact = lambda a: np.array(a.astype(mx.float32), dtype=np.float64)[0]
    s, qd, kd, vd, dd, bd = (exact(a) for a in (layer.state, q, k, v, decay, beta))
    qd = qd / np.sqrt((qd**2).sum(-1, keepdims=True) + 1e-6) / KEYS**0.5
    kd = kd / np.sqrt((kd**2).sum(-1, keepdims=True) + 1e-6)
    want = []
    for t in range(T):
        s = s * dd[t][:, None, None]
        for h in range(3):
            error = vd[t, :, h] - np.einsum("hvk,hk->hv", s, kd[t, :, h])
            s = s + (error * bd[t, :, h][:, None])[:, :, None] * kd[t, :, h][:, None, :]
        want.append(np.einsum("hvk,hk->hv", s, qd[t]))
    off = lambda got, truth: np.sqrt(((got - truth) ** 2).mean() / (truth**2).mean())
    want = np.stack(want)
    assert off(exact(wide[0]), want) < max(1e-6, 1.5 * off(exact(mx.concatenate(reads, axis=1)), want))
    assert off(exact(wide[1]), s) < max(1e-6, 1.5 * off(exact(state), s))


class _Runtime:
    """What the prompt loops ask of a runtime, over a tiny Nano."""

    backend_id = "nemochonk"
    mtp_enabled = True
    model_path = Path("tiny-nano")

    def __init__(self, model) -> None:
        self.model = model
        self.diagnostic_counters: dict[str, int] = {}
        self.forwards: list[int] = []

    def make_cache(self):
        return self.model.make_cache()

    def make_mtp_cache(self):
        return []

    def forward_ar(self, tokens, *, cache, return_hidden=False, emit_logits=True, logits_keep=None, **_):
        self.forwards.append(int(tokens.shape[1]))
        return self.model(tokens, cache=cache, return_hidden=return_hidden, emit_logits=emit_logits, logits_keep=logits_keep)

    def update_mtp_cache(self, hidden_states, token_ids, **_):
        return hidden_states.sum()


@pytest.fixture(scope="module")
def model():
    nano.reset_nemochonk_kernel_discovery()
    return _make_random_nano(_tiny_nano_args(), dtype=mx.bfloat16)


@pytest.fixture(autouse=True)
def _small_ladder(monkeypatch):
    for name, value in {
        "MTPLX_SUSTAINED_PREFILL": "1",
        "MTPLX_PREFILL_CHUNK_SIZE": "80",
        "MTPLX_GDN_BOUNDARY_TAIL_INTERVAL": "8",
        "MTPLX_GDN_BOUNDARY_TAIL_MIN_RUNG": "8",
        "MTPLX_GDN_BOUNDARY_TAIL_BACKOFF": "3",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("MTPLX_GDN_BOUNDARY_INFORWARD", raising=False)


def _prompt(n: int) -> list[int]:
    return [int(t) for t in np.random.default_rng(n).integers(1, 96, n)]


def _cold(model, prompt, stable):
    rt, sink = _Runtime(model), []
    cache, logits, hidden, *_ = generation._prefill_committed_mtp_history_streaming(
        rt, list(prompt), gdn_boundary_sink=sink, stable_prefix_len=stable
    )
    mx.eval(logits, hidden)
    return rt, cache, logits, sink


def _values(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def test_a_cold_prompt_goes_in_whole_steps_and_resumes_where_it_did(model, monkeypatch) -> None:
    prompt = _prompt(130)
    rt, cache, logits, sink = _cold(model, prompt, stable=117)
    assert rt.forwards == [80, 50]
    monkeypatch.setenv("MTPLX_GDN_BOUNDARY_INFORWARD", "0")
    cut, _, cut_logits, cut_sink = _cold(model, prompt, stable=117)
    assert len(cut.forwards) > 3 and cut.forwards[-1] == 1
    assert [r[0] for r in sink] == [r[0] for r in cut_sink] and {80, 117, 129} <= {r[0] for r in sink}
    assert np.allclose(_values(logits), _values(cut_logits), atol=0.05)

    # Every kept position carries its own token count and goes on to the same answer.
    for position, snapshot, kept_hidden in sink:
        fresh = model.make_cache()
        mx.eval(model(mx.array([prompt[:position]]), cache=fresh, return_hidden=True, emit_logits=False)[1])
        for entry, state, meta in zip(fresh, snapshot.states, snapshot.meta_states):
            if isinstance(entry, nano.NemoChonkGDPCache):
                assert entry.can_restore_boundary(state, meta, position)
                assert all(np.allclose(_values(a), _values(b), atol=2e-2) for a, b in zip(state, entry.state_leaves))
                entry.replace_state(state, meta)
            else:
                assert state is None
        again = model(mx.array([prompt[position:]]), cache=fresh, return_hidden=True)[0][:, -1]
        assert np.allclose(_values(again), _values(logits), atol=0.05), position
        assert kept_hidden.shape == (1, 1, 64)
    assert all(not entry.boundaries for entry in cache if isinstance(entry, nano.NemoChonkGDPCache))


@pytest.mark.parametrize("new", [20, 100])
def test_a_saved_chat_reads_its_new_tokens_in_as_few_steps(model, monkeypatch, new: int) -> None:
    prompt, cached = _prompt(60 + new), 60

    def warm():
        rt, sink = _Runtime(model), []
        cache = rt.make_cache()
        mx.eval(rt.forward_ar(mx.array([prompt[:cached]]), cache=cache, return_hidden=True, emit_logits=False)[1])
        rt.forwards.clear()
        restored = SimpleNamespace(cache=cache, mtp_history_cache=[], hidden=None, entry=SimpleNamespace(prefix_len=cached))
        logits, *_ = generation._prefill_restored_prompt_suffix(
            rt, restored, prompt[cached:], base_hidden_variant="post_norm", mtp_hidden_variant="post_norm",
            mtp_history_policy="committed", cached_tokens=cached, gdn_boundary_sink=sink, stable_prefix_len=len(prompt) - 5,
        )
        return rt.forwards, [r[0] for r in sink], _values(logits)

    monkeypatch.setenv("MTPLX_SMALL_SUFFIX_FUSED_MAX", "64")
    steps, kept, logits = warm()
    assert steps == ([20] if new == 20 else [80, 19, 1])
    monkeypatch.setenv("MTPLX_GDN_BOUNDARY_INFORWARD", "0")
    cut_steps, cut_kept, cut_logits = warm()
    assert len(cut_steps) > len(steps)
    assert kept == cut_kept and {len(prompt) - 5, len(prompt) - 1} <= set(kept)
    assert np.allclose(logits, cut_logits, atol=0.05)


def test_a_step_starts_on_the_gpu_while_python_builds_the_rest(monkeypatch) -> None:
    """Its first layer goes over alone and then every second one, each with the memory those layers leave."""
    before, real, handed = mx.default_device(), mx.async_eval, []
    monkeypatch.setattr(mx, "async_eval", lambda *arrays: (handed.append({id(a) for a in arrays}), real(*arrays)))
    mx.set_default_device(mx.cpu)
    try:
        five_layers = _make_random_nano(_tiny_nano_args(pattern="M-*EM-M-*E"))
        cache = five_layers.make_cache()
        with nano.nemochonk_reference_mode():
            with attention_phase("prefill"):
                mx.eval(five_layers(mx.array([_prompt(40)]), cache=cache))
            memory = [{id(leaf) for leaf in entry.state_leaves} for entry in cache]
            assert len(handed) == 2 and memory[0] <= handed[0] and memory[1] | memory[2] <= handed[1]
            handed.clear()
            mx.eval(five_layers(mx.array([_prompt(3)]), cache=cache))  # a round, not a prompt
            assert not handed
    finally:
        mx.set_default_device(before)


def test_a_step_that_starts_early_keeps_every_bit(model, monkeypatch) -> None:
    def read(layers: int) -> list[mx.array]:
        monkeypatch.setattr(nano, "_HAND_OVER_LAYERS", layers)
        _, cache, logits, sink = _cold(model, _prompt(130), stable=117)
        kept = [leaf for _, snapshot, hidden in sink for leaf in (hidden, *(a for state in snapshot.states for a in state or ()))]
        return [logits, *(leaf for entry in cache for leaf in entry.state_leaves), *kept]

    late = read(0)
    assert len(late) > 20
    for layers in (1, 2):
        assert all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(read(layers), late, strict=True))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows, queries", [(300, 300), (2100, 64), (2100, 45)])
def test_queries_that_share_the_rows_attend_as_exactly_as_alone(monkeypatch, dtype: mx.Dtype, rows: int, queries: int) -> None:
    """Lists with gaps, a query that picked one row and one that picked none, against 64-bit arithmetic."""
    if not nax_detect.nax_hardware_available():
        pytest.skip("needs tensor units")
    rng = np.random.default_rng(rows + queries)
    draw = lambda *shape: mx.array((rng.standard_normal(shape) * 1.3).astype(np.float32)).astype(dtype)
    q, cache = draw(queries, 16, 256), dsa.dsa_kv_fp8_quant(draw(rows, 256), draw(rows, 256))
    positions = np.arange(rows - queries, rows, dtype=np.int32)
    picks = None
    if rows > 2048:
        picks = np.stack([rng.permutation(rows)[:512] for _ in range(queries)]).astype(np.int32)
        picks[1, 1:], picks[2] = -1, -1
        picks[1, 0] = 7
    given = {"topk_indices": None if picks is None else mx.array(picks), "kv_len": rows}
    dsa.reset_route_counters()
    shared = dsa.dsa_sparse_mqa_attend(q, cache, mx.array(positions), **given)
    assert dsa.route_counters()["dsa_shared_attend"] == 1
    monkeypatch.setattr(dsa, "_SHARED_MAX_ROWS", 0)
    alone = dsa.dsa_sparse_mqa_attend(q, cache, mx.array(positions), **given)
    assert dsa.route_counters()["dsa_shared_attend"] == 1

    raw = np.array(cache)
    code, scale = raw[:, :512].astype(np.int32), np.ascontiguousarray(raw[:, 512:]).view(np.float32).astype(np.float64)
    exponent, mantissa = code >> 3 & 15, code & 7
    kv = np.where(exponent > 0, np.exp2(exponent - 7.0) * (1 + mantissa / 8), np.exp2(-6.0) * mantissa / 8)
    kv = kv * np.where(code & 128, -1.0, 1.0) * np.repeat(scale, 128, axis=1)
    want = np.zeros((queries, 16, 256))
    for i in range(queries):
        seen = np.arange(positions[i] + 1) if picks is None else picks[i][(picks[i] >= 0) & (picks[i] <= positions[i])]
        if len(seen):
            score = np.array(q[i].astype(mx.float32), dtype=np.float64) @ kv[seen, :256].T / 16
            share = np.exp(score - score.max(1, keepdims=True))
            want[i] = share / share.sum(1, keepdims=True) @ kv[seen, 256:]
    off = lambda got: np.sqrt(((_values(got).astype(np.float64) - want) ** 2).mean() / (want**2).mean())
    assert off(shared) < max(2e-4, 1.05 * off(alone))
    assert picks is None or not np.any(_values(shared[2]))


def _steps(n: int) -> list[int]:
    chunk = generation._prefill_chunk_size(n)
    return [b - a for a, b in generation._whole_steps(generation._build_prefill_chunk_spans(n, chunk), chunk)]


def test_a_started_server_reads_wide_steps_and_a_short_rest_joins_the_last(monkeypatch) -> None:
    """With the settings a real start leaves behind on an M5, not with a width set by hand."""
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE")
    on_m5 = fs.fast_lane_env_stamp("nemochonk", capabilities=(fs.TENSOR_UNIT_GPU,))
    profiles.apply_profile_env("sustained", runtime_env_overrides=on_m5)
    assert _steps(4241) == [4241] and _steps(6000) == [4096, 1904]
    assert _steps(8193) == [4096, 4097] and _steps(33000)[-1] == 4328
    rt = SimpleNamespace(backend_id="nemochonk")
    assert generation.prefill_forward_widths(rt, 30_000, None) == [4096, 2048]
    assert generation.prefill_forward_widths(SimpleNamespace(backend_id="other"), 30_000, None) == [4096]
    # Checkpoints stay where 2,048-token steps would leave them, whatever the step.
    inside = generation._checkpoints_inside([(0, 4241)], 4240, (60,))
    assert {60, 2048, 4240} <= set(inside)
    # Where memory asked for 2,048, no step is wider than what was priced.
    with generation.prefill_chunk_size_override(2048):
        assert _steps(4241) == [2048, 2048, 145]
    # A width an operator exports is kept to the row, on the same Mac.
    os.environ.update(MTPLX_PREFILL_CHUNK_SIZE_DENSE="1024", MTPLX_PREFILL_CHUNK_SIZE_REPAGE="1024")
    assert _steps(4241) == [1024] * 4 + [145]


def test_macs_without_tensor_units_read_2048_and_join_too(monkeypatch) -> None:
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g16s")
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE")
    profiles.apply_profile_env("sustained", runtime_env_overrides=fs.fast_lane_env_stamp("nemochonk"))
    assert _steps(4241) == [2048, 2193] and _steps(6000) == [2048, 2048, 1904]
