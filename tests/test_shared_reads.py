"""Several agents read together while others write: what happens to one agent stays with that agent.

CPU only. The scheduler, the coordinator, the driver and the bank of saved chats are the real ones,
around a tiny model. Time is a virtual clock that only layers, restores and writing rounds move.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.batching import layer_slices
from mtplx.batching.admission import Qwen4PagedCapacity
from mtplx.batching.layer_slices import LayerSlices
from mtplx.batching.v3_scheduler import (
    Qwen4ConcurrentBatchCoordinator,
    V3ContinuousScheduler,
    V3RequestSpec,
    V3SchedulerConfig,
)
from mtplx.models.qwen4_exp import TextArgs, TextModel
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank

LAYERS = 8


@pytest.fixture(scope="module")
def model():
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    tiny = TextModel(
        TextArgs(
            model_type="qwen4_exp_text", vocab_size=128, hidden_size=32, num_hidden_layers=LAYERS,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (LAYERS // 4),
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=32,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_conv_kernel_dim=4, hc_count=2, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=8, indexer_budget=512, indexer_compress_ratio=4, tie_word_embeddings=False,
        )
    )
    mx.eval(tiny.parameters())
    return tiny


class Machine:
    """One server. ``save`` puts a conversation in the bank, ``ask`` sends an agent's request."""

    def __init__(self, model, monkeypatch, *, width=512, restore_s=0.040, round_s=0.020):
        self.now, self.model = 1000.0, model
        self.restore_s, self.round_s = restore_s, round_s
        self.bank = SessionBank(max_entries=64, max_bytes=256 << 20, checkpoint_budget_bytes=0)
        self.runtime = SimpleNamespace(
            model=model, model_path="tiny", mtp_enabled=False, make_cache=model.make_cache
        )
        state = SimpleNamespace(
            runtime=self.runtime, session_bank=self.bank, sessions=None, allow_swap=True,
            args=SimpleNamespace(preserve_thinking="on", generation_mode="ar"),
            metal_memory_caps={"memory_limit_bytes": 64 << 30},
        )
        self.driver = server._Qwen4BatchedExecutionDriver(state, model, model)
        self.coordinator = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=self.driver.prefill_fn,
            prefill_packed_fn=self.driver.prefill_packed_fn,
            batched_decode_fn=self.driver.batched_decode_fn,
            free_slot_state_fn=self.driver.free_slot_state_fn,
        )
        self.coordinator.prompt_layers = 40  # so that a chunk is as wide as on the real model
        self.sched = V3ContinuousScheduler(
            config=V3SchedulerConfig(
                max_lanes=32, prefill_chunk_tokens=width, enable_cow_prefix=False, enable_prefix_coalescing=False
            ),
            hooks=self.coordinator,
            clock=lambda: self.now,
            release_slot_fn=self.driver.release_slot,
        )
        self.sched.qwen4_capacity = Qwen4PagedCapacity(
            bytes_per_row=2048, fixed_bytes=4096, budget_bytes=64 << 30, context_rows=8192, has_mtp=False
        )
        state.v3_scheduler = SimpleNamespace(scheduler=self.sched)
        self.sent: dict[str, list[float]] = {}
        self.forwards: list[int] = []
        self.on_layer = self.on_round = lambda: None

        clock = SimpleNamespace(perf_counter=lambda: self.now, monotonic=lambda: self.now, time=time.time)
        monkeypatch.setattr(server, "time", clock)
        monkeypatch.setattr(layer_slices, "time", clock)
        ends_at, restore = LayerSlices.ends_at, self.driver._restore_v3_best_prefix
        decode = self.coordinator.decode_microbatch
        single, packed = type(model).read_steps, type(model).forward_packed_prefill

        def layer(slices, index):
            self.now += (0.045 + slices._rows / 3700) / LAYERS
            self.on_layer()
            return ends_at(slices, index)

        def restored(**kw):
            found = restore(**kw)
            self.now += self.restore_s if found[0] is not None else 0.0
            return found

        def decoded(microbatch, *, contexts):
            self.now += self.round_s
            self.on_round()
            results = decode(microbatch, contexts=contexts)
            for slot, result in zip(microbatch.slots, results):
                self.sent[slot.request_id] += [self.now] * result.generated_tokens
            return results

        def read_steps(tiny, x, cache, **kw):
            self.forwards.append(int(x.shape[1]))
            return single(tiny, x, cache, **kw)

        def forward_packed(tiny, ids, spans, caches, **kw):
            self.forwards.append(int(ids.shape[0]))
            return packed(tiny, ids, spans, caches, **kw)

        monkeypatch.setattr(LayerSlices, "ends_at", layer)
        monkeypatch.setattr(self.driver, "_restore_v3_best_prefix", restored)
        monkeypatch.setattr(self.coordinator, "decode_microbatch", decoded)
        monkeypatch.setattr(type(model), "read_steps", read_steps)
        monkeypatch.setattr(type(model), "forward_packed_prefill", forward_packed)

    def save(self, name, ids):
        cache = self.model.make_cache()
        logits = self.model(mx.array([ids]), cache=cache)
        mx.eval(logits, *[leaf for entry in cache for leaf in entry.state if leaf is not None])
        assert self.bank.put(
            runtime=self.runtime, token_ids=tuple(ids), cache=cache, logits=logits[:, -1:, :], hidden=None,
            session_id=name, hidden_variant="post_norm", mtp_history_policy="cycle",
        )

    def ask(self, name, ids, out=4, on_token=None):
        self.sent[name] = []
        return self.sched.submit(
            V3RequestSpec(
                request_id=name, prompt_ids=tuple(ids), max_tokens=out, verify_width=1,
                metadata={
                    "session_id": name,
                    "token_callback": on_token or (lambda tokens: self.sent[name].append(self.now)),
                    "generation_kwargs": {
                        "session_bank": self.bank, "session_id": name, "generation_mode": "ar",
                        "commit_prompt_prefix_to_bank": False, "commit_final_state_to_bank": False,
                    },
                },
            )
        )

    def writer(self):
        slot = self.ask("writer", prompt(1, 40), out=4000)
        self.run(lambda: slot.tokens_generated > 5)
        return slot

    def run(self, done):
        for _ in range(3000):
            if done():
                return
            assert self.sched.step(), "stalled"
        raise AssertionError("never finished")

    def finish(self, *slots):
        self.run(lambda: all(slot.is_terminal for slot in slots))

    def held(self):
        """Slots somebody still keeps a cache, a state or a paused chunk for."""
        reads = {s.slot_id for read in self.sched._reads_in_flight for s in read.slots}
        driver = self.driver
        return {*driver._live_slots, *driver._slot_single_caches, *self.coordinator.active_slot_ids(), *reads}


def prompt(seed, tokens):
    return [(seed * 37 + i * 7 + (i * i) % 11) % 120 + 1 for i in range(tokens)]


def gaps(times):
    return [later - earlier for earlier, later in zip(times, times[1:])]


@pytest.fixture
def machine(model, monkeypatch):
    mx.set_default_device(mx.cpu)
    return lambda **kw: Machine(model, monkeypatch, **kw)


@pytest.fixture
def alone(machine, model):
    """What an agent answers when nobody else is there."""

    def answer(ids):
        lone = machine()
        slot = lone.ask("alone", ids)
        lone.finish(slot)
        return slot.emitted_tokens

    return answer


# ------------------------------------------------------------- A cancelled agent stays away


@pytest.mark.parametrize("inside_a_layer", [False, True])
def test_a_read_nobody_waits_for_any_more_ends_on_the_owner(machine, model, monkeypatch, inside_a_layer):
    m = machine()
    m.writer()
    ended = []
    packed = type(model).forward_packed_prefill

    def watched(*a, **kw):
        try:
            return (yield from packed(*a, **kw))
        finally:
            ended.append(threading.get_ident())

    monkeypatch.setattr(type(model), "forward_packed_prefill", watched)
    slots = [m.ask("a", prompt(5, 200)), m.ask("b", prompt(6, 250))]
    m.run(lambda: m.sched._reads_in_flight)

    def cancel_both():
        m.on_layer = lambda: None
        client = threading.Thread(target=lambda: [m.sched.cancel("a"), m.sched.cancel("b")])
        client.start()
        client.join()

    if inside_a_layer:
        m.on_layer = cancel_both
        m.run(lambda: slots[0].is_terminal)
    else:
        cancel_both()
        assert not ended
        m.sched.step()
    assert ended == [threading.get_ident()]
    assert not m.held() - {m.sched.get_slot("writer").slot_id}
