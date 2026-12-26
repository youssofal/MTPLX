"""Several agents read together while others write: what happens to one agent stays with that agent.

CPU only. The scheduler, the coordinator, the driver and the bank of saved chats are the real ones,
around a tiny model. Time is a virtual clock that only layers, restores and writing rounds move.
"""

from __future__ import annotations

import gc
import threading
import time
import weakref
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.server.openai  # noqa: F401  first: it gives the recurrent layers their class, and a model file that is loaded before it keeps the library's
from mtplx import checkpoint_anchors
from mtplx.batching import layer_slices
from mtplx.batching.admission import Qwen4PagedCapacity
from mtplx.batching.layer_slices import LayerCosts, LayerSlices, run_to_end, sliced_by
from mtplx.batching.state import RequestPhase
from mtplx.batching.v3_scheduler import (
    Qwen4ConcurrentBatchCoordinator,
    V3ContinuousScheduler,
    V3RequestSpec,
    V3SchedulerConfig,
)
from mtplx.kernels import gdn_recurrence_wide
from mtplx.models.qwen4_exp import PagedBatchedQSACache, QSACache, TextArgs, TextModel
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank

LAYERS = 8


@pytest.fixture(scope="module")
def model():
    before = mx.default_device()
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
    yield tiny
    mx.set_default_device(before)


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
        self.coordinator.prompt_layers = (1.0,) * 40  # so that a chunk is as wide as on the real model
        self.coordinator.saved_prefix_tokens = self.driver.saved_prefix_tokens
        self.sched = V3ContinuousScheduler(
            config=V3SchedulerConfig(max_lanes=32, prefill_chunk_tokens=width),
            hooks=self.coordinator,
            clock=lambda: self.now,
            release_slot_fn=self.driver.release_slot,
        )
        self.sched.qwen4_capacity = Qwen4PagedCapacity(
            bytes_per_row=2048, fixed_bytes=4096, budget_bytes=64 << 30, context_rows=8192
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

    def ask(self, name, ids, out=4, on_token=None, shared=None, sampler=None, grammar=None, keep=False, leaves=None):
        self.sent[name] = []
        return self.sched.submit(
            V3RequestSpec(
                request_id=name, prompt_ids=tuple(ids), max_tokens=out, verify_width=1, shared_prefix_tokens=shared,
                has_grammar=grammar is not None,
                metadata={
                    "session_id": name, "sampler": sampler, "request_observability": {"stable_prefix_len": leaves},
                    "token_callback": on_token or (lambda tokens: self.sent[name].append(self.now)),
                    "generation_kwargs": {
                        "session_bank": self.bank, "session_id": name, "generation_mode": "ar", "constraint_spec": grammar,
                        "commit_prompt_prefix_to_bank": keep, "commit_final_state_to_bank": False,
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

    def answer(ids, out=4):
        lone = machine()
        slot = lone.ask("alone", ids, out=out)
        lone.finish(slot)
        return slot.emitted_tokens

    return answer


# ---------------------------------------------------------------- A ready agent writes


def test_a_cached_agent_keeps_writing_while_another_prompt_is_read(machine):
    m = machine(width=2048, restore_s=0.050)
    m.writer()
    m.save("cached", prompt(2, 300))
    arrived = m.now
    cached, cold = m.ask("cached", prompt(2, 300), out=12), m.ask("cold", prompt(3, 1500))
    m.finish(cached, cold)
    assert m.forwards[-1] == 1500
    assert m.sent["cached"][0] - arrived == pytest.approx(0.050)
    assert cached.first_token_s == m.sent["cached"][0]
    assert max(gaps(m.sent["cached"])) <= 0.110  # one pause and one round
    assert max(gaps(m.sent["writer"])) <= 0.110


def test_cached_agents_that_return_together_do_not_wait_for_each_other(machine):
    m = machine(restore_s=0.050)
    for i in range(6):
        m.save(f"a{i}", prompt(10 + i, 200))
    slots = [m.ask(f"a{i}", prompt(10 + i, 200)) for i in range(6)]
    m.finish(*slots)
    assert not m.forwards[1:]
    assert max(max(gaps(m.sent[f"a{i}"])) for i in range(6)) <= 0.180  # six chats at once: the pause of agents


def test_agents_with_the_same_saved_start_read_their_own_parts_together(machine):
    m = machine(width=2048, restore_s=0.005)
    rules = prompt(2, 300)
    m.writer()
    m.save("rules", rules)
    slots = [m.ask(f"a{i}", rules + prompt(10 + i, 200), shared=300) for i in range(4)]
    m.finish(*slots)
    assert m.forwards[1:] == [4 * 200]
    assert max(gaps(m.sent["writer"])) <= 0.200  # five chats at work, also those that wait: the pause of agents and one round


@pytest.mark.parametrize("agents", [1, 3])
def test_a_question_beside_a_chat_reads_only_itself(machine, model, agents):
    """It leaves the chat where the answer to the last prompt begins, a few tokens before that prompt's end. The group had
    no checkpoint there, so the whole last message was read again: up to 2,555 tokens for each summary OpenCode writes
    beside its agent (26 December 2026). Now the read records one on its way, also when several prompts share it."""
    m = machine(width=2048)
    m.bank.checkpoint_budget_bytes = None
    rules = prompt(2, 300)
    m.save("rules", rules)
    chats = [rules + prompt(10 + i, 400) for i in range(agents)]
    m.finish(*[m.ask(f"a{i}", chat, shared=300, keep=True, leaves=690) for i, chat in enumerate(chats)])
    assert m.forwards == [agents * 400]  # no forward of its own
    for i, chat in enumerate(chats):
        entry = next(e for e in m.bank._entries.values() if e.token_ids == tuple(chat))
        kept = {int(record[0]): record[1].states for record in entry.gdn_boundaries}
        assert sorted(kept) == [690, 700]
        cold = model.make_cache()
        mx.eval(model(mx.array([chat[:690]]), cache=cold))
        for layer, state in zip(cold, kept[690]):
            if state is not None:
                assert all(mx.allclose(a, b, atol=1e-4).item() for a, b in zip(layer.state, state))
        m.finish(m.ask(f"question{i}", chat[:690] + prompt(30, 60)))
        assert m.forwards[-1] == 60


def test_agents_in_other_folders_read_only_their_own_part(machine, monkeypatch):
    """They share rules and tools up to a place inside the system prompt. The first one that leaves the others there records
    a checkpoint on its way, and the next ones, alone or together, go on from it."""
    start, user, answer, tool = 125, 121, 122, 123
    monkeypatch.setattr(checkpoint_anchors, "_TURN_MARKERS", (start, (user,), (answer,), tool))
    m = machine(width=2048)
    m.bank.checkpoint_budget_bytes = None
    rules = [start, 124, *prompt(2, 1500)]
    agent = lambda i: rules + prompt(20 + i, 60) + [start, user] + prompt(30 + i, 40) + [start, answer]
    size = len(agent(0))
    for i in range(2):
        m.finish(m.ask(f"a{i}", agent(i), keep=True))
    m.finish(m.ask("a2", agent(2), keep=True))
    m.finish(*[m.ask(f"a{i}", agent(i), keep=True) for i in (3, 4, 5)])
    own = size - (len(rules) - 64)
    assert m.forwards == [size, size, own, 3 * own]
    # From nothing and all at once: the first one learns the place from those that wait.
    m = machine(width=2048)
    m.bank.checkpoint_budget_bytes = None
    m.finish(*[m.ask(f"a{i}", agent(i), keep=True) for i in range(4)])
    assert sum(m.forwards) == size + 3 * own


def test_a_full_store_still_takes_a_chats_next_checkpoints(machine, monkeypatch):
    """A store in use is always full. A checkpoint was recorded only when there was room for the whole chat once more, so
    with three agents on a 64 GB Mac each chat kept the ones of its first turns, and a compaction or a question beside it
    read 10,000 to 21,000 tokens again. A new one takes the place of the one that is worth least."""
    m = machine(width=2048)
    m.bank.checkpoint_budget_bytes = None
    chat, others = prompt(2, 600), prompt(9, 600)
    m.finish(m.ask("busy", others, keep=True))
    m.finish(m.ask("chat", chat, keep=True, leaves=590))
    monkeypatch.setattr(server, "_in_flight_session_ids", lambda _state: {"busy", "chat"})
    for turn in range(3):
        m.bank.max_bytes = m.bank.total_nbytes  # and nobody at rest
        chat = chat + prompt(3 + turn, 40)
        m.finish(m.ask("chat", chat, keep=True, leaves=len(chat) - 10))
        kept = next(e for e in m.bank._entries.values() if e.token_ids == tuple(chat))
        assert len(chat) - 10 in [int(record[0]) for record in kept.gdn_boundaries]


def test_a_prompt_waits_for_the_single_chat_that_reads_the_same_start(machine):
    """A chat that is alone reads its prompt in a lane of its own, and the group gets turns in between. An agent that came
    in the middle of it found nothing saved and read the common start as well, in turns with it."""
    m = machine(width=2048)
    rules = prompt(2, 1500)
    single = tuple(rules + prompt(20, 100))
    m.coordinator.suspended_solo_reads = single, len(single)
    agent, stranger = m.ask("agent", rules + prompt(21, 100)), m.ask("stranger", prompt(3, 300))
    m.finish(stranger)
    assert m.forwards == [300] and agent.phase is RequestPhase.QUEUED
    m.coordinator.suspended_solo_reads = single, 0  # read, and not in the bank yet
    m.sched.step()
    assert agent.phase is RequestPhase.QUEUED
    m.save("single", rules)
    m.coordinator.suspended_solo_reads = None
    m.finish(agent)
    assert m.forwards == [300, 100]
    # It does not wait for longer than the common start is worth, nor for what is saved already.
    m.coordinator.suspended_solo_reads = tuple(prompt(5, 1000) + prompt(6, 1100)), 2100
    m.finish(m.ask("impatient", prompt(5, 1000) + prompt(22, 100)))
    m.coordinator.suspended_solo_reads = single, len(single)
    m.finish(m.ask("known", rules + prompt(23, 100)))
    assert m.forwards == [300, 100, 1100, 100]


def test_the_group_knows_the_end_of_two_system_turns_before_any_single_chat(model, monkeypatch):
    """Qwen 4 writes a system turn of its own (effort, tools) before the client's. When a server's first requests came
    together, the group kept a checkpoint after the first of the two, and the real end was thinned out of growing chats."""
    from tests.test_next_prompt_edge import _ChatTokenizer, _message, _words, SYSTEM, USER

    monkeypatch.setattr(checkpoint_anchors, "_SYSTEM_MARKERS", None)
    monkeypatch.setattr(checkpoint_anchors, "_TURN_MARKERS", None)
    ours, theirs = _message(SYSTEM, _words(2100, 1)), _message(SYSTEM, _words(900, 2))
    chat = ours + theirs + _message(USER, _words(50, 3))
    server._Qwen4BatchedExecutionDriver(SimpleNamespace(runtime=SimpleNamespace(tokenizer=_ChatTokenizer())), model, model)
    assert checkpoint_anchors.system_segment_end(chat) == len(ours) + len(theirs)
    assert checkpoint_anchors.turn_markers() is not None


def test_nobodys_first_word_waits_for_the_others_prompts_to_be_saved(machine):
    m = machine(width=2048, restore_s=0.005)
    rules, save = prompt(2, 300), m.driver._materialize_cache_leaves
    m.save("rules", rules)

    def slowly(*a, **kw):
        m.now += 0.060
        return save(*a, **kw)

    m.driver._materialize_cache_leaves = slowly
    slots = [m.ask(f"a{i}", rules + prompt(10 + i, 200), shared=300) for i in range(4)]
    m.finish(*slots)
    assert m.forwards == [4 * 200]
    assert len({m.sent[f"a{i}"][0] for i in range(4)}) == 1


def test_writers_get_a_round_between_a_prompts_first_word_and_its_save(machine):
    m = machine(width=2048)
    m.writer()
    save = m.driver._materialize_cache_leaves

    def slowly(*a, **kw):
        m.now += 0.060
        return save(*a, **kw)

    m.driver._materialize_cache_leaves = slowly
    reader = m.ask("reader", prompt(3, 1500))
    m.finish(reader)
    said = m.sent["reader"][0]
    assert any(0 < at - said <= 0.021 for at in m.sent["writer"])
    assert max(gaps(m.sent["writer"])) <= 0.110


def test_writers_get_a_round_between_the_steps_that_save_a_shared_start(machine):
    """On the GPU the save took 81 ms, the copy of 12,000 tokens 182, both right after the last layers."""
    m = machine(width=2048)
    m.writer()
    save, copy, parts = m.driver._commit_slot_cache_to_bank, m.driver._build_qwen4_cow_checkpoint, []

    def saved(**kw):
        m.now += 0.060
        return save(**kw)

    def copied(**kw):
        steps = copy(**kw)
        while True:
            m.now += 0.060
            parts.append(m.now)
            try:
                next(steps)
            except StopIteration as done:
                return done.value
            yield

    m.driver._commit_slot_cache_to_bank, m.driver._build_qwen4_cow_checkpoint = saved, copied
    rules = prompt(2, 5996)
    slots = [m.ask(f"a{i}", rules + prompt(10 + i, 300), shared=5996, keep=True) for i in range(2)]
    m.finish(*slots)
    assert len(parts) == 3 and slots[1].prefix_restored_tokens == 5996
    assert max(gaps(m.sent["writer"])) <= 0.140  # a pause of reading, one of these steps and a round


def test_three_agents_with_longer_rests_do_not_all_wait_for_the_last_one(machine):
    m = machine(width=2048, restore_s=0.005)
    rules = prompt(2, 300)
    m.writer()
    m.save("rules", rules)
    slots = [m.ask(f"a{i}", rules + prompt(10 + i, 500), shared=300) for i in range(3)]
    m.finish(*slots)
    assert m.forwards[1:] == [2 * 500, 500]


@pytest.mark.parametrize("common", [1_000, 7_000])
def test_a_short_question_does_not_wait_for_a_long_shared_start(machine, common):
    """The reader of a shared start went before everybody, however far that start reached."""
    m = machine(restore_s=0.005)
    rules = prompt(2, 300)
    lead, _ = [m.ask(f"a{i}", rules + prompt(3, common) + prompt(10 + i, 300), shared=300, keep=True) for i in range(2)]
    m.run(lambda: lead.prompt_tokens_done >= 300)
    asked = m.now
    m.finish(m.ask("short", prompt(7, 5)))
    assert m.sent["short"][0] - asked <= 3 * (0.045 + 512 / 3700)


@pytest.mark.parametrize("late", [False, True])
def test_agents_that_start_together_read_what_they_have_in_common_once(machine, alone, late):
    """They meet at the end of the system prompt, here 300 tokens. His five had 3,000 more in common."""
    m = machine(width=512, restore_s=0.005)
    m.bank.checkpoint_budget_bytes = 64 << 20
    rules, notes = prompt(2, 300), prompt(3, 1500)
    asked = {f"a{i}": rules + notes + prompt(10 + i, 400 + 10 * i) for i in range(4)}
    asked["other"] = rules + prompt(20, 700)  # the same client, another kind of agent
    slots = {name: m.ask(name, ids, shared=300, keep=True) for name, ids in list(asked.items())[: 2 if late else None]}
    if late:  # the others come while the first one reads
        m.run(lambda: slots["a0"].prompt_tokens_done > 300)
        slots.update({name: m.ask(name, ids, shared=300, keep=True) for name, ids in list(asked.items())[2:]})
    m.finish(*slots.values())
    assert sum(m.forwards) == 1800 + 400 + 410 + 420 + 430 + 700
    for name, slot in slots.items():
        assert slot.error is None and slot.emitted_tokens == alone(asked[name]), name
    assert not m.held()


def test_a_few_new_tokens_do_not_wait_for_another_agents_long_read(machine):
    m = machine(width=2048, restore_s=0.005)
    rules, history = prompt(2, 300), prompt(4, 400)
    m.writer()
    m.save("rules", rules)
    m.save("short", rules + history)
    long = m.ask("long", rules + prompt(3, 1500), shared=300)
    m.run(lambda: m.sched._reads_in_flight)
    arrived = m.now
    short = m.ask("short", rules + history + prompt(5, 30), shared=300)
    m.finish(short, long)
    assert short.saved_prefix_tokens == 700
    assert m.sent["short"][0] - arrived <= 0.250
    assert m.sent["short"][0] < m.sent["long"][0]


def test_an_agent_with_the_same_prompt_starts_right_after_the_first(machine, alone):
    """Agents that check one finding get the same words. The second one waited behind everybody with less to read."""
    m = machine(width=2048, restore_s=0.005)
    rules, task = prompt(2, 300), prompt(3, 1500)
    m.writer()
    m.save("rules", rules)
    first, second = (m.ask(name, rules + task, shared=300, keep=True) for name in ("first", "second"))
    m.run(lambda: m.sched._reads_in_flight)
    other = m.ask("other", rules + prompt(5, 900), shared=300)
    m.finish(first, second, other)
    assert m.forwards[-2:] == [1500, 900]
    assert m.sent["first"][0] < m.sent["second"][0] < m.sent["other"][0]
    assert first.emitted_tokens == second.emitted_tokens == alone(rules + task)


@pytest.mark.parametrize("writing", (True, False))
def test_a_read_under_way_is_not_put_aside_for_one_of_the_same_length(machine, writing):
    m = machine(width=2048, restore_s=0.005)
    rules = prompt(2, 300)
    writer = m.writer()
    m.save("rules", rules)
    first = m.ask("first", rules + prompt(10, 530), shared=300)
    m.run(lambda: m.sched._reads_in_flight)
    if not writing:
        writer.cancel_event.set()
    others = [m.ask(f"b{i}", rules + prompt(11 + i, 500), shared=300) for i in range(2)]
    m.finish(first, *others)
    assert m.forwards[1:] == [530, 2 * 500]
    assert m.sent["first"][0] < min(m.sent[f"b{i}"][0] for i in range(2))


def test_a_row_of_restores_does_not_add_up_to_one_long_pause(machine):
    m = machine(restore_s=0.018, round_s=0.100)
    m.writer()
    for i in range(12):
        m.save(f"a{i}", prompt(20 + i, 80))
    slots = [m.ask(f"a{i}", prompt(20 + i, 80) + prompt(60 + i, 20), out=2) for i in range(12)]
    m.finish(*slots)
    assert all(slot.prefix_restored_tokens == 80 for slot in slots)
    assert m.sched.stats.prefix_restored_tokens == 12 * 80
    assert max(gaps(m.sent["writer"])) <= 0.200  # the round itself takes half of it


def test_agents_that_wait_for_the_disk_do_not_hold_up_the_ready_ones(machine):
    m = machine(restore_s=0.005)
    m.writer()
    names = ["ready0", "ready1", "disk0", "disk1", "disk2", "disk3", "disk4"]
    for i, name in enumerate(names):
        m.save(name, prompt(20 + i, 80))
    arrived, restore, lookups = m.now, m.driver._restore_v3_best_prefix, []

    def lookup(**kw):
        slot = kw["slot"]
        if slot.request_id.startswith("ready"):
            return restore(**kw)
        lookups.append(slot.request_id)
        m.now += 0.004
        slot.metadata.update(_ssd_prefetch_pending=True, _ssd_prefetch_deadline_s=time.monotonic() + 1000)
        return m.driver._SSD_PREFETCH_PENDING, 0

    m.driver._restore_v3_best_prefix = lookup
    slots = [m.ask(name, prompt(20 + i, 80) + prompt(60 + i, 100)) for i, name in enumerate(names)]
    m.finish(*slots[:2])
    assert m.sent["ready0"][0] - arrived <= 0.300
    assert sorted(lookups) == names[2:]  # once each, not again in every plan


def test_a_slow_mac_gets_to_read_what_it_has_restored(machine):
    m = machine(restore_s=0.005)
    m.writer()
    prepare = m.driver._prepare_slot_for_prefill

    def slowly(*a, **kw):
        m.now += 0.003  # also for an agent that was restored before
        return prepare(*a, **kw)

    m.driver._prepare_slot_for_prefill = slowly
    for i in range(8):
        m.save(f"a{i}", prompt(20 + i, 80))
    m.finish(*[m.ask(f"a{i}", prompt(20 + i, 80) + prompt(60 + i, 20), out=2) for i in range(8)])


def test_two_newcomers_with_different_prompts_read_one_after_the_other_beside_a_writer(machine):
    """The shorter one first and at full share, then the longer one. Their shared read pauses like any other."""

    def waits(writing):
        m = machine(round_s=0.030)
        if writing:
            m.writer()
        arrived = m.now
        slots = m.ask("long", prompt(3, 3000), out=2), m.ask("short", prompt(2, 1200), out=2)
        m.finish(*slots)
        return m.sent["short"][0] - arrived, m.sent["long"][0] - arrived, m.sent.get("writer", ())

    short_alone, long_alone, _ = waits(writing=False)
    short, long, written = waits(writing=True)
    assert short < long
    assert short <= 2.0 * short_alone and long <= 2.0 * long_alone
    assert max(gaps(written)) <= 0.100


def test_the_groups_pages_move_once_for_all_agents_that_were_let_in(machine, monkeypatch):
    """Their prompts are read one after the other, and the pool only counted those that had begun: it was allocated
    anew and copied for every other agent that joined, 220 to 440 ms in which everybody waited."""
    grow, moved = PagedBatchedQSACache._grow_pool, []

    def growing(pool, pages, **kw):
        before = pool._pool_cap
        grow(pool, pages, **kw)
        if before and pool._pool_cap != before:
            moved.append((before, pool._pool_cap))

    monkeypatch.setattr(PagedBatchedQSACache, "_grow_pool", growing)
    m = machine(width=2048)
    slots = [m.ask(f"a{i}", prompt(10 + i, 5_000), out=400) for i in range(5)]
    m.run(lambda: all(slot.tokens_generated for slot in slots))
    assert m.sched.stats.peak_active_lanes == 5 and not moved


class BesideAChat:
    """A chat writes alone while agents come. Where the pools of their group get their memory: in a round, or not."""

    def __init__(self, m, monkeypatch):
        self.m, self.made, self.inside, self.pools = m, [], False, weakref.WeakSet()
        m.coordinator.external_decoder_active = True
        decode, shapes = m.coordinator.decode_microbatch, PagedBatchedQSACache._ensure_buffer_shapes

        def in_a_round(*a, **kw):
            self.inside = True
            try:
                return decode(*a, **kw)
            finally:
                self.inside = False

        def gets_memory(pool, **samples):
            empty = pool.k_pages is None
            shapes(pool, **samples)
            if empty and pool.k_pages is not None:
                self.made.append("round" if self.inside else "reading")
                self.pools.add(pool)

        monkeypatch.setattr(m.coordinator, "decode_microbatch", in_a_round)
        monkeypatch.setattr(PagedBatchedQSACache, "_ensure_buffer_shapes", gets_memory)

    def until(self, done):
        for _ in range(3000):
            if done():
                return
            if not self.m.sched.step():
                self.m.now += 0.030
                self.m.sched.record_external_decode(0.030)
        raise AssertionError("never finished")


def test_a_chat_does_not_wait_for_the_pages_of_the_first_agent(machine, alone, monkeypatch):
    """They were made in the group's first round, 240 ms in which the chat stood still, the longest of its pauses."""
    m = machine(width=2048)
    beside = BesideAChat(m, monkeypatch)
    slots = [m.ask(f"a{i}", prompt(10 + i, 5_000), out=6) for i in range(2)]
    beside.until(lambda: all(slot.is_terminal for slot in slots))
    assert beside.made == ["reading"] * 2  # the tiny model has two layers of attention
    assert m.driver._ready_pools == (None, ())
    assert [slot.emitted_tokens for slot in slots] == [alone(prompt(10 + i, 5_000), out=6) for i in range(2)]


def test_an_agent_is_read_and_answered_when_there_is_no_memory_for_pages_early(machine, monkeypatch):
    def full(*_a, **_kw):
        raise RuntimeError("no memory")

    m = machine(width=2048)
    beside = BesideAChat(m, monkeypatch)
    monkeypatch.setattr(PagedBatchedQSACache, "ready_for", full)
    slots = [m.ask(f"a{i}", prompt(10 + i, 5_000), out=6) for i in range(2)]
    beside.until(lambda: all(slot.is_terminal for slot in slots))
    assert not any(slot.error for slot in slots) and beside.made == ["round"] * 2


def test_an_agent_that_is_cancelled_takes_the_pages_of_its_group_along(machine, monkeypatch):
    m = machine(width=2048)
    beside = BesideAChat(m, monkeypatch)
    m.ask("gone", prompt(10, 9_000)), m.ask("next", prompt(11, 9_000))
    beside.until(lambda: len(beside.pools) == 2)
    m.sched.cancel("gone"), m.sched.cancel("next")
    beside.until(lambda: not m.held())
    gc.collect()
    assert m.driver._ready_pools == (None, ()) and not beside.pools


# ------------------------------------------------------------- A cancelled agent stays away


def test_an_agent_cancelled_after_its_restore_never_comes_back(machine, alone):
    m = machine()
    m.writer()
    m.save("gone", prompt(2, 400))
    gone, other = m.ask("gone", prompt(2, 400) + prompt(5, 600)), m.ask("other", prompt(3, 1100))
    m.run(lambda: gone.prefix_restored_tokens)
    m.sched.cancel("gone")
    m.forwards.clear()
    m.finish(other)
    assert sum(m.forwards) == 1100
    m.sched.cancel("writer")
    m.sched.step()
    assert not m.held() and not m.sched._reserved_bytes
    assert other.emitted_tokens == alone(prompt(3, 1100))


@pytest.mark.parametrize("budget", [0, None])
def test_an_agent_cancelled_inside_a_shared_forward_changes_nothing_for_the_others(machine, alone, budget):
    """With a budget, as on a server, the read records a checkpoint for each of them on its way."""
    m = machine(width=1024)
    m.bank.checkpoint_budget_bytes = budget
    m.writer()
    gone, other = m.ask("gone", prompt(5, 300), leaves=290), m.ask("other", prompt(6, 310), leaves=300)
    m.run(lambda: m.sched._reads_in_flight)
    assert m.forwards[-1] == 610
    m.sched.cancel("gone")
    m.sched.step()
    assert gone.slot_id not in m.held() - {s.slot_id for s in m.sched._reads_in_flight[0].slots}
    m.finish(other)
    assert not m.held() - {m.sched.get_slot("writer").slot_id}
    assert gone.emitted_tokens == []
    assert other.error is None and other.emitted_tokens == alone(prompt(6, 310))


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


# ------------------------------------------------------------------ A failure is private


@pytest.mark.parametrize("fails", ["restore", "read"])
def test_a_failed_read_ends_only_its_own_agent(machine, alone, model, monkeypatch, fails):
    m = machine()
    broken, other = m.ask("broken", prompt(5, 600)), m.ask("other", prompt(6, 700))
    target = (m.driver, "_prepare_slot_for_prefill") if fails == "restore" else (type(model), "read_steps")
    works, calls = getattr(*target), []

    def first_call_fails(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError("no room for this one")
        return works(*a, **kw)

    monkeypatch.setattr(*target, first_call_fails)
    m.finish(broken, other)
    assert broken.phase == RequestPhase.FAILED and isinstance(broken.error, MemoryError)
    assert broken.error.__traceback__ is None  # it would keep the caches alive
    assert other.phase == RequestPhase.FINISHED and other.error is None
    assert not m.held()
    monkeypatch.setattr(*target, works)
    assert other.emitted_tokens == alone(prompt(6, 700))


def test_a_first_token_that_fails_does_not_end_the_agents_read_with_it(machine, alone):
    def broken_handler(_tokens):
        raise ValueError("this client cannot take a token")

    m = machine()
    broken, other = m.ask("broken", prompt(5, 200), on_token=broken_handler), m.ask("other", prompt(6, 250))
    m.finish(broken, other)
    assert m.forwards == [450]
    assert broken.phase == RequestPhase.FAILED and isinstance(broken.error, ValueError)
    assert other.phase == RequestPhase.FINISHED and other.emitted_tokens == alone(prompt(6, 250))


def test_a_token_an_agent_cannot_take_does_not_end_the_others_in_its_round(machine, alone):
    taken = []

    def takes_one(tokens):
        if taken:
            raise ValueError("this client cannot take a second token")
        taken.append(tokens)

    m = machine()
    m.sched.hooks = hooks = object.__new__(server._ServerV3SchedulerHooks)
    hooks.state, hooks.qwen4_driver, hooks.qwen4_coordinator = m.driver.state, m.driver, m.coordinator
    broken, other = m.ask("broken", prompt(5, 200), on_token=takes_one), m.ask("other", prompt(6, 250))
    m.finish(broken, other)
    assert len(taken) == 1
    assert broken.phase == RequestPhase.FAILED and isinstance(broken.error, ValueError)
    assert broken.error.__traceback__ is None
    assert other.phase == RequestPhase.FINISHED and other.emitted_tokens == alone(prompt(6, 250))
    assert not m.held()


def test_a_checkpoint_that_fails_ends_only_its_own_agent(machine, alone, monkeypatch):
    m = machine()
    capture = m.driver._capture_v3_gdn_checkpoint

    def no_room(slot, *a, **kw):
        if slot.request_id == "broken":
            raise MemoryError("no room for the checkpoint")
        return capture(slot, *a, **kw)

    monkeypatch.setattr(m.driver, "_capture_v3_gdn_checkpoint", no_room)
    # One stops where its system prompt ends, worth a checkpoint; the other gets its first word from the same forward.
    monkeypatch.setattr(m.driver, "_system_end", lambda _state, slot: 160 if slot.request_id == "broken" else 0)
    broken, other = m.ask("broken", prompt(5, 240)), m.ask("other", prompt(6, 250))
    m.finish(broken, other)
    assert m.forwards == [160 + 250]
    assert broken.phase == RequestPhase.FAILED and isinstance(broken.error, MemoryError)
    assert other.phase == RequestPhase.FINISHED and other.emitted_tokens == alone(prompt(6, 250))
    assert not m.held()


def test_a_shared_forward_that_fails_spares_the_agent_that_was_not_in_it(machine, model, monkeypatch):
    m = machine()
    packed = type(model).forward_packed_prefill

    def fails_half_way(*a, **kw):
        yield next(packed(*a, **kw))
        raise RuntimeError("the shared forward broke")

    m.writer()
    monkeypatch.setattr(type(model), "forward_packed_prefill", fails_half_way)
    inside = [m.ask("a", prompt(5, 240)), m.ask("b", prompt(6, 260))]
    outside = m.ask("outside", prompt(7, 600))
    m.finish(*inside, outside)
    assert [slot.phase for slot in inside] == [RequestPhase.FAILED] * 2
    assert outside.phase == RequestPhase.FINISHED and len(outside.emitted_tokens) == 4


# ------------------------------------------------------------------ Memory runs short


def test_agents_that_take_turns_write_what_they_write_alone(machine, alone):
    m, room = machine(), [1 << 60]
    capacity = m.sched.qwen4_capacity = replace(
        m.sched.qwen4_capacity, layers=11, growth_guard=lambda peak, _slot, saved_room=lambda: 0: peak + saved_room() <= room[0],
        held_pools=m.driver.held_pools)
    # Three chats of 24 pages start together, share a pool of 128, and each asks for more room after some 40 words.
    for i in range(3):
        m.save(f"a{i}", prompt(5 + i, 6100))
    slots = [m.ask(f"a{i}", prompt(5 + i, 6100), out=60) for i in range(3)]
    m.run(lambda: all(slot.tokens_generated > 5 for slot in slots))
    assert m.driver.held_pools().group == 128 and sorted(m.driver.held_pools().streams) == [s.slot_id for s in slots]
    # Another app takes the rest of the memory: enough is left to split the group, not to grow it.
    room[0] = capacity.detach_peak(slots, slots)
    m.run(lambda: m.sched._draining is not None and len(m.driver._active_slot_ids) == 1)
    paused = [m.driver._slot_single_caches[s.slot_id] for s in slots if s.slot_id not in m.driver._active_slot_ids]
    assert len(paused) == 2 and all(type(e) is QSACache for cache in paused for e in cache if hasattr(e, "kv"))
    assert not any(slot.is_terminal for slot in slots)
    room[0] = 1 << 60
    m.finish(*slots)
    for i, slot in enumerate(slots):
        assert slot.emitted_tokens == alone(prompt(5 + i, 6100), out=60)
    assert not m.held()


# --------------------------------------------------------------- Kernels are counted per prompt


@pytest.mark.parametrize("shared", [False, True])
def test_a_paused_prompt_does_not_count_the_writers_kernels(machine, monkeypatch, shared):
    monkeypatch.setattr(gdn_recurrence_wide, "_STATS", dict.fromkeys(gdn_recurrence_wide._STATS, 0))
    m = machine()
    m.writer()

    def round_uses_a_kernel():
        gdn_recurrence_wide._STATS["calls"] += 1
        gdn_recurrence_wide._STATS["fallbacks"] += 1

    m.on_round = round_uses_a_kernel
    slots = [m.ask(f"a{i}", prompt(5 + i, 240)) for i in range(2 if shared else 1)]
    m.run(lambda: all(slot.tokens_generated for slot in slots))
    assert gdn_recurrence_wide._STATS["calls"] >= 2 and m.forwards[-1] == 240 * len(slots)
    for slot in slots:
        assert slot.metadata["qwen4_prefill"] == {"prefill_total_steps": 1, "prefill_native_steps": 0}
        routes = slot.metadata["qwen4_prefill_routes"]
        assert not routes["custom_kernel_chunks"] and not routes["custom_kernel_fallbacks"]
        assert not any(routes["gdn_wide_recurrence"].values())


def test_a_solo_prompt_counts_its_own_kernels_once_and_nobody_elses(monkeypatch):
    from mtplx.generation import _PrefillCoverage

    stats = dict.fromkeys(gdn_recurrence_wide._STATS, 0)
    monkeypatch.setattr(gdn_recurrence_wide, "_STATS", stats)

    def the_group_writes(_seconds):
        stats["calls"] += 5
        stats["fallbacks"] += 1

    def forward():
        slices = layer_slices.current_slices()
        slices.begin(64, [1.0] * 4)
        for index in range(4):
            stats["calls"] += 1
            if slices.ends_at(index):
                yield from slices.pause()

    coverage = _PrefillCoverage()
    with sliced_by(LayerSlices(lambda: 1e-9, LayerCosts(1e-6), turn=the_group_writes)), coverage.forward():
        run_to_end(forward())
    assert stats["calls"] == 4 + 3 * 5
    assert coverage.routes["gdn_wide_recurrence"]["calls"] == 4
    assert coverage.routes["custom_kernel_chunks"] == {"gdn_recurrence_wide": 1}
    assert (coverage.native_steps, coverage.total_steps) == (1, 1)
