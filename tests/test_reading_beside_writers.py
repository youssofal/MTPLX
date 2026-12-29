"""Reading a prompt while others write: the writers never stutter and the newcomer starts soon.

The founder's limits: while somebody reads, a writing stream's 95th percentile gap stays at or
under 80 ms and no gap reaches 250 ms. The newcomer gets what the round leaves of 75 ms, so it can
start within 1.7 times of reading alone only while a round takes less than about 25 ms. Streams of a
client's agents, which nobody watches, only keep the second limit.

CPU only: the GPU's time is a virtual clock, the scheduler is the real one.
"""

from __future__ import annotations

import contextvars
from types import SimpleNamespace

import pytest

from mtplx.batching import layer_slices
from mtplx.batching.admission import Qwen4PagedCapacity
from mtplx.batching.layer_slices import LayerCosts, LayerSlices, PausedRead, current_slices, run_to_end, sliced_by
from mtplx.batching.state import RequestPhase
from mtplx.batching.v3_scheduler import (
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    device_work_profile_for_chip,
)

# A test may end with a chunk still paused. The driver closes those when it releases the slot.
pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")

KINDS = (1.0, 1.0, 1.0, 2.0) * 10  # three recurrent layers, one attention layer


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class Gpu:
    """The server's driver with time as the only effect: prompts pause between layers."""

    prompt_layers = KINDS

    def __init__(self, clock: Clock, *, tokens_per_s: float = 3700.0, m5: bool = True) -> None:
        """``tokens_per_s``: how fast it reads a whole chunk of 4,096. An M5 has the faster attention for wide ones."""
        self.clock = clock
        self.tokens_per_s, self.m5 = tokens_per_s, m5
        self.solo_writing = self.suspended_solo_agent = False
        self.reads: dict[int, PausedRead] = {}
        self.runs: list[tuple[str, float]] = []
        self.chunks: list[tuple[str, int]] = []
        self.round_ends: dict[str, list[float]] = {}

    # who writes outside the scheduler
    @property
    def suspended_solo(self) -> bool:
        return self.solo_writing

    @property
    def external_decoder_active(self) -> bool:
        return self.solo_writing

    def layer_s(self, kind: float, tokens: int, depth: int) -> float:
        """Timed layer by layer on a hot M5 Max that read 2,430 tokens a second (35B Optimized-Quality, 811 MHz, 26 December)."""
        if kind == 1.0:
            ms = 5.8 + 0.0076 * tokens
        elif self.m5 and (tokens >= 2048 or depth >= 32_768):
            ms = 5.3 + 0.0128 * tokens
        else:  # every token against all that came before
            ms = 8.4 + 0.0067 * tokens + 0.9e-6 * tokens * depth
        return ms / 1000 * 2430.0 / self.tokens_per_s

    def _forward(self, slot, tokens):
        slices = current_slices()
        slices.begin(tokens, KINDS)
        for index, kind in enumerate(KINDS):
            self.clock.advance(self.layer_s(kind, tokens, slot.prompt_tokens_done))
            if slices.ends_at(index):
                yield from slices.pause()
        self.chunks.append((slot.request_id, tokens))
        done = slot.prompt_tokens_done + tokens >= slot.prompt_len
        return V3PrefillStepResult(tokens_consumed=tokens, done_prefill=done, first_token_emitted=done)

    def prefill_chunk(self, slot, *, token_budget, context):
        read = self.reads.pop(slot.slot_id, None)
        if read is None:

            def steps():
                with sliced_by(LayerSlices(context.read_budget_s, context.read_costs)):
                    return (yield from self._forward(slot, min(token_budget, slot.remaining_prefill_tokens)))

            read = PausedRead(steps())
        started = self.clock()
        done, result = read.step()
        self.runs.append((slot.request_id, self.clock() - started))
        if done:
            return result
        self.reads[slot.slot_id] = read
        return V3PrefillStepResult(tokens_consumed=0, done_prefill=False, paused=True)

    def round_s(self, writers: int) -> float:
        return 0.016 + 0.0035 * writers

    def decode_microbatch(self, microbatch, *, contexts):
        self.clock.advance(self.round_s(microbatch.batch_size))
        out = []
        for slot in microbatch.slots:
            self.round_ends.setdefault(slot.request_id, []).append(self.clock())
            finished = slot.tokens_generated + 2 >= slot.max_tokens
            out.append(V3DecodeStepResult(slot_id=slot.slot_id, generated_tokens=2, finished=finished))
        return out

    def postcommit(self, slot, *, context):
        return None

    def release_slot(self, slot_id):
        read = self.reads.pop(slot_id, None)
        if read is not None:
            read.close()


@pytest.fixture(autouse=True)
def _virtual_time(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(layer_slices, "time", SimpleNamespace(perf_counter=clock))
    return clock


def _scheduler(clock: Clock, gpu: Gpu, *, chip: str = "Apple M5 Max", cores: int = 40, width: int = 4096):
    config = V3SchedulerConfig(
        max_lanes=16,
        device_profile=device_work_profile_for_chip(chip, gpu_cores=cores),
        prefill_chunk_tokens=width,
        enable_cow_prefix=False,
        enable_prefix_coalescing=False,
    )
    return V3ContinuousScheduler(config=config, hooks=gpu, clock=clock)


def _submit(sched, name: str, tokens: int, out: int = 100_000, agent: str = "", chat: str | None = None):
    """``agent`` names the chat that started it, ``chat`` its own session."""
    metadata = {} if chat is None else {"session_id": chat}
    return sched.submit(V3RequestSpec(request_id=name, prompt_ids=[7] * tokens, max_tokens=out, agent=agent, metadata=metadata))


def _alone_s(tokens: int, **gpu_kw) -> float:
    clock = Clock()
    layer_slices.time.perf_counter = clock
    gpu = Gpu(clock, **gpu_kw)
    sched = _scheduler(clock, gpu)
    slot = _submit(sched, "alone", tokens)
    started = clock()
    while slot.first_token_s is None:
        assert sched.step()
    return clock() - started


def _gaps(marks: list[float], start: float, end: float) -> list[float]:
    inside = [t for t in marks if start - 0.2 <= t <= end + 0.2]
    return sorted(b - a for a, b in zip(inside, inside[1:]))


def _assert_smooth(gaps: list[float], limit: float = 0.080) -> None:
    assert gaps
    assert gaps[int(0.95 * (len(gaps) - 1))] <= limit
    assert gaps[-1] < 0.250


@pytest.mark.parametrize("tokens", [12_000, 60_000, 100_000])
def test_a_solo_writer_stays_smooth_and_the_newcomer_starts_within_1_7x(_virtual_time, tokens):
    alone = _alone_s(tokens)
    clock = layer_slices.time.perf_counter = _virtual_time
    gpu = Gpu(clock)
    sched = _scheduler(clock, gpu)
    gpu.solo_writing = True
    newcomer = None
    marks, arrived = [], None
    for turn in range(200_000):
        clock.advance(0.017)  # the solo turn's own round
        marks.append(clock())
        if turn == 5:
            newcomer = _submit(sched, "new", tokens)
            arrived = clock()
        if newcomer is not None:
            sched.record_external_decode(0.017)
            sched.step()
            if newcomer.first_token_s is not None:
                break
    first = newcomer.first_token_s - arrived
    _assert_smooth(_gaps(marks, arrived, newcomer.first_token_s))
    assert first <= 1.7 * alone, (first, alone)


def _wait_beside(clock: Clock, gpu: Gpu, writers: int, tokens: int, agents: int = 0) -> tuple[float, list[float]]:
    """A newcomer's wait for its first token beside a group that writes, and the writers' gaps meanwhile.
    The last ``agents`` of the writers are a client's agents."""
    layer_slices.time.perf_counter = clock
    sched = _scheduler(clock, gpu)
    group = [_submit(sched, f"w{i}", 512, agent="?" if i >= writers - agents else "") for i in range(writers)]
    while any(s.tokens_generated < 40 for s in group):
        assert sched.step()
    newcomer = _submit(sched, "new", tokens)
    arrived = clock()
    while newcomer.first_token_s is None:
        assert sched.step()
    gaps = [gap for w in group for gap in _gaps(gpu.round_ends[w.request_id], arrived, newcomer.first_token_s)]
    return newcomer.first_token_s - arrived, sorted(gaps)


@pytest.mark.parametrize("rate", [3700.0, 2600.0, 1900.0])
@pytest.mark.parametrize("rest", [300, 506, 700, 1000])
def test_a_short_rest_is_read_in_one_chunk(_virtual_time, rate, rest):
    """Cut in two it would pay for the expert weights twice, and its end would wait for another chunk."""
    gpu = Gpu(_virtual_time, tokens_per_s=rate)
    _, gaps = _wait_beside(_virtual_time, gpu, 3, rest)
    assert [tokens for name, tokens in gpu.chunks if name == "new"] == [rest]
    assert gaps[-1] <= 0.090


@pytest.mark.parametrize("before", [300, 700, 1_300])
def test_a_short_prompt_does_not_make_the_next_one_narrow(_virtual_time, before):
    """Its layers cost nearly as much as wide ones, so a price for each token made 2,048 tokens look two to four times too dear.
    His fifth agent got pieces of 1,033 tokens and waited 172 seconds."""
    clock, hot = _virtual_time, {"tokens_per_s": 2430.0}
    gpu = Gpu(clock, **hot)
    gpu.round_s = lambda _writers: 0.028
    sched = _scheduler(clock, gpu)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    for name, tokens in (("short", before), ("long", 20_000)):
        slot, arrived = _submit(sched, name, tokens), clock()
        while slot.first_token_s is None:
            assert sched.step()
    assert min(tokens for name, tokens in gpu.chunks[:-1] if name == "long") >= 2048
    assert slot.first_token_s - arrived <= 2.0 * _alone_s(20_000, **hot)


def test_nor_on_a_mac_without_the_faster_attention(_virtual_time):
    """Nothing there forces a wide piece, so the price of a narrow one has to leave room for it: the expert weights
    are read once in either."""
    clock, gpu = _virtual_time, Gpu(_virtual_time, tokens_per_s=1100.0, m5=False)
    sched = _scheduler(clock, gpu, chip="Apple M4 Max", width=2048)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    slot = _submit(sched, "long", 12_000)
    while slot.first_token_s is None:
        assert sched.step()
    assert sum(name == "long" for name, _ in gpu.chunks) <= 9


@pytest.mark.parametrize("chip, cores", [("Apple M5", 10), ("Apple M5 Pro", 20)])
def test_smaller_m5s_read_wide_enough_for_the_faster_attention(_virtual_time, chip, cores):
    gpu = Gpu(_virtual_time, tokens_per_s=3700.0 * cores / 40)
    width = device_work_profile_for_chip(chip, gpu_cores=cores).max_prefill_chunk_tokens
    sched = _scheduler(_virtual_time, gpu, chip=chip, cores=cores, width=width)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    slot, arrived = _submit(sched, "new", 20_000), _virtual_time()
    while slot.first_token_s is None:
        assert sched.step()
    assert min(tokens for name, tokens in gpu.chunks[:-1] if name == "new") >= 2048
    assert _gaps(gpu.round_ends["w"], arrived, slot.first_token_s)[-1] < 0.250


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("tokens, pieces", [(5_400, [3352, 2048]), (4_096, [4096]), (4_100, [2052, 2048]), (1_500, [1500])])
def test_no_prompt_ends_in_a_narrow_piece(_virtual_time, tokens, pieces, beside):
    """An M5 reads fewer than 2,048 tokens with the slow attention. Deep in a prompt the first such layer took 300 ms."""
    gpu = Gpu(_virtual_time)
    sched = _scheduler(_virtual_time, gpu)
    if beside:
        writer = _submit(sched, "w", 256, agent="?")
        while writer.tokens_generated < 10:
            assert sched.step()
    slot = _submit(sched, "new", tokens)
    while slot.first_token_s is None:
        assert sched.step()
    read = [n for name, n in gpu.chunks if name == "new"]
    assert read == pieces if not beside else min(read) >= min(2048, tokens)


@pytest.mark.parametrize("beside", [True, False])
@pytest.mark.parametrize("tokens", [2_100, 2_750, 3_250, 5_400, 5_500, 6_500])
def test_nobody_reads_between_the_end_of_a_prompt_and_its_first_round(_virtual_time, tokens, beside):
    """In that round its agent joins the others: 300 to 600 ms, and another prompt had read for 135 ms just before."""
    gpu = Gpu(_virtual_time, tokens_per_s=2430.0)
    sched, events = _scheduler(_virtual_time, gpu), []
    read, write = gpu.prefill_chunk, gpu.decode_microbatch

    def reading(slot, **kw):
        result = read(slot, **kw)
        events.append(f"{slot.request_id} {'ended' if result.done_prefill else 'read'}")
        return result

    gpu.prefill_chunk, gpu.decode_microbatch = reading, lambda *a, **kw: (events.append("round"), write(*a, **kw))[1]
    writer = _submit(sched, "w", 256, agent="?") if beside else None
    while beside and writer.tokens_generated < 10:
        assert sched.step()
    short, long = _submit(sched, "short", tokens, agent="?"), _submit(sched, "long", 30_000, agent="?")
    while long.first_token_s is None:
        assert sched.step()
    assert events[events.index("short ended") + 1] == "round"


def test_one_slow_round_does_not_lengthen_the_pauses_after_it(_virtual_time):
    """A round after a join, or one that is recorded, takes 200 to 600 ms. The next ones do not."""
    gpu, rounds = Gpu(_virtual_time), []

    def round_s(writers):
        rounds.append(writers)
        return 0.400 if len(rounds) == 60 else 0.037

    gpu.round_s = round_s
    _, gaps = _wait_beside(_virtual_time, gpu, 3, 12_000)
    assert sum(gap > 0.080 for gap in gaps) == 3  # that round itself, once for each writer


def test_a_chats_slow_first_round_does_not_stop_it_again(_virtual_time):
    """The chat's first round records its steps. The prompts beside it then read 240 to 400 ms at a time,
    and it stood still for 686 ms (26 December)."""
    gpu = Gpu(_virtual_time, tokens_per_s=2430.0)
    sched = _scheduler(_virtual_time, gpu)
    gpu.solo_writing = True
    newcomer = _submit(sched, "new", 12_000)
    for round_s in (0.500, *[0.030] * 40):
        _virtual_time.advance(round_s)
        sched.record_external_decode(round_s)
        sched.step()
    reads = [seconds for _, seconds in gpu.runs]
    assert newcomer.first_token_s is None and max(reads) <= 0.085 and max(reads[4:]) <= 0.060


def test_a_newcomer_keeps_its_share_beside_a_chat_whose_rounds_are_long(_virtual_time):
    """A round of 200 ms, as on a slower Mac with two or three chats: reading gets 0.6 of that, not one pause of 75 ms."""
    gpu = Gpu(_virtual_time, tokens_per_s=1100.0, m5=False)
    gpu.round_s = lambda _writers: 0.200
    sched = _scheduler(_virtual_time, gpu, chip="Apple M4 Max", width=2048)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    slot = _submit(sched, "new", 12_000)
    while slot.first_token_s is None:
        assert sched.step()
    reads = sorted(seconds for name, seconds in gpu.runs if name == "new")
    assert reads[len(reads) // 2] >= 0.090


@pytest.mark.parametrize("tokens", [12_000, 60_000])
def test_one_writer_and_a_newcomer_on_a_cool_mac_keep_both_limits(_virtual_time, tokens):
    alone = _alone_s(tokens)
    wait, gaps = _wait_beside(_virtual_time, Gpu(_virtual_time), 1, tokens)
    _assert_smooth(gaps)
    assert wait <= 1.7 * alone


@pytest.mark.parametrize("tokens", [3_000, 12_000, 60_000, 100_000])
@pytest.mark.parametrize("tokens_per_s", [3700.0, 2600.0, 1900.0])
@pytest.mark.parametrize("writers, round_s", [(3, 0.031), (4, 0.038), (4, 0.046)])
def test_a_group_stays_smooth_on_a_hot_mac_while_one_reads(_virtual_time, writers, round_s, tokens_per_s, tokens):
    """Rounds and prompt speeds as measured under heavy thermal pressure (35B Bare-Speed, 23 December).

    At the hottest an attention layer of 2,048 tokens takes 40 ms. A narrower one takes longer on an M5."""
    alone = _alone_s(tokens, tokens_per_s=tokens_per_s)
    gpu = Gpu(_virtual_time, tokens_per_s=tokens_per_s)
    gpu.round_s = lambda _writers: round_s
    wait, gaps = _wait_beside(_virtual_time, gpu, writers, tokens)
    limit = 0.090 if tokens_per_s == 1900.0 and round_s == 0.046 else 0.080
    if tokens > 3_000:
        _assert_smooth(gaps, limit)
    # A short read has too few gaps for a 95th percentile, and its first pauses still learn this width's cost.
    assert gaps[-1] <= limit + 0.010
    # What the round leaves of 75 ms, 40 percent more for narrower chunks and pauses that do not fill, and the start.
    assert wait <= 1.4 * alone * 0.075 / (0.075 - round_s) + 0.3


@pytest.mark.parametrize("tokens", [6_000, 12_000])
@pytest.mark.parametrize("writers, round_s", [(2, 0.034), (4, 0.056), (5, 0.067)])
def test_a_prompt_beside_agents_gets_most_of_the_gpu(_virtual_time, writers, round_s, tokens):
    """Rounds and prompt speed of the 35B Optimized-Quality with a client's agents on a hot Mac (25 December).
    With the pauses of a watched chat a prompt of 12,000 tokens waited 15 seconds beside four of them."""
    hot = {"tokens_per_s": 2900.0}
    alone = _alone_s(tokens, **hot)

    def beside(agents):
        gpu = Gpu(_virtual_time, **hot)
        gpu.round_s = lambda _writers: round_s
        return _wait_beside(_virtual_time, gpu, writers, tokens, agents)

    wait, gaps = beside(agents=writers)
    assert wait <= 1.55 * alone * 0.180 / (0.180 - round_s) and gaps[-1] <= 0.225
    watched, gaps = beside(agents=writers - 1)
    assert wait <= 0.75 * watched
    assert gaps[-1] <= 1.6 * round_s + 0.060  # one chat somebody watches, and everybody keeps its pauses


@pytest.mark.parametrize("alone", [False, True], ids=["in the group", "beside it"])
def test_a_chat_leaves_its_own_agents_most_of_the_gpu(_virtual_time, alone):
    """Claude Code itself, 26 December: the chat wrote almost all the time while its agents worked. Their prompts got a
    third of the GPU, and agents that came back with 4,000 to 7,700 new tokens waited 27 to 80 seconds."""
    hot = {"tokens_per_s": 2000.0}
    undisturbed = _alone_s(7_000, **hot)
    layer_slices.time.perf_counter = _virtual_time

    def wait(chat, started_by):
        gpu = Gpu(_virtual_time, **hot)
        gpu.round_s = lambda _writers: 0.060
        sched = _scheduler(_virtual_time, gpu)
        for _ in range(5):
            sched.record_external_decode(0.060)
        gpu.suspended_solo_session_id, gpu.solo_writing = chat, alone
        writer = None if alone else _submit(sched, "chat", 512, chat=chat)
        while writer is not None and writer.tokens_generated < 20:
            assert sched.step()
        slot, arrived = _submit(sched, "new", 7_000, agent=started_by), _virtual_time()
        while slot.first_token_s is None:
            if alone:
                _virtual_time.advance(0.060)  # the chat's own round
                sched.record_external_decode(0.060)
            sched.step()
        return slot.first_token_s - arrived, max(seconds for name, seconds in gpu.runs if name == "new")

    own, longest = wait("chat", "chat")
    assert own <= 2 * undisturbed and longest <= 0.100
    others, _ = wait("chat", "another")
    unknown, _ = wait("chat", "?")
    assert others == pytest.approx(unknown) and others >= 1.4 * own  # somebody watches this chat, and it waits for nobody


def test_a_chat_whose_rounds_are_short_keeps_its_pace_beside_its_own_agents(_virtual_time):
    gpu = Gpu(_virtual_time)
    gpu.round_s = lambda _writers: 0.024
    sched = _scheduler(_virtual_time, gpu)
    writer = _submit(sched, "chat", 512, chat="chat")
    while writer.tokens_generated < 40:
        assert sched.step()
    slot, arrived = _submit(sched, "new", 12_000, agent="chat"), _virtual_time()
    while slot.first_token_s is None:
        assert sched.step()
    _assert_smooth(_gaps(gpu.round_ends["chat"], arrived, slot.first_token_s))


def _chats_that_write(sched, how_many: int) -> list:
    chats = [_submit(sched, f"writer{i}", 64, chat=f"writer{i}") for i in range(how_many)]
    while min(chat.tokens_generated for chat in chats) < 20:
        assert sched.step()
    return chats


def test_when_more_chats_wait_than_write_they_get_most_of_the_gpu(_virtual_time):
    """24 Pi agents on a hot M5 Max, 26 December: five wrote at full pace, and 17 prompts of 5,000 tokens had no first
    word after 80 seconds, because reading got a third of the GPU."""
    hot = {"tokens_per_s": 2400.0}
    undisturbed = _alone_s(5_000, **hot)
    layer_slices.time.perf_counter = _virtual_time
    gpu = Gpu(_virtual_time, **hot)
    gpu.round_s = lambda _writers: 0.060
    sched = _scheduler(_virtual_time, gpu)
    writers = _chats_that_write(sched, 4)
    wrote, arrived = sum(chat.tokens_generated for chat in writers), _virtual_time()
    waiting = [_submit(sched, f"new{i}", 5_000, chat=f"new{i}") for i in range(10)]
    while sum(slot.first_token_s is None for slot in waiting) > 7:  # after these three as many write as wait
        assert sched.step()
    took = _virtual_time() - arrived
    assert took <= 3 * 1.8 * undisturbed  # it was 3 * 2.8
    gaps = _gaps(gpu.round_ends["writer0"], arrived, _virtual_time())
    assert gaps[int(0.95 * (len(gaps) - 1))] <= 0.190 and gaps[-1] < 0.250
    assert sum(chat.tokens_generated for chat in writers) - wrote >= 4 * 10 * took  # everybody goes on


def test_a_long_prompt_has_its_turn_in_a_stream_of_short_ones(_virtual_time):
    """The same run: whoever had been served came back with a short tool result and went first again."""
    gpu = Gpu(_virtual_time, tokens_per_s=2400.0)
    gpu.round_s = lambda _writers: 0.060
    sched = _scheduler(_virtual_time, gpu)
    _chats_that_write(sched, 4)
    long, started = _submit(sched, "long", 20_000, chat="long"), _virtual_time()
    short, waited, n = [], [], 0
    while long.first_token_s is None:
        for slot in [s for s in short if s.first_token_s is not None]:
            waited.append(slot.first_token_s - slot.submitted_s)
            slot.cancel_event.set()  # it has its word, and the next one like it is there
            short.remove(slot)
        while len(short) < 5:
            n += 1
            short.append(_submit(sched, f"short{n}", 900, chat=f"short{n}"))
        assert sched.step()
    assert long.first_token_s - started <= 60.0  # it was 150
    assert sum(waited[:20]) / 20 <= 8.0  # and until its turn comes the short ones go first


@pytest.mark.parametrize("back", [{"tool_append": True}, {"_coalesced_prefix_tokens": 193}])
def test_the_short_return_of_a_chat_goes_before_agents_that_have_waited_long(_virtual_time, back):
    """His run of 25 December: its five agents had waited half a minute when the chat came back with 107 tokens."""
    gpu = Gpu(_virtual_time)
    sched = _scheduler(_virtual_time, gpu)
    sched.qwen4_capacity = Qwen4PagedCapacity(bytes_per_row=2048, fixed_bytes=4096, budget_bytes=1 << 40, context_rows=8192)
    agents = [_submit(sched, f"agent{i}", 900, agent="chat") for i in range(3)]
    _virtual_time.advance(60.0)
    chat = sched.submit(V3RequestSpec(request_id="chat", prompt_ids=[7] * 300, max_tokens=100, metadata={"session_id": "chat", **back}))
    while chat.first_token_s is None:
        assert sched.step()
    assert all(agent.first_token_s is None for agent in agents)


def test_a_chats_few_words_do_not_wait_for_a_whole_prompt_that_has_waited_long(_virtual_time):
    """In a crowd every window is a chat, and Pi's agents too. A short question waited for all of a long prompt: 114 s instead of 9."""
    gpu = Gpu(_virtual_time, tokens_per_s=2400.0)
    sched = _scheduler(_virtual_time, gpu)
    long = [_submit(sched, f"long{i}", 20_000, chat=f"long{i}") for i in range(4)]
    _virtual_time.advance(120.0)
    assert sched.step()
    question = _submit(sched, "question", 300, chat="question")
    while question.first_token_s is None:
        assert sched.step()
    assert question.first_token_s - question.submitted_s <= 1.5
    assert all(slot.first_token_s is None for slot in long)


@pytest.mark.parametrize("others", [{"agent": "another"}, {"chat": "other"}])
@pytest.mark.parametrize("writers", [1, 2])
def test_a_watched_chat_keeps_its_pace_however_many_wait(_virtual_time, writers, others):
    """He writes in one window and starts six agents in another."""
    gpu = Gpu(_virtual_time, tokens_per_s=2400.0)
    gpu.round_s = lambda _writers: 0.025
    sched = _scheduler(_virtual_time, gpu)
    _chats_that_write(sched, writers)
    arrived, new = _virtual_time(), [_submit(sched, f"new{i}", 6_000, **others) for i in range(6)]
    while new[0].first_token_s is None:
        assert sched.step()
    _assert_smooth(_gaps(gpu.round_ends["writer0"], arrived, new[0].first_token_s))


@pytest.mark.parametrize("tokens", [900, 5_200])
@pytest.mark.parametrize("writers, waiting", [(1, 3), (2, 2), (3, 1), (7, 1), (15, 1)])
def test_who_comes_back_to_a_crowd_of_chats_is_read_most_of_the_time(_virtual_time, writers, waiting, tokens):
    """A benchmark with a Pi in every pane: 4, 8, 16 chats for the server, and nobody watches them all. One came back with
    a tool's 900 tokens, or the 5,200 of the guide they all read first, and got a third of the GPU. Of four, often only
    one or two write while the others wait."""
    hot = {"tokens_per_s": 2430.0}
    undisturbed = _alone_s(tokens, **hot)
    layer_slices.time.perf_counter = _virtual_time
    gpu = Gpu(_virtual_time, **hot)
    gpu.round_s = lambda _writers: 0.045
    sched = _scheduler(_virtual_time, gpu)
    _chats_that_write(sched, writers)
    back = [_submit(sched, f"back{i}", tokens, chat=f"back{i}") for i in range(waiting)]
    while back[0].first_token_s is None:
        assert sched.step()
    assert back[0].first_token_s - back[0].submitted_s <= 1.7 * undisturbed + 0.1  # it was three times
    gaps = _gaps(gpu.round_ends["writer0"], back[0].submitted_s, back[0].first_token_s)
    assert gaps[-1] <= 0.225


@pytest.mark.parametrize("writers, newcomers", [(1, 1), (1, 2), (2, 1)])
def test_a_few_newcomers_do_not_slow_the_chats_that_write(_virtual_time, writers, newcomers):
    gpu = Gpu(_virtual_time)
    gpu.round_s = lambda _writers: 0.030
    sched = _scheduler(_virtual_time, gpu)
    _chats_that_write(sched, writers)
    arrived, new = _virtual_time(), [_submit(sched, f"new{i}", 5_000, chat=f"new{i}") for i in range(newcomers)]
    while any(slot.first_token_s is None for slot in new):
        assert sched.step()
    _assert_smooth(_gaps(gpu.round_ends["writer0"], arrived, new[0].first_token_s))


def test_an_agent_that_writes_alone_leaves_a_prompt_most_of_the_gpu(_virtual_time):
    def longest_read(agent):
        gpu = Gpu(_virtual_time)
        sched = _scheduler(_virtual_time, gpu)
        gpu.solo_writing, gpu.suspended_solo_agent = True, agent
        newcomer = _submit(sched, "new", 12_000)
        while newcomer.first_token_s is None:
            _virtual_time.advance(0.020)  # the solo turn's own round
            sched.record_external_decode(0.020)
            sched.step()
        assert sched.stats.prefill_stall_overruns == 0
        return max(seconds for _, seconds in gpu.runs[4:])

    assert longest_read(agent=False) <= 0.060
    assert 0.120 <= longest_read(agent=True) <= 0.190


def test_many_writers_leave_the_reader_a_fixed_share(_virtual_time):
    gpu = Gpu(_virtual_time)
    gpu.round_s = lambda writers: 0.100
    wait, gaps = _wait_beside(_virtual_time, gpu, 8, 12_000)
    runs = sorted(s for name, s in gpu.runs if name == "new")
    assert 0.045 <= runs[len(runs) // 2] <= runs[-1] <= 0.065
    assert gaps[-1] < 0.250 and wait <= 4.0 * _alone_s(12_000)


def test_the_solo_turn_and_the_group_each_get_a_round_after_every_read(_virtual_time):
    clock = _virtual_time
    gpu = Gpu(clock)
    sched = _scheduler(clock, gpu)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    _submit(sched, "new", 12_000)
    gpu.solo_writing = True
    order = []
    for _ in range(60):
        clock.advance(0.017)
        sched.record_external_decode(0.017)
        order.append("solo")
        reads, rounds = len(gpu.runs), len(gpu.round_ends["w"])
        sched.step()
        order += ["read"] * (len(gpu.runs) - reads) + ["group"] * (len(gpu.round_ends["w"]) - rounds)
    # Two short runs may share one pause. A pause never passes the limit with both rounds in it.
    text = "".join(word[0] for word in order if word != "solo")
    assert "rrr" not in text and "gg" not in text
    assert text.count("g") >= 0.4 * len(text)


def test_a_chunk_runs_whole_when_nobody_writes(_virtual_time):
    gpu = Gpu(_virtual_time)
    sched = _scheduler(_virtual_time, gpu)
    slot = _submit(sched, "alone", 10_300)
    while slot.first_token_s is None:
        assert sched.step()
    assert [tokens for _, tokens in gpu.chunks] == [4096, 4096, 10_300 - 8192]
    assert len(gpu.runs) == 3


def test_cancelling_a_reader_mid_chunk_drops_the_chunk(_virtual_time):
    gpu = Gpu(_virtual_time)
    sched = _scheduler(_virtual_time, gpu)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    slot = _submit(sched, "new", 12_000)
    while not sched._reads_in_flight:
        assert sched.step()
    sched.cancel("new")
    sched.step()
    assert slot.phase == RequestPhase.CANCELLED and not sched._reads_in_flight
    other = _submit(sched, "other", 3000)
    while other.first_token_s is None:
        assert sched.step()


@pytest.mark.parametrize(
    "chip, cores, tokens_per_s",
    [("Apple M1 Max", 32, 420.0), ("Apple M4 Pro", 20, 700.0), ("Apple M5 Max", 40, 3700.0)],
)
def test_a_slower_mac_reads_narrower_chunks_not_longer_pauses(_virtual_time, chip, cores, tokens_per_s):
    clock = _virtual_time
    gpu = Gpu(clock, tokens_per_s=tokens_per_s, m5="M5" in chip)
    sched = _scheduler(clock, gpu, chip=chip, cores=cores, width=1024 if "M1" in chip else 2048)
    writer = _submit(sched, "w", 256)
    while writer.tokens_generated < 10:
        assert sched.step()
    newcomer = _submit(sched, "new", 6_000)
    while newcomer.first_token_s is None:
        assert sched.step()
    settled = [s for name, s in gpu.runs if name == "new"][4:]
    assert max(settled) <= 0.100


def test_a_paused_read_keeps_its_scopes_to_itself():
    phase = contextvars.ContextVar("phase", default="none")
    closed = []

    def steps():
        token = phase.set("reading")
        try:
            yield
            assert phase.get() == "reading"
            yield
        finally:
            phase.reset(token)
            closed.append(True)

    read = PausedRead(steps())
    assert read.step() == (False, None)
    assert phase.get() == "none"
    phase.set("writing")
    assert read.step() == (False, None)
    read.close()
    assert closed == [True] and phase.get() == "writing"


def test_a_solo_prompt_gives_its_pauses_away_and_does_not_count_them(_virtual_time):
    clock, turns = _virtual_time, []

    def turn(seconds):
        turns.append(seconds)
        clock.advance(0.020)

    slices = LayerSlices(lambda: 0.050, LayerCosts(1e-6), turn=turn)

    def forward():
        current_slices().begin(2048, [1.0] * 40)
        for index in range(40):
            clock.advance(0.015)
            if current_slices().ends_at(index):
                yield from current_slices().pause()
        return "logits"

    with sliced_by(slices):
        assert run_to_end(forward()) == "logits"
    assert 13 <= len(turns) <= 15 and max(turns) <= 0.050
    assert slices.take_given_s() == pytest.approx(0.020 * len(turns))
    assert slices.take_given_s() == 0.0


def _solo_reads(clock: Clock, gpu: Gpu, tokens: int, newcomers: dict[str, tuple[float, int]]):
    """The first agent reads ``tokens`` outside the scheduler, as the server's solo lane does, and nobody writes yet.

    ``newcomers`` arrive in the group: name -> (seconds after the start, prompt tokens).
    Returns when the solo prompt was read and how long each newcomer waited for its first token.
    """
    from mtplx.server.openai import _maybe_yield_serial_to_v3_step

    layer_slices.time.perf_counter = clock
    sched = _scheduler(clock, gpu)
    group = SimpleNamespace(scheduler=sched, pump_step=sched.step, owner_work_pending=sched.has_pending_work)
    server = SimpleNamespace(v3_scheduler=group, model_scheduler=None, runtime=None)
    solo = SimpleNamespace(request_id="solo", prompt_tokens_done=0, prompt_len=tokens)
    started, arrived = clock(), {}

    def unread() -> int:
        return tokens - solo.prompt_tokens_done

    def turn(seconds: float) -> None:
        for name, (at, length) in newcomers.items():
            if name not in arrived and clock() - started >= at:
                arrived[name] = (_submit(sched, name, length), started + at)
        _maybe_yield_serial_to_v3_step(server, prefill_elapsed_s=seconds, prefill_remaining=unread())

    slices = LayerSlices(lambda: sched.read_budget_s(unread()), sched.read_costs, turn=turn)
    while unread():
        width = min(unread(), sched.peer_prefill_limit() or 4096)
        before = clock()
        with sliced_by(slices):
            run_to_end(gpu._forward(solo, width))
        solo.prompt_tokens_done += width
        turn(clock() - before - slices.take_given_s())
    read_s = clock() - started
    while any(slot.first_token_s is None for slot, _ in arrived.values()):
        assert sched.step()
    return read_s, {name: slot.first_token_s - at for name, (slot, at) in arrived.items()}


@pytest.mark.parametrize("tokens", [300, 3_000, 12_000])
def test_a_shorter_prompt_overtakes_the_first_agents_long_one(_virtual_time, tokens):
    hot = {"tokens_per_s": 2600.0}
    alone, chunk = _alone_s(tokens, **hot), _alone_s(4096, **hot)
    clock = _virtual_time
    undisturbed, _ = _solo_reads(clock, Gpu(clock, **hot), 60_000, {})
    read_s, waits = _solo_reads(clock, Gpu(clock, **hot), 60_000, {"new": (1.0, tokens)})
    # It waits for the chunk in flight, then it reads almost as if alone.
    assert waits["new"] <= chunk + 1.25 * alone + 0.1
    # The first agent loses that reading and then has a writer beside it.
    assert read_s <= 1.7 * undisturbed + 1.25 * alone


def test_a_longer_prompt_waits_its_turn_behind_the_first_agent(_virtual_time):
    """Equal shares as before: the first agent never stops for one that has more left to read than itself."""
    clock = _virtual_time
    sched = _scheduler(clock, Gpu(clock))
    _submit(sched, "long", 30_000)
    assert sched.read_budget_s(20_000) == 0.0
    sched.step()  # let in, and its first chunk read
    assert sched.read_budget_s(20_000) == 0.0
    assert sched.read_budget_s(40_000) > 0.0
