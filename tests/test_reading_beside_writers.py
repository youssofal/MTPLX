"""Reading a prompt while others write: the writers never stutter and the newcomer starts soon.

The founder's limits: while somebody reads, a writing stream's 95th percentile gap stays at or
under 80 ms and no gap reaches 250 ms. The newcomer's first token comes within 1.7 times of
reading alone. CPU only: the GPU's time is a virtual clock, the scheduler is the real one.
"""

from __future__ import annotations

import contextvars
from types import SimpleNamespace

import pytest

from mtplx.batching import layer_slices
from mtplx.batching.layer_slices import LayerSlices, PausedRead, current_slices, run_to_end, sliced_by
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

LAYERS = 40
KINDS = ["gdn", "gdn", "gdn", "qsa"] * 10


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class Gpu:
    """The server's driver with time as the only effect: prompts pause between layers."""

    prompt_layers = LAYERS

    def __init__(self, clock: Clock, *, tokens_per_s: float = 3700.0, fixed_s: float = 0.045) -> None:
        self.clock = clock
        self.tokens_per_s, self.fixed_s = tokens_per_s, fixed_s
        self.solo_writing = False
        self.reads: dict[int, PausedRead] = {}
        self.slices: dict[int, LayerSlices] = {}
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

    def layer_s(self, tokens: int) -> float:
        return (self.fixed_s + tokens / self.tokens_per_s) / LAYERS

    def _forward(self, slot, tokens):
        slices = current_slices()
        slices.begin(tokens, KINDS)
        for index, kind in enumerate(KINDS):
            self.clock.advance(self.layer_s(tokens) * (1.6 if kind == "qsa" else 0.8))
            if slices.ends_at(index):
                slices.close()
                yield
                slices.reopen()
        self.chunks.append((slot.request_id, tokens))
        done = slot.prompt_tokens_done + tokens >= slot.prompt_len
        return V3PrefillStepResult(tokens_consumed=tokens, done_prefill=done, first_token_emitted=done)

    def prefill_chunk(self, slot, *, token_budget, context):
        read = self.reads.pop(slot.slot_id, None)
        if read is None:
            slices = self.slices.setdefault(slot.slot_id, LayerSlices(context.read_budget_s))

            def steps():
                with sliced_by(slices):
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


def _submit(sched, name: str, tokens: int, out: int = 100_000):
    return sched.submit(V3RequestSpec(request_id=name, prompt_ids=[7] * tokens, max_tokens=out))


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


def _assert_smooth(gaps: list[float]) -> None:
    assert gaps
    assert gaps[int(0.95 * (len(gaps) - 1))] <= 0.080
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


@pytest.mark.parametrize("writers", [1, 3])
@pytest.mark.parametrize("tokens", [12_000, 60_000])
def test_a_group_of_writers_stays_smooth_while_one_reads(_virtual_time, writers, tokens):
    alone = _alone_s(tokens)
    clock = layer_slices.time.perf_counter = _virtual_time
    gpu = Gpu(clock)
    sched = _scheduler(clock, gpu)
    group = [_submit(sched, f"w{i}", 512) for i in range(writers)]
    while any(s.tokens_generated < 40 for s in group):
        assert sched.step()
    newcomer = _submit(sched, "new", tokens)
    arrived = clock()
    while newcomer.first_token_s is None:
        assert sched.step()
    for name in ("w0", f"w{writers - 1}"):
        _assert_smooth(_gaps(gpu.round_ends[name], arrived, newcomer.first_token_s))
    assert newcomer.first_token_s - arrived <= 1.7 * alone


def test_many_writers_leave_the_reader_a_fixed_share(_virtual_time):
    clock = _virtual_time
    gpu = Gpu(clock)
    gpu.round_s = lambda writers: 0.100
    sched = _scheduler(clock, gpu)
    group = [_submit(sched, f"w{i}", 256) for i in range(8)]
    while any(s.tokens_generated < 6 for s in group):
        assert sched.step()
    newcomer = _submit(sched, "new", 12_000)
    while newcomer.first_token_s is None:
        assert sched.step()
    runs = [s for name, s in gpu.runs if name == "new"]
    assert 0.050 <= sorted(runs)[len(runs) // 2] <= 0.080
    assert max(runs) < 0.150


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
    slot = _submit(sched, "alone", 10_000)
    while slot.first_token_s is None:
        assert sched.step()
    assert [tokens for _, tokens in gpu.chunks] == [4096, 4096, 10_000 - 8192]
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
    gpu = Gpu(clock, tokens_per_s=tokens_per_s)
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

    slices = LayerSlices(lambda: 0.050, turn=turn)

    def forward():
        current_slices().begin(2048, KINDS)
        for index in range(LAYERS):
            clock.advance(0.015)
            if current_slices().ends_at(index):
                current_slices().close()
                yield
                current_slices().reopen()
        return "logits"

    with sliced_by(slices):
        assert run_to_end(forward()) == "logits"
    assert 13 <= len(turns) <= 15 and max(turns) <= 0.050
    assert slices.take_given_s() == pytest.approx(0.020 * len(turns))
    assert slices.take_given_s() == 0.0
