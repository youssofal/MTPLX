"""The counter sampler on a busy GPU: one seed, position and draw must always give one token.

Its softmax and min-p kernels reduce twice in one shared scratch array. Until a barrier was put
between the two, a group of threads that ran late read thread 0's partial sum where the row's maximum
had been, and its tokens got several hundred times their probability: one odd token, once in a while,
with the right random number. ``test_late_threads_read_the_maximum`` makes threads late on purpose
and needs no luck.

The stress run is slow, so it only runs when asked for the number of seconds to spend:

    MTPLX_RUN_SAMPLER_STRESS=120 pytest tests/test_counter_sampler_busy_gpu.py

or on its own, which also runs the kernels without the barrier and writes its counts as it goes:

    python tests/test_counter_sampler_busy_gpu.py --seconds 120 --out counts.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import numpy as np
import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mtplx import fast_sampling as fs
from mtplx.sampling import SamplerConfig

CONFIGS = {
    "all controls": SamplerConfig(
        temperature=0.9, top_p=0.95, top_k=32, min_p=0.02, repetition_penalty=1.18,
        presence_penalty=0.35, frequency_penalty=0.25, logit_bias=((5, 1.25), (17, -2.0)),
    ),
    "top-k 20, top-p 0.95": SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
    "temperature only": SamplerConfig(temperature=1.0, top_p=1.0, top_k=0),
}

BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
# The two kernels, the line after which slot 0 is free to be written again, and their factories.
KERNELS = {
    "softmax": ("const uint rbad = s_bad[0];\n", "const float rmax = s_buf[0];", "_v3_row_softmax_kernel"),
    "min-p": ("const float pmax = s_buf[0];\n", "const float pmax = s_buf[0];", "_v3_row_min_p_renorm_kernel"),
}
# The threads named here wait before they read slot 0.
LATE = """
        if (LATE_THREADS) {
            for (uint k = 0u; k < 4000u; ++k) {
                atomic_fetch_add_explicit(&s_wait, k ^ tid, memory_order_relaxed);
            }
        }
"""


def _kernel(which: str, *, barrier: bool, late: str = "") -> Any:
    """The shipped kernel text, with or without its barrier; ``late`` says in Metal which threads run late."""
    after, read, factory = KERNELS[which]
    made: dict[str, Any] = {}
    real = mx.fast.metal_kernel
    mx.fast.metal_kernel = lambda **text: made.update(text)
    try:
        getattr(fs, factory).__wrapped__()
    finally:
        mx.fast.metal_kernel = real
    head, tail = made["source"].split(after)
    comment, rest = tail.split(BARRIER, 1)
    assert "Slot 0 takes a sum next" in comment and comment.count("\n") == 1, "the barrier has moved"
    if not barrier:
        made["source"] = head + after + rest
    if late:
        wait = LATE.replace("LATE_THREADS", late)
        made["source"] = "        threadgroup atomic_uint s_wait;\n" + made["source"].replace(read, wait + "        " + read)
        made["name"] += "_late"
    made["name"] += "" if barrier else "_no_barrier"
    return real(**made)


def _softmax(kernel: Any, logits: mx.array, inverse_temperature: float) -> mx.array:
    rows, vocab = logits.shape
    return kernel(
        inputs=[logits, mx.array([inverse_temperature], dtype=mx.float32), mx.array([vocab], dtype=mx.uint32)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, vocab), (rows,), (rows,), (rows,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.uint32],
    )[0]


def _min_p(kernel: Any, probs: mx.array, min_p: float) -> mx.array:
    rows, vocab = probs.shape
    return kernel(
        inputs=[probs, mx.array([min_p], dtype=mx.float32), mx.array([vocab], dtype=mx.uint32)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, vocab), (rows,)], output_dtypes=[mx.float32, mx.uint32],
    )[0]


def _late_rows_wrong(which: str, *, barrier: bool, rows: int = 64, vocab: int = 193) -> int:
    logits = np.random.default_rng(3).normal(size=(rows, vocab)).astype(np.float32) * 2.0
    right = np.exp((logits - logits.max(-1, keepdims=True)).astype(np.float64) / 0.9)
    right /= right.sum(-1, keepdims=True)
    if which == "softmax":
        got = np.array(_softmax(_kernel(which, barrier=barrier, late="tid >= 32u"), mx.array(logits), 1.0 / 0.9))
    else:
        got = np.array(_min_p(_kernel(which, barrier=barrier, late="tid >= 32u"), mx.array(right.astype(np.float32)), 0.05))
        right = np.where(right >= 0.05 * right.max(-1, keepdims=True), right, 0.0)
        right /= right.sum(-1, keepdims=True)
    return int((np.abs(got - right).max(-1) > 1e-5).sum())


def _reported_draw(kernel: Any) -> int:
    """The draw that went wrong on 23 December 2026, with this softmax kernel. The right token is 3; it gave 48."""
    row = np.random.default_rng(2026).normal(size=(193,)).astype(np.float32) * 2.0
    row[[11, 73]] = 4.25
    mask = np.arange(193) % 3 == 0
    mask[[5, 11, 17, 73]] = True
    shipped = fs._v3_row_softmax_kernel
    fs._v3_row_softmax_kernel = lambda: kernel  # type: ignore[assignment]
    try:
        return int(fs.sample_from_logits_counter_gpu(
            mx.array(row[None]), CONFIGS["all controls"], seeds=7777777, positions=142, draws=3,
            grammar_bitmask=fs.pack_grammar_bitmask(mask[None]), seen_token_ids=[[5, 11, 17, 73, 100]],
            completion_token_counts=[{5: 2, 11: 1, 73: 3}],
        ).item())
    finally:
        fs._v3_row_softmax_kernel = shipped  # type: ignore[assignment]


def _reported_draws() -> dict[str, dict[str, int]]:
    """That draw with one group of 32 threads late at a time (192 is the last column, so group 6 is the last)."""
    return {
        name: {f"group {g} late": _reported_draw(_kernel("softmax", barrier=barrier, late=f"(tid >> 5u) == {g}u"))
               for g in range(1, 7)}
        for name, barrier in (("without barrier", False), ("with barrier", True))
    }


def _needs_gpu() -> None:
    if not mx.metal.is_available() or not fs._on_metal_gpu():
        pytest.skip("needs a Metal GPU")


@pytest.mark.gpu
def test_the_reported_wrong_token_needs_one_late_group():
    _needs_gpu()
    late = "(tid >> 5u) == 3u"
    assert _reported_draw(_kernel("softmax", barrier=False, late=late)) == 48
    assert _reported_draw(_kernel("softmax", barrier=True, late=late)) == 3


@pytest.mark.gpu
@pytest.mark.parametrize("which", KERNELS)
def test_late_threads_read_the_maximum(which: str):
    _needs_gpu()
    assert _late_rows_wrong(which, barrier=False) > 0, "the late threads were not late: this test proves nothing"
    assert _late_rows_wrong(which, barrier=True) == 0


# ------------------------------------------------------------------ the stress run

# Batch, width, vocabulary: the shapes of test_gpu_sampler_batch_and_round_shape_invariance, which drew
# one wrong token on a busy GPU, their neighbours, many rows at once, and a real vocabulary.
SHAPES = [
    *[(b, w, 193) for b in (1, 3, 8) for w in (1, 4, 8)],
    (2, 2, 193), (7, 1, 193), (4, 16, 193), (3, 4, 4096), (512, 4, 193), (4, 2, 151936),
]
MARGIN = 2e-5  # a random number this close to a step of the running sum may round either way


class Case(NamedTuple):
    name: str
    config: SamplerConfig
    logits: np.ndarray
    mask: np.ndarray | None
    seen: list[list[int]] | None
    counts: list[dict[int, int]] | None
    seeds: np.ndarray
    positions: np.ndarray
    draws: np.ndarray
    probs: np.ndarray
    uniforms: np.ndarray
    tokens: np.ndarray
    sure: np.ndarray


def _shape(case: Any) -> tuple[mx.array, mx.array]:
    return fs.shape_target_probs_gpu(
        mx.array(case.logits), case.config,
        grammar_bitmask=None if case.mask is None else fs.pack_grammar_bitmask(case.mask),
        seen_token_ids=case.seen, completion_token_counts=case.counts,
    )


def make_cases(seed: int = 2026) -> list[Case]:
    """Inputs with their right answer, worked out with nothing else on the GPU and drawn in NumPy."""
    rng = np.random.default_rng(seed)
    cases = []
    for config_name, config in CONFIGS.items():
        for batch, width, vocab in SHAPES:
            rows, prefix = batch * width, (batch, width)
            controls = config_name == "all controls"
            if controls and rows > 64:
                continue  # the penalties walk the rows in Python
            logits = rng.normal(size=(*prefix, vocab)).astype(np.float32) * 2.0
            draft = Case(
                f"{config_name}, {batch}x{width}, vocabulary {vocab}", config, logits,
                rng.random((*prefix, vocab)) < 0.6 if controls else None,
                [rng.integers(0, vocab, 5).tolist() for _ in range(rows)] if controls else None,
                [{int(t): int(rng.integers(1, 4)) for t in rng.integers(0, vocab, 3)} for _ in range(rows)]
                if controls else None,
                rng.integers(1, 2**62, size=prefix, dtype=np.uint64),
                rng.integers(1, 100_000, size=prefix, dtype=np.uint64),
                rng.integers(0, 16, size=prefix, dtype=np.uint32),
                *[np.zeros(0)] * 4,
            )
            probs = np.array(_shape(draft)[0])
            raw = fs.philox_u32x4_np(draft.seeds, draft.positions, draft.draws)[..., 0]
            uniforms = (raw >> np.uint32(8)).astype(np.float64) / 16777216.0
            cdf = np.cumsum(probs, axis=-1, dtype=np.float64)
            steps = np.where(probs > 0, np.abs(cdf - uniforms[..., None]), np.inf)
            cases.append(draft._replace(
                probs=probs, uniforms=uniforms,
                tokens=np.argmax((probs > 0) & (cdf > uniforms[..., None]), axis=-1),
                sure=(steps.min(axis=-1) > MARGIN) & (uniforms < cdf[..., -1] - MARGIN),
            ))
    return cases


class Tally:
    """Counts draws and shaped rows, and keeps the first wrong ones in full."""

    def __init__(self, folder: Path | None, label: str) -> None:
        self.folder, self.label, self.lock = folder, label, threading.Lock()
        self.count = dict(calls=0, tokens=0, wrong_tokens=0, rows_shaped=0, wrong_rows=0)
        self.first: list[dict[str, Any]] = []

    def check(self, case: Case, where: str) -> None:
        """The failing test's comparison: shape the rows once by themselves and once inside the sampler."""
        probs, support = _shape(case)
        tokens = fs.sample_from_logits_counter_gpu(
            mx.array(case.logits), case.config,
            seeds=mx.array(case.seeds, dtype=mx.uint64), positions=mx.array(case.positions, dtype=mx.uint64),
            draws=mx.array(case.draws, dtype=mx.uint32),
            grammar_bitmask=None if case.mask is None else fs.pack_grammar_bitmask(case.mask),
            seen_token_ids=case.seen, completion_token_counts=case.counts,
        )
        mx.eval(probs, support, tokens)
        got, shaped = np.array(tokens), np.array(probs)
        bad = (got != case.tokens) & case.sure
        bad_rows = (np.abs(shaped - case.probs) > 1e-3 * case.probs + 1e-7).any(axis=-1)
        with self.lock:
            for key, more in zip(self.count, (1, case.sure.sum(), bad.sum(), bad.size, bad_rows.sum())):
                self.count[key] += int(more)
            number = len(self.first)
            if not (bad.any() or bad_rows.any()) or number >= 12:
                return
            self.first.append({
                "case": case.name, "where": where, "at": time.strftime("%H:%M:%SZ", time.gmtime()),
                "rows with a wrong token": np.argwhere(bad).tolist()[:8], "got": got[bad].tolist()[:8],
                "want": case.tokens[bad].tolist()[:8], "rows shaped wrong": np.argwhere(bad_rows).tolist()[:8],
                "late groups": [
                    _groups_with_too_much(shaped[tuple(r)], case.probs[tuple(r)]) for r in np.argwhere(bad_rows)[:8]
                ],
            })
        if self.folder is not None:
            np.savez_compressed(
                self.folder / f"wrong-{self.label}-{number}.npz", logits=case.logits, seeds=case.seeds,
                positions=case.positions, draws=case.draws, want=case.tokens, got=got, want_probs=case.probs,
                got_probs=shaped, want_uniforms=case.uniforms,
            )


def _products(stop: threading.Event, _: Any) -> None:
    """Two large matrix products in flight at all times."""
    a = mx.random.normal((2048, 2048)).astype(mx.float16) / 2048.0
    ahead = [a, a]
    while not stop.is_set():
        ahead.append(ahead[-1] @ a + a)
        mx.async_eval(ahead[-1])
        mx.eval(ahead.pop(0))


def _small_arrays(stop: threading.Event, _: Any) -> None:
    """Small arrays dropped while the GPU still works on them, and a cache flush now and then."""
    rng = np.random.default_rng(7)
    turn = 0
    while not stop.is_set():
        turn += 1
        noise = mx.array(rng.integers(0, 2**31, size=int(rng.integers(1, 32))).astype((np.uint64, np.uint32, np.float32)[turn % 3]))
        mx.async_eval(noise + noise, mx.full(noise.shape, 0xFFFFFFFF, dtype=mx.uint32))
        if turn % 64 == 0:
            mx.eval(noise * 3)
        if turn % 512 == 0:
            mx.clear_cache()


def _groups_with_too_much(got: np.ndarray, want: np.ndarray) -> list[int]:
    """Which of the eight groups of 32 threads gave their columns too much probability: the late ones."""
    return sorted({int(column) % 256 // 32 for column in np.flatnonzero(got > want * 1.5)})


def _softmax_rows(kernel: Any, shipped: Any, rows: int, vocab: int, seconds: float) -> dict[str, Any]:
    """Only the softmax kernel, as many rows as fit into the time, compared on the GPU."""
    logits = mx.random.normal((rows, vocab), key=mx.random.key(rows)) * 2.0
    want = _softmax(shipped, logits, 1.0)
    mx.eval(logits, want)
    done = wrong = 0
    late: list[list[int]] = []
    began = time.monotonic()
    while time.monotonic() - began < seconds:
        got = [_softmax(kernel, logits, 1.0) for _ in range(8)]
        off = mx.stack([(mx.abs(each - want) > 1e-3 * want + 1e-7).any(axis=-1) for each in got])
        mx.eval(off, *got)
        found = np.argwhere(np.array(off))
        wrong += len(found)
        done += 8 * rows
        for launch, row in found[: max(0, 12 - len(late))]:
            late.append(_groups_with_too_much(np.array(got[launch][int(row)]), np.array(want[int(row)])))
    return {"rows": done, "wrong_rows": wrong, "late groups of the first wrong rows": late}


def _same_bits(cases: list[Case], old: Any) -> str:
    """With nobody late, the kernel with the barrier must return the old kernel's bits."""
    same = total = 0
    for case in cases:
        logits = mx.array(case.logits.reshape(-1, case.logits.shape[-1]))
        new = _softmax(fs._v3_row_softmax_kernel(), logits, 1.0 / case.config.temperature)
        same += int((new == _softmax(old, logits, 1.0 / case.config.temperature)).all(axis=-1).sum().item())
        total += int(logits.shape[0])
    return f"{same} of {total} rows"


def stress(seconds: float, out: Path | None = None, without_barrier: bool = False) -> dict[str, Any]:
    cases = make_cases()
    same_bits = None
    folder = out.parent if out else None
    shipped = fs._v3_row_softmax_kernel, fs._v3_row_min_p_renorm_kernel
    arms: dict[str, tuple[Callable[[], Any], ...]] = {"with barrier": shipped}
    if without_barrier:
        old = [_kernel(which, barrier=False) for which in KERNELS]
        same_bits = _same_bits(cases, old[0])
        arms = {"without barrier": tuple((lambda k=k: k) for k in old), "with barrier": shipped}
    report: dict[str, Any] = {
        "same bits with and without the barrier, nobody late": same_bits, "mlx": mx.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cases": len(cases),
        "late threads, rows wrong of 64": {
            f"{which}, {'with' if barrier else 'without'} barrier": _late_rows_wrong(which, barrier=barrier)
            for which in KERNELS for barrier in (False, True)
        },
        "the reported draw, one group late": _reported_draws(),
        "phases": [],
    }

    def save() -> None:
        if out is not None:
            out.write_text(json.dumps(report, indent=1))

    def same_sampler(stop: threading.Event, tally: Tally) -> None:
        rng = np.random.default_rng(11)
        while not stop.is_set():
            tally.check(cases[rng.integers(len(cases))], "second thread")

    loads = [
        ("matrix products", (_products,), False, 0.2),
        ("products, the same sampler and small arrays", (_products, same_sampler, _small_arrays), False, 0.4),
        ("the same, with another process on the GPU", (_products, same_sampler, _small_arrays), True, 0.4),
    ]
    save()
    try:
        for name, others, process, share in loads:
            for arm, kernels in arms.items():
                fs._v3_row_softmax_kernel, fs._v3_row_min_p_renorm_kernel = kernels  # type: ignore[assignment]
                span = share * seconds / len(arms)
                tally = Tally(folder, f"{len(report['phases'])}")
                stop = threading.Event()
                threads = [threading.Thread(target=work, args=(stop, tally), daemon=True) for work in others]
                helper = subprocess.Popen([sys.executable, "-B", __file__, "--load", str(span)]) if process else None
                for thread in threads:
                    thread.start()
                rng = np.random.default_rng(5)
                began = time.monotonic()
                row: dict[str, Any] = {"load": name, "kernels": arm}
                try:
                    while time.monotonic() - began < 0.6 * span:
                        tally.check(cases[rng.integers(len(cases))], "main thread")
                    for rows, vocab in ((2048, 193), (16, 151936)):
                        row[f"softmax alone, {rows} rows of {vocab}"] = _softmax_rows(
                            kernels[0](), shipped[0](), rows, vocab, 0.2 * span
                        )
                finally:
                    stop.set()
                    for thread in threads:
                        thread.join(timeout=20)
                    if helper is not None:
                        helper.wait(timeout=30)
                report["phases"].append({
                    **row, "seconds": round(time.monotonic() - began, 1), **tally.count, "first wrong": tally.first,
                })
                save()
    finally:
        fs._v3_row_softmax_kernel, fs._v3_row_min_p_renorm_kernel = shipped  # type: ignore[assignment]
    for arm in arms:
        rows = [r for r in report["phases"] if r["kernels"] == arm]
        alone = [v for r in rows for v in r.values() if isinstance(v, dict)]
        report[arm] = {k: sum(r[k] for r in rows) for k in ("calls", "tokens", "wrong_tokens", "rows_shaped", "wrong_rows")}
        report[arm]["softmax alone"] = {k: sum(v[k] for v in alone) for k in ("rows", "wrong_rows")}
    save()
    return report


@pytest.mark.gpu
@pytest.mark.skipif(
    not os.environ.get("MTPLX_RUN_SAMPLER_STRESS"), reason="set MTPLX_RUN_SAMPLER_STRESS=<seconds> to run it"
)
def test_same_draw_same_token_on_a_busy_gpu():
    seen = stress(float(os.environ["MTPLX_RUN_SAMPLER_STRESS"]))["with barrier"]
    assert seen["tokens"] > 0
    assert (seen["wrong_tokens"], seen["wrong_rows"], seen["softmax alone"]["wrong_rows"]) == (0, 0, 0), json.dumps(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--load", type=float, help="only keep the GPU busy for this many seconds")
    options = parser.parse_args()
    if options.load:
        done = threading.Event()
        threading.Timer(options.load, done.set).start()
        _products(done, None)
    else:
        result = stress(options.seconds, options.out, without_barrier=True)
        print(json.dumps({k: v for k, v in result.items() if k != "phases"}, indent=1))
