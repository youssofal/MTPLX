"""Regression checks for model preparation at launch."""

import select
import subprocess


def test_heartbeat_stops_before_next_tick(monkeypatch):
    from mtplx.ui.progress import ModelLoadProgress

    popen = subprocess.Popen

    def capture(*args, **kwargs):
        kwargs["stdout"] = subprocess.PIPE
        return popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", capture)
    with ModelLoadProgress("Testing", interval_s=1.5) as progress:
        proc = progress._heartbeat_proc
        assert proc is not None and select.select([proc.stdout], [], [], 5)[0]
        assert "elapsed" in proc.stdout.readline()
    assert proc.returncode == 0  # A sleeping helper used to require SIGKILL.


def test_lut4_reference_reuse_requires_identical_live_outputs(monkeypatch, tmp_path):
    import mlx.core as mx
    from mtplx.kernels import moe_grouped_verify as grouped
    from mtplx.kernels.first_use import ProofCache

    calls = []

    def reference(block, x, hyper, inject):
        calls.append(block)
        return x

    monkeypatch.setattr(grouped, "_lut4_block_reference", reference)
    with mx.stream(mx.cpu):
        x = mx.ones((1, 4, 8), dtype=mx.bfloat16)

        def trial():
            cache = ProofCache({"model": "fixture"}, tmp_path)
            return grouped._lut4_check(1, x, None, None, cache, (1, 4))

        assert trial()("grouped", x) is None
        assert trial()("grouped", x) is None
        # Only the selected elements belong to the proof, even for a strided view.
        strided = mx.stack([x, -x], axis=-1)[..., 0]
        assert not memoryview(strided).c_contiguous
        assert trial()("grouped", strided) is None
        assert len(calls) == 1
        assert trial()("staged_nax", x) is None
        assert len(calls) == 2
        assert trial()("grouped", -x) is not None
        assert trial()("grouped", -x) is not None
        assert len(calls) == 4

        with monkeypatch.context() as probe:
            probe.setattr(grouped, "_lut4_block_reference", lambda *_: x * float("nan"))
            assert trial()("grouped", x * 2) is not None
        assert trial()("grouped", x * 2) is not None
        assert len(calls) == 5
