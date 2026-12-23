"""Long prompts on M1 to M3: a pass stays narrow enough for macOS's interactive GPU limit (#422)."""

import pytest

from mtplx import generation


@pytest.fixture
def gpu(monkeypatch):
    def set_gpu(generation_number, cores):
        monkeypatch.setattr(generation, "_prefill_watchdog_gpu_gen", lambda: generation_number)
        monkeypatch.setattr("mtplx.kernels.nax_q8_matmul.gpu_core_count", lambda: cores)

    # What the sustained profile stamps: the width that used to win over the hardware's limit.
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "2048")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_REPAGE", "2048")
    monkeypatch.delenv("MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT", raising=False)
    return set_gpu


@pytest.mark.parametrize("gen, cores, widths", [
    (14, 76, (2048, 1024, 512, 256)),  # M2 Ultra: the contributor's four passing prompts
    (13, 32, (2048, 512, 256, 128)),   # M1 Max
    (14, 38, (2048, 512, 256, 128)),   # M2 Max
    (14, 19, (2048, 256, 128, 128)),   # M2 Pro
    (14, 0, (2048, 256, 128, 128)),    # core count unknown: the smallest passes
])
def test_m1_and_m2_step_down_with_context_and_cores(gpu, gen, cores, widths):
    gpu(gen, cores)
    assert tuple(generation._prefill_chunk_size(n) for n in (29_300, 65_536, 126_345, 253_814)) == widths


@pytest.mark.parametrize("gen", [16, 17, 0])
def test_newer_gpus_keep_the_profile_width(gpu, gen, monkeypatch):
    gpu(gen, 40)
    monkeypatch.setattr(generation, "_auto_default_prefill_chunk_size", lambda *_: pytest.fail("no limit applies here"))
    assert [generation._prefill_chunk_size(n) for n in (1_000, 126_345, 253_814)] == [2048] * 3


def test_an_explicit_width_still_wins(gpu, monkeypatch):
    gpu(14, 38)
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "1536")
    assert generation._prefill_chunk_size(253_814) == 1536
