"""Where Mistral's own download lies on this Mac, for the tests that read its real files.

Most Macs do not have it: such a test then skips, or works on a small copy it builds itself.
"""
from pathlib import Path

import pytest
from huggingface_hub.constants import HF_HUB_CACHE


def _snapshot(repo: str, revision: str) -> Path:
    name = f"models--{repo.replace('/', '--')}/snapshots/{revision}"
    places = (Path(HF_HUB_CACHE) / name, Path.home() / "Models/hf/hub" / name)
    return next((place for place in places if place.is_dir()), places[0])


NANO = _snapshot("mistralai/NemoChonk-Nano-95B-A7B-Preview", "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07")
DFLASH2 = _snapshot("TensorFold/NemoChonk-Nano-95B-A7B-DFlash2", "58774b4a72a121a0ed1dfdb33de1504649b11a3f")
needs_nano = pytest.mark.skipif(not NANO.is_dir(), reason="Mistral's own download is not on this Mac")
