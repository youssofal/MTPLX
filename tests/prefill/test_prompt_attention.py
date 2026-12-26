"""A prompt's masked attention on a Mac without tensor units (mtplx/kernels/prompt_attention.py).

Every bit is the library's for the heads of the 35B and Flash-Next, for rows that see everything, chosen blocks or only
themselves, and for histories that end anywhere: the library adds what is left after its steps of 16 keys first.  On a Mac with tensor units start the process as an older one:

    MLX_METAL_GPU_ARCH=applegpu_g13s MTPLX_FORCE_GPU_FAMILY_FALLBACK=1 python -m pytest tests/prefill/test_prompt_attention.py
"""

from __future__ import annotations

import shutil
import subprocess

import mlx.core as mx
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import launch_cuts, prefill_moe_tiles, prompt_attention, prompt_rows
from mtplx.models import qwen4_exp

older_mac = pytest.mark.skipif(
    nax_detect.nax_available() or not launch_cuts.on_gpu(),
    reason="serves only a GPU without tensor units (start the process with the rehearsal switch)",
)


@pytest.fixture(autouse=True)
def _as_found(monkeypatch):
    for name in ("CUTS", "_PROBES", "_REPLAY_MARKERS", "_VERDICT", "_DECLINED", "_AT_INSTALL", "_ENGAGED"):
        monkeypatch.setattr(launch_cuts, name, type(getattr(launch_cuts, name))(getattr(launch_cuts, name)))
    monkeypatch.setattr(prompt_attention, "_PROVEN", {})
    launch_cuts.CUTS.pop(prompt_attention.CUT, None)  # as in a process that has read no prompt yet


def _drawn(heads: int, rows: int, keys: int, dtype: mx.Dtype, shared: int = 2):
    a, b, c = mx.random.split(mx.random.key(rows + keys), 3)
    draw = lambda count, length, key: mx.random.normal((1, count, length, 256), key=key).astype(dtype)  # noqa: E731
    return draw(heads, rows, a), draw(shared, keys, b), draw(shared, keys, c)


def _masks(rows: int, keys: int) -> dict[str, mx.array]:
    """What a row may see: all of the past, 4-key blocks its neighbours mostly share and a tail, or itself alone."""

    at, now = mx.arange(keys)[None], mx.arange(rows)[:, None] + keys - rows
    past = at <= now
    liked = mx.random.uniform(shape=(-(-rows // 32), -(-keys // 4)), key=mx.random.key(1))
    own = mx.random.uniform(shape=(rows, -(-keys // 4)), key=mx.random.key(2))
    chosen = mx.repeat(0.7 * mx.repeat(liked, 32, axis=0)[:rows] + 0.3 * own > 0.75, 4, axis=1)[:, :keys]
    return {"all of the past": past, "chosen blocks": (chosen | (at > now - 5)) & past, "itself": at == now}


@older_mac
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("heads", [16, 24], ids=["35B", "flash_next"])
@pytest.mark.parametrize("rows, keys", [(2048, 2048), (512, 5000), (300, 4100), (77, 4099), (64, 9216), (33, 65)])
def test_every_bit_is_the_library_s(heads, rows, keys, dtype):
    q, k, v = _drawn(heads, rows, keys, dtype)
    for name, mask in _masks(rows, keys).items():
        mask = mask[None, None]
        assert prompt_attention.fits(q, k, v, mask)
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
        assert launch_cuts.bits_equal(prompt_attention.attend(q, k, v, scale=0.0625, mask=mask), want), name


@older_mac
def test_a_bank_with_room_to_grow_is_read_right():
    """The keys and values of a chat are the front of a longer bank, so their rows are not next to each other."""

    q, k, v = _drawn(16, 64, 1024, mx.float16)
    k, v = k[:, :, :700], v[:, :, :700]
    mask = _masks(64, 700)["chosen blocks"][None, None]
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    assert launch_cuts.bits_equal(prompt_attention.attend(q, k, v, scale=0.0625, mask=mask), want)


@older_mac
def test_only_a_prompt_takes_it_and_only_when_proven(monkeypatch):
    q, k, v = _drawn(16, 256, 900, mx.float16)
    mask = _masks(256, 900)["chosen blocks"][None, None]
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    calls, real = [], prompt_attention.attend
    monkeypatch.setattr(prompt_attention, "attend", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    read = lambda: qwen4_exp._prefill_dense_slice(q, k, v, scale=0.0625, mask=mask)  # noqa: E731
    assert launch_cuts.bits_equal(read(), want) and not calls
    with attention_phase("prefill"):
        assert launch_cuts.bits_equal(read(), want) and len(calls) == 2  # the proof and the prompt
        monkeypatch.setattr(prompt_attention, "_PROVEN", {})
        monkeypatch.setattr(prompt_attention, "attend", lambda *a, **kw: calls.append(1) or real(*a, **kw) * 2)
        assert launch_cuts.bits_equal(read(), want) and len(calls) == 3  # the proof fails, the library reads the prompt
    assert "other bits than the library" in launch_cuts.refused()[prompt_attention.CUT][0]


def test_what_it_leaves_to_the_library():
    q, k, v = _drawn(16, 64, 128, mx.float16)
    mask = mx.ones((1, 1, 64, 128), dtype=mx.bool_)
    assert prompt_attention.fits(q, k, v, mask)
    assert not prompt_attention.fits(q, k, v, None) and not prompt_attention.fits(q, k, v, "causal")
    assert not prompt_attention.fits(q, k, v, mask.astype(mx.float16))  # a mask that is added
    assert not prompt_attention.fits(q[:, :, :8], k, v, mask[:, :, :8])  # a check of a few rows
    assert not prompt_attention.fits(q[..., :128], k[..., :128], v[..., :128], mask)  # a head the library has a kernel for


@pytest.mark.skipif(not nax_detect.nax_available(), reason="needs tensor units")
def test_a_mac_with_tensor_units_keeps_its_own_way():
    q, k, v = _drawn(16, 64, 128, mx.bfloat16)
    mask = mx.ones((1, 1, 64, 128), dtype=mx.bool_)
    assert prompt_attention.fits(q, k, v, mask) and prompt_attention.prompt(q, k, v, scale=0.0625, mask=mask) is None
    assert not prompt_attention._PROVEN


ARGUMENTS = {
    "_LIT": "const device bool* mask, const constant int* mask_shape, device ushort* tiles, device int* count",
    "_SCORES": "const device T_* q, const constant int* q_shape, const device T_* k, const constant int* k_shape, "
    "const device bool* mask, const device ushort* tiles, const device int* count, device T_* plane",
    "_VALUES": "const device T_* p, const constant int* p_shape, const device T_* v, const device ushort* tiles, "
    "const device int* count, device T_* y",
}


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Apple's Metal compiler")
@pytest.mark.parametrize("name", ARGUMENTS)
@pytest.mark.parametrize("real", ["half", "bfloat"])
def test_macos_14_can_build_it(name, real):
    arguments = ", ".join(f"{one} [[buffer({at})]]" for at, one in enumerate(ARGUMENTS[name].split(", ")))
    source = f"""{prefill_moe_tiles._mlx_preamble_text()}
{prompt_rows.header()}
using T_ = {real};
constant constexpr int DIM = 256, REPEAT = 8, F = 8;
[[kernel]] void check({arguments},
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{
{getattr(prompt_attention, name)}
}}
"""
    build = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-w", "-x", "metal", "-c", "-", "-o", "/dev/null"],
        input=source.encode(), capture_output=True, check=False,
    )
    assert build.returncode == 0, build.stderr.decode()[:2000]
