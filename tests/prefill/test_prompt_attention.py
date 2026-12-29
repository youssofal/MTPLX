"""A prompt's masked attention on a Mac without tensor units (mtplx/kernels/prompt_attention.py).

Every bit is the library's for the heads of the 35B and Flash-Next, for rows that see everything, chosen blocks or only
themselves, and for histories that end anywhere: the library adds what is left after its steps of 16 keys first.  On a Mac with tensor units start the process as an older one:

    MLX_METAL_GPU_ARCH=applegpu_g13s MTPLX_FORCE_GPU_FAMILY_FALLBACK=1 python -m pytest tests/prefill/test_prompt_attention.py
"""

from __future__ import annotations

import shutil
import subprocess
from functools import partial
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import nax_detect, runtime
from mtplx.attention_context import attention_phase
from mtplx.kernels import launch_cuts, prefill_dense_rows, prefill_moe_tiles, prompt_attention, prompt_rows, prompt_seen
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
@pytest.mark.parametrize("block", [4, 8])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("heads", [16, 24], ids=["35B", "flash_next"])
@pytest.mark.parametrize(
    "rows, keys", [(2048, 2048), (512, 5000), (300, 4096), (77, 4097), (64, 9216), (33, 65), (40, 131), (32, 32771)]
)
def test_every_bit_is_the_library_s(heads, rows, keys, dtype, block):
    q, k, v = _drawn(heads, rows, keys, dtype)
    for name, mask in _masks(rows, keys).items():
        mask = mask[None, None]
        assert prompt_attention.fits(q, k, v, mask)
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
        assert launch_cuts.bits_equal(prompt_attention.attend(q, k, v, scale=0.0625, mask=mask, block=block), want), name


@older_mac
@pytest.mark.parametrize("heads", [16, 24], ids=["35B", "flash_next"])
@pytest.mark.parametrize("rows, keys, height", [(2048, 9216, 136), (1000, 5000, 64), (300, 4097, 72)])
def test_a_slice_of_its_rows_has_the_same_bits(monkeypatch, heads, rows, keys, height):
    """Over a long history a prompt's rows go in thin slices, so that both tables stay small."""

    monkeypatch.setenv(prefill_dense_rows._ENV, str(height))
    monkeypatch.setenv(prefill_dense_rows._ENV_MIN_MB, "0")
    q, k, v = _drawn(heads, rows, keys, mx.bfloat16)
    for name, mask in _masks(rows, keys).items():
        call = dict(scale=0.0625, mask=mask[None, None])
        assert prefill_dense_rows.applies(q, k, call["mask"])
        whole = prompt_attention.attend(q, k, v, **call)
        assert launch_cuts.bits_equal(prefill_dense_rows.sdpa(q, k, v, **call, inner=prompt_attention.attend), whole), name


@older_mac
def test_a_long_history_does_not_make_its_tables_larger(monkeypatch):
    """2,048 rows of the 35B over 24,576 keys: 3 GiB in 3.2.0's one call, half a GiB in slices of tables that are no wider
    than eight rows can see."""

    monkeypatch.delenv(prefill_dense_rows._ENV, raising=False)
    monkeypatch.setattr(prefill_dense_rows, "memory_left", lambda: 0)
    q, k, v = _drawn(16, 2048, 24576, mx.bfloat16)
    call = dict(scale=0.0625, mask=prompt_seen.chosen(2048, 24576, mx.random.key(3)))
    mx.eval(q, k, v, call["mask"])
    row = prompt_attention.table_bytes(16, 2, 24576, 513, mx.bfloat16) + 3 * 24576

    def peak(read) -> int:
        mx.synchronize()
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(read())
        mx.synchronize()
        return mx.get_peak_memory() - before

    whole = peak(lambda: prompt_attention.attend(q, k, v, **call))
    seen = partial(prompt_attention.attend, most_blocks=513)
    cut = peak(lambda: prefill_dense_rows.sdpa(q, k, v, **call, inner=seen, row_bytes=row))
    assert whole > 3 << 30 and cut < prefill_dense_rows.billed_rows(2048, row) * row + (1 << 27), (whole, cut)
    assert launch_cuts.bits_equal(prefill_dense_rows.sdpa(q, k, v, **call, inner=seen, row_bytes=row), prompt_attention.attend(q, k, v, **call))


@older_mac
@pytest.mark.parametrize("block", [4, 8])
@pytest.mark.parametrize("heads", [16, 24], ids=["35B", "flash_next"])
@pytest.mark.parametrize("rows, keys, most", [(2048, 9216, 65), (300, 20001, 513), (64, 65536, 513)])
def test_the_tables_are_as_wide_as_eight_rows_can_see(heads, rows, keys, most, block, monkeypatch):
    """3.2.0 kept both tables as wide as the history: 12.5 GiB for one piece at 100,000 tokens."""

    q, k, v = _drawn(heads, rows, keys, mx.bfloat16)
    mask = prompt_seen.chosen(rows, keys, mx.random.key(3), budget=most - 1)
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    find, score, chances, gather = prompt_attention._kernels()
    tables = []

    def kept(kernel):
        return lambda **kw: tables.append(kw["output_shapes"][0]) or kernel(**kw)

    monkeypatch.setattr(prompt_attention, "_kernels", lambda: (find, kept(score), kept(chances), gather))
    got = prompt_attention.attend(q, k, v, scale=0.0625, mask=mask, block=block, most_blocks=most)
    assert launch_cuts.bits_equal(got, want)
    assert tables == [(1, heads, rows, min(-(-keys // 8) * 8, 8 * most * block))] * 2


@older_mac
@pytest.mark.parametrize("lie", ["the front of a longer bank", "a part of its middle", "rows between the rows of other heads"])
def test_keys_and_values_are_read_where_they_lie(lie):
    """A chat's keys and values are the front of a longer bank, so its heads are not next to each other. The kernels read them
    there: a copy of both for every slice took 0.28 GB at 136,469 tokens, seventy times a piece of 2,048."""

    q, k, v = _drawn(16, 64, 1024, mx.float16)
    if lie == "rows between the rows of other heads":
        q, k, v = (mx.contiguous(x.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3) for x in (q, k, v))
    first = 100 if lie == "a part of its middle" else 0
    k, v = k[:, :, first : first + 700], v[:, :, first : first + 700]
    beside_each_other = mx.contiguous(k), mx.contiguous(v)
    mask = _masks(64, 700)["chosen blocks"][None, None]
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    mx.eval(q, k, v, mask, want, *beside_each_other)

    def read(k, v):
        mx.synchronize()
        mx.clear_cache()
        rest = mx.get_active_memory()
        mx.reset_peak_memory()
        got = prompt_attention.attend(q, k, v, scale=0.0625, mask=mask)
        mx.eval(got)
        mx.synchronize()
        assert launch_cuts.bits_equal(got, want)
        return mx.get_peak_memory() - rest

    assert read(k, v) < read(*beside_each_other) + k.nbytes // 2, "a copy of the keys or the values"


@older_mac
@pytest.mark.parametrize("keys", [262_139, 262_144, 300_001])
def test_a_chat_longer_than_its_block_numbers_is_read_in_blocks_of_eight_keys(keys):
    """A block's number has 16 bits. The library read such a chat, with a table as wide as the chat."""

    q, k, v = _drawn(16, 40, keys, mx.bfloat16)
    mask = prompt_seen.chosen(40, keys, mx.random.key(5))
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    assert launch_cuts.bits_equal(prompt_attention.prompt(q, k, v, scale=0.0625, mask=mask, most_blocks=513), want)
    assert prompt_attention._PROVEN == ({(8, mx.bfloat16, 4): 4} if keys == 262_139 else {(8, mx.bfloat16, 8): 8})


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
        assert launch_cuts.bits_equal(read(), want) and len(calls) == 3  # the proof, short and long, and the prompt
        monkeypatch.setattr(prompt_attention, "_PROVEN", {})
        monkeypatch.setattr(prompt_attention, "attend", lambda *a, **kw: calls.append(1) or real(*a, **kw) * 2)
        assert launch_cuts.bits_equal(read(), want) and len(calls) == 5  # no block passes, the library reads the prompt
    assert "other bits than the library" in launch_cuts.refused()[prompt_attention.CUT][0]


@older_mac
def test_a_gpu_that_adds_a_step_in_another_order_gets_the_library_s_own_steps(monkeypatch):
    """Two blocks of 4 keys share the 8 terms of a step.  Where that changes a bit, blocks of 8 keys serve instead."""

    q, k, v = _drawn(16, 256, 900, mx.float16)
    mask = _masks(256, 900)["chosen blocks"][None, None]
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask)
    real = prompt_attention.attend
    monkeypatch.setattr(prompt_attention, "attend", lambda *a, block, **kw: real(*a, block=block, **kw) * (2 if block == 4 else 1))
    with attention_phase("prefill"):
        assert launch_cuts.bits_equal(qwen4_exp._prefill_dense_slice(q, k, v, scale=0.0625, mask=mask), want)
    assert prompt_attention._PROVEN == {(8, mx.float16, 4): 8} and prompt_attention.CUT not in launch_cuts.refused()


@older_mac
def test_the_load_proves_it_so_no_first_prompt_waits(monkeypatch):
    attention = SimpleNamespace(indexer=object(), head_dim=256, n_heads=16, n_kv_heads=2)
    norm = SimpleNamespace(weight=mx.ones((4,), dtype=mx.float16))
    layers = [SimpleNamespace(linear_attn=object()), SimpleNamespace(self_attn=attention, input_layernorm=norm)]
    runtime._warmup_qwen4_prefill_kernels(SimpleNamespace(model=SimpleNamespace(layers=layers)), {})
    assert prompt_attention._PROVEN == {(8, mx.float16, 4): 4}
    monkeypatch.setattr(prompt_attention, "_differs", None)
    q, k, v = _drawn(16, 64, 128, mx.float16)
    assert prompt_attention.prompt(q, k, v, scale=0.0625, mask=mx.ones((1, 1, 64, 128), dtype=mx.bool_)) is not None


def test_what_it_leaves_to_the_library():
    q, k, v = _drawn(16, 64, 128, mx.float16)
    mask = mx.ones((1, 1, 64, 128), dtype=mx.bool_)
    assert prompt_attention.fits(q, k, v, mask)
    assert not prompt_attention.fits(q, k, v, None) and not prompt_attention.fits(q, k, v, "causal")
    assert not prompt_attention.fits(q, k, v, mask.astype(mx.float16))  # a mask that is added
    assert not prompt_attention.fits(q[:, :, :8], k, v, mask[:, :, :8])  # a check of a few rows
    assert not prompt_attention.fits(q, k[:, :1], v[:, :1], mask)  # one key head: other bits from 65,536 tokens on
    assert not prompt_attention.fits(q[..., :128], k[..., :128], v[..., :128], mask)  # a head the library has a kernel for


@pytest.mark.skipif(not nax_detect.nax_available(), reason="needs tensor units")
def test_a_mac_with_tensor_units_keeps_its_own_way():
    q, k, v = _drawn(16, 64, 128, mx.bfloat16)
    mask = mx.ones((1, 1, 64, 128), dtype=mx.bool_)
    assert prompt_attention.fits(q, k, v, mask) and prompt_attention.prompt(q, k, v, scale=0.0625, mask=mask) is None
    assert not prompt_attention._PROVEN


ARGUMENTS = {
    "_LIT": "const device bool* mask, const constant int* mask_shape, device ushort* blocks, device int* count, device ushort* place",
    "_SCORES": "const device T_* q, const constant int* q_shape, const device T_* k, const constant int* k_shape, const constant int64_t* k_strides, "
    "const device bool* mask, const device ushort* blocks, const device int* count, const constant int& wide, device T_* plane",
    "_CHANCES": "const device T_* plane, const constant int* plane_shape, const device ushort* place, "
    "const constant int* place_shape, device T_* chances",
    "_VALUES": "const device T_* p, const constant int* p_shape, const device T_* v, const constant int* v_shape, const constant int64_t* v_strides, "
    "const device ushort* blocks, const device int* count, device T_* y",
}
PLACES = {
    "uint3": "threadgroup_position_in_grid thread_position_in_threadgroup threads_per_threadgroup",
    "uint": "thread_index_in_simdgroup simdgroup_index_in_threadgroup simdgroups_per_threadgroup",
}


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Apple's Metal compiler")
@pytest.mark.parametrize("name", ARGUMENTS)
@pytest.mark.parametrize("real", ["half", "bfloat"])
@pytest.mark.parametrize("block", [4, 8])
def test_macos_14_can_build_it(name, real, block):
    arguments = ", ".join(f"{one} [[buffer({at})]]" for at, one in enumerate(ARGUMENTS[name].split(", ")))
    places = ", ".join(f"{kind} {place} [[{place}]]" for kind, names in PLACES.items() for place in names.split())
    source = f"""{prefill_moe_tiles._mlx_preamble_text()}
{prompt_rows.header()}
{prompt_attention._HEADER}
using T_ = {real};
constant constexpr int DIM = 256, REPEAT = 8, F = 8, B = {block};
[[kernel]] void check({arguments}, {places}) {{
{getattr(prompt_attention, name)}
}}
"""
    build = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-w", "-x", "metal", "-c", "-", "-o", "/dev/null"],
        input=source.encode(), capture_output=True, check=False,
    )
    assert build.returncode == 0, build.stderr.decode()[:2000]
