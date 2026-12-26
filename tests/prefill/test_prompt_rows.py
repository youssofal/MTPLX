"""A prompt's packed products on M1 and M2 (mtplx/kernels/prompt_rows.py).

The bits are the library's for every packing, dtype, width and count of rows our packs meet, the library keeps the
products it adds in slices, only a prompt takes the kernel, and a Mac that gets other bits or no gain is left alone.
On a newer Mac the process has to start as an older one:

    MLX_METAL_GPU_ARCH=applegpu_g13s MTPLX_FORCE_GPU_FAMILY_FALLBACK=1 python -m pytest tests/prefill/test_prompt_rows.py
"""

from __future__ import annotations

import shutil
import subprocess

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import launch_cuts, one_read_rows, prefill_moe_tiles, prompt_rows
from mtplx.kernels.expert_block import products
from mtplx.kernels.expert_block.geometry import Packing, Product

older_mac = pytest.mark.skipif(
    nax_detect.nax_available() or not launch_cuts.on_gpu(),
    reason="serves only a GPU without tensor units (start the process with the rehearsal switch)",
)


@pytest.fixture(autouse=True)
def _as_found(monkeypatch):
    """Whatever a test installs or proves is gone after it."""

    monkeypatch.setattr(mx, "quantized_matmul", prompt_rows._LIBRARY)
    for name in ("CUTS", "_PROBES", "_REPLAY_MARKERS", "_VERDICT", "_DECLINED", "_AT_INSTALL", "_ENGAGED"):
        monkeypatch.setattr(launch_cuts, name, type(getattr(launch_cuts, name))(getattr(launch_cuts, name)))
    launch_cuts.CUTS.pop(prompt_rows.CUT, None)
    monkeypatch.setattr(prompt_rows, "_PROVEN", {})
    monkeypatch.setattr(prompt_rows, "_TIMED", {})
    monkeypatch.setattr(prompt_rows, "_SERVED", {"products": 0})


def _pack(k: int, n: int, bits: int, group: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
    a, b, c = mx.random.split(mx.random.key(k + n + bits), 3)
    w = mx.random.randint(0, 2**32 - 1, (n, k * bits // 32), dtype=mx.uint32, key=a)
    s = (0.002 + 0.01 * mx.random.uniform(shape=(n, k // group), key=b)).astype(dtype)
    return w, s, (-s.astype(mx.float32) * 2 ** (bits - 1) + 0.003 * mx.random.normal((n, k // group), key=c)).astype(dtype)


def _library(x, pack, bits, group):
    return prompt_rows._LIBRARY(x, *pack, transpose=True, group_size=group, bits=bits)


#: Inputs, outputs, bits and group of the 35B, the 27B, the 9B, the 4B and Nano.  Wide matrices are cut to 1,024 outputs.
SHAPES = {
    "35B recurrent in": (2048, 1024, 8, 64),
    "35B recurrent out": (4096, 1024, 8, 64),
    "35B shared expert down": (512, 2048, 8, 64),
    "3.6 35B shared expert": (2048, 1024, 4, 32),
    "27B gate and up": (5120, 1024, 4, 32),
    "27B down": (17408, 1024, 4, 32),
    "27B attention out": (6144, 1024, 8, 64),
    "9B gate and up": (4096, 1024, 6, 64),
    "9B down": (12288, 1024, 6, 64),
    "4B gate and up": (2560, 1024, 4, 64),
    "Nano gate and up": (3072, 1024, 8, 64),
    "wide groups": (4096, 1024, 4, 128),
    "six bits, narrow groups": (2048, 1024, 6, 32),
    "six bits, wide groups": (4096, 1024, 6, 128),
}


@older_mac
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_every_product_of_our_packs_keeps_its_bits(shape, dtype):
    k, n, bits, group = shape
    pack = _pack(k, n, bits, group, dtype)
    random = mx.random.normal((2048, k), key=mx.random.key(5)).astype(dtype)
    # Rows whose sums nearly cancel show another order of adding.  Random rows hide it.
    sharp = products.sharp_rows(pack, Product(k, n, Packing(group, bits)), dtype, 4, 7)
    assert sharp is not None
    for rows in (2048, 1000, 577, 512, 300, 271):  # whole tiles, a short last tile, and less than half a tile
        assert prompt_rows.one_sum(rows, k, n, group)
        for x in (random[:rows], mx.tile(sharp, (512, 1))[:rows]):
            x = mx.contiguous(x)
            ours = prompt_rows.product(x, *pack, bits=bits, group=group)
            assert launch_cuts.bits_equal(ours, _library(x, pack, bits, group)), rows


@older_mac
def test_the_library_keeps_the_products_it_adds_in_slices():
    """``one_sum`` is the library's own rule: where it says no, one long sum gives other bits."""

    said = set()
    for rows, k, n, group in ((2048, 2048, 256, 64), (1024, 2048, 256, 64), (300, 512, 2048, 64), (40, 1024, 3072, 32), (64, 2048, 12352, 64), (100, 512, 1024, 128)):
        pack = _pack(k, n, 8, group, mx.float16)
        x = mx.random.normal((rows, k), key=mx.random.key(rows)).astype(mx.float16)
        same = launch_cuts.bits_equal(prompt_rows.product(x, *pack, bits=8, group=group), _library(x, pack, 8, group))
        assert same == prompt_rows.one_sum(rows, k, n, group), (rows, k, n, group)
        said.add(same)
    assert said == {True, False}


m1_or_m2 = pytest.mark.skipif(not one_read_rows.library_repeats_reads(), reason="installs only on M1 and M2 (rehearse with applegpu_g13s)")


@m1_or_m2
def test_only_a_prompt_takes_the_kernel(monkeypatch):
    monkeypatch.setattr(prompt_rows, "timed", lambda *_: (2.0, 1.0))
    assert prompt_rows.install()
    pack = _pack(2048, 1024, 8, 64, mx.float16)
    x = mx.random.normal((1, 700, 2048), key=mx.random.key(1)).astype(mx.float16)
    want = _library(x, pack, 8, 64)

    def through_the_library_call(x):
        return mx.quantized_matmul(x, *pack, transpose=True, group_size=64, bits=8)

    assert launch_cuts.bits_equal(through_the_library_call(x), want) and prompt_rows.report()["products"] == 0
    with attention_phase("prefill"):
        assert launch_cuts.bits_equal(through_the_library_call(x), want) and prompt_rows.report()["products"] == 1
        few = through_the_library_call(x[:, :32])  # a prompt's last few rows
    assert launch_cuts.bits_equal(few, _library(x[:, :32], pack, 8, 64)) and prompt_rows.report()["products"] == 1
    assert prompt_rows.report()["refused"] == []


@m1_or_m2
def test_a_mac_times_both_forms_and_keeps_the_faster(monkeypatch):
    assert prompt_rows.install()
    library, ours = prompt_rows.timed(8, 64, mx.float16)
    assert 0 < library < 1000 and 0 < ours < 1000
    pack = _pack(2048, 1024, 8, 64, mx.float16)
    x = mx.random.normal((700, 2048), key=mx.random.key(1)).astype(mx.float16)
    for ms, served in (((1.0, 1.0), 0), ((1.0, 0.9), 1)):
        monkeypatch.setitem(prompt_rows._TIMED, (8, 64, mx.float16), ms)
        with attention_phase("prefill"):
            got = mx.quantized_matmul(x, *pack, transpose=True, group_size=64, bits=8)
        assert launch_cuts.bits_equal(got, _library(x, pack, 8, 64)) and prompt_rows.report()["products"] == served
    assert prompt_rows.report()["library_and_ours_ms"] == {"8-bit g64": [1.0, 0.9]}


@m1_or_m2
def test_a_gpu_that_gives_other_bits_keeps_the_library(monkeypatch):
    real = prompt_rows.product

    def one_bit_off(*args, **kwargs):
        y = real(*args, **kwargs)
        flat = y.reshape(-1).view(mx.uint16)
        return mx.concatenate([flat[:1] ^ 1, flat[1:]]).view(y.dtype).reshape(y.shape)

    monkeypatch.setattr(prompt_rows, "product", one_bit_off)
    assert prompt_rows.install()
    pack = _pack(2048, 1024, 8, 64, mx.float16)
    x = mx.random.normal((700, 2048), key=mx.random.key(1)).astype(mx.float16)
    with attention_phase("prefill"):
        got = mx.quantized_matmul(x, *pack, transpose=True, group_size=64, bits=8)
    assert launch_cuts.bits_equal(got, _library(x, pack, 8, 64))
    said = prompt_rows.report()
    assert said["products"] == said["proven"] == 0 and said["refused"] == ["8-bit g64 float16: random rows give other bits than the library"]


def test_a_newer_mac_never_installs_it(monkeypatch):
    monkeypatch.setattr(one_read_rows, "library_repeats_reads", lambda: False)
    assert not prompt_rows.install()
    assert mx.quantized_matmul is prompt_rows._LIBRARY and prompt_rows.report() == {}


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Apple's Metal compiler")
@pytest.mark.parametrize("std", ["metal3.1", "metal3.2"], ids=["macos14", "macos15"])
def test_an_older_macos_can_build_every_form_we_ship(std):
    sizes = f"64, {prompt_rows._ROW_BLOCKS}, {prompt_rows._COLUMN_BLOCKS}"
    forms = [f"check<{real}, {bits}, {sizes}>" for real in ("half", "bfloat") for bits in prompt_rows._BITS]
    source = f"""{prefill_moe_tiles._mlx_preamble_text()}
{prompt_rows.header()}
template <typename T, int BITS, int GS, int ROW_BLOCKS, int COLUMN_BLOCKS>
[[kernel]] void check(
    const device T* x [[buffer(0)]], const constant int* x_shape [[buffer(1)]], const device uint* w [[buffer(2)]],
    const constant int* w_shape [[buffer(3)]], const device T* scales [[buffer(4)]], const device T* biases [[buffer(5)]],
    device T* y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{
{prompt_rows._SOURCE}
}}
""" + "\n".join(f'template [[host_name("form{i}")]] [[kernel]] decltype({form}) {form};' for i, form in enumerate(forms))
    build = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-w", "-x", "metal", "-c", "-", "-o", "/dev/null"],
        input=source.encode(), capture_output=True, check=False,
    )
    assert build.returncode == 0, build.stderr.decode()[:2000]


@m1_or_m2
def test_the_load_proves_and_times_it_so_no_first_prompt_waits(monkeypatch):
    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.QuantizedLinear(512, 1024, bias=False, bits=6), nn.Linear(8, 8), nn.QuantizedLinear(512, 1024, bias=False, bits=2)]

    trunk = Trunk()
    trunk.set_dtype(mx.float16)
    prompt_rows.prove_at_load(trunk)
    assert not prompt_rows._PROVEN  # nothing is installed yet, as on an M3 or later
    assert prompt_rows.install()
    prompt_rows.prove_at_load(trunk)
    assert set(prompt_rows._PROVEN) == set(prompt_rows._TIMED) == {(6, 64, mx.float16)}
    monkeypatch.setattr(prompt_rows, "_differs", None)
    pack = _pack(4096, 1024, 6, 64, mx.float16)
    x = mx.random.normal((700, 4096), key=mx.random.key(1)).astype(mx.float16)
    with attention_phase("prefill"):
        got = mx.quantized_matmul(x, *pack, transpose=True, group_size=64, bits=6)
    assert launch_cuts.bits_equal(got, _library(x, pack, 6, 64))
