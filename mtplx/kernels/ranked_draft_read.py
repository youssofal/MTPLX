"""Project a single draft row directly from its target's ranked affine rows."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts
from .expert_block import products, tables
from .expert_block.geometry import DTYPES, Unfit, dense_product, pack

CUT = "ranked_draft_read"


@lru_cache(maxsize=None)
def _kernel(product):
    header = products.header({}, {"HEAD": product})
    header += f"constant int BITS = {product.packing.bits}, GROUP = {product.packing.group};\n"
    # A simdgroup scores two ranked rows. The affine dot and reduction have
    # the serving library's one-vector summation order for whole input tiles.
    source = """
        constexpr uint tile = 2u * get_pack_factor<BITS, 32>();
        const uint lane = thread_index_in_simdgroup;
        const uint first = 2u * (thread_position_in_grid.x / 32u);
        const size_t row0 = size_t(ids[first]) * EB_HEAD_IN;
        const size_t row1 = size_t(ids[first + 1]) * EB_HEAD_IN;
        const device uchar *packed = reinterpret_cast<const device uchar *>(words);
        float a = 0, b = 0;
        for (uint column = lane * tile; column < uint(EB_HEAD_IN); column += 32u * tile) {
            thread float activation[tile];
            const float sum = load_vector<T, float, tile, BITS>(x + column, activation);
            const size_t i = row0 + column, j = row1 + column;
            a += qdot<float, tile, BITS>(packed + i / 8 * BITS, activation,
                                        float(scales[i / GROUP]), float(biases[i / GROUP]), sum);
            b += qdot<float, tile, BITS>(packed + j / 8 * BITS, activation,
                                        float(scales[j / GROUP]), float(biases[j / GROUP]), sum);
        }
        const T left = T(simd_sum(a)), right = T(simd_sum(b));
        if (lane == 0) {
            out[first] = left;
            out[first + 1] = right;
        }
    """
    return mx.fast.metal_kernel(
        name=products.named(CUT, header, source), header=header, source=source,
        input_names=["x", "words", "scales", "biases", "ids"], output_names=["out"],
    )


def _read(head, product, ids, x):
    return _kernel(product)(
        inputs=[x, *pack(head), ids], template=[("T", x.dtype)],
        grid=(16 * ids.size, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*x.shape[:-1], ids.size)], output_dtypes=[x.dtype],
    )[0]


def _selected(head, ids, x):
    return mx.quantized_matmul(x, *(mx.take(a, ids, axis=0) for a in pack(head)),
                               bits=head.bits, group_size=head.group_size, transpose=True)


class _RankedDraftHead(nn.Module):
    def __init__(self, head, product, ids):
        super().__init__()
        self.projection = head
        self.ids = ids
        self.product = product

    def __call__(self, x):
        if x.dtype == self.projection.scales.dtype and x.ndim and x.shape[-1] == x.size == self.product.inputs:
            launch_cuts.engaged(CUT)
            return _read(self.projection, self.product, self.ids, x)
        launch_cuts.declined(CUT, f"ranked affine projection at {x.shape} in {x.dtype}")
        return _selected(self.projection, self.ids, x)


def _prove(head, product, ids):
    # A selected row's address does not change its dot. Use evenly spread
    # rows from the actual ranking so the install proof needs only a small
    # stock matrix, even on an 8 GB Mac.
    count = min(64, ids.size)
    sample = ids[mx.arange(count) * (ids.size - 1) // (count - 1)]
    dtype = head.scales.dtype
    inputs = [mx.random.normal((1, 1, product.inputs), key=mx.random.key(35)).astype(dtype)]
    for seed, index in enumerate((sample[0], sample[-1])):
        row = products.sharp(products.codes(pack(head), product, int(index.item()), None),
                             product.packing.group, dtype, seed)
        if row is not None:
            inputs.append(row.reshape(1, 1, product.inputs))
    for context in (tables.EAGER, tables.COMPILED):
        for x in inputs:
            want = tables.run(context, lambda a: _selected(head, sample, a), x)
            got = tables.run(context, lambda a: _read(head, product, sample, a), x)
            if not products.same(want, got):
                return f"{context} ranked affine rows differ from the compact head"
    return None


def _probe():
    linear = nn.Linear(512, 16, bias=False)
    linear.set_dtype(mx.float16)
    head = nn.QuantizedLinear.from_linear(linear, bits=4, group_size=64)
    relabel = mx.array([15, 3, 8, 10, 1, 6, 13, 0], dtype=mx.int32)
    return _prove(head, dense_product(head, "draft projection"), relabel)


launch_cuts.register(CUT, "A", "read ranked draft rows without gathering a second weight matrix", _probe)


def bind(head, ids):
    if not launch_cuts.serves(CUT):
        return None
    try:
        product = dense_product(head, "draft projection")
        bits, group = product.packing.bits, product.packing.group
        whole_tiles = products.FAST in products.candidates(product, 1)
        if (bits not in (4, 5, 6, 8) or not whole_tiles or group not in (32, 64)
                or ids.size < 8 or ids.size % 8 or head.scales.dtype not in DTYPES):
            raise Unfit(f"ranked affine layout {product} at {ids.size} rows and {head.scales.dtype}")
        why = _prove(head, product, ids)
        if why:
            raise Unfit(why)
    except (Unfit, ValueError, RuntimeError) as exc:
        launch_cuts.declined(CUT, str(exc))
        return None
    return _RankedDraftHead(head, product, ids)
