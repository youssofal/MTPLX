"""The two products of a prompt's mixers: every bit of a plain walk over the same steps of the matrix unit."""

import mlx.core as mx
import pytest

from mtplx.kernels import hc_prefill_nax, prompt_mixer

pytestmark = pytest.mark.skipif(not hc_prefill_nax.available(), reason="needs the M5's matrix units")

#: ``rows @ w.T`` in the walk these kernels had before: steps of 32 columns in their order, sums in 32 bits, 16 rows by 32 outputs a SIMD
#: group. Every lane brings eight neighbouring columns, the first four to one half of the step and the other four to the other half, and loads
#: them for its four rows of weights when it needs them, one number after the other.
_PLAIN = """
    const int row0 = int(threadgroup_position_in_grid.y) * 16, out0 = int(threadgroup_position_in_grid.x) * 32;
    const int last = int(a_shape[0]) - 1;
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = product.template get_right_input_cooperative_tensor<T, T, float>();
    auto sum = product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    for (short i = 0; i < 16; ++i) sum[i] = 0.0f;
    const device uint8_t* bytes = reinterpret_cast<const device uint8_t*>(w);
    for (int k = 0; k < K; k += 32) {
        for (short m = 0; m < 4; ++m) {
            const size_t line = size_t(out0 + at.y + (m & 1) * 8 + (m >> 1) * 16);
            const float scale = float(scales[line * size_t(K / GS) + size_t(k / GS)]), bias = float(biases[line * size_t(K / GS) + size_t(k / GS)]);
            for (short c = 0; c < 8; ++c) {
                const int column = k + 2 * at.x + c;
                const uint8_t two = bytes[line * size_t(K * BITS / 8) + size_t(column * BITS / 8)];
                right[(c >> 2) * 16 + m * 4 + (c & 3)] = static_cast<T>(scale * float(BITS == 8 ? two : (column & 1) ? two >> 4 : two & 15) + bias);
            }
        }
        for (short r = 0; r < 2; ++r) {
            const device T* row = a + size_t(metal::min(row0 + at.y + r * 8, last)) * size_t(K) + size_t(k);
            for (short c = 0; c < 8; ++c) left[(c >> 2) * 8 + r * 4 + (c & 3)] = row[2 * at.x + c];
        }
        product.run(left, right, sum);
    }
    for (short r = 0; r < 2; ++r) {
        const int row = row0 + at.y + r * 8;
        if (row <= last) for (short n = 0; n < 2; ++n) for (short c = 0; c < 4; ++c) y[size_t(row) * size_t(N) + size_t(out0 + n * 16 + at.x + c)] = static_cast<T>(sum[n * 8 + r * 4 + c]);
    }
"""


def _plain(a, w, scales, biases, bits, group):
    rows, k, n = int(a.shape[0]), int(a.shape[1]), int(w.shape[0])
    kernel = mx.fast.metal_kernel(name="mixer_plain_walk", input_names=["a", "w", "scales", "biases"], output_names=["y"], header=prompt_mixer._METAL["unit.header"], source=_PLAIN)
    return kernel(
        inputs=[a, w, scales, biases], template=[("T", a.dtype), ("K", k), ("N", n), ("BITS", bits), ("GS", group)],
        grid=(n, -(-rows // 16), 1), threadgroup=(32, 1, 1), output_shapes=[(rows, n)], output_dtypes=[a.dtype],
    )[0]


def _sigmoid(x):
    """The mixers' own sigmoid (MLX has two that differ in the last bit at a few inputs); ``tests/test_hc_prefill_nax.py`` holds it against the model's."""
    kernel = mx.fast.metal_kernel(name="mixer_plain_sigmoid", input_names=["x"], output_names=["y"], header=prompt_mixer._METAL["unit.header"], source="const uint i = thread_position_in_grid.x; y[i] = mtplx_hc_exact_sigmoid(x[i]);")
    return kernel(inputs=[x], grid=(x.size, 1, 1), threadgroup=(32, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


def _packed(outs, columns, bits, group, dtype, size, key):
    keys = mx.random.split(key, 3)
    w = mx.random.randint(0, 1 << 31, (outs, columns * bits // 32), key=keys[0]).astype(mx.uint32) * 2 + 1
    scales = (0.0005 + size * mx.random.uniform(shape=(outs, columns // group), key=keys[1])).astype(dtype)
    return w, scales, (-60 * size * mx.random.uniform(shape=scales.shape, key=keys[2])).astype(dtype)


def _rows(rows, columns, dtype, key):
    """Rows and columns of very different size: only then do the sums round, and only then does their order show."""
    keys = mx.random.split(key, 3)
    size = mx.random.randint(-3, 3, (rows, 1), key=keys[1]) + mx.random.randint(-6, 4, (1, columns), key=keys[2])
    return (mx.random.normal((rows, columns), key=keys[0]) * 2.0 ** size.astype(mx.float32)).astype(dtype)


def _same(got, want):
    assert mx.all(mx.isfinite(want)) and got.shape == want.shape and got.dtype == want.dtype
    return mx.array_equal(got.view(mx.uint16), want.view(mx.uint16))


ROWS = (1, 15, 32, 33, 47, 113, 512, 700)
SIZES = [(2048, 256, 8, 64), (2048, 256, 4, 32), (2560, 320, 8, 64), (2560, 320, 4, 64), (2048, 256, 8, 128)]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hidden, rank, bits, group", SIZES)
def test_into_the_narrow_columns(hidden, rank, bits, group, dtype):
    for rows in ROWS:
        streams, packed = _rows(rows, 4 * hidden, dtype, mx.random.key(rows)), _packed(rank, 4 * hidden, bits, group, dtype, 0.004, mx.random.key(1))
        quarter = (_plain(streams, *packed, bits, group).astype(mx.float32) * 0.25).astype(dtype)
        want = (quarter.astype(mx.float32) * _sigmoid(quarter).astype(mx.float32)).astype(dtype)
        assert _same(prompt_mixer.down(streams, *packed, hc=4, hidden=hidden, bits=bits, group_size=group), want), rows


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("hidden, rank, bits, group", SIZES)
def test_and_back(hidden, rank, bits, group, inject, dtype):
    for rows in ROWS:
        small, normed = _rows(rows, rank, dtype, mx.random.key(rows)), _rows(rows, 4 * hidden, dtype, mx.random.key(2))
        packed = _packed(4 * hidden, rank, bits, group, dtype, 0.003, mx.random.key(3))  # no gate so small that a sum of its products has no number of its own
        partials = mx.random.normal((rows, 4, 4)) if inject else mx.zeros((1,))
        gated = (_sigmoid(_plain(small, *packed, bits, group)) * normed).reshape(rows, 4, hidden)
        want = mx.zeros((rows, hidden), dtype=dtype)  # a sum starts from zero: four negative zeros make a positive one
        for stream in range(4):
            want = gated[:, stream] + want
        got, weights = prompt_mixer.up(small, *packed, normed, partials, hc=4, hidden=hidden, bits=bits, group_size=group, inject=inject)
        assert _same(got, want * mx.array(0.25, dtype)), rows
        if inject:
            total = partials[:, 0]
            for stream in range(1, 4):
                total = total + partials[:, stream]
            logit = (total.astype(dtype).astype(mx.float32) * 0.25).astype(dtype)
            assert _same(weights, (2.0 * _sigmoid(logit).astype(mx.float32)).astype(dtype)), rows
