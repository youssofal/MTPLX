"""Wide dense affine products with a register epilogue and one store per output."""

from functools import lru_cache

import mlx.core as mx

from .expert_block import products, tables
from .expert_block.geometry import pack


_DOT = """
template <typename T, int Bits, int Group, int Inputs, int Rows>
inline void dense_dot_rows(const device uint *weights, const device T *scales,
                           const device T *biases, const device T *x,
                           uint channel, uint lane, thread float (&result)[Rows]) {
    constexpr uint groups = Inputs / Group;
    const device uchar *codes = reinterpret_cast<const device uchar *>(weights)
                              + channel * (Inputs * Bits / 8);
    for (uint group = lane % 8; group < groups; group += 8) {
        const uint at = channel * groups + group;
        const float scale = float(scales[at]), bias = float(biases[at]);
        for (uint k = group * Group; k < (group + 1) * Group; k += 8) {
            float dequantized[8];
            dequantize<float, 8, Bits>(codes + k * Bits / 8, scale, bias, dequantized);
            for (uint row = 0; row < Rows; ++row) {
                float dot = 0;
                for (uint i = 0; i < 8; ++i)
                    dot += float(x[row * Inputs + k + i]) * dequantized[i];
                result[row] += dot;
            }
        }
    }
    for (uint row = 0; row < Rows; ++row)
        for (uint distance = 4; distance; distance >>= 1)
            result[row] += simd_shuffle_down(result[row], distance);
}
"""


@lru_cache(maxsize=None)
def _kernel(shapes, rows, emit_raw):
    pair = len(shapes) == 2
    names = ("gate", "up") if pair else ("down",)
    sized = {name.upper(): shape for name, shape in zip(names, shapes)}
    header = products.header({"ROWS": rows}, sized) + _DOT
    inputs = ["x"]
    body = ["const uint channel = thread_position_in_grid.x / 8;",
            "const uint lane = thread_index_in_simdgroup;"]
    for name, shape in zip(names, shapes):
        operands = [name + suffix for suffix in ("_w", "_s", "_b")]
        inputs.extend(operands)
        body.append(f"float {name}[EB_ROWS] = {{0}};")
        body.append(
            f"dense_dot_rows<T, {shape.packing.bits}, {shape.packing.group}, EB_{name.upper()}_IN, EB_ROWS>"
            f"({', '.join(operands)}, x, channel, lane, {name});"
        )
    inputs.append("silu" if pair else "residual")
    body.extend(["if (lane % 8 == 0) {", "    for (uint row = 0; row < EB_ROWS; ++row) {",
                 f"        const uint at = row * EB_{names[0].upper()}_OUT + channel;"])
    value = ("float(silu[as_type<ushort>(T(gate[row]))]) * float(T(up[row]))"
             if pair else "float(residual[at]) + float(T(down[row]))")
    body.append(f"        output[at] = T({value});")
    raw = []
    if emit_raw:
        for name in names:
            output = "raw_" + name
            raw.append(output)
            body.append(f"        {output}[at] = T({name}[row]);")
    body.extend(["    }", "}"])
    source = "\n".join(body)
    return mx.fast.metal_kernel(
        name=products.named("dense_mlp_wide", header, source), header=header, source=source,
        input_names=inputs, output_names=["output", *raw],
    )


def launch(layers, shapes, x, residual=None, *, emit_raw=False):
    rows, columns = int(x.shape[-2]), shapes[0].outputs
    extra = tables.activation(x.dtype) if residual is None else residual
    outputs = 1 + (len(layers) if emit_raw else 0)
    return _kernel(shapes, rows, emit_raw)(
        inputs=[x, *(leaf for layer in layers for leaf in pack(layer)), extra],
        template=[("T", x.dtype)], grid=(8 * columns, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, rows, columns)] * outputs, output_dtypes=[x.dtype] * outputs,
    )
