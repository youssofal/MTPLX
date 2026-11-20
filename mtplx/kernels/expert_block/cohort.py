"""Gather a cohort by expert and multiply all its rows over one read of each weight tile.

The group map retains the original (token, top-k slot) of every operand. A
projected row uses the scalar product's lane partition, accumulation and
SIMD reduction. Its position in the expert's group changes only where the
result is written.
"""

from functools import lru_cache

import mlx.core as mx

from .. import library_source
from . import products
from .geometry import Product


_GROUP = """
    const uint pair = threadgroup_position_in_grid.x;
    const uint row = thread_index_in_simdgroup;
    const uint expert = ids[pair];
    uint member = UINT_MAX;
    if (row < Rows) {
        for (uint slot = 0; slot < TopK; ++slot) {
            const uint pos = row * TopK + slot;
            if (ids[pos] == expert) { member = pos; break; }
        }
    }
    const uint first = simd_min(member);
    const uint owns = member != UINT_MAX;
    const uint count = simd_sum(owns);
    const uint rank = simd_prefix_exclusive_sum(owns);
    const uint base = pair * (Rows + 1);
    if (row == 0) groups[base] = pair == first ? count : 0;
    if (pair == first && owns) groups[base + 1 + rank] = member;
"""

# One simdgroup owns one matrix output. Each lane keeps its weight bytes in
# registers while it visits the input vectors assigned to this expert.
_PROJECT = """
    constexpr uint values = get_pack_factor<Bits, 32>() * Packs;
    constexpr uint bytes = get_bytes_per_pack<Bits, 32>() * Packs;
    const uint leader = threadgroup_position_in_grid.y;
    const uint group = leader * (Rows + 1);
    const uint count = groups[group];
    if (count == 0) return;
    const uint out = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    if (out >= Outputs) return;

    const uint lane = thread_index_in_simdgroup;
    const size_t matrix_row = size_t(ids[leader]) * Outputs + out;
    const device uchar *packed = reinterpret_cast<const device uchar *>(weights)
                                 + matrix_row * (Inputs * Bits / 8);
    const size_t scale_row = matrix_row * (Inputs / GroupSize);
    float partial[Rows] = {};
    for (uint k = lane * values; k < Inputs; k += 32 * values) {
        alignas(4) uchar tile[bytes];
        for (uint i = 0; i < bytes; ++i) tile[i] = packed[k * Bits / 8 + i];
        const float scale = float(scales[scale_row + k / GroupSize]);
        const float bias = float(biases[scale_row + k / GroupSize]);
        for (uint member = 0; member < count; ++member) {
            const uint pos = groups[group + 1 + member];
            const size_t input_row = PerPair ? pos : pos / TopK;
            float inputs[values];
            const float sum = load_vector<T, float, values, Bits>(x + input_row * Inputs + k, inputs);
            partial[member] += cohort_dot<float, values, Bits>(tile, inputs, scale, bias, sum);
        }
    }
    for (uint member = 0; member < count; ++member) {
        const float product = simd_sum(partial[member]);
        if (lane == 0) y[size_t(groups[group + 1 + member]) * Outputs + out] = T(product);
    }
"""


@lru_cache(maxsize=1)
def _group_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_cohort_expert_groups", input_names=["ids"], output_names=["groups"], source=_GROUP
    )


def group_pairs(ids):
    """One leader per expert, followed by its ordered original pair indices.

    A top-k contains distinct expert ids per token. One SIMD lane owns each
    token; inactive lanes vote empty and never read a token's slots.
    """
    rows, top_k = ids.shape
    if not 0 < rows <= 32 or top_k <= 0:
        raise ValueError("expert grouping needs 1 to 32 token rows and a nonempty top-k")
    return _group_kernel()(
        inputs=[ids], template=[("Rows", rows), ("TopK", top_k)],
        grid=(32 * rows * top_k, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows * top_k, rows + 1)], output_dtypes=[mx.uint32],
    )[0]


@lru_cache(maxsize=1)
def _project_kernel():
    # Use the installed dot arithmetic on a register tile. Only the pointer
    # address space changes. No arithmetic from the dependency is vendored.
    templates, why = library_source.products()
    if templates is None:
        raise ValueError(why)
    text = templates.text
    signature = "inline U qdot("
    following = "inline U qdot_safe("
    if signature not in text or following not in text:
        raise ValueError("the installed quantized product has no callable scalar dot")
    start = text.rindex("template <", 0, text.index(signature))
    end = text.rindex("template <", 0, text.index(following, start))
    register_dot = text[start:end].replace(signature, "inline U cohort_dot(").replace("const device ", "const thread ")
    return mx.fast.metal_kernel(
        name="mtplx_cohort_expert_product", input_names=["x", "weights", "scales", "biases", "ids", "groups"],
        output_names=["y"], header=text + "\n" + register_dot, source=_PROJECT,
    )


def project(matrix, shape: Product, form, x, ids, groups, *, per_pair=False):
    """One output per original pair. The down product reads each pair's own vector."""
    rows, top_k = ids.shape
    bits, group_size = shape.packing.bits, shape.packing.group
    if form not in (products.PLAIN, products.FAST):
        raise ValueError(f"ungrouped scalar arithmetic {form}")
    packs = 2 if form == products.FAST and bits != 2 else 1
    values = ({3: 8, 5: 8, 6: 4}.get(bits) or 32 // bits) * packs
    if shape.inputs % (32 * values) or group_size % values:
        raise ValueError("the scalar product has a partial SIMD tile")
    return _project_kernel()(
        inputs=[x, matrix.weight, matrix.scales, matrix.biases, ids, groups],
        template=[("T", x.dtype), ("Inputs", shape.inputs), ("Outputs", shape.outputs), ("Rows", rows),
                  ("TopK", top_k), ("GroupSize", group_size), ("Bits", bits), ("Packs", packs), ("PerPair", per_pair)],
        grid=(128 * ((shape.outputs + 3) // 4), rows * top_k, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, top_k, shape.outputs)], output_dtypes=[x.dtype],
    )[0]


def block_output(binding, plan, residuals, inputs):
    """The scalar plan's arithmetic, with the routed gate, up and down grouped across sessions."""
    from . import front, tables, tail
    from . import COMPILED

    block, g = binding.block, binding.geometry
    width = int(inputs[0].shape[1])
    rows = width * len(inputs)
    flat = mx.concatenate(inputs, axis=0).reshape(rows, g.hidden)
    logits, shared_logit, shared_h = front.launch(block, g, plan.front, flat)[:3]
    ids, scores = tail.launch(g, logits)[:2]
    groups = group_pairs(ids)
    routed = block.switch_mlp
    gate = project(routed.gate_proj, g.routed_in, plan.routed["routed_in"], flat, ids, groups)
    up = project(routed.up_proj, g.routed_up, plan.routed["routed_up"], flat, ids, groups)
    activated = (tables.activation(g.dtype)[gate.view(mx.uint16)].astype(mx.float32) * up.astype(mx.float32)).astype(g.dtype)
    down = project(routed.down_proj, g.routed_down, plan.ending["routed_down"], activated, ids, groups, per_pair=True)
    # Keep the solo width for both the shared down projection and the combine.
    # In particular a large batch must not change the stock reduction of the top-k axis.
    outputs = []
    for row, h in enumerate(residuals):
        part = slice(row * width, (row + 1) * width)
        mixed = (down[part] * scores[part, :, None]).sum(axis=1)
        shared = block.shared_expert.down_proj(shared_h[part].reshape(1, width, g.shared_inter))
        sg = tables.gate(g.dtype, COMPILED)[shared_logit[part].view(mx.uint16)].reshape(1, width, 1)
        outputs.append(h + (mixed.reshape(1, width, g.hidden) + sg * shared))
    return outputs
