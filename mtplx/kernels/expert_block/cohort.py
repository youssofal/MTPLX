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

CUT = "cohort_verify"


_GROUP = """
    constexpr uint pairs = Rows * TopK;
    constexpr uint simds = (pairs + 31) / 32;
    threadgroup uint ids_by_pair[pairs];
    threadgroup uint leaders_per_simd[simds];
    const uint pair = thread_position_in_threadgroup.x;
    const uint simd = simdgroup_index_in_threadgroup;
    if (pair < pairs) {
        ids_by_pair[pair] = ids[pair];
        for (uint i = 0; i < Rows + 2; ++i) groups[pair * (Rows + 2) + i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    bool first = pair < pairs;
    if (first) {
        uint earlier = 0;
        for (uint i = 0; i < pair; ++i) {
            earlier += uint(ids_by_pair[i] == ids_by_pair[pair]);
        }
        first = (earlier % Rows) == 0;
    }
    uint rank = simd_prefix_exclusive_sum(uint(first));
    const uint local_count = simd_sum(uint(first));
    if (thread_index_in_simdgroup == 0) leaders_per_simd[simd] = local_count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < simd; ++i) rank += leaders_per_simd[i];
    if (pair == 0) {
        uint count = 0;
        for (uint i = 0; i < simds; ++i) count += leaders_per_simd[i];
        grids[0] = (GateOutputs + 7) / 8; grids[1] = count; grids[2] = 1;
        grids[3] = (DownOutputs + 7) / 8; grids[4] = count; grids[5] = 1;
    }
    if (first) {
        const uint base = rank * (Rows + 2);
        uint count = 0;
        groups[base + 1] = pair;
        for (uint i = pair; i < pairs && count < Rows; ++i) {
            if (ids_by_pair[i] == ids_by_pair[pair]) groups[base + 2 + count++] = i;
        }
        groups[base] = count;
    }
"""

# One simdgroup owns four matrix outputs. Each lane keeps its weight bytes in
# registers while it visits the input vectors assigned to this expert.
_PROJECT = """
    constexpr uint values = get_pack_factor<Bits, 32>() * Packs;
    constexpr uint bytes = get_bytes_per_pack<Bits, 32>() * Packs;
    const uint expert_tile = threadgroup_position_in_grid.y;
    if (expert_tile >= live_grids[PerPair ? 4 : 1]) return;
    const uint group = expert_tile * (Rows + 2);
    const uint leader = groups[group + 1];
    const uint count = groups[group];
    if (count == 0) return;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint first_output = threadgroup_position_in_grid.x * 8 + sg * 4;
    if (first_output >= Outputs) return;
    const size_t expert = size_t(ids[leader]);
    const size_t matrix_row = expert * Outputs + first_output;
    const device uchar *packed = reinterpret_cast<const device uchar *>(weights)
                                 + matrix_row * (Inputs * Bits / 8);
    const size_t scale_row = matrix_row * (Inputs / GroupSize);

    if (count == 1) {
        const uint pos = groups[group + 2];
        const device T *input = x + size_t(PerPair ? pos : pos / TopK) * Inputs;
        device T *output = y + size_t(pos) * Outputs;
        const size_t expert_weights = expert * (size_t(Outputs) * Inputs * Bits / 32);
        const size_t expert_groups = expert * (size_t(Outputs) * Inputs / GroupSize);
        const uint3 tile = uint3(0, threadgroup_position_in_grid.x, 0);
        if (Fast)
            qmv_fast_impl<T, GroupSize, Bits>(weights + expert_weights, scales + expert_groups,
                biases + expert_groups, input, output, CohortInputs, CohortOutputs, tile, sg, lane);
        else
            qmv_impl<T, GroupSize, Bits>(weights + expert_weights, scales + expert_groups,
                biases + expert_groups, input, output, CohortInputs, CohortOutputs, tile, sg, lane);
        return;
    }

    float partial[Rows][4] = {};
    for (uint k = lane * values; k < Inputs; k += 32 * values) {
        alignas(4) uchar tile[4][bytes];
        float scale[4], bias[4];
        for (uint o = 0; o < 4; ++o) {
            const size_t address = o * (Inputs * Bits / 8) + k * Bits / 8;
            for (uint i = 0; i < bytes; ++i) tile[o][i] = packed[address + i];
            const size_t at = scale_row + o * (Inputs / GroupSize) + k / GroupSize;
            scale[o] = float(scales[at]);
            bias[o] = float(biases[at]);
        }
        for (uint member = 0; member < count; ++member) {
            const uint pos = groups[group + 2 + member];
            const size_t input_row = PerPair ? pos : pos / TopK;
            float inputs[values];
            const float sum = load_vector<T, float, values, Bits>(x + input_row * Inputs + k, inputs);
            for (uint o = 0; o < 4; ++o)
                partial[member][o] += cohort_dot<float, values, Bits>(tile[o], inputs, scale[o], bias[o], sum);
        }
    }
    for (uint member = 0; member < count; ++member) {
        const size_t base = size_t(groups[group + 2 + member]) * Outputs + first_output;
        for (uint o = 0; o < 4; ++o) {
            const float product = simd_sum(partial[member][o]);
            if (lane == 0 && first_output + o < Outputs) y[base + o] = T(product);
        }
    }
"""


@lru_cache(maxsize=1)
def _group_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_cohort_expert_groups",
        input_names=["ids"],
        output_names=["groups", "grids"],
        source=_GROUP,
    )


def group_pairs(ids, gate_outputs, down_outputs):
    """One leader per expert, followed by its ordered original pair indices.

    Each distinct expert gets one contiguous tile. The second output holds
    the gate/up and down threadgroup grids sized by the GPU for this round.
    """
    rows, top_k = ids.shape
    pairs = rows * top_k
    if not 0 < rows <= 32 or not 0 < pairs <= 1024:
        raise ValueError("expert assignments must fit one threadgroup")
    threads = ((pairs + 31) // 32) * 32
    return _group_kernel()(
        inputs=[ids],
        template=[
            ("Rows", rows),
            ("TopK", top_k),
            ("GateOutputs", gate_outputs),
            ("DownOutputs", down_outputs),
        ],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(pairs, rows + 2), (2, 3)],
        output_dtypes=[mx.uint32, mx.uint32],
    )


def check_grouping():
    """Each expert's live grid must visit precisely its original row and slot pairs."""
    ids = [[3, 1], [7, 3], [1, 2], [3, 7]]
    groups, grids = group_pairs(mx.array(ids, mx.uint32), 16, 24)
    by_expert = {}
    for i, expert in enumerate(e for row in ids for e in row):
        by_expert.setdefault(expert, []).append(i)
    expected = list(by_expert.values())
    actual = [row[2:2 + row[0]] for row in groups.tolist() if row[0]]
    if actual != expected or grids.tolist() != [[2, len(expected), 1], [3, len(expected), 1]]:
        return "the live expert groups or dispatch grids differ from the router assignments"
    return None


@lru_cache(maxsize=32)
def _project_kernel(per_pair, inputs, outputs):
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
    register_dot = (
        text[start:end]
        .replace(signature, "inline U cohort_dot(")
        .replace("const device ", "const thread ")
    )
    return mx.fast.metal_kernel(
        name="mtplx_cohort_expert_product_down"
        if per_pair
        else "mtplx_cohort_expert_product_input",
        input_names=["x", "weights", "scales", "biases", "ids", "groups", "live_grids"],
        output_names=["y"],
        header=(
            text
            + "\n"
            + register_dot
            + f"\nconstant int CohortInputs={inputs}, CohortOutputs={outputs};\n"
        ),
        source=_PROJECT,
    )


def project(matrix, shape: Product, form, x, ids, groups, *, per_pair=False):
    """One output per original pair. The down product reads each pair's own vector."""
    rows, top_k = ids.shape
    bits, group_size = shape.packing.bits, shape.packing.group
    if form not in (products.PLAIN, products.FAST):
        raise ValueError(f"ungrouped scalar arithmetic {form}")
    packs = 2 if form == products.FAST and bits != 2 else 1
    values = ({3: 8, 5: 8, 6: 4}.get(bits) or 32 // bits) * packs
    if shape.inputs % (32 * values) or group_size % values or shape.outputs % 8:
        raise ValueError("the scalar product has a partial SIMD tile")
    table, grids = groups
    return _project_kernel(per_pair, shape.inputs, shape.outputs)(
        inputs=[x, matrix.weight, matrix.scales, matrix.biases, ids, table, grids],
        template=[
            ("T", x.dtype),
            ("Inputs", shape.inputs),
            ("Outputs", shape.outputs),
            ("Rows", rows),
            ("TopK", top_k),
            ("GroupSize", group_size),
            ("Bits", bits),
            ("Packs", packs),
            ("PerPair", per_pair),
            ("Fast", form == products.FAST),
        ],
        grid=(64 * (shape.outputs // 8), rows * top_k, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, top_k, shape.outputs)],
        output_dtypes=[x.dtype],
    )[0]


def block_output(binding, plan, residuals, inputs):
    """The scalar plan's arithmetic, with the routed gate, up and down grouped across sessions."""
    from . import ending, front, tables, tail

    block, g = binding.block, binding.geometry
    width = int(inputs[0].shape[1])
    rows = width * len(inputs)
    flat = mx.concatenate(inputs, axis=0).reshape(rows, g.hidden)
    logits, shared_logit, shared_h = front.launch(block, g, plan.front, flat)[:3]
    ids, scores = tail.launch(g, logits)[:2]
    groups = group_pairs(ids, g.inter, g.hidden)
    routed = block.switch_mlp
    gate = project(
        routed.gate_proj, g.routed_in, plan.routed["routed_in"], flat, ids, groups
    )
    up = project(
        routed.up_proj, g.routed_up, plan.routed["routed_up"], flat, ids, groups
    )
    activated = (
        tables.activation(g.dtype)[gate.view(mx.uint16)].astype(mx.float32)
        * up.astype(mx.float32)
    ).astype(g.dtype)
    down = project(
        routed.down_proj,
        g.routed_down,
        plan.ending["routed_down"],
        activated,
        ids,
        groups,
        per_pair=True,
    )
    residual = mx.concatenate(residuals).reshape(rows, g.hidden)
    output = ending.cohort_ending(
        block,
        g,
        plan.ending["shared_down"],
        down,
        scores,
        shared_h,
        shared_logit,
        residual,
    )
    output = output.reshape(len(inputs), width, g.hidden)
    return [output[i : i + 1] for i in range(len(inputs))]
