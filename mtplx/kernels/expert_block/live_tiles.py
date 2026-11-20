"""Rank rounded router scores and dispatch just the selected expert tiles."""

from collections import defaultdict
from functools import lru_cache

import mlx.core as mx

from mtplx.engine import builder, runtime
from mtplx.engine.site import compare_outputs
from mtplx.kernels import launch_cuts, library_source
from mtplx.kernels.expert_block import products, routed, tables, tail
from mtplx.kernels.expert_block.geometry import pack

CUT = "verify_expert_grids"
_GRID_SLOT = 10

# Each router row uses the same elements per thread and SIMD reductions as
# the original softmax. Positive, rounded probabilities are monotone in their
# unsigned bits. The expert ID breaks a tie. Adding one reserves zero for
# candidates already selected.
_ROUTE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint warp = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = tid / ROW_THREADS;
    const uint local = tid % ROW_THREADS;
    const uint row_warp = local / 32;

    threadgroup float reduction[ROWS * ROW_WARPS];
    threadgroup uint winners[ROWS * TOP_K];
    threadgroup uint best_in_warp[ROWS * ROW_WARPS];
    threadgroup T kept_mass[ROWS * TOP_K];
    float values[READS];
    uint candidates[READS];
    float maximum = -INFINITY;
    for (uint j = 0; j < READS; ++j) {
        const uint expert = local * READS + j;
        values[j] = expert < EXPERTS ? float(logits[row * EXPERTS + expert]) : -INFINITY;
        if (values[j] > maximum) maximum = values[j];
    }
    maximum = simd_max(maximum);
    if (lane == 0) reduction[row * ROW_WARPS + row_warp] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < ROW_WARPS ? reduction[row * ROW_WARPS + lane] : -INFINITY);
    float total = 0;
    for (uint j = 0; j < READS; ++j) {
        values[j] = softmax_exp(values[j] - maximum);
        total += values[j];
    }
    total = simd_sum(total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) reduction[row * ROW_WARPS + row_warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = 1.0f / simd_sum(lane < ROW_WARPS ? reduction[row * ROW_WARPS + lane] : 0.0f);
    for (uint j = 0; j < READS; ++j) {
        const uint expert = local * READS + j;
        const T mass = T(values[j] * inverse);
        if (expert < EXPERTS) gates[row * EXPERTS + expert] = mass;
        candidates[j] = expert < EXPERTS ? (uint(as_type<ushort>(mass)) << 16) | (expert + 1) : 0;
    }
    for (uint rank = 0; rank < TOP_K; ++rank) {
        uint best = 0;
        for (uint j = 0; j < READS; ++j) best = max(best, candidates[j]);
        best = simd_max(best);
        if (lane == 0) best_in_warp[row * ROW_WARPS + row_warp] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint picked = simd_max(lane < ROW_WARPS ? best_in_warp[row * ROW_WARPS + lane] : 0u);
        const uint slot = row * TOP_K + TOP_K - rank - 1;
        if (local == 0) {
            winners[slot] = (picked & 0xffffu) - 1u;
            expert_ids[slot] = winners[slot];
            kept_mass[slot] = as_type<T>(ushort(picked >> 16));
        }
        for (uint j = 0; j < READS; ++j) if (candidates[j] == picked) candidates[j] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (local == 0) {
        T mass = T(0);
        for (uint j = 0; j < TOP_K; ++j) mass = T(float(mass) + float(kept_mass[row * TOP_K + j]));
        for (uint j = 0; j < TOP_K; ++j) {
            const T value = kept_mass[row * TOP_K + j];
            scores[row * TOP_K + j] = NORMALIZE ? T(float(value) / float(mass)) : value;
        }
    }

    // Every TILE-th occurrence of an expert owns its next tile. An exclusive
    // scan assigns consecutive tile indices before the owners fill them.
    threadgroup uint tile_counts[ROWS * ROW_WARPS];
    uint occurrence = 0;
    if (tid < PAIRS) {
        for (uint j = 0; j < tid; ++j) occurrence += winners[j] == winners[tid];
    }
    const uint owner = tid < PAIRS && occurrence % TILE == 0;
    uint tile = simd_prefix_exclusive_sum(owner);
    const uint count = simd_sum(owner);
    if (lane == 0) tile_counts[warp] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < warp; ++j) tile += tile_counts[j];
    if (owner) {
        constexpr uint header = DOWN_BLOCKS ? 2 : 0;
        const uint base = tile * (TILE + header);
        uint used = 0;
        for (uint j = tid; j < PAIRS && used < TILE; ++j) {
            if (winners[j] == winners[tid]) slots[base + header + used++] = j;
        }
        if (DOWN_BLOCKS) {
            slots[base] = used;
            slots[base + 1] = tid;
        }
        while (used < TILE) slots[base + header + used++] = PAIRS;
    }
    if (tid == 0) {
        uint live = 0;
        for (uint j = 0; j < ROWS * ROW_WARPS; ++j) live += tile_counts[j];
        dims[0] = BLOCKS;
        dims[1] = live;
        dims[2] = 1;
        if (DOWN_BLOCKS) { dims[3] = DOWN_BLOCKS; dims[4] = live; dims[5] = 1; }
    }
"""


@lru_cache(maxsize=None)
def _router(rows, experts, top_k, tile, blocks, normalize, down_blocks=0):
    row, reason = library_source.softmax_row()
    if row is None:
        raise ValueError(reason)
    threads = tail.threads(experts, row.reads)
    if rows * threads > 1024 or top_k > threads or experts >= (1 << 16):
        raise ValueError("router rows, expert IDs or tile owners exceed the kernel layout")
    sizes = dict(ROWS=rows, EXPERTS=experts, TOP_K=top_k, TILE=tile, BLOCKS=blocks, NORMALIZE=int(normalize),
                 READS=row.reads, ROW_THREADS=threads, ROW_WARPS=threads // 32, PAIRS=rows * top_k,
                 DOWN_BLOCKS=down_blocks)
    header = row.helpers + "\n" + "\n".join(f"constant uint {name} = {value};" for name, value in sizes.items())
    return mx.fast.metal_kernel(
        name=products.named("live_router", header, _ROUTE), header=header, source=_ROUTE,
        input_names=["logits"], output_names=["expert_ids", "scores", "gates", "slots", "dims"],
    ), rows * threads


@lru_cache(maxsize=None)
def _routed(g, rows, forms, tile):
    sizes = dict(TOP_K=g.top_k, IN_WORDS=g.routed_in.words, IN_GROUPS=g.routed_in.groups,
                 UP_WORDS=g.routed_up.words, UP_GROUPS=g.routed_up.groups, PAIRS=rows * g.top_k, TILE=tile)
    header = products.header(sizes, {"RIN": g.routed_in, "RUP": g.routed_up})
    source = f"""
        const uint sg = simdgroup_index_in_threadgroup % 2u;
        const uint lane = thread_index_in_simdgroup;
        const uint block = threadgroup_position_in_grid.x;
        const uint tile = threadgroup_position_in_grid.y;
        const bool grouped = threads_per_threadgroup.x > {products.THREADS}u;
        if (grouped && tile >= dims[1]) return;
        // The direct grid covers each actual pair exactly once. In an indirect
        // grid each pair of SIMD groups owns one member of this live tile.
        const uint pair = grouped ? slots[tile * uint(EB_TILE) + simdgroup_index_in_threadgroup / 2u] : tile;
        if (pair < uint(EB_PAIRS)) {{
            const size_t expert = size_t(expert_ids[pair]);
            {routed._products(g, forms)}
        }}
        threadgroup_barrier(mem_flags::mem_device);
        if (pair < uint(EB_PAIRS) && lane == 0u) {{ {routed._ACTIVATE} }}
    """
    name = products.named("live_routed", header, source)
    builder.register_indirect_grid(name, _GRID_SLOT, (products.THREADS * tile, 1, 1))
    return mx.fast.metal_kernel(
        name=name, header=header, source=source,
        input_names=["x", "in_w", "in_s", "in_b", "up_w", "up_s", "up_b", "expert_ids", "activation", "slots", "dims"],
        output_names=["routed_h", "in_raw", "up_raw"],
    )


def route(g, logits, tile, *, down_blocks=0):
    """Rank the live rows and emit the original pair positions and GPU dispatch dimensions."""
    rows = logits.shape[0]
    router, threads = _router(rows, g.experts, g.top_k, tile, products.blocks(g.inter), g.norm_topk, down_blocks)
    return router(
        inputs=[logits], template=[("T", g.dtype)], grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(rows, g.top_k), (rows, g.top_k), (rows, g.experts),
                       (rows * g.top_k, tile + (2 if down_blocks else 0)), (2, 3) if down_blocks else (3,)],
        output_dtypes=[mx.uint32, g.dtype, g.dtype, mx.uint32, mx.uint32],
    )


def launch(block, g, forms, x, logits, tile):
    rows = x.shape[0]
    pairs, blocks = rows * g.top_k, products.blocks(g.inter)
    ids, scores, gates, slots, dims = route(g, logits, tile)
    experts = block.switch_mlp
    threads = products.THREADS
    samples = _routed(g, rows, tuple(forms[name] for name in routed.NAMES), tile)(
        inputs=[x, *pack(experts.gate_proj), *pack(experts.up_proj), ids, tables.activation(g.dtype), slots, dims],
        template=[("T", g.dtype)], grid=(threads * blocks, pairs, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(rows, g.top_k, g.inter)] * 3, output_dtypes=[g.dtype] * 3,
    )
    return [ids, scores, gates, *samples]


def _choice(g, bindings, rows, context, plan, proofs):
    """Price MLX's exact per-pair grid and the native grouped grid against the current block."""
    from dataclasses import replace
    from mlx.utils import tree_flatten

    x = mx.random.normal((rows, g.hidden), key=mx.random.key(7128 + rows)).astype(g.dtype)
    logits = tail._cases(g, rows, 4517 + rows)
    endpoints = [bindings[0].block] if len(bindings) == 1 else [bindings[0].block, bindings[-1].block]

    def functions(block, tile):
        def current(x, scores):
            ids, kept, gates = tail.launch(g, scores)
            return [ids, kept, gates, *routed.launch(block, g, plan.routed, x, ids)]

        def candidate(x, scores):
            return launch(block, g, plan.routed, x, scores, tile)

        return (mx.compile(current), mx.compile(candidate)) if context == tables.COMPILED else (current, candidate)

    for tile in (2, 4):
        bench = []

        def prove():
            engine = runtime.Engine(label="expert grid first use")
            mx.eval(x, logits)
            for block in endpoints:
                functions_ = functions(block, tile)
                weights = [a for _, a in tree_flatten(block.parameters())] + [tables.activation(g.dtype)]
                mx.eval(weights)
                engine.pin(weights)
                inputs = [x, logits[0]]
                recorded = []
                for fn in functions_:
                    mx.eval(fn(*inputs))
                    program, _ = engine.record_function(fn, inputs, name=CUT)
                    recorded.append(program)
                ir = recorded[-1].ir
                indirect = [s for s in ir.steps if s.indirect_grid is not None]
                if len(indirect) != 1:
                    return None, "the expert product has no unique live dispatch grid"
                step = indirect[0]
                direct = replace(step, indirect_grid=None, dispatch=(
                    "threads", (products.THREADS * products.blocks(g.inter), rows * g.top_k, 1), (products.THREADS, 1, 1),
                ))
                recorded.append(engine.seal(replace(ir, steps=[direct if s is step else s for s in ir.steps])))
                parent, candidate = functions_
                for scores in logits:
                    expected = parent(x, scores)
                    actual = candidate(x, scores)
                    for found in (actual, engine.run(recorded[1], [x, scores])):
                        failure = compare_outputs(found, expected)
                        if failure is not None:
                            return None, f"expert IDs, scores, gates or projected row differs: {failure}"
                if block is endpoints[0]:
                    bench.extend((engine, recorded))
            return tile, None

        def race(_):
            engine, programs = bench
            pairs = []
            for scores in (logits[0], logits[-1]):
                inputs = [x, scores]
                times = [[] for _ in programs]
                for i in range(6):
                    order = range(3) if i % 2 == 0 else reversed(range(3))
                    for j in order:
                        engine.run(programs[j], inputs)
                        if i:
                            times[j].append(engine.last_run()["gpu_ns"])
                pairs.append((min(times[0]), max(min(times[1]), min(times[2]))))
            return max(pairs, key=lambda pair: pair[1] / pair[0])

        key = [g.proof_shape(), rows, context, sorted(plan.routed.items()), tile]
        result, reason = proofs.decide(CUT, key, prove, race=race)
        if result is not None:
            return result
        launch_cuts.declined(CUT, f"{rows} rows, {context}, {tile}-row tiles: {reason}")
    return None


def install(layers, proofs):
    from mtplx.kernels import expert_block

    if not launch_cuts.serves(CUT):
        return
    groups = defaultdict(list)
    for layer in layers:
        binding = getattr(layer, expert_block._ATTR, None)
        if binding is not None:
            groups[binding.geometry].append(binding)
    if not groups:
        launch_cuts.declined(CUT, "no bound expert block")
    for g, bindings in groups.items():
        chosen = {}
        first = bindings[0]
        for rows in first.widths:
            if rows < 2:
                continue  # each expert of a single row is distinct
            for context in (tables.EAGER, tables.COMPILED):
                plan = first.wide.get((rows, context)) or expert_block._PLANS.get((g, rows, context))
                if plan is not None and plan.tail and plan.routed:
                    tile = _choice(g, bindings, rows, context, plan, proofs)
                    if tile is not None:
                        chosen[rows, context] = (tile, tuple(sorted(plan.routed.items())))
        for binding in bindings:
            binding.live_tiles = chosen


def _probe():
    if not runtime.available() or not getattr(runtime.native_module(), "SUPPORTS_INDIRECT_DISPATCH", False):
        return "native engine cannot replay the GPU grid"
    return library_source.softmax_row()[1]


launch_cuts.register(CUT, "A", "form only the selected expert tiles and replay their GPU-sized product",
                     _probe, replay_markers=("mtplx_expert_block_live_routed_",))
