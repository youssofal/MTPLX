"""Rank rounded router scores and dispatch just the selected expert tiles."""

from collections import defaultdict
from functools import lru_cache

import mlx.core as mx

from mtplx.engine import builder, runtime
from mtplx.engine.site import compare_outputs
from mtplx.kernels import launch_cuts, library_source
from mtplx.kernels.first_use import Mismatch, gpu_minima
from mtplx.kernels.expert_block import products, routed, tables, tail
from mtplx.kernels.expert_block.geometry import pack
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CUT = "verify_expert_grids"
_GRID_SLOT = 10

# Each router row uses the same elements per thread and SIMD reductions as
# the original softmax. Positive, rounded probabilities are monotone in their
# unsigned bits. The expert ID breaks a tie. Adding one reserves zero for
# candidates already selected.
_ROUTE = _METAL["_ROUTE"]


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
def _routed(g, rows, forms, tile, indirect=True):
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
    name = products.named("live_routed" if indirect else "live_routed_per_pair", header, source)
    if indirect:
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


def launch(block, g, forms, x, logits, tile, *, indirect=True):
    rows = x.shape[0]
    pairs, blocks = rows * g.top_k, products.blocks(g.inter)
    ids, scores, gates, slots, dims = route(g, logits, tile)
    experts = block.switch_mlp
    threads = products.THREADS
    samples = _routed(g, rows, tuple(forms[name] for name in routed.NAMES), tile, indirect)(
        inputs=[x, *pack(experts.gate_proj), *pack(experts.up_proj), ids, tables.activation(g.dtype), slots, dims],
        template=[("T", g.dtype)], grid=(threads * blocks, pairs, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(rows, g.top_k, g.inter)] * 3, output_dtypes=[g.dtype] * 3,
    )
    return [ids, scores, gates, *samples]


def _choice(g, bindings, rows, context, plan, proofs):
    """Price MLX's exact per-pair grid and the native grouped grid against the current block."""
    from mlx.utils import tree_flatten

    x = mx.random.normal((rows, g.hidden), key=mx.random.key(7128 + rows)).astype(g.dtype)
    logits = tail._cases(g, rows, 4517 + rows)
    endpoints = (bindings[0].block, bindings[-1].block) if len(bindings) > 1 else (bindings[0].block,)

    def functions(block, tile, indirect=True):
        def current(x, scores):
            ids, kept, gates = tail.launch(g, scores)
            return [ids, kept, gates, *routed.launch(block, g, plan.routed, x, ids)]

        def candidate(x, scores):
            return launch(block, g, plan.routed, x, scores, tile, indirect=indirect)

        return (mx.compile(current), mx.compile(candidate)) if context == tables.COMPILED else (current, candidate)

    for tile in (2, 4):
        key = [g.proof_shape(), rows, context, sorted(plan.routed.items()), tile]
        def prove():
            engine = runtime.Engine(label="expert grid first use")
            mx.eval(x, logits)
            for block in endpoints:
                parent, candidate = functions(block, tile)
                weights = [a for _, a in tree_flatten(block.parameters())] + [tables.activation(g.dtype)]
                mx.eval(weights)
                engine.pin(weights)
                mx.eval(candidate(x, logits[0]))
                program, _ = engine.record_function(candidate, [x, logits[0]], name=CUT)
                if sum(s.indirect_grid is not None for s in program.ir.steps) != 1:
                    return None, "the expert product has no unique live dispatch grid"
                for scores in logits:
                    expected = parent(x, scores)
                    for found in (candidate(x, scores), engine.run(program, [x, scores])):
                        failure = compare_outputs(found, expected)
                        if failure is not None:
                            return None, Mismatch(f"expert IDs, scores, gates or projected row differs: {failure}")
            return tile, None

        result, reason = proofs.decide(CUT, key, prove)
        if result is not None:
            first = endpoints[0]
            pinned = [a for _, a in tree_flatten(first.parameters())] + [tables.activation(g.dtype)]
            for indirect, pattern in ((True, 0), (False, 0), (True, -1), (False, -1)):
                current, candidate = functions(first, tile, indirect)
                result, reason = proofs.decide(
                    CUT, [*key, "live" if indirect else "per_pair", "spread" if pattern == 0 else "shared"],
                    lambda tile=tile: (tile, None),
                    race=lambda _, now=(current, candidate, [x, logits[pattern]]): gpu_minima(*now, pinned=pinned),
                )
                if result is None:
                    break
            if result is not None:
                return tile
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
                plan = first.wide.get((rows, context)) or first.plans.get((rows, context))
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


from mtplx.kernels.expert_block import bind_experts


launch_cuts.register(CUT, "A", "form only the selected expert tiles and replay their GPU-sized product",
                     _probe, bind_hybrid=bind_experts, replay_markers=("mtplx_expert_block_live_routed_",))
