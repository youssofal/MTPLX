"""Static gates for the production QSA prefill Metal module.

These tests intentionally read and parse the module instead of importing it.
They are safe on hosts without MLX/Metal and cannot compile or dispatch a
kernel.  Numeric Metal parity belongs to the later operator-controlled gate.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.metal_source import module_source

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "mtplx" / "kernels" / "qsa_prefill_flash.py"
MODULE_TEXT = module_source(MODULE_PATH)
MODULE_TREE = ast.parse(MODULE_TEXT, filename=str(MODULE_PATH))


def _assignment(name: str) -> ast.expr:
    for node in MODULE_TREE.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id == name for target in targets
            ):
                assert node.value is not None
                return node.value
    raise AssertionError(f"missing module assignment {name}")


def _literal(name: str):
    return ast.literal_eval(_assignment(name))


def _function_source(name: str) -> str:
    for node in MODULE_TREE.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return ast.get_source_segment(MODULE_TEXT, node) or ""
    raise AssertionError(f"missing function {name}")


def test_production_geometry_is_narrow_and_explicit():
    assert _literal("_BATCH") == 1
    assert _literal("_Q_HEADS") == 24
    assert _literal("_KV_HEADS") == 2
    assert _literal("_GQA") == 12
    assert _literal("_HEAD_DIM") == 256
    assert _literal("_MAX_CONTEXT") == 1_048_576
    assert _literal("_COMPRESS_RATIO") == 4
    assert _literal("_TOP_K_BLOCKS") == 512
    assert _literal("_M_ROWS") == 16
    assert _literal("_TILE_BLOCKS") == 8
    assert _literal("_SIMD_WIDTH") == 32
    assert _literal("_EXPECTED_SCALE") == 0.0625

    assert ast.unparse(_assignment("_TOKENS_PER_TILE")) == (
        "_TILE_BLOCKS * _COMPRESS_RATIO"
    )
    assert ast.unparse(_assignment("_THREADS")) == "_SIMD_WIDTH"


SOURCES = ("_SOURCE", "_STAGED_SOURCE")


def test_both_sources_are_one_m16_n32_tensorops_simdgroup_per_row_and_kv_head():
    header = _literal("_HEADER")
    assert "MetalPerformancePrimitives/MetalPerformancePrimitives.h" in header
    assert "qsa_nax_coord" in header
    for name in SOURCES:
        source = _literal(name)
        assert "constexpr int TOKENS_PER_TILE = 32" in source, name
        assert "constexpr int TILE_BLOCKS = TOKENS_PER_TILE / BLOCK_TOKENS" in source
        assert "uint local_active_slots = 0u" in source
        assert "const uint active_blocks = simd_max(local_active_slots)" in source
        assert "block_id >= 0 && block_id < complete_blocks" in source
        assert "const int active_selected_tiles" in source
        assert "const int active_tiles" in source
        assert "const int row = work / KV_HEADS" in source
        assert "const int kv_head = work - row * KV_HEADS" in source
        assert "mpp::tensor_ops::matmul2d_descriptor(" in source
        assert "16, 32, 16, false, true, true" in source
        # macOS 27 SDK: the destination tensor strips the address space.
        assert "metal::remove_addrspace_t<decltype(" in source

        # All potentially non-contiguous inputs use the strides injected by MLX.
        for stride_name in (
            "q_strides",
            "k_strides",
            "v_strides",
            "block_ids_strides",
            "block_valid_strides",
        ):
            assert stride_name in source, (name, stride_name)

    kernel_factory = _function_source("_kernel")
    for input_name in ('"q"', '"k"', '"v"', '"block_ids"', '"block_valid"'):
        assert input_name in kernel_factory
    assert "ensure_row_contiguous=False" in kernel_factory

    forbidden = (
        "mx.take",
        "scaled_dot_product_attention",
        "dense_mask",
        "concatenate",
    )
    implementation = _function_source("qsa_prefill_flash")
    for token in forbidden:
        for name in SOURCES:
            assert token not in _literal(name)
        assert token not in implementation


def test_direct_source_reads_the_cache_in_place_without_threadgroup_memory():
    source = _literal("_SOURCE")
    # Two descriptors: QK with a transposed right operand, PV without, so V is
    # read in its natural [token, dim] layout and never staged as V-transpose.
    assert "16, 32, 16, false, false, true" in source
    assert "mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk" in source
    assert "mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv" in source
    assert source.count("mm_qk.run(qk_a, qk_b, qk_c)") == 1
    assert source.count("mm_pv.run(pv_a, pv_b, pv_c)") == 1
    # No staging: no threadgroup allocation, no threadgroup barrier.
    assert "threadgroup T" not in source
    assert "simdgroup_barrier" not in source
    assert "tg_tile" not in source
    # The query fragments are read once per threadgroup, not once per tile.
    assert "T q_frag[D_FRAGS][QSA_ELEMS_PER_FRAG]" in source
    assert source.index("T q_frag[D_FRAGS]") < source.index(
        "for (int tile_index = 0; tile_index < active_tiles; ++tile_index)"
    )
    # Production layout takes vector reads; any other feature stride takes the
    # strided reads. One loop-invariant branch, uniform across the simdgroup.
    assert "const bool unit_stride = q_strides[3] == 1 && k_strides[3] == 1 &&" in source
    assert "k[k_at + size_t(col)]" in source
    assert "k[k_at + size_t(col) * k_strides[3]]" in source
    assert "v[v_at + size_t(col)]" in source
    assert "v[v_at + size_t(col) * v_strides[3]]" in source
    # The selection itself never substitutes for causality: a producer bug
    # cannot make an incomplete/future block visible, and an invalid slot
    # never produces a cache address.
    assert source.index("block_id < complete_blocks") < source.index("k[k_at")
    assert "block_token[local_block] = ok ? block_id * BLOCK_TOKENS : -1" in source
    assert "if (token >= 0) {" in source


def test_staged_source_is_the_2_11_3_kernel_kept_as_the_rollback():
    source = _literal("_STAGED_SOURCE")
    assert "constexpr int M_ROWS = 16" in source
    assert "(TOP_K_BLOCKS + TILE_BLOCKS - 1) / TILE_BLOCKS" in source
    assert "mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup>" in source
    assert source.count("mm.run(ct_a, ct_b, ct_c)") == 2

    # Exactly one 32xHEAD_DIM T tile exists. It is K row-major first and then the
    # same allocation is overwritten as V^T for PV.
    assert source.count("threadgroup T tg_tile[TOKENS_PER_TILE * HEAD_DIM]") == 1
    assert "threadgroup T tile_k" not in source
    assert "threadgroup T tile_v" not in source
    k_store = "tg_tile[token_slot * HEAD_DIM + dim]"
    vt_store = "tg_tile[dim * TOKENS_PER_TILE + token_slot]"
    assert k_store in source
    assert vt_store in source
    assert source.index(k_store) < source.index(vt_store)
    assert "simdgroup_barrier(mem_flags::mem_threadgroup)" in source

    assert "if (k_strides[3] == 1 && (HEAD_DIM % 256) == 0)" in source
    assert "if (v_strides[3] == 1 && (HEAD_DIM % 256) == 0)" in source
    assert "struct alignas(sizeof(T)) QSAReadVector8" in source
    assert "uchar bytes[sizeof(T) * 8]" in source
    assert "threadgroup QSAReadVector8" in source
    assert "thread QSAReadVector8" in source
    assert source.count("const device QSAReadVector8") == 2
    assert "const device vec<T, 4>" not in source
    assert "int dim0 = int(lane) * 8" in source
    assert "for (int dim = int(lane); dim < HEAD_DIM; dim += 32)" in source
    assert source.index("block_id < complete_blocks") < source.index("k[k_at]")


def test_both_sources_recheck_validity_and_add_only_the_visible_causal_tail():
    for name in SOURCES:
        source = _literal(name)
        assert "bool(block_valid[valid_at])" in source, name
        assert "block_id >= 0 && block_id < complete_blocks" in source
        assert "const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS" in source
        assert "const int tail_start = complete_blocks * BLOCK_TOKENS" in source
        assert "const int tail_count = query_pos + 1 - tail_start" in source
        assert "tile_index == active_selected_tiles" in source
        assert "tile_index < active_tiles" in source
    assert (
        "token_valid = token_slot < tail_count && token < total_tokens"
        in _literal("_STAGED_SOURCE")
    )
    direct = _literal("_SOURCE")
    assert "token = (token_slot < tail_count && t < total_tokens) ? t : -1" in direct
    assert (
        "token_valid = token_slot < tail_count &&"
        "\n                            tail_start + token_slot < total_tokens" in direct
    )


def test_both_sources_use_fp32_online_softmax_and_tensorops_pv():
    for name in SOURCES:
        source = _literal(name)
        assert "float row_max[2]" in source, name
        assert "float row_sum[2]" in source
        assert "float out_frag[OUT_GROUPS][2][QSA_ELEMS_PER_FRAG]" in source
        assert "float probabilities[2][QSA_ELEMS_PER_FRAG]" in source
        assert "const float new_max = metal::max(row_max[row_part], tile_max)" in source
        assert "metal::exp(row_max[row_part] - new_max)" in source
        assert "metal::exp(score - new_max)" in source
        assert (
            "row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum"
            in source
        )
        assert "const float factor = correction[row_part]" in source
        assert (
            "row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f" in source
        )
        # No decode-style scalar token loop remains in either source.
        assert "dot_partial" not in source
        assert "simd_sum" not in source
        assert "TOP_K_BLOCKS * HEAD_DIM" not in source
        assert "Q_HEADS * TOP_K_BLOCKS" not in source

    staged = _literal("_STAGED_SOURCE")
    assert (
        "out_frag[group][dim_half]"
        "\n                                [row_part * QSA_ELEM_COLS + col] *= factor"
        in staged
    )
    assert "ct_a[row_part * QSA_ELEM_COLS + col] = T(" in staged
    # Direct: the rescale of the running output rides in the destination load
    # (the same fp32 multiply), and the probabilities enter PV in T.
    direct = _literal("_SOURCE")
    assert "pv_c[at] = out_frag[group][0][at] * factor" in direct
    assert "pv_c[QSA_ELEMS_PER_FRAG + at] = out_frag[group][1][at] * factor" in direct
    assert "pv_a[elem] = T(probabilities[token_half][elem])" in direct


def test_the_source_switch_defaults_to_split_and_keeps_both_older_sources():
    assert _literal("_KERNEL_VARIANTS") == ("split", "direct", "staged")
    assert _literal("_DEFAULT_VARIANT") == "split"
    variant = _function_source("_kernel_variant")
    assert 'os.environ.get("MTPLX_QSA_PREFILL_FLASH_KERNEL") or ""' in variant
    assert "return raw if raw in _KERNEL_VARIANTS else _DEFAULT_VARIANT" in variant
    factory = _function_source("_kernel")
    assert "header, source = _SPLIT_HEADER, _SPLIT_SOURCE" in factory
    assert "header, source = _HEADER, (_STAGED_SOURCE if staged else _SOURCE)" in factory
    assert '"" if staged else "_direct"' in factory
    entry = _function_source("qsa_prefill_flash")
    assert "variant = _kernel_variant()" in entry
    assert "out = _split_checked(queries, keys, values, block_ids, block_valid, **arguments)" in entry
    # A call the split source hands back is served by the direct source.
    assert 'variant = "direct"' in entry
    assert "return _launch(variant, queries, keys, values, block_ids, block_valid, **arguments)" in entry


def test_the_split_source_is_checked_on_first_use_and_counts_what_it_hands_back():
    checked = _function_source("_split_checked")
    assert "_SPLIT_CHECKED.get(key)" in checked
    assert "in_compiled_step_body" in checked
    assert '_launch(\n            "direct"' in checked
    assert "_SPLIT_RMS_BOUND" in checked and "_SPLIT_MAX_BOUND" in checked
    assert "mx.isfinite(ours)" in checked
    for counter in ("split_fallbacks", "split_checks", "split_unchecked_calls", "split_calls"):
        assert f'_STATS["{counter}"] += 1' in checked, counter
    assert '_STATS["split_check_failures"] += 1' in _function_source("_split_fail")


def test_the_split_source_is_two_simdgroups_a_row_and_kv_head_each_owning_half_the_dims():
    source = _literal("_SPLIT_SOURCE")
    # The header is the shared one plus the split source's own helpers.
    header_node = _assignment("_SPLIT_HEADER")
    assert ast.unparse(header_node.left) == "_HEADER"
    header = ast.literal_eval(header_node.right)
    assert ast.unparse(_assignment("_SPLIT_THREADS")) == "2 * _SIMD_WIDTH"
    assert "const int dim_half_owned = int(thread_at >> 5)" in source
    assert "const int row = work / KV_HEADS" in source
    assert "const int kv_head = work - row * KV_HEADS" in source
    # Products of 32 head dims and of 16 tokens in two pieces.
    assert "16, 32, 32, false, true, true" in source
    assert "16, 32, 32, false, false, true" in source
    assert source.count("mm_qk.run(qk_a, qk_b, qk_c)") == 1
    assert header.count("mm_pv.run(pv_a, pv_b, DEST)") == 2
    assert "p_low[elem] = PT(probabilities[elem] - float(high))" in source
    # The halves meet through 4 KiB of threadgroup memory, two barriers a tile.
    assert "threadgroup float exchange[2 * EXCHANGE]" in source
    assert source.count("threadgroup_barrier(mem_flags::mem_threadgroup)") == 2
    # Same selection semantics as the other two sources.
    assert "uint local_active_slots = 0u" in source
    assert source.count("block_id >= 0 && block_id < complete_blocks") == 3
    assert "metal::remove_addrspace_t<decltype(" in source
    for stride_name in ("q_strides", "k_strides", "v_strides", "block_ids_strides", "block_valid_strides"):
        assert stride_name in source, stride_name
    for token in ("mx.take", "scaled_dot_product_attention", "dense_mask", "concatenate"):
        assert token not in source and token not in header


def test_wrapper_launch_and_output_contract_match_one_tg_per_row_and_kv_head():
    implementation = _function_source("_launch")
    assert "threads = _SPLIT_THREADS if split else _THREADS" in implementation
    assert "grid=(rows * kv_heads * threads, 1, 1)" in implementation
    assert "threadgroup=(threads, 1, 1)" in implementation
    assert "output_shapes=[(batch, query_heads, rows, head_dim)]" in implementation
    assert "output_dtypes=[queries.dtype]" in implementation
    assert 'template = [("T", queries.dtype)]' in implementation
    assert 'template += [("PT", mx.float16)]' in implementation
    assert '("HEAD_DIM", head_dim)' in implementation
    assert '("KV_HEADS", kv_heads)' in implementation
    assert '("GQA", gqa)' in implementation
    assert '("BLOCK_TOKENS", ratio)' in implementation
    assert '("TOP_K_BLOCKS", top_k_blocks)' in implementation
    assert ".reshape(" not in implementation
    assert ".reshape(" not in _function_source("qsa_prefill_flash")


def test_validator_and_entry_point_fail_closed_outside_the_contract():
    validator = _function_source("_unsupported_reason")
    required_guards = (
        "_on_metal_device()",
        "qsa_indexer_select_nax_available()",
        "queries.ndim != 4",
        "block_ids.ndim != 2",
        "head_dim % 32 != 0",
        "1 <= gqa <= _M_ROWS",
        "queries.dtype not in _SUPPORTED_DTYPES",
        "block_ids.dtype != mx.int32",
        "block_valid.dtype != mx.bool_",
        "(rows, top_k_blocks)",
        "operator.index(pos_start)",
        "operator.index(total_tokens)",
        "operator.index(compress_ratio)",
        "32 % ratio_i != 0",
        "pos_start_i + rows != total_tokens_i",
        "total_tokens_i > capacity",
        "total_tokens_i > _MAX_CONTEXT",
        "total_tokens_i // ratio_i <= top_k_blocks",
        "scale_f <= 0.0",
    )
    for guard in required_guards:
        assert guard in validator

    # Dynamic tensor scalars are rejected rather than host-synchronized from
    # inside a future mx.compile region.
    assert "isinstance(pos_start, mx.array)" in validator
    assert "isinstance(total_tokens, mx.array)" in validator

    implementation = _function_source("qsa_prefill_flash")
    assert "reason = _unsupported_reason(" in implementation
    assert "if reason is not None:" in implementation
    assert 'raise ValueError(f"unsupported QSA prefill flash call: {reason}")' in (
        implementation
    )


def test_active_module_contains_no_retained_scalar_kernel_source():
    assert "_SCALAR_SOURCE" not in MODULE_TEXT
