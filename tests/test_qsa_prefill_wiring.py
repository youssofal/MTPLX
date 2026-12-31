"""MLX-free wiring gates for the end-to-end QSA large-prefill lane."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "mtplx" / "models" / "qwen4_exp.py"
PROFILES_PATH = ROOT / "mtplx" / "profiles.py"
MODEL_TEXT = MODEL_PATH.read_text(encoding="utf-8")
MODEL_TREE = ast.parse(MODEL_TEXT, filename=str(MODEL_PATH))


def _top_function(name: str) -> ast.FunctionDef:
    return next(
        node
        for node in MODEL_TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _class_method(class_name: str, method_name: str) -> ast.FunctionDef:
    cls = next(
        node
        for node in MODEL_TREE.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )


def _source(node: ast.AST) -> str:
    value = ast.get_source_segment(MODEL_TEXT, node)
    assert value is not None
    return value


def test_large_prefill_is_phase_gated_with_device_scoped_auto_default():
    enabled = _source(_top_function("_qsa_prefill_enabled"))
    route = _source(_top_function("_qsa_large_prefill_enabled"))
    selector_floor = _source(_top_function("_qsa_prefill_min_context"))
    flash_floor = _source(_top_function("_qsa_prefill_flash_min_context"))
    flash_route = _source(_top_function("_qsa_prefill_flash_attention_enabled"))
    # Explicit env wins both ways; unset resolves auto through the flash
    # kernel's own device gate (NAX machines on, everything else off until
    # the portable tier carries its own hardware receipts).
    assert 'raw in {"1", "true", "yes", "on"}' in enabled
    assert 'raw in {"0", "false", "no", "off"}' in enabled
    assert "qsa_prefill_lane_auto_supported()" in enabled
    assert 'current_attention_phase() == "prefill"' in route
    assert "int(rows) >= _qsa_prefill_min_rows()" in route
    # The gate reads the EARLIEST query's history.  Since 2026-09-18 the floor
    # passes through _qsa_prefill_crossover, which may only LOWER it, and only
    # for forwards of 2,048 rows or more (MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT;
    # the row floor has an A/B switch, off by default).
    assert "int(total_tokens) - int(rows) >= _qsa_prefill_floor(rows)" in route
    # Since 2026-11-11 a forward of 2,048 rows or more is also past the
    # crossover when the context it REACHES is: it can only admit.
    assert "or _qsa_prefill_reaches_wide_crossover(rows, total_tokens)" in route
    reaches = _source(_top_function("_qsa_prefill_reaches_wide_crossover"))
    assert "wide >= 2049" in reaches
    assert "int(rows) >= _QSA_PREFILL_WIDE_ROWS" in reaches
    assert "int(total_tokens) >= wide" in reaches
    assert "_qsa_prefill_crossover(rows, _qsa_prefill_min_context())" in _source(
        _top_function("_qsa_prefill_floor")
    )
    crossover = _source(_top_function("_qsa_prefill_crossover"))
    assert "int(rows) >= _qsa_prefill_lowered_min_rows()" in crossover
    lowered = _source(_top_function("_qsa_prefill_lowered_min_rows"))
    assert 'os.environ.get("MTPLX_QSA_PREFILL_LOWERED_MIN_ROWS")' in lowered
    assert "else _QSA_PREFILL_WIDE_ROWS" in lowered
    assert "return min(int(general), wide)" in crossover
    assert "return int(general)" in crossover
    assert 'os.environ.get("MTPLX_QSA_PREFILL_MIN_CONTEXT") or 32768' in (
        selector_floor
    )
    # 32768 flash crossover: 2026-08-30 ABBA receipts (flat at the 32K rung
    # both orders, full win beyond) retired the conservative 65536.
    assert 'os.environ.get("MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT") or 32768' in (
        flash_floor
    )
    assert "_qsa_large_prefill_enabled(rows, total_tokens)" in flash_route
    assert (
        "int(total_tokens) - int(rows) >= _qsa_prefill_flash_floor(rows)"
        in flash_route
    )
    assert (
        "_qsa_prefill_crossover(rows, _qsa_prefill_flash_min_context())"
        in _source(_top_function("_qsa_prefill_flash_floor"))
    )


def test_prefill_lane_env_resolution_wins_over_auto(monkeypatch):
    import mtplx.models.qwen4_exp as qwen4_exp

    for auto in (True, False):
        monkeypatch.setattr(
            qwen4_exp, "qsa_prefill_lane_auto_supported", lambda a=auto: a
        )
        monkeypatch.setenv("MTPLX_QSA_PREFILL", "1")
        assert qwen4_exp._qsa_prefill_enabled() is True
        monkeypatch.setenv("MTPLX_QSA_PREFILL", "0")
        assert qwen4_exp._qsa_prefill_enabled() is False
        monkeypatch.delenv("MTPLX_QSA_PREFILL", raising=False)
        assert qwen4_exp._qsa_prefill_enabled() is auto


def test_serve_admission_prices_transients_by_resolved_lane():
    """The #393 dense transient term must be dropped when the lane serves.

    Measured 2026-08-30: 262K cold prefill peaked at 87.4 GB with the lane
    (weights + KV + aux + flat reserve), against the dense-priced ~115 GB
    that originally wedged the machine. Pricing the dense lane while the
    sparse lane serves would refuse a window the machine demonstrably holds.
    """

    server_text = (ROOT / "mtplx" / "server" / "openai.py").read_text(
        encoding="utf-8"
    )
    anchor = server_text.index("_plan_transient_per_token = _plan_transient_from_config")
    window = server_text[anchor : anchor + 700]
    assert "_qsa_prefill_enabled as _qsa_prefill_lane_resolved" in window
    assert "_qsa_prefill_lane_resolved()" in window
    assert "_plan_transient_per_token = 0" in window
    assert (
        '"prefill_transient_bytes_per_token": _plan_transient_per_token'
        in server_text
    )


def test_indexer_routes_large_prefill_to_compact_blocks_in_both_paths():
    eager = _source(_class_method("QSAIndexer", "_select_eager"))
    mode = _source(_class_method("QSAIndexer", "_compiled_mode"))
    compiled = _source(_class_method("QSAIndexer", "_call_rows_compiled"))
    rows = _source(_class_method("QSAIndexer", "_call_rows"))

    assert '("flash_prefill", block_ids, block_valid)' in eager
    assert "block_ids = mx.where(" in eager
    assert 'return "prefill_blocks"' in mode
    assert 'if mode == "prefill_blocks"' in compiled
    assert '("flash_prefill", block_ids, block_valid)' in compiled
    # The Metal block selector, behind the simd selector's first-use proof.
    assert "qsa_indexer_prefill_proof.blocks_metal(" in rows
    assert 'return ("flash_prefill", block_ids, block_valid)' in rows

    # The scalar row selector must never become the accidental large-S route.
    assert "and (decode or S < _qsa_prefill_min_rows())" in rows


def test_compile_capture_is_limited_to_the_full_chunk_widths():
    """One canonical width, plus the family's wide prefill rungs when the lane
    arms it (2026-09-18; the 3,072 rung 2026-11-12): one trace per full chunk
    width, never one per suffix tail."""

    supported = _source(_class_method("QSAIndexer", "_compiled_route_supported"))
    constructor = _source(_class_method("QSAIndexer", "_get_compiled_indexer_core"))
    assert (
        'mode not in ("prefill_blocks", "update_only")' in supported
        and "rows not in _qsa_prefill_compile_row_set()" in supported
    )
    row_set = _source(_top_function("_qsa_prefill_compile_row_set"))
    assert "rows = {_qsa_prefill_compile_rows()}" in row_set
    assert 'os.environ.get("MTPLX_QWEN4_PREFILL_WIDE_CHUNK")' in row_set
    assert "if wide > 2048:" in row_set
    assert "rows.update(_wide_prefill_rungs(wide))" in row_set
    assert 'mode == "update_only"' in supported
    assert 'current_attention_phase() == "prefill"' in supported
    assert (
        "prefill_score_workspace_bytes=_qsa_prefill_score_workspace_bytes()"
        in constructor
    )


def test_attention_consumes_blocks_directly_before_any_dense_ndim_path():
    call = _source(_class_method("Attention", "__call__"))
    assert "self._call_single_pre_o_proj(" in call
    attention = _source(_class_method("Attention", "_call_single_pre_o_proj"))
    branch = attention.index('sel_mask[0] == "flash_prefill"')
    dense_ndim = attention.index("sel_mask.ndim == 1")
    assert branch < dense_ndim
    assert "_qsa_flash_serves(" in attention
    assert "qsa_prefill_flash(" in attention
    serves = _source(_top_function("_qsa_flash_serves"))
    assert "_qsa_prefill_flash_attention_enabled(int(q.shape[2]), total_tokens)" in serves
    assert "qsa_prefill_flash_supported(" in serves
    assert "cache.kv.keys" in attention
    assert "cache.kv.values" in attention
    assert "_qsa_blocks_to_dense_mask(" in attention


@pytest.mark.parametrize("start, rows", [(0, 90), (1, 37), (601, 40), (4099, 64)])
def test_the_dense_mask_shows_a_row_its_chosen_blocks_and_its_own_open_one(start, rows):
    """Slots that are padded, invalid, past the chat or not complete before the row select nothing, and the mask of some
    rows is those rows of the whole mask: a long prompt's mask is made slice by slice."""

    import mlx.core as mx
    import numpy as np

    from mtplx.models.qwen4_exp import _qsa_blocks_to_dense_mask

    total, rnd = start + rows, np.random.default_rng(rows)
    ids, valid = rnd.integers(-2, total // 4 + 3, (rows, 24)).astype(np.int32), rnd.random((rows, 24)) < 0.8
    want = np.zeros((rows, total), dtype=bool)
    for row in range(rows):
        position = start + row
        complete = (position + 1) // 4
        want[row, 4 * complete : position + 1] = True
        for block, real in zip(ids[row], valid[row]):
            if real and 0 <= block < complete:
                want[row, 4 * block : 4 * block + 4] = True
    make = lambda a, b: np.array(_qsa_blocks_to_dense_mask(  # noqa: E731
        mx.array(ids[a:b]), mx.array(valid[a:b]), pos_start=start + a, total_tokens=total, compress_ratio=4))[0, 0]
    assert np.array_equal(make(0, rows), want)
    assert np.array_equal(make(8, 24), want[8:24])


def test_all_prefill_knobs_are_registered_for_validated_operator_overrides():
    profiles = PROFILES_PATH.read_text(encoding="utf-8")
    for key in (
        "MTPLX_QSA_PREFILL",
        "MTPLX_QSA_PREFILL_MIN_ROWS",
        "MTPLX_QSA_PREFILL_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT",
        "MTPLX_QSA_PREFILL_SCORE_MB",
        "MTPLX_QSA_PREFILL_COMPILE_ROWS",
    ):
        assert f'"{key}"' in profiles


def test_the_float32_dense_yardstick_is_a_switch_nobody_reads_unset(monkeypatch):
    """MTPLX_QWEN4_PREFILL_DENSE_F32: a measuring instrument for the exactness
    gate (dense prefill attention with float32 scores), off unless set."""

    import mlx.core as mx
    import numpy as np

    from mtplx.attention_context import attention_phase
    from mtplx.models import qwen4_exp

    mx.random.seed(5)
    rows, total = 40, 600
    q = (mx.random.normal((1, 4, rows, 16)) * 3.0).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, total, 16)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, total, 16)).astype(mx.bfloat16)
    mask = (mx.arange(total)[None, :] <= (total - rows + mx.arange(rows))[:, None])[None, None]
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_DENSE_F32", raising=False)
    with attention_phase("prefill"):
        assert not qwen4_exp._prefill_dense_float32_applies(q, mask)
        monkeypatch.setenv("MTPLX_QWEN4_PREFILL_DENSE_F32", "1")
        assert qwen4_exp._prefill_dense_float32_applies(q, mask)
        assert not qwen4_exp._prefill_dense_float32_applies(q, None)
        assert not qwen4_exp._prefill_dense_float32_applies(q[:, :, :8], mask[..., :8, :])
    assert not qwen4_exp._prefill_dense_float32_applies(q, mask)  # not a prefill forward
    monkeypatch.setattr(qwen4_exp, "_PREFILL_DENSE_F32_SLICE_ROWS", 16)
    got = qwen4_exp._prefill_dense_float32(q, k, v, scale=0.25, mask=mask)
    assert got.dtype == mx.bfloat16 and tuple(got.shape) == (1, 4, rows, 16)
    qn, kn, vn = (np.array(a[0].astype(mx.float32), dtype=np.float64) for a in (q, k, v))
    mn = np.array(mask[0, 0])
    worst = 0.0
    for head in range(4):
        scores = np.where(mn, (qn[head] @ kn[head // 2].T) * 0.25, -np.inf)
        p = np.exp(scores - scores.max(-1, keepdims=True))
        ref = (p / p.sum(-1, keepdims=True)) @ vn[head // 2]
        worst = max(worst, float(np.abs(np.array(got[0, head].astype(mx.float32)) - ref).max()))
    assert worst <= 2e-2  # bf16 rounding of the result only
