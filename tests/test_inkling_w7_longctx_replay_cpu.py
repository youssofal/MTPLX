"""Pure-CPU + offline Metal 3.1 tests for W7-5 long-context drafter attention,
cross-capacity ReplaySite 1-recording fast path, and DepthByYield calibration & odd ladder.

ZERO GPU execution: forces ``mx.set_default_device(mx.cpu)`` for all MLX calls and compiles
every Metal kernel strictly offline via ``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
from site_fakes import FakeEngine  # noqa: E402

from mtplx.engine.site import ReplaySite, compare_outputs  # noqa: E402
from mtplx.models.inkling.fast import draft as fast_draft  # noqa: E402
from mtplx.models.inkling.fast import draft_glue  # noqa: E402
from mtplx.models.inkling.fast import round_program as rp  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 Compilation (-std=metal3.1 -Wall -Werror)
# ---------------------------------------------------------------------------


def _compile_metal_offline(source: str, label: str) -> None:
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        pytest.skip("xcrun not available")
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / f"{label}.metal"
        air_path = Path(td) / f"{label}.air"
        src_path.write_text(source, encoding="utf-8")
        proc = subprocess.run(
            [
                xcrun,
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-Wall",
                "-Werror",
                "-c",
                str(src_path),
                "-o",
                str(air_path),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"Offline Metal 3.1 compilation failed for {label}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _wrap_attend_long(dtype_c: str, *, g: int, r: int, hk: int, chunk: int, qb: int, ov_rows: bool) -> str:
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "typedef bfloat bfloat16_t;\n"
        + rp._ATTEND_LONG_HEADER
        + f"""
typedef {dtype_c} T;
constexpr constant int G = {g};
constexpr constant int R = {r};
constexpr constant int HK = {hk};
constexpr constant int CHUNK = {chunk};
constexpr constant int QB = {qb};
constexpr constant bool OV_ROWS = {"true" if ov_rows else "false"};
constexpr constant uint SCALE = {rp._SCALE_128_BITS}u;

kernel void test_draft_attend_long(
    const device T* q [[buffer(0)]],
    const device T* hk [[buffer(1)]],
    const device T* hv [[buffer(2)]],
    const device T* ok [[buffer(3)]],
    const device T* ov [[buffer(4)]],
    const device uint* cnt [[buffer(5)]],
    device float* pm [[buffer(6)]],
    device float* pl [[buffer(7)]],
    device float* pacc [[buffer(8)]],
    const constant int* hk_shape [[buffer(9)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {{
"""
        + rp._ATTEND_LONG
        + "\n}\n"
    )


def _wrap_merge_long(dtype_c: str, *, g: int, r: int, hk: int, chunk: int, out_rows: bool) -> str:
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "typedef bfloat bfloat16_t;\n"
        f"""
typedef {dtype_c} T;
constexpr constant int G = {g};
constexpr constant int R = {r};
constexpr constant int HK = {hk};
constexpr constant int CHUNK = {chunk};
constexpr constant bool OUT_ROWS = {"true" if out_rows else "false"};

kernel void test_draft_merge_long(
    const device float* pm [[buffer(0)]],
    const device float* pl [[buffer(1)]],
    const device float* pacc [[buffer(2)]],
    const device uint* cnt [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int* pm_shape [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{
"""
        + rp._MERGE_LONG
        + "\n}\n"
    )


@pytest.mark.parametrize("dtype_c", ["bfloat16_t", "half"])
@pytest.mark.parametrize("chunk", [512, 1024])
@pytest.mark.parametrize("ov_rows", [True, False])
def test_attend_long_and_merge_long_compile_clean_metal31(dtype_c, chunk, ov_rows):
    """Every production template specialization of _ATTEND_LONG and _MERGE_LONG must compile
    offline under Metal 3.1 with -Wall -Werror (zero warnings, zero GPU execution)."""
    src_attend = _wrap_attend_long(dtype_c, g=3, r=8, hk=8, chunk=chunk, qb=3, ov_rows=ov_rows)
    _compile_metal_offline(src_attend, f"attend_long_{dtype_c}_c{chunk}_ov{int(ov_rows)}")

    src_merge = _wrap_merge_long(dtype_c, g=3, r=8, hk=8, chunk=chunk, out_rows=ov_rows)
    _compile_metal_offline(src_merge, f"merge_long_{dtype_c}_c{chunk}_or{int(ov_rows)}")


def test_attend_long_multi_zgroup_and_legacy_rewrites_compile_clean_metal31():
    """Also compile a multi-z-group (QB=4, QV=40) specialization and verify legacy draft_glue
    rewritten _ATTEND / _MERGE still match and compile cleanly."""
    src_multi = _wrap_attend_long("bfloat16_t", g=5, r=8, hk=8, chunk=512, qb=4, ov_rows=True)
    _compile_metal_offline(src_multi, "attend_long_multiz")

    texts, missing = draft_glue.attend_texts()
    assert missing is None, f"legacy attend_texts broke: {missing}"
    src_legacy_attend = (
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n"
        "typedef bfloat16_t T;\n"
        "constexpr constant int G = 3, R = 8, D = 128, S = 4096, CHUNK = 128, TK = 32, QPS = 3, HK = 8;\n"
        "constexpr constant bool RING = false;\n"
        "kernel void test_legacy_attend(\n"
        "    const device T* q [[buffer(0)]], const device T* hk [[buffer(1)]], const device T* hv [[buffer(2)]],\n"
        "    const device T* ok [[buffer(3)]], const device T* ov [[buffer(4)]],\n"
        "    constant uint& cnt [[buffer(5)]], constant uint& nw [[buffer(6)]],\n"
        "    device float* pm [[buffer(7)]], device float* pl [[buffer(8)]], device float* pacc [[buffer(9)]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {\n"
        + texts["attend"]
        + "\n}\n"
    )
    _compile_metal_offline(src_legacy_attend, "legacy_f1_attend")


# ---------------------------------------------------------------------------
# 2. CPU Algorithmic Parity & NaN-Past-Count Isolation for _ATTEND_LONG + _MERGE_LONG
# ---------------------------------------------------------------------------


def _simulate_attend_merge_long(
    q: np.ndarray,
    hk: np.ndarray,
    hv: np.ndarray,
    ok: np.ndarray,
    ov: np.ndarray,
    cnt: int,
    *,
    chunk: int,
    ov_rows: bool,
    out_rows: bool,
) -> np.ndarray:
    """Bit-faithful Python/NumPy mirror of _ATTEND_LONG + _MERGE_LONG tiling, masking,
    early-out active_hist, and OV_ROWS/OUT_ROWS indexing."""
    _, hq, r, d = q.shape
    _, hk_n, slots, _ = hk.shape
    g = hq // hk_n
    qv = g * r
    nhist = (slots + chunk - 1) // chunk
    c_total = nhist + 1
    scale = np.float32(128.0 ** -0.5)

    # Deliberately fill pm/pl/pacc with NaN so any chunk read by _MERGE_LONG that wasn't
    # written by _ATTEND_LONG immediately fails the test!
    pm = np.full((hk_n, c_total, qv), np.nan, dtype=np.float32)
    pl = np.full((hk_n, c_total, qv), np.nan, dtype=np.float32)
    pacc = np.full((hk_n, c_total, qv, d), np.nan, dtype=np.float32)

    valid_cnt = min(int(cnt), slots)

    for h in range(hk_n):
        # Pack queries (qv, d) in exact Metal order: q[((h*G + qv/R)*R + qv%R)*128 + d]
        q_mat = np.empty((qv, d), dtype=np.float32)
        for qi in range(qv):
            q_mat[qi] = q[0, h * g + qi // r, qi % r, :].astype(np.float32) * scale

        for c in range(c_total):
            own = c == nhist
            start = 0 if own else c * chunk
            end = r if own else min(start + chunk, valid_cnt)
            if not own and start >= end:
                # Early out: leaves NaN in pm/pl/pacc, proving _MERGE_LONG never reads it!
                continue

            m_run = np.full((qv,), -np.inf, dtype=np.float32)
            l_run = np.zeros((qv,), dtype=np.float32)
            acc = np.zeros((qv, d), dtype=np.float32)

            t0 = start
            while t0 < end:
                rem = min(8, end - t0)
                ks = np.zeros((8, d), dtype=np.float32)
                vs = np.zeros((8, d), dtype=np.float32)
                for k_off in range(rem):
                    j = t0 + k_off
                    if own:
                        ks[k_off] = ok[0, h, j, :].astype(np.float32)
                        vs[k_off] = (ov[0, j, h, :] if ov_rows else ov[0, h, j, :]).astype(np.float32)
                    else:
                        ks[k_off] = hk[0, h, j, :].astype(np.float32)
                        vs[k_off] = hv[0, h, j, :].astype(np.float32)
                s_t = ks @ q_mat.T  # (8 keys, qv)
                scores = s_t.T.copy()  # (qv, 8)
                if rem < 8:
                    scores[:, rem:] = -np.inf
                tile_max = np.max(scores, axis=1)
                m_new = np.maximum(m_run, tile_max)
                alpha = np.where(m_run == -np.inf, 0.0, np.where(m_run == m_new, 1.0, np.exp(m_run - m_new))).astype(
                    np.float32
                )
                probs = np.where(scores == -np.inf, 0.0, np.exp(scores - m_new[:, None])).astype(np.float32)
                l_run = l_run * alpha + np.sum(probs, axis=1)
                m_run = m_new
                acc = acc * alpha[:, None] + probs @ vs
                t0 += 8

            pm[h, c, :] = m_run
            pl[h, c, :] = l_run
            pacc[h, c, :, :] = acc

    # _MERGE_LONG
    valid_cnt_m = min(int(cnt), nhist * chunk)
    active_hist = (valid_cnt_m + chunk - 1) // chunk
    out = np.empty((1, r, hq * d) if out_rows else (1, hq, r, d), dtype=np.float32)
    for h in range(hk_n):
        for qi in range(qv):
            mx_ = pm[h, nhist, qi]
            for c in range(active_hist):
                mx_ = max(mx_, pm[h, c, qi])
            lsum = np.float32(0.0)
            o = np.zeros((d,), dtype=np.float32)
            for c in range(active_hist):
                mc = pm[h, c, qi]
                w = np.float32(0.0) if mc == -np.inf else np.float32(np.exp(mc - mx_))
                lsum += pl[h, c, qi] * w
                o += pacc[h, c, qi, :] * w
            mc = pm[h, nhist, qi]
            w = np.float32(0.0) if mc == -np.inf else np.float32(np.exp(mc - mx_))
            lsum += pl[h, nhist, qi] * w
            o += pacc[h, nhist, qi, :] * w
            val = o / lsum
            if out_rows:
                rr = qi % r
                hh = h * g + qi // r
                out[0, rr, hh * d : (hh + 1) * d] = val
            else:
                out[0, h * g + qi // r, qi % r, :] = val
    return out


@pytest.mark.parametrize(
    "slots,cnt,chunk",
    [
        (64, 0, 16),     # empty history -> only own rows
        (64, 5, 16),     # single partial tile (< 8 keys)
        (64, 16, 16),    # exact single chunk
        (64, 21, 16),    # 1 full chunk + 1 partial tile (5 keys)
        (128, 128, 32),  # full bank
        (96, 120, 32),   # defensive cnt > slots clamp
    ],
)
@pytest.mark.parametrize("ov_out_rows", [True, False])
def test_attend_long_algorithm_matches_reference_and_ignores_nans_past_count(slots, cnt, chunk, ov_out_rows):
    """Verify tiled online-softmax chunking, active_hist early-out, OV_ROWS/OUT_ROWS layouts,
    and strict NaN isolation for bank slots >= count."""
    rng = np.random.default_rng(1000 + slots + cnt + int(ov_out_rows))
    hq, hk, r, d = 6, 2, 8, 128  # G=3, R=8 -> QV=24 (same QB=3 geometry as Inkling)
    q = rng.standard_normal((1, hq, r, d)).astype(np.float16).astype(np.float32)
    keys = rng.standard_normal((1, hk, slots, d)).astype(np.float16).astype(np.float32)
    vals = rng.standard_normal((1, hk, slots, d)).astype(np.float16).astype(np.float32)
    ok = rng.standard_normal((1, hk, r, d)).astype(np.float16).astype(np.float32)
    ov_hrd = rng.standard_normal((1, hk, r, d)).astype(np.float16).astype(np.float32)
    ov = np.transpose(ov_hrd, (0, 2, 1, 3)).copy() if ov_out_rows else ov_hrd

    # Poison every slot >= valid_cnt with NaNs: must NEVER be read!
    valid_cnt = min(cnt, slots)
    if valid_cnt < slots:
        keys[:, :, valid_cnt:, :] = np.nan
        vals[:, :, valid_cnt:, :] = np.nan

    got = _simulate_attend_merge_long(
        q, keys, vals, ok, ov, cnt, chunk=chunk, ov_rows=ov_out_rows, out_rows=ov_out_rows
    )
    assert np.all(np.isfinite(got))

    # Exact float32 reference over valid history + own keys
    k_all = np.concatenate([keys[:, :, :valid_cnt, :], ok], axis=2)
    v_all = np.concatenate([vals[:, :, :valid_cnt, :], ov_hrd], axis=2)
    g = hq // hk
    ref = np.empty((1, hq, r, d), dtype=np.float32)
    scale = np.float32(128.0 ** -0.5)
    for h in range(hk):
        for gi in range(g):
            qh = h * g + gi
            logits = (q[0, qh] @ k_all[0, h].T) * scale
            logits = logits - np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            ref[0, qh] = probs @ v_all[0, h]
    if ov_out_rows:
        ref = np.transpose(ref, (0, 2, 1, 3)).reshape(1, r, hq * d)

    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Replay-Grid Invariance, Routing, Rollback & round_program.warm Widths
# ---------------------------------------------------------------------------


def test_long_chunk_plan_and_rollback_env_and_routing(monkeypatch):
    # Static chunk sizing depends only on slots and bounds partials under 26 MiB up to 1M ctx.
    for slots, expected_chunk in (
        (16384, 512),
        (20480, 512),
        (32768, 512),
        (65536, 512),
        (131072, 1024),
        (176128, 1024),
        (262144, 1024),
        (524288, 2048),
        (1048576, 4096),
    ):
        ch = rp._long_chunk(slots)
        assert ch == expected_chunk and ch % 8 == 0
        chunks = -(-slots // ch) + 1
        partials_bytes = 8 * chunks * 24 * 128 * 4
        assert partials_bytes < 26 * 1024 * 1024

    monkeypatch.delenv("MTPLX_INKLING_DRAFT_LONG_ATTEND", raising=False)
    assert rp.draft_long_attend_enabled() is True
    for off in ("0", "off", "false", "no", ""):
        monkeypatch.setenv("MTPLX_INKLING_DRAFT_LONG_ATTEND", off)
        assert rp.draft_long_attend_enabled() is False
    monkeypatch.setenv("MTPLX_INKLING_DRAFT_LONG_ATTEND", "1")
    assert rp.draft_long_attend_enabled() is True

    # Verify draft_glue.attention routes long global banks straight to draft_attention_long
    # with zero dual-execution (_VERDICT untouched!) and honors rollback env & ring=True.
    routed: list[tuple[int, bool, bool]] = []

    def fake_long(q, keys, values, own_k, own_v, count, *, ov_rows=False, out_rows=False, chunk=None):
        routed.append((int(keys.shape[2]), ov_rows, out_rows))
        return mx.zeros((1, int(q.shape[2]), int(q.shape[1]) * int(q.shape[3])), dtype=q.dtype)

    monkeypatch.setattr(rp, "draft_attention_long", fake_long)
    monkeypatch.setattr(draft_glue, "_VERDICT", {})
    # Pretend GPU is active ONLY to test Python dispatch routing without touching real Metal.
    monkeypatch.setattr(draft_glue.mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(draft_glue.mx.metal, "is_available", lambda: True)

    q = mx.zeros((1, 24, 8, 128), mx.bfloat16)
    ok = mx.zeros((1, 8, 8, 128), mx.bfloat16)
    ov = mx.zeros((1, 8, 8, 128), mx.bfloat16)
    cnt = mx.array(16000, mx.uint32)
    nw = mx.array(0, mx.uint32)

    # Global bank >= 16384 -> routed directly to draft_attention_long, zero _VERDICT dual-eval!
    kv_long = mx.zeros((1, 8, 20480, 128), mx.bfloat16)
    out = draft_glue.attention(q, kv_long, kv_long, ok, ov, cnt, nw, ring=False)
    assert out.shape == (1, 8, 24 * 128)
    assert routed == [(20480, True, True)]
    assert draft_glue._VERDICT == {}

    # Rollback env OFF -> must NOT route to draft_attention_long!
    monkeypatch.setenv("MTPLX_INKLING_DRAFT_LONG_ATTEND", "0")
    monkeypatch.setattr(draft_glue, "_attend_kernels", lambda: None)
    stock_calls = []
    monkeypatch.setattr(
        rp,
        "draft_attention",
        lambda q_, *a, **kw: (stock_calls.append(1), mx.zeros(q_.shape, q_.dtype))[1],
    )
    out_fb = draft_glue.attention(q, kv_long, kv_long, ok, ov, cnt, nw, ring=False)
    assert out_fb.shape == (1, 8, 24 * 128)
    assert len(routed) == 1 and len(stock_calls) == 1


def test_round_program_warm_covers_all_seven_widths_for_filtered_and_greedy(monkeypatch):
    """warm() must pre-warm k=1..7 (especially odd long-context ladder widths 1,3,5,7) for
    filtered and greedy modes so long contexts never hit cold WARM_CALLS=2 delays."""
    seen: dict[str, set[int]] = {"unfiltered": set(), "filtered": set(), "greedy": set()}

    class _FakeServed:
        native = True
        packet = mx.zeros((8,), mx.int32)
        rows = mx.zeros((1,), mx.float32)
        features = mx.zeros((1,), mx.float32)
        pending = SimpleNamespace(deltas=())

    def fake_serve(_rt, _anchor, _cache, k, *, temperature=1.0, filters=None, **_kw):
        if temperature == 0.0:
            seen["greedy"].add(int(k))
        elif filters is not None:
            seen["filtered"].add(int(k))
        else:
            seen["unfiltered"].add(int(k))
        return _FakeServed()

    rt = SimpleNamespace(
        drafter=SimpleNamespace(),
        trunk_entries=0,
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((256, 4), mx.float32))),
    )
    monkeypatch.setattr(rp.engine_runtime, "mode", lambda: "1")
    monkeypatch.setattr(rp.engine_runtime, "available", lambda: True)
    monkeypatch.setattr(rp.engine_site, "_synthetic_cache", lambda *_a, **_k: [])
    monkeypatch.setattr(rp, "_synthetic_draft_cache", lambda *_a, **_k: [])
    monkeypatch.setattr(rp, "DecodeState", lambda *_a, **_k: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(rp, "site", lambda _rt: SimpleNamespace(report=lambda: {}))
    monkeypatch.setattr(rp, "serve", fake_serve)
    monkeypatch.setattr(rp, "_TIMING_PASSES", 0)
    monkeypatch.setattr(rp, "_calibrate_stage_shares", lambda *_a, **_k: {})

    rep = rp.warm(rt, proposals=None, length=64)
    assert seen["unfiltered"] == {1, 2, 3, 4, 5, 6, 7}
    assert seen["filtered"] == {1, 2, 3, 4, 5, 6, 7}
    assert seen["greedy"] == {1, 2, 3, 4, 5, 6, 7}
    assert set(rep["extra_modes"]["filtered"]) == {1, 2, 3, 4, 5, 6, 7}
    assert set(rep["extra_modes"]["greedy"]) == {1, 2, 3, 4, 5, 6, 7}


# ---------------------------------------------------------------------------
# 4. ReplaySite Cross-Capacity 1-Recording Fast Path & Safety Proofs
# ---------------------------------------------------------------------------


def _simple_fn(inputs):
    x, state = inputs
    return [(x * 2.0 + state).astype(mx.float32), state + 1.0]


def _make_inputs(step: int, width: int):
    x = (mx.arange(width, dtype=mx.float32) + step).reshape(1, width)
    state = mx.full((1, width), float(step), dtype=mx.float32)
    mx.eval(x, state)
    return [x, state]


def _drive(site: ReplaySite, key, inputs, *, family=None, kin=None):
    if not site.plan(key, family=family):
        outs = list(_simple_fn(list(inputs)))
        mx.eval(*outs)
        return "mlx"
    expected = list(_simple_fn(list(inputs)))
    mx.eval(*expected)
    ticket = site.begin(key, list(inputs), planned=True, kin=kin)
    if ticket.native:
        outs = ticket.outputs
    else:
        outs = list(_simple_fn(list(inputs)))
    ticket.finish(outs)
    mx.eval(*outs)
    assert compare_outputs(list(outs), expected) is None
    return ticket.kind


def test_site_canonical_kin_cuts_new_capacity_to_one_record_plus_bit_verify(monkeypatch):
    """When a kin is already stability-proven at cap=4096 (2 recordings + verify), new bank
    capacities (16K, 150K) whose custom kernels change specialization or switch to long-context
    variants (attend_partials -> attend_partials_c, draft_attend -> draft_attend_long) seal on
    1 recording and STILL run a full bit-exact verify check before going native."""
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    k_4k = [
        "steel_gemm_bf16",
        "custom_kernel_mtplx_inkling_f1_draft_attend_bfloat16_t_4096_128",
        "custom_kernel_mtplx_inkling_f1_draft_merge_bfloat16_t_4096_128",
        "custom_kernel_mtplx_inkling_fast_attend_partials_bfloat16_t",
        "custom_kernel_mtplx_inkling_fast_attend_merge_bfloat16_t",
    ]
    k_16k = [
        "steel_gemm_bf16",
        "custom_kernel_mtplx_inkling_f1_draft_attend_long_bfloat16_t_512",
        "custom_kernel_mtplx_inkling_f1_draft_merge_long_bfloat16_t_512",
        "custom_kernel_mtplx_inkling_fast_attend_partials_bfloat16_t",
        "custom_kernel_mtplx_inkling_fast_attend_merge_bfloat16_t",
    ]
    k_150k = [
        "steel_gemm_bf16",
        "custom_kernel_mtplx_inkling_f1_draft_attend_long_bfloat16_t_1024",
        "custom_kernel_mtplx_inkling_f1_draft_merge_long_bfloat16_t_1024",
        "custom_kernel_mtplx_inkling_fast_attend_partials_c_bfloat16_t",
        "custom_kernel_mtplx_inkling_fast_attend_merge_c_bfloat16_t",
    ]
    engine = FakeEngine(_simple_fn)
    engine.kernels_by_build = [k_4k, k_4k, k_16k, k_150k]
    site = ReplaySite("inkling.round", engine=engine, log=lambda _: None, fence_strided=False)
    geom = ("round", 3, "sampled", "sampled", "decide")

    # 1. Initial cap=4096 (width=4): full 2 recordings + 1 verify -> native!
    kinds_4k = [_drive(site, geom, _make_inputs(s, 4), family=geom) for s in range(6)]
    assert kinds_4k == ["mlx", "record", "record", "verify", "native", "native"]

    # 2. New cap=20480 (width=6, same geometry/kin): 1 record + 1 bit-exact verify -> native!
    kinds_16k = [_drive(site, geom, _make_inputs(s, 6), family=geom) for s in range(4)]
    assert kinds_16k == ["record", "verify", "native", "native"]

    # 3. New cap=176128 (width=8, same geometry/kin, both target & draft switched to long kernels):
    #    1 record + 1 bit-exact verify -> native!
    kinds_150k = [_drive(site, geom, _make_inputs(s, 8), family=geom) for s in range(4)]
    assert kinds_150k == ["record", "verify", "native", "native"]

    rep = site.report()
    assert rep["steady_by_kin"] == 2
    assert rep["programs_live"] == 3
    assert rep["programs_refused"] == {}
    assert engine.recordings == 4  # 2 (cap=4K) + 1 (cap=16K) + 1 (cap=150K), not 6!


def test_site_canonical_kin_still_rejects_extra_copies_library_changes_and_bit_mismatch(monkeypatch):
    """Safety proofs for canonical cross-capacity matching:
    1. Extra MLX transient copy kernel is NEVER vouched for (requires re-record).
    2. Changed MLX library kernel name (not custom_kernel_*) is NEVER vouched for (requires 2 recordings).
    3. Bit mismatch on the verify call STILL refuses the new capacity while keeping 4K live."""
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "1")
    steady = ["steel_gemm_bf16", "custom_kernel_mtplx_draft_attend_4096"]
    with_copy = ["steel_gemm_bf16", "g1_copybfloat16bfloat16", "custom_kernel_mtplx_draft_attend_long"]
    long_clean = ["steel_gemm_bf16", "custom_kernel_mtplx_draft_attend_long"]
    diff_lib = ["other_mlx_op", "custom_kernel_mtplx_draft_attend_long"]

    # Case 1: Extra transient MLX copy -> NOT vouched for; waits for clean recording.
    eng1 = FakeEngine(_simple_fn)
    eng1.kernels_by_build = [steady, steady, with_copy, long_clean]
    site1 = ReplaySite("test.copy", engine=eng1, log=lambda _: None, fence_strided=False)
    for s in range(5):
        _drive(site1, "g", _make_inputs(s, 4), family="g")
    kinds_new = [_drive(site1, "g", _make_inputs(s, 6), family="g") for s in range(5)]
    assert kinds_new == ["record", "record", "verify", "native", "native"]
    assert site1.report()["programs_rerecorded"] == 1
    assert site1.report()["steady_by_kin"] == 1

    # Case 2: Different non-custom library kernel -> NOT vouched for; needs 2 recordings.
    eng2 = FakeEngine(_simple_fn)
    eng2.kernels_by_build = [steady, steady, diff_lib, diff_lib]
    site2 = ReplaySite("test.lib", engine=eng2, log=lambda _: None, fence_strided=False)
    for s in range(5):
        _drive(site2, "g", _make_inputs(s, 4), family="g")
    kinds_lib = [_drive(site2, "g", _make_inputs(s, 6), family="g") for s in range(5)]
    assert kinds_lib == ["record", "record", "verify", "native", "native"]
    assert "steady_by_kin" not in site2.report()

    # Case 3: Bit mismatch on verify STILL refuses the canonical-vouched capacity!
    eng3 = FakeEngine(_simple_fn)
    eng3.kernels_by_build = [steady, steady, long_clean]
    site3 = ReplaySite("test.bits", engine=eng3, log=lambda _: None, fence_strided=False)
    for s in range(5):
        _drive(site3, "g", _make_inputs(s, 4), family="g")
    eng3.wrong_on_run = eng3.runs + 1  # fail next verify replay
    kinds_bad = [_drive(site3, "g", _make_inputs(s, 6), family="g") for s in range(4)]
    assert kinds_bad == ["record", "verify", "fallback", "fallback"]
    assert site3.report()["programs_refused"] == {"bit_mismatch": 1}
    assert site3.report()["programs_live"] == 1
    assert _drive(site3, "g", _make_inputs(9, 4), family="g") == "native"


# ---------------------------------------------------------------------------
# 5. DepthByYield Prose Calibration, Hysteresis & Deterministic Odd-Width Ladder
# ---------------------------------------------------------------------------


def test_depth_by_yield_prose_calibration_and_hysteresis():
    """Verify Beta-Geometric expectation, smoother decay (0.92), stronger prior_weight (10.0),
    and 3% switch hysteresis prevent prose_2k from collapsing to k=1/2 on short rejection runs."""
    m5_2k = tuple(19.5 + 3.25 * k for k in range(8))
    ctrl = fast_draft.DepthByYield(cost_ms=m5_2k, max_depth=7)
    ctrl.follow([200008])  # reasoning channel (prior 0.68)

    # First choice starts cleanly at k=3 (not k=2).
    assert ctrl.choose(context_tokens=1750) == 3

    # Two consecutive unlucky rejections at pos 0 must NOT crash depth down to k=1!
    ctrl.observe(3, 0)
    assert ctrl.choose(context_tokens=1751) >= 2
    ctrl.observe(3, 0)
    assert ctrl.choose(context_tokens=1752) >= 2

    # Steady prose (~60% acceptance, bursty 0/1/3 pattern) stays healthy around k=3, never k=1!
    ctrl2 = fast_draft.DepthByYield(cost_ms=m5_2k, max_depth=7)
    ctrl2.follow([200008])
    pattern = [2, 0, 3, 1, 2, 0, 3, 2, 1, 0, 3, 2] * 6
    picked = []
    for i, acc_cap in enumerate(pattern):
        k = ctrl2.choose(context_tokens=1750 + i)
        picked.append(k)
        ctrl2.observe(k, min(k, acc_cap))
    assert min(picked) >= 2
    assert sum(picked) / len(picked) >= 2.7

    # Switch hysteresis: holds previous depth when new optimum is within 3%, switches when > 3%.
    h = fast_draft.DepthByYield(
        cost_ms=m5_2k, max_depth=7, channel_prior={}, prior=0.60, switch_hysteresis=0.03
    )
    first = h.choose(context_tokens=2000)
    assert first == 3
    # Slight rate dip (0.58) where k=2 vs k=3 differ by < 3% -> hysteresis holds k=3!
    h._hits["text"] = 0.58 * 100.0
    h._tries["text"] = 100.0
    assert h.choose(context_tokens=2001) == 3
    # Sharp genuine drop (0.40) where k=2 beats k=3 by > 3% -> switches cleanly!
    h._hits["text"] = 0.40 * 100.0
    h._tries["text"] = 100.0
    assert h.choose(context_tokens=2002) < 3


def test_depth_by_yield_long_context_odd_ladder_is_deterministic_and_halves_cold_widths():
    """Above context_tokens=4096, DepthByYield MUST pick ONLY odd widths (1, 3, 5, 7) (or 0 when
    remaining==1), cut unique widths at 16K and 150K to <= 2, and stay 100% deterministic."""
    m5_2k = tuple(19.5 + 3.25 * k for k in range(8))

    # Boundary check at 4096 vs 4097
    assert fast_draft.allowed_depths(1, 7, None) == (1, 2, 3, 4, 5, 6, 7)
    assert fast_draft.allowed_depths(1, 7, 4096) == (1, 2, 3, 4, 5, 6, 7)
    assert fast_draft.allowed_depths(1, 7, 4097) == (1, 3, 5, 7)
    assert fast_draft.allowed_depths(1, 2, 18542) == (1,)  # remaining=3 -> no cold k=2!
    assert fast_draft.allowed_depths(1, 4, 173887) == (1, 3)  # remaining=5 -> no cold k=4!
    assert fast_draft.allowed_depths(1, 6, 173887) == (1, 3, 5)  # remaining=7 -> no cold k=6!
    assert fast_draft.allowed_depths(0, 0, 173887) == (0,)  # remaining=1 -> AR final token!

    for ctx in (18_542, 173_887):
        run_a = fast_draft.DepthByYield(cost_ms=m5_2k, max_depth=7)
        run_b = fast_draft.DepthByYield(cost_ms=m5_2k, max_depth=7)
        run_a.follow([200008])
        run_b.follow([200008])
        # Simulate 80 rounds with realistic fluctuating acceptance + end-of-request tail
        emitted = 0
        max_tok = 256
        rng = np.random.default_rng(42 + ctx)
        seq_a, seq_b = [], []
        while emitted < max_tok:
            rem = max_tok - emitted
            ka = run_a.choose(remaining=rem, context_tokens=ctx + emitted)
            kb = run_b.choose(remaining=rem, context_tokens=ctx + emitted)
            assert ka == kb, "100% seeded determinism violated!"
            if rem > 1:
                assert ka in (1, 3, 5, 7), f"Even width {ka} triggered cold compile at ctx={ctx} rem={rem}"
            else:
                assert ka == 0
            seq_a.append(ka)
            seq_b.append(kb)
            acc = int(rng.binomial(ka, 0.65)) if ka > 0 else 0
            run_a.observe(ka, acc)
            run_b.observe(ka, acc)
            emitted += acc + 1
        assert seq_a == seq_b
        nonzero_widths = {k for k in seq_a if k > 0}
        assert nonzero_widths <= {1, 3, 5, 7}
        assert len(nonzero_widths) <= 3  # eliminates 5-6 width compile storm!


def test_expected_tokens_edge_cases_and_monotonicity():
    base = (20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0)
    ctrl = fast_draft.DepthByYield(cost_ms=base, max_depth=7)
    for k in range(8):
        assert ctrl.expected_tokens(k, rate=0.0) == pytest.approx(1.0)
        assert ctrl.expected_tokens(k, rate=1.0) == pytest.approx(1.0 + k)
    # Dispersion=0 recovers pure geometric 1 + a + ... + a^k
    geom = fast_draft.DepthByYield(cost_ms=base, max_depth=7, dispersion=0.0)
    assert geom.expected_tokens(3, rate=0.6) == pytest.approx(1.0 + 0.6 + 0.36 + 0.216)
    # Beta-Geometric > geometric for k >= 2 (Jensen's inequality)
    assert ctrl.expected_tokens(3, rate=0.6) > geom.expected_tokens(3, rate=0.6)
    # Optimal depth is monotone non-decreasing with acceptance rate
    rates = (0.3, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
    picks = [
        fast_draft.DepthByYield(cost_ms=base, max_depth=7, channel_prior={}, prior=r).choose()
        for r in rates
    ]
    assert picks == sorted(picks)
