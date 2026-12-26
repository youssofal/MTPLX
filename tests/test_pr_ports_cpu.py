"""CPU-only unit tests and offline Metal compile matrix for Wave 1-B PR ports
(#659, #728, #729, #730, #731, #732), standalone FP16 MMA probe, and M1-M4 A/B kit.

ZERO GPU execution: all MLX arrays stay strictly on CPU and all Metal shaders are
verified offline via ``xcrun -sdk macosx metal -Wall -Werror -c``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBE_METAL_PATH = REPO_ROOT / "native" / "probes" / "fp16_mma_probe.metal"
BENCH_SCRIPT_PATH = REPO_ROOT / "scripts" / "bench_chip_ab.py"


@pytest.fixture(autouse=True)
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert mx.default_device() == mx.cpu
        yield
    finally:
        mx.set_default_device(prev)


def _xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "-find", "metal"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _compile_metal_offline(source: str, *, std: str) -> bytes:
    """Compile a self-contained public-MSL unit with ZERO private MLX include paths."""
    with tempfile.NamedTemporaryFile(suffix=".metal", mode="w", delete=False) as handle:
        handle.write(source)
        src_path = Path(handle.name)
    air_path = src_path.with_suffix(".air")
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={std}",
        "-Wall",
        "-Werror",
        "-c",
        str(src_path),
        "-o",
        str(air_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Metal {std} compile failed:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Metal {std} warnings under -Wall -Werror:\n{res.stderr}"
        data = air_path.read_bytes()
        assert len(data) > 0
        return data
    finally:
        src_path.unlink(missing_ok=True)
        air_path.unlink(missing_ok=True)


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_chip_ab", BENCH_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_chip_ab"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. PR #659: jit_router stale-model ref equality, orphan cleanup, default-OFF idle unload
# ---------------------------------------------------------------------------


def test_pr659_stale_model_ref_comparison_avoids_spurious_reload(monkeypatch):
    from mtplx.server import jit_router as JR

    spawned: list[object] = []

    class FakeProc:
        def __init__(self, pid: int):
            self.pid = pid
            self._rc = None

        def poll(self):
            return self._rc

        def send_signal(self, _sig):
            self._rc = 0

        def terminate(self):
            self._rc = 0

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    base_model = JR.JitModel(
        model_id="Org/Alpha",
        ref="/models/alpha",
        peak_memory_gib=12.0,
        names=frozenset({"org/alpha", "alpha"}),
        weights_bytes=10 * 1024**3,
    )
    current_catalog = [base_model]

    def fake_spawn(argv):
        proc = FakeProc(99_000_000 + len(spawned))
        spawned.append(proc)
        return proc

    monkeypatch.setattr(JR, "_child_healthy", lambda _port: True)
    monkeypatch.setattr(JR, "_child_chat_entry", lambda _port: {"supports_vision": True})
    sup = JR.ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: list(current_catalog),
        spawn=fake_spawn,
        ready_timeout_s=5.0,
        stop_grace_s=1.0,
        ram_gib=128.0,
    )
    try:
        m0 = sup.resolve("Org/Alpha")
        sup.acquire(m0)
        sup.release()
        assert len(spawned) == 1

        # Simulate sidecar write changing disk weight bytes / peak estimate on rescan.
        rescanned = dataclasses.replace(
            m0,
            weights_bytes=11 * 1024**3,
            peak_memory_gib=13.5,
        )
        assert rescanned != m0 and rescanned.ref == m0.ref
        assert JR._same_model_ref(m0, rescanned) is True

        current_catalog[0] = rescanned
        sup.acquire(rescanned)
        sup.release()
        assert len(spawned) == 1, "metadata change on same model.ref must not trigger reload"

        # /v1/models must still report loaded=True after rescan updates weights_bytes.
        import http.client
        import threading
        from http.server import ThreadingHTTPServer

        srv = ThreadingHTTPServer(("127.0.0.1", 0), JR.make_handler(sup, api_key=None))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert body["data"][0]["id"] == "Org/Alpha"
            assert body["data"][0]["loaded"] is True
            assert body["data"][0]["supports_vision"] is True
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        sup.shutdown()


def test_pr659_child_serve_env_and_spawn_set_parent_pid_watchdogs(monkeypatch):
    from mtplx.server import jit_router as JR

    captured: dict[str, object] = {}

    class DummyProc:
        pid = 54321

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return DummyProc()

    monkeypatch.setenv("MTPLX_API_KEY", "secret-token")
    monkeypatch.setenv("MTPLX_AUTH", "legacy-secret")
    monkeypatch.setattr(JR.subprocess, "Popen", fake_popen)

    JR.ModelSupervisor._spawn_child(["python3", "-m", "mtplx.cli", "serve", "--no-auth"])
    env = captured["kwargs"]["env"]
    assert captured["kwargs"]["start_new_session"] is True
    assert env["MTPLX_APP_PARENT_PID"] == str(os.getpid())
    assert env["MTPLX_AIME_PARENT_PID"] == str(os.getpid())
    assert "MTPLX_API_KEY" not in env
    assert "MTPLX_AUTH" not in env

    explicit = JR.child_serve_env({"KEEP": "yes", "MTPLX_API_KEY": "x"}, parent_pid=4242)
    assert explicit["MTPLX_APP_PARENT_PID"] == "4242"
    assert explicit["MTPLX_AIME_PARENT_PID"] == "4242"
    assert explicit["KEEP"] == "yes"
    assert "MTPLX_API_KEY" not in explicit


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="SIGHUP unavailable")
def test_pr659_router_shuts_down_cleanly_on_sighup(tmp_path):
    script = tmp_path / "run_sighup.py"
    script.write_text(
        textwrap.dedent(
            """
            import argparse, signal, sys
            from mtplx.server import jit_router
            jit_router.discover_models = lambda **k: []
            args = argparse.Namespace(host="127.0.0.1", port=0)
            prev_hup = signal.getsignal(signal.SIGHUP)
            print("ready", flush=True)
            rc = jit_router.run_jit_router(args, [])
            restored = signal.getsignal(signal.SIGHUP) is prev_hup
            print(f"clean-exit {rc} restored={restored}", flush=True)
            """
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        # Wait briefly for run_jit_router to install SIGHUP handler and print listening banner.
        assert proc.stderr is not None
        deadline = time.monotonic() + 10.0
        saw_listen = False
        while time.monotonic() < deadline:
            line = proc.stderr.readline()
            if "[mtplx-jit] listening on" in line:
                saw_listen = True
                break
        assert saw_listen, "router did not reach listening state"
        proc.send_signal(signal.SIGHUP)
        out, _err = proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert "clean-exit 0 restored=True" in out
    assert proc.returncode == 0


def test_pr659_idle_unload_is_opt_in_off_by_default():
    from mtplx.server import jit_router as JR

    assert JR.DEFAULT_IDLE_UNLOAD_S == 0.0
    assert JR.OPT_IN_IDLE_UNLOAD_S == 300.0

    # Unset flag & unset env -> OFF (0.0), never surprise 300s unload.
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(), env={}) == 0.0
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(jit_idle_unload=0.0), env={}) == 0.0
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(), env={JR.IDLE_UNLOAD_ENV: "0"}) == 0.0
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(), env={JR.IDLE_UNLOAD_ENV: "off"}) == 0.0

    # Explicit opt-in via env preset or custom seconds or CLI flag.
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(), env={JR.IDLE_UNLOAD_ENV: "1"}) == 300.0
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(), env={JR.IDLE_UNLOAD_ENV: "true"}) == 300.0
    assert JR.resolve_idle_unload_seconds(argparse.Namespace(), env={JR.IDLE_UNLOAD_ENV: "180"}) == 180.0
    assert (
        JR.resolve_idle_unload_seconds(argparse.Namespace(jit_idle_unload=45.0), env={}) == 45.0
    )
    # Explicit CLI ``--jit-idle-unload 0`` overrides env opt-in.
    assert (
        JR.resolve_idle_unload_seconds(
            argparse.Namespace(jit_idle_unload=0.0, _cli_flags={"jit_idle_unload"}),
            env={JR.IDLE_UNLOAD_ENV: "1"},
        )
        == 0.0
    )


# ---------------------------------------------------------------------------
# 2. PR #728: Inkling FP16 LONG decode attention (attend.py)
# ---------------------------------------------------------------------------


def test_pr728_attend_fp16_long_routing_and_source_helpers():
    from mtplx.models.inkling.fast import attend as A

    # Source contract: packed_low / packed_high helpers exist and _PARTIALS/_PARTIALS_WIDE
    # no longer hardcode BF16 << 16 shifts.
    assert "packed_low<half>" in A._HEADER
    assert "packed_high<half>" in A._HEADER
    assert "<< 16" not in A._PARTIALS
    assert "0xffff0000u" not in A._PARTIALS
    assert "<< 16" not in A._PARTIALS_WIDE
    assert "0xffff0000u" not in A._PARTIALS_WIDE

    # Both BF16 and FP16 admit LONG mode on global visits when lane_tree_ok is True.
    for dt in (mx.bfloat16, mx.float16):
        assert A._resolve_long_mode(dt, window=False, rows=1, wide=False, long=1, tree_ok=True) == 1
        assert A._resolve_long_mode(dt, window=False, rows=6, wide=False, long=2, tree_ok=True) == 2
        assert A._resolve_long_mode(dt, window=False, rows=24, wide=True, long=2, tree_ok=True) == 2
        assert A._resolve_long_mode(dt, window=False, rows=24, wide=False, long=2, tree_ok=True) == 0
        assert A._resolve_long_mode(dt, window=True, rows=6, wide=False, long=2, tree_ok=True) == 0
        assert A._resolve_long_mode(dt, window=False, rows=6, wide=False, long=0, tree_ok=True) == 0
        assert A._resolve_long_mode(dt, window=False, rows=6, wide=False, long=2, tree_ok=False) == 0

    assert A._resolve_long_mode(mx.float32, window=False, rows=6, wide=False, long=2, tree_ok=True) == 0


@pytest.mark.skipif(not _xcrun_metal_available(), reason="xcrun metal unavailable")
@pytest.mark.parametrize("std", ["metal3.1", "metal4.0"])
@pytest.mark.parametrize("dtype_c", ["half", "bfloat16_t"])
@pytest.mark.parametrize("long_mode", [0, 1, 2])
def test_pr728_attend_offline_metal_compile_partials_and_atomic(std: str, dtype_c: str, long_mode: int):
    from mtplx.models.inkling.fast import attend as A

    # Compile _attend_atomic_source (which embeds _HEADER + _PARTIALS / _PARTIALS_WIDE) with zero MLX headers!
    for wide in (False, True):
        rows = 24 if wide else 6
        groups = -(-rows // A.WIDE_GROUP) if wide else 1
        _kname, src = A._attend_atomic_source(
            dtype_c, False, 64, 1024, A.SCALE_BITS, rows, long_mode, wide, A.WIDE_GROUP, groups
        )
        _compile_metal_offline(src, std=std)


# ---------------------------------------------------------------------------
# 3. PR #729: Inkling FP16 frame reads (frame_reads.py)
# ---------------------------------------------------------------------------


def test_pr729_frame_reads_fp16_admission_and_dtype_keyed_verdicts(monkeypatch):
    from mtplx.models.inkling.fast import frame_reads as FR

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.delenv("MTPLX_INKLING_FRAME_READS", raising=False)

    b_bf16 = mx.zeros((1, 4, 256), dtype=mx.bfloat16)
    b_fp16 = mx.zeros((1, 4, 256), dtype=mx.float16)
    b_fp32 = mx.zeros((1, 4, 256), dtype=mx.float32)

    assert FR._usable([b_bf16, b_bf16]) is None
    assert FR._usable([b_fp16, b_fp16]) is None
    assert FR._usable([b_bf16, b_fp16]) == "stream_dtype"
    assert FR._usable([b_fp32]) == "stream_dtype"
    assert FR._usable([]) == "shape"

    # Verify pass_stack and final_hidden isolate verdict cache keys by stream dtype.
    seen_keys: list[tuple] = []

    def fake_decide(key, _kernel, stock):
        seen_keys.append(key)
        return stock()

    monkeypatch.setattr(FR, "_decide", fake_decide)
    stand = mx.zeros((256,), dtype=mx.float32)

    FR.pass_stack([b_bf16, b_bf16], 1e-6, stand)
    FR.pass_stack([b_fp16, b_fp16], 1e-6, stand)
    assert len(seen_keys) == 2
    assert seen_keys[0] != seen_keys[1]
    assert seen_keys[0][-1] == str(mx.bfloat16)
    assert seen_keys[1][-1] == str(mx.float16)

    # final_hidden: matching FP16 norm admitted; mismatched BF16 norm on FP16 stream rejected.
    seen_keys.clear()
    model_fp16 = SimpleNamespace(
        config={"attn_res_normalize_values": True},
        final_query=mx.zeros((1, 256), dtype=mx.float32),
        final_norm=mx.ones((256,), dtype=mx.float16),
        eps=1e-6,
    )
    FR.final_hidden(model_fp16, None, [b_fp16], b_fp16, lambda: b_fp16)
    assert len(seen_keys) == 1
    assert str(mx.float16) in seen_keys[0]

    seen_keys.clear()
    model_mismatch = SimpleNamespace(
        config={"attn_res_normalize_values": True},
        final_query=mx.zeros((1, 256), dtype=mx.float32),
        final_norm=mx.ones((256,), dtype=mx.bfloat16),
        eps=1e-6,
    )
    FR.final_hidden(model_mismatch, None, [b_fp16], b_fp16, lambda: b_fp16)
    assert seen_keys == [], "mismatched bf16 final_norm on fp16 stream must fall back"


# ---------------------------------------------------------------------------
# 4. PR #730: Inkling FP16 prompt glue guard (prompt_glue.py)
# ---------------------------------------------------------------------------


def test_pr730_prompt_glue_fp16_guard_preserves_bf16_and_handles_edge_cases(monkeypatch):
    from mtplx.models.inkling.fast import prompt_glue as PG

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.delenv(PG.FP16_ENV, raising=False)
    monkeypatch.delenv(PG.INPUT_NORM_ENV, raising=False)

    p_bf16 = mx.zeros((1, 64, 256), dtype=mx.bfloat16)
    p_fp16 = mx.zeros((1, 64, 256), dtype=mx.float16)
    p_fp32 = mx.zeros((1, 64, 256), dtype=mx.float32)
    g_bf16 = mx.ones((256,), dtype=mx.bfloat16)
    g_fp16 = mx.ones((256,), dtype=mx.float16)

    # Default ON: both BF16 and FP16 admitted.
    assert PG._unserved(p_bf16, [p_bf16], g_bf16, "t") is None
    assert PG._unserved(p_fp16, [p_fp16], g_fp16, "t") is None
    assert PG._unserved(p_fp32, [p_fp16], g_fp16, "t") is None
    assert PG._unserved(p_fp16, [p_bf16], g_fp16, "t") == "stream_dtype"

    # PR #730 edge case: empty closed + float32 partial rejected on read.py fallback path.
    monkeypatch.setenv(PG.INPUT_NORM_ENV, "0")
    assert PG._unserved(p_fp32, [], g_fp16, "t") == "stream_dtype"
    assert PG._unserved(p_fp32, [], g_bf16, "t") == "stream_dtype"
    monkeypatch.setenv(PG.INPUT_NORM_ENV, "1")
    assert PG._unserved(p_fp32, [], g_fp16, "t") is None

    # Disabling FP16 guard disables FP16 while leaving M5 BF16 100% untouched.
    monkeypatch.setenv(PG.FP16_ENV, "0")
    assert PG._stream_dtype_ok(mx.bfloat16) is True
    assert PG._stream_dtype_ok(mx.float16) is False
    assert PG._unserved(p_bf16, [p_bf16], g_bf16, "t") is None
    assert PG._unserved(p_fp16, [p_fp16], g_fp16, "t") == "stream_dtype"

    # Verify all_metal_shaders exports FP16 output_gate too.
    shaders = dict(PG.all_metal_shaders())
    assert "output_gate_fp16" in shaders["mtplx_inkling_prompt_output_gate"]


# ---------------------------------------------------------------------------
# 5. PR #731: Inkling FP16 NVFP4 halved TG staging (prompt_experts.py)
# ---------------------------------------------------------------------------


def test_pr731_prompt_experts_half_stage_dispatch_and_honest_comments(monkeypatch):
    from mtplx.models.inkling.fast import prompt_experts as PE

    # Zero private MLX headers and zero false "2x FP16 MMA" claims.
    assert "mlx::steel" not in PE.PRODUCT_SIMD_HALF_STAGE
    assert "steel/gemm/mma.h" not in PE.PRODUCT_SIMD_HALF_STAGE
    assert "2x" not in PE.PRODUCT_SIMD_HALF_STAGE.lower()

    monkeypatch.delenv(PE.SIMD_HALF_STAGE_ENV, raising=False)
    monkeypatch.delenv(PE.SIMD_HALF_MMA_ENV, raising=False)
    assert PE.simd_half_stage_enabled() is True
    assert PE.simd_half_mma_enabled() is False

    # Routing selection matrix:
    assert PE._simd_use_half_stage(mx.float16, True) is True
    assert PE._simd_use_half_stage(mx.float16, False) is False
    assert PE._simd_use_half_stage(mx.bfloat16, True) is False
    assert PE._simd_use_half_stage(mx.bfloat16, False) is False

    # Mocked CPU dispatch check for simd_product:
    calls: list[tuple[str, bool]] = []

    def fake_half(mapped, rounded=None, half_mma=False):
        calls.append(("half", half_mma))
        return lambda **kw: (mx.zeros(kw["output_shapes"][0], kw["output_dtypes"][0]),)

    def fake_float(mapped, rounded=None):
        calls.append(("float", False))
        return lambda **kw: (mx.zeros(kw["output_shapes"][0], kw["output_dtypes"][0]),)

    monkeypatch.setattr(PE, "_simd_half_product_kernel", fake_half)
    monkeypatch.setattr(PE, "_simd_product_kernel", fake_float)

    packed_fp4 = SimpleNamespace(
        mode="nvfp4",
        codes=mx.zeros((4, 64, 8), dtype=mx.uint32),
        scales=mx.zeros((4, 64, 4), dtype=mx.uint8),
    )
    packed_fp8 = SimpleNamespace(
        mode="mxfp8",
        codes=mx.zeros((4, 64, 16), dtype=mx.uint32),
        scales=mx.zeros((4, 64, 2), dtype=mx.uint8),
    )
    tiles = mx.zeros((5,), dtype=mx.int32)
    starts = mx.zeros((5,), dtype=mx.int32)
    outer = mx.ones((8,), dtype=mx.float32)
    e_outer = mx.ones((4,), dtype=mx.float32)

    PE.simd_product(
        mx.zeros((8, 64), dtype=mx.float16), packed_fp4, tiles, starts, 8,
        rounded=(mx.float16, outer, e_outer),
    )
    assert calls[-1] == ("half", False)

    monkeypatch.setenv(PE.SIMD_HALF_MMA_ENV, "1")
    PE.simd_product(
        mx.zeros((8, 64), dtype=mx.float16), packed_fp4, tiles, starts, 8,
        rounded=(mx.float16, outer, e_outer),
    )
    assert calls[-1] == ("half", True)

    monkeypatch.setenv(PE.SIMD_HALF_STAGE_ENV, "0")
    PE.simd_product(
        mx.zeros((8, 64), dtype=mx.float16), packed_fp4, tiles, starts, 8,
        rounded=(mx.float16, outer, e_outer),
    )
    assert calls[-1] == ("float", False)

    monkeypatch.setenv(PE.SIMD_HALF_STAGE_ENV, "1")
    PE.simd_product(mx.zeros((8, 64), dtype=mx.bfloat16), packed_fp4, tiles, starts, 8)
    assert calls[-1] == ("float", False)
    PE.simd_product(mx.zeros((8, 64), dtype=mx.float16), packed_fp8, tiles, starts, 8)
    assert calls[-1] == ("float", False)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="xcrun metal unavailable")
@pytest.mark.parametrize("std", ["macos-metal2.3", "metal3.1", "metal4.0"])
@pytest.mark.parametrize("half_mma", [0, 1], ids=["f32_mma", "f16_mma"])
def test_pr731_prompt_experts_half_stage_offline_metal_compile(std: str, half_mma: int):
    from mtplx.models.inkling.fast import prompt_experts as PE

    # Compiles cleanly across Metal 2.3, 3.1, and 4.0 with ZERO MLX include directories!
    for mapped in (0, 1):
        rowmap_arg = "const device uint* rowmap [[buffer(1)]]," if mapped else ""
        rowmap_sig = "const device uint*," if mapped else ""
        src = "\n".join(
            [
                "#include <metal_stdlib>",
                "#include <metal_simdgroup_matrix>",
                "using namespace metal;",
                PE.DECODE,
                f"#define PROMPT_ROWMAP {mapped}",
                f"#define SIMD_HALF_MMA {half_mma}",
                "#define SIMD_ROUNDED 1",
                "#define ROUNDED_SCALED 1",
                f"""
template <int K, int N, int E, typename O>
kernel void k_simd_half_scaled(
    const device half* x [[buffer(0)]],
    {rowmap_arg}
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    const device float* outer [[buffer(6)]],
    const device float* expert_outer [[buffer(7)]],
    device O* y [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_SIMD_HALF_STAGE}
}}
template [[host_name("k_simd_half_scaled_inst")]] kernel void
k_simd_half_scaled<2304, 2304, 128, half>(
    const device half*, {rowmap_sig} const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, const device float*, const device float*,
    device half*, uint3, uint3, uint);
""",
                "#undef SIMD_ROUNDED",
                "#undef ROUNDED_SCALED",
                "#define SIMD_ROUNDED 0",
                "#define ROUNDED_SCALED 0",
                f"""
template <int K, int N, int E>
kernel void k_simd_half_f32(
    const device half* x [[buffer(0)]],
    {rowmap_arg}
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    device float* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_SIMD_HALF_STAGE}
}}
template [[host_name("k_simd_half_f32_inst")]] kernel void
k_simd_half_f32<1152, 2304, 128>(
    const device half*, {rowmap_sig} const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, device float*, uint3, uint3, uint);
""",
            ]
        )
        _compile_metal_offline(src, std=std)


# ---------------------------------------------------------------------------
# 6. PR #732: Inkling SIMD prompt flash TG-KV staging + inline gate + zero MLX headers
# ---------------------------------------------------------------------------


def test_pr732_prompt_flash_tg_kv_supports_inline_gate_and_zero_private_headers(monkeypatch):
    from mtplx.models.inkling.fast import prompt_flash as PF

    # Source contract: zero private MLX headers or BaseMMAFrag references.
    for blob in (
        PF._HEADER_SIMD_TG,
        PF._SOURCE_SIMD_TG,
        PF._SOURCE_SIMD_TG_GATED,
        PF._SOURCE_SIMD_TG_PARTIAL,
        PF._SOURCE_SIMD_TG_PASS,
        PF._SOURCE_SIMD_TG_PASS_GATED,
    ):
        assert "mlx::steel" not in blob
        assert "BaseMMAFrag" not in blob
        assert "steel/attn" not in blob

    # Inline-gate rejection from original PR #732 is FIXED on W8:
    dummy_gate = mx.zeros((1, 64, 24 * 128), dtype=mx.float16)
    monkeypatch.delenv(PF.SIMD_TG_KV_ENV, raising=False)
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_FLASH_TGM", raising=False)
    assert PF._use_tg_kv("simd", 3, True, None, None) is False      # wrong on an M2 Pro: only when asked
    monkeypatch.setenv(PF.SIMD_TG_KV_ENV, "1")
    assert PF._use_tg_kv("simd", 3, True, None, None) is True
    assert PF._use_tg_kv("simd", 3, True, dummy_gate, None) is True
    assert PF._use_tg_kv("simd", 3, True, dummy_gate, 6) is True
    assert PF._use_tg_kv("simd", 3, True, dummy_gate, 3) is False
    assert PF._use_tg_kv("tensor", 3, True, dummy_gate, None) is False
    assert PF._use_tg_kv("simd", 2, True, dummy_gate, None) is False
    assert PF._use_tg_kv("simd", 3, False, dummy_gate, None) is False

    monkeypatch.setenv(PF.SIMD_TG_KV_ENV, "0")
    assert PF._use_tg_kv("simd", 3, True, dummy_gate, None) is False
    monkeypatch.setenv(PF.SIMD_TG_KV_ENV, "1")

    # Asked for, it serves on a non-NAX M1-M4 GPU without the library's headers (simd_text -> None).
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(PF, "tensor_units", lambda: False)
    monkeypatch.setattr(PF, "simd_text", lambda: (None, "missing:steel/attn/mma.h"))
    assert PF.form() == "simd"

    q = mx.zeros((1, 24, 64, 128), dtype=mx.float16)
    k = mx.zeros((1, 8, 128, 128), dtype=mx.float16)
    v = mx.zeros((1, 8, 128, 128), dtype=mx.float16)
    prof = mx.zeros((1, 64, 24, 64), dtype=mx.float16)
    sink = mx.zeros((1, 64, 24), dtype=mx.float16)
    assert PF.decline(q, k, v, prof, sink, 1024) is None

    # Mocked single-pass gated dispatch hits _kernel_simd_tg(True) with TG_M=6.
    dispatched: list[tuple[str, bool, int]] = []

    def fake_tg(gated=False):
        def launch(**kw):
            tpl = dict(kw["template"])
            dispatched.append(("tg_single", gated, tpl["TG_M"]))
            return (mx.zeros(kw["output_shapes"][0], kw["output_dtypes"][0]),)

        return launch

    monkeypatch.setattr(PF, "_kernel_simd_tg", fake_tg)
    out_g = PF.flash_attention(q, k, v, prof, sink, 1024, gate=dummy_gate)
    assert out_g.shape == (1, 64, 24 * 128)
    assert dispatched[-1] == ("tg_single", True, 6)

    out_u = PF.flash_attention(q, k, v, prof, sink, 1024, gate=None)
    assert out_u.shape == (1, 24, 64, 128)
    assert dispatched[-1] == ("tg_single", False, 6)

    # Mocked #422 key-split gated dispatch routes to _kernel_simd_tg_partial with TG_M=6.
    def fake_tg_partial():
        def launch(**kw):
            tpl = dict(kw["template"])
            dispatched.append(("tg_partial", False, tpl["TG_M"]))
            return tuple(mx.zeros(s, d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"]))

        return launch

    monkeypatch.setattr(PF, "_kernel_simd_tg_partial", fake_tg_partial)
    out_split = PF.flash_attention(q, k, v, prof, sink, 0, gate=dummy_gate, key_splits=[(0, 2), (2, 4)])
    assert out_split.shape == (1, 64, 24 * 128)
    assert dispatched[-2:] == [("tg_partial", False, 6), ("tg_partial", False, 6)]

    # Mocked outer-pass gated dispatch routes to _kernel_simd_tg_pass(True) with TG_M=6.
    def fake_tg_pass(gated=False):
        def launch(**kw):
            tpl = dict(kw["template"])
            dispatched.append(("tg_pass", gated, tpl["TG_M"]))
            return tuple(mx.zeros(s, d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"]))

        return launch

    monkeypatch.setattr(PF, "_kernel_simd_tg_pass", fake_tg_pass)
    monkeypatch.setenv(PF.KEY_SPLIT_ENV, "0")
    monkeypatch.setenv(PF.PASS_KEYS_ENV, "64")
    out_pass = PF.flash_attention(q, k, v, prof, sink, 0, gate=dummy_gate)
    assert out_pass.shape == (1, 64, 24 * 128)
    assert dispatched[-2:] == [("tg_pass", True, 6), ("tg_pass", True, 6)]


@pytest.mark.skipif(not _xcrun_metal_available(), reason="xcrun metal unavailable")
@pytest.mark.parametrize(
    "std,dtype_c",
    [
        ("macos-metal2.3", "half"),
        ("metal3.1", "half"),
        ("metal3.1", "bfloat16_t"),
        ("metal4.0", "half"),
        ("metal4.0", "bfloat16_t"),
    ],
)
def test_pr732_prompt_flash_simd_tg_offline_metal_compile_all_modes(std: str, dtype_c: str):
    from mtplx.models.inkling.fast import prompt_flash as PF

    bf_alias = "" if std == "macos-metal2.3" else "using bfloat16_t = bfloat;\n"
    preamble = f"#include <metal_stdlib>\nusing namespace metal;\n{bf_alias}{PF._HEADER_SIMD_TG}\n"

    src = preamble + f"""
template <typename T, int G, int TG_M, int HQ, int WINDOW, int EXTENT, uint SCALE>
kernel void k_tg_single(
    const device T* q [[buffer(0)]],
    const constant int64_t* q_strides [[buffer(1)]],
    const device T* k [[buffer(2)]],
    const constant int64_t* k_strides [[buffer(3)]],
    const device T* v [[buffer(4)]],
    const constant int64_t* v_strides [[buffer(5)]],
    const device T* prof [[buffer(6)]],
    const constant int64_t* prof_strides [[buffer(7)]],
    const device T* sink [[buffer(8)]],
    const constant int64_t* sink_strides [[buffer(9)]],
    const device int* params [[buffer(10)]],
    device T* out [[buffer(11)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PF._SOURCE_SIMD_TG}
}}

template <typename T, int G, int TG_M, int HQ, int WINDOW, int EXTENT, uint SCALE>
kernel void k_tg_gated(
    const device T* q [[buffer(0)]],
    const constant int64_t* q_strides [[buffer(1)]],
    const device T* k [[buffer(2)]],
    const constant int64_t* k_strides [[buffer(3)]],
    const device T* v [[buffer(4)]],
    const constant int64_t* v_strides [[buffer(5)]],
    const device T* prof [[buffer(6)]],
    const constant int64_t* prof_strides [[buffer(7)]],
    const device T* sink [[buffer(8)]],
    const constant int64_t* sink_strides [[buffer(9)]],
    const device int* params [[buffer(10)]],
    const device T* gate [[buffer(11)]],
    device T* out [[buffer(12)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PF._SOURCE_SIMD_TG_GATED}
}}

template <typename T, int G, int TG_M, int HQ, int WINDOW, int EXTENT, uint SCALE>
kernel void k_tg_partial(
    const device T* q [[buffer(0)]],
    const constant int64_t* q_strides [[buffer(1)]],
    const device T* k [[buffer(2)]],
    const constant int64_t* k_strides [[buffer(3)]],
    const device T* v [[buffer(4)]],
    const constant int64_t* v_strides [[buffer(5)]],
    const device T* prof [[buffer(6)]],
    const constant int64_t* prof_strides [[buffer(7)]],
    const device T* sink [[buffer(8)]],
    const constant int64_t* sink_strides [[buffer(9)]],
    const device int* params [[buffer(10)]],
    device float* out_acc [[buffer(11)]],
    device float* out_max [[buffer(12)]],
    device float* out_sum [[buffer(13)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PF._SOURCE_SIMD_TG_PARTIAL}
}}

template <typename T, int G, int TG_M, int HQ, int WINDOW, int EXTENT, uint SCALE, int PASS_MODE>
kernel void k_tg_pass_gated(
    const device T* q [[buffer(0)]],
    const constant int64_t* q_strides [[buffer(1)]],
    const device T* k [[buffer(2)]],
    const constant int64_t* k_strides [[buffer(3)]],
    const device T* v [[buffer(4)]],
    const constant int64_t* v_strides [[buffer(5)]],
    const device T* prof [[buffer(6)]],
    const constant int64_t* prof_strides [[buffer(7)]],
    const device T* sink [[buffer(8)]],
    const constant int64_t* sink_strides [[buffer(9)]],
    const device int* params [[buffer(10)]],
    const device float* in_acc [[buffer(11)]],
    const device float* in_max [[buffer(12)]],
    const device float* in_sum [[buffer(13)]],
    const device T* gate [[buffer(14)]],
    device T* out [[buffer(15)]],
    device float* out_acc [[buffer(16)]],
    device float* out_max [[buffer(17)]],
    device float* out_sum [[buffer(18)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PF._SOURCE_SIMD_TG_PASS_GATED}
}}

template [[host_name("tg_single_glb")]] kernel void
k_tg_single<{dtype_c}, 3, 6, 24, 0, 1024, {PF.SCALE_BITS}u>(
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device int*, device {dtype_c}*, uint3, uint3);

template [[host_name("tg_gated_win")]] kernel void
k_tg_gated<{dtype_c}, 3, 6, 24, 1024, 1024, {PF.SCALE_BITS}u>(
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device int*, const device {dtype_c}*, device {dtype_c}*, uint3, uint3);

template [[host_name("tg_partial_glb")]] kernel void
k_tg_partial<{dtype_c}, 3, 6, 24, 0, 1024, {PF.SCALE_BITS}u>(
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device int*, device float*, device float*, device float*, uint3, uint3);

template [[host_name("tg_pass_p0")]] kernel void
k_tg_pass_gated<{dtype_c}, 3, 6, 24, 0, 1024, {PF.SCALE_BITS}u, 0>(
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device int*, const device float*, const device float*, const device float*,
    const device {dtype_c}*, device {dtype_c}*, device float*, device float*, device float*, uint3, uint3);

template [[host_name("tg_pass_p2")]] kernel void
k_tg_pass_gated<{dtype_c}, 3, 6, 24, 0, 1024, {PF.SCALE_BITS}u, 2>(
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device {dtype_c}*, const constant int64_t*,
    const device int*, const device float*, const device float*, const device float*,
    const device {dtype_c}*, device {dtype_c}*, device float*, device float*, device float*, uint3, uint3);
"""
    _compile_metal_offline(src, std=std)


# ---------------------------------------------------------------------------
# 7. Standalone Mixed-Precision FP16 MMA Probe (native/probes/fp16_mma_probe.metal)
# ---------------------------------------------------------------------------


def test_standalone_fp16_mma_probe_contains_required_kernels():
    text = PROBE_METAL_PATH.read_text(encoding="utf-8")
    for kernel_name in (
        "mtplx_probe_gemm_f16_f16_f32",
        "mtplx_probe_gemm_f16stage_f32mma_f32",
        "mtplx_probe_gemm_f32_f32_f32",
        "mtplx_probe_alu_half8x8_to_float",
        "mtplx_probe_alu_float8x8_to_float",
    ):
        assert f"kernel void {kernel_name}" in text


@pytest.mark.skipif(not _xcrun_metal_available(), reason="xcrun metal unavailable")
@pytest.mark.parametrize("std", ["macos-metal2.3", "metal3.1", "metal4.0"])
def test_standalone_fp16_mma_probe_compiles_across_metal_matrix(std: str):
    air = _compile_metal_offline(PROBE_METAL_PATH.read_text(encoding="utf-8"), std=std)
    assert len(air) > 1024


# ---------------------------------------------------------------------------
# 8. 1-Command M1-M4 Contributor A/B Verification Kit (scripts/bench_chip_ab.py)
# ---------------------------------------------------------------------------


def test_bench_chip_ab_helpers_math_and_schedule():
    mod = _load_bench_module()

    assert mod.build_interleaved_schedule(3, pattern="abab") == ["A", "B", "A", "B", "A", "B"]
    assert mod.build_interleaved_schedule(3, pattern="abba") == ["A", "B", "B", "A", "A", "B"]

    a = struct.pack("<4H", 1, 2, 3, 4)
    b = struct.pack("<4H", 1, 2, 99, 4)
    assert mod.count_bit_mismatches(a, a, elem_bytes=2) == 0
    assert mod.count_bit_mismatches(a, b, elem_bytes=2) == 1

    err = mod.numeric_error_metrics([1.0, 2.0, 3.0], [1.0, 2.01, 3.0])
    assert err["all_finite"] is True
    assert err["max_abs"] == pytest.approx(0.01)
    assert err["rel_rms"] > 0.0

    err_nan = mod.numeric_error_metrics([1.0, 2.0], [1.0, float("nan")])
    assert err_nan["all_finite"] is False

    assert mod.kl_divergence_logits([1.0, 2.0, 0.5], [1.0, 2.0, 0.5]) == pytest.approx(0.0, abs=1e-12)
    kl = mod.symmetric_kl_logits([2.0, 0.0, -1.0], [1.5, 0.2, -0.8])
    assert math.isfinite(kl) and kl > 0.0

    stats = mod.summarize_timings([10.0, 12.0, 11.0, 13.0])
    assert stats["n"] == 4
    assert stats["median_ms"] == 11.5
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 13.0


def test_bench_chip_ab_cli_dry_run_and_compile_probe(tmp_path):
    json_out = tmp_path / "ab_report.json"
    md_out = tmp_path / "ab_report.md"
    cmd = [
        sys.executable,
        str(BENCH_SCRIPT_PATH),
        "--dry-run",
        "--compile-probe",
        "--pairs",
        "2",
        "--format",
        "json",
        "--json-out",
        str(json_out),
        "--md-out",
        str(md_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"bench_chip_ab --dry-run failed:\n{res.stderr}"

    payload = json.loads(res.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["overall_pass"] is True
    assert payload["config"]["schedule"] == ["A", "B", "A", "B"]

    ident = payload["identity"]
    for key in ("chip", "macos_version", "macos_build", "metal_compiler", "mlx_version", "git_sha"):
        assert key in ident and ident[key]

    if _xcrun_metal_available():
        stds = {row["standard"]: row["status"] for row in payload["compile_probe"]}
        assert stds == {"macos-metal2.3": "pass", "metal3.1": "pass", "metal4.0": "pass"}

    assert json_out.is_file() and json.loads(json_out.read_text(encoding="utf-8"))["mode"] == "dry_run"
    md_text = md_out.read_text(encoding="utf-8")
    assert "# MTPLX M1-M4 Chip A/B Verification Report" in md_text
    assert "| `fp16_mma_probe` |" in md_text
    assert "| `inkling_simd_prompt_flash` |" in md_text
