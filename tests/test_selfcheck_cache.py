"""Unit + integration tests for disk-cached kernel self-checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat

import mlx.core as mx
import pytest

from mtplx import kernel_selfcheck
from mtplx.engine.selfcheck_cache import (
    CACHE_ENV_VAR,
    CACHE_PATH_ENV_VAR,
    KernelSelfCheckCache,
    SelfCheckFingerprint,
    compute_kernel_source_sha256,
    make_fingerprint,
    run_cached_selfcheck,
    selfcheck_cache_enabled,
)


def _base_fp(**overrides) -> SelfCheckFingerprint:
    fields = dict(
        mtplx_version="2.13.4",
        mlx_version="0.32.2",
        macos_version="27.0.1/26.0.0",
        gpu_arch_or_chip="applegpu_g17s",
        kernel_source_sha256="a" * 64,
        check_id="gqa_packed_sdpa",
        dtype_sig="dtype=bfloat16;bits=4;gs=64;layout=affine;tol=0.02",
    )
    fields.update(overrides)
    return SelfCheckFingerprint(**fields)


def test_cache_enabled_by_default_and_bypass_env(monkeypatch) -> None:
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    assert selfcheck_cache_enabled() is True

    for falsy in ("0", "false", "OFF", "no", "disabled"):
        monkeypatch.setenv(CACHE_ENV_VAR, falsy)
        assert selfcheck_cache_enabled() is False

    for truthy in ("1", "true", "on", "yes", ""):
        monkeypatch.setenv(CACHE_ENV_VAR, truthy)
        assert selfcheck_cache_enabled() is True


def test_cache_hit_skips_rerun_across_instances(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    cache_file = tmp_path / "kernel_selfchecks.json"
    src_file = tmp_path / "toy_kernel.py"
    src_file.write_text("KERNEL_SOURCE = 'v1'\n", encoding="utf-8")

    calls = {"n": 0}

    def probe() -> float:
        calls["n"] += 1
        return 0.00125

    passed1, dmax1, hit1 = run_cached_selfcheck(
        check_id="toy_lane",
        dtype_sig="bf16;b4;g64",
        tolerance=0.02,
        probe=probe,
        source_paths=[src_file],
        cache_path=cache_file,
        mtplx_version="2.13.4",
        mlx_version="0.32.2",
        macos_version="27.0",
        gpu_arch_or_chip="applegpu_g16s",
    )
    assert (passed1, hit1) == (True, False)
    assert dmax1 == pytest.approx(0.00125)
    assert calls["n"] == 1
    assert cache_file.exists()

    # No stray temp files left behind from atomic write.
    assert list(tmp_path.glob("*.tmp")) == []

    # Second run (simulating server restart with fresh cache object) hits disk.
    passed2, dmax2, hit2 = run_cached_selfcheck(
        check_id="toy_lane",
        dtype_sig="bf16;b4;g64",
        tolerance=0.02,
        probe=probe,
        source_paths=[src_file],
        cache_path=cache_file,
        mtplx_version="2.13.4",
        mlx_version="0.32.2",
        macos_version="27.0",
        gpu_arch_or_chip="applegpu_g16s",
    )
    assert (passed2, hit2) == (True, True)
    assert dmax2 == pytest.approx(0.00125)
    assert calls["n"] == 1  # probe was NOT re-executed


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("mtplx_version", "2.13.5"),
        ("mlx_version", "0.33.0"),
        ("macos_version", "27.1"),
        ("gpu_arch_or_chip", "applegpu_g15g"),
        ("kernel_source_sha256", "b" * 64),
        ("check_id", "other_lane"),
        ("dtype_sig", "dtype=float16;bits=4;gs=64;layout=affine;tol=0.02"),
    ],
)
def test_every_fingerprint_field_change_invalidates(tmp_path, field, new_value) -> None:
    cache = KernelSelfCheckCache(tmp_path / "kernel_selfchecks.json")
    fp1 = _base_fp()
    assert cache.store_pass(fp1, dmax=0.001, tolerance=0.02) is True
    assert cache.lookup(fp1, max_dmax=0.02) is not None

    fp2 = _base_fp(**{field: new_value})
    assert cache.lookup(fp2, max_dmax=0.02) is None


def test_source_file_edit_invalidates_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    cache_file = tmp_path / "kernel_selfchecks.json"
    src_file = tmp_path / "metal_kernel.py"
    src_file.write_text("SOURCE = 'kernel v1'\n", encoding="utf-8")

    calls = {"n": 0}

    def probe() -> float:
        calls["n"] += 1
        return 0.0

    _, _, hit1 = run_cached_selfcheck(
        check_id="edit_test",
        dtype_sig="bf16",
        tolerance=0.0,
        probe=probe,
        source_paths=[src_file],
        cache_path=cache_file,
    )
    assert hit1 is False and calls["n"] == 1

    # Edit kernel source on disk -> sha256 changes -> must re-run.
    src_file.write_text("SOURCE = 'kernel v2'\n", encoding="utf-8")
    _, _, hit2 = run_cached_selfcheck(
        check_id="edit_test",
        dtype_sig="bf16",
        tolerance=0.0,
        probe=probe,
        source_paths=[src_file],
        cache_path=cache_file,
    )
    assert hit2 is False and calls["n"] == 2

    # Repeat unchanged v2 -> hits cache.
    _, _, hit3 = run_cached_selfcheck(
        check_id="edit_test",
        dtype_sig="bf16",
        tolerance=0.0,
        probe=probe,
        source_paths=[src_file],
        cache_path=cache_file,
    )
    assert hit3 is True and calls["n"] == 2


def test_failures_are_never_cached(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    cache_file = tmp_path / "kernel_selfchecks.json"
    cache = KernelSelfCheckCache(cache_file)
    fp = _base_fp()

    # Direct store_pass refuses non-ok status, dmax > tol, NaN, inf, negative.
    assert cache.store_pass(fp, dmax=0.0, status="fallback") is False
    assert cache.store_pass(fp, dmax=0.5, tolerance=0.02, status="ok") is False
    assert cache.store_pass(fp, dmax=float("nan"), tolerance=0.02) is False
    assert cache.store_pass(fp, dmax=float("inf"), tolerance=0.02) is False
    assert cache.store_pass(fp, dmax=-0.01, tolerance=0.02) is False
    assert not cache_file.exists()

    # Probe returning dmax > tolerance is never cached.
    calls = {"n": 0}

    def mismatch_probe() -> float:
        calls["n"] += 1
        return 1.5

    for _ in range(2):
        passed, dmax, from_cache = run_cached_selfcheck(
            check_id="bad_lane",
            dtype_sig="bf16",
            tolerance=0.02,
            probe=mismatch_probe,
            extra_texts=["src"],
            cache_path=cache_file,
        )
        assert passed is False
        assert from_cache is False
        assert dmax == pytest.approx(1.5)
    assert calls["n"] == 2

    # Probe raising an exception is never cached.
    def raising_probe() -> float:
        calls["n"] += 1
        raise RuntimeError("metal compile failed")

    for _ in range(2):
        passed, dmax, from_cache = run_cached_selfcheck(
            check_id="boom_lane",
            dtype_sig="bf16",
            tolerance=0.02,
            probe=raising_probe,
            extra_texts=["src"],
            cache_path=cache_file,
        )
        assert passed is False
        assert from_cache is False
        assert dmax == float("inf")
    assert calls["n"] == 4
    assert not cache_file.exists()

    # Even if someone manually tampers a fallback entry into JSON, lookup rejects it.
    tampered = {
        "schema_version": 1,
        "entries": {
            fp.cache_key(): {
                "fingerprint": fp.to_dict(),
                "status": "fallback",
                "dmax": 0.0,
                "recorded_at": 1.0,
            }
        },
    }
    cache_file.write_text(json.dumps(tampered), encoding="utf-8")
    assert cache.lookup(fp, max_dmax=0.02) is None


def test_corrupt_json_recovers_gracefully(tmp_path) -> None:
    cache_file = tmp_path / "kernel_selfchecks.json"
    cache = KernelSelfCheckCache(cache_file)
    fp = _base_fp()

    for payload in (
        "{not valid json",
        "",
        "[]",
        json.dumps({"schema_version": 999, "entries": {}}),
        json.dumps({"schema_version": 1, "entries": "not-a-dict"}),
    ):
        cache_file.write_text(payload, encoding="utf-8")
        assert cache.lookup(fp, max_dmax=0.02) is None

    # Storing a new pass rebuilds a clean, valid JSON file atomically.
    assert cache.store_pass(fp, dmax=0.0, tolerance=0.02) is True
    hit = cache.lookup(fp, max_dmax=0.02)
    assert hit is not None and hit.dmax == 0.0
    parsed = json.loads(cache_file.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 1
    assert fp.cache_key() in parsed["entries"]


def test_readonly_filesystem_recovers_gracefully(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    ro_dir = tmp_path / "readonly_dir"
    ro_dir.mkdir()
    cache_file = ro_dir / "kernel_selfchecks.json"

    # Make directory read-only (skip assertion if running as root where chmod doesn't block).
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.access(ro_dir, os.W_OK):
            pytest.skip("process has write permission despite 0500 mode (e.g. root)")
        calls = {"n": 0}

        def probe() -> float:
            calls["n"] += 1
            return 0.002

        passed, dmax, from_cache = run_cached_selfcheck(
            check_id="ro_lane",
            dtype_sig="bf16",
            tolerance=0.02,
            probe=probe,
            extra_texts=["src"],
            cache_path=cache_file,
        )
        assert passed is True
        assert from_cache is False
        assert dmax == pytest.approx(0.002)
        assert calls["n"] == 1
        assert not cache_file.exists()
    finally:
        ro_dir.chmod(stat.S_IRWXU)


def test_env_zero_bypasses_cache_read_and_write(tmp_path, monkeypatch) -> None:
    cache_file = tmp_path / "kernel_selfchecks.json"
    calls = {"n": 0}

    def probe() -> float:
        calls["n"] += 1
        return 0.0

    # Populate cache first.
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    _, _, hit1 = run_cached_selfcheck(
        check_id="bypass_lane",
        dtype_sig="bf16",
        tolerance=0.01,
        probe=probe,
        extra_texts=["v1"],
        cache_path=cache_file,
    )
    assert hit1 is False and calls["n"] == 1

    # Bypass with MTPLX_KERNEL_SELFCHECK_CACHE=0 -> must re-run probe!
    monkeypatch.setenv(CACHE_ENV_VAR, "0")
    passed, dmax, hit2 = run_cached_selfcheck(
        check_id="bypass_lane",
        dtype_sig="bf16",
        tolerance=0.01,
        probe=probe,
        extra_texts=["v1"],
        cache_path=cache_file,
    )
    assert (passed, dmax, hit2) == (True, 0.0, False)
    assert calls["n"] == 2


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal GPU")
def test_kernel_selfcheck_integration_uses_disk_cache(tmp_path, monkeypatch) -> None:
    """End-to-end check on mtplx.kernel_selfcheck.run_kernel_selfcheck:
    warm restart hits disk cache, MTPLX_KERNEL_SELFCHECK_CACHE=0 bypasses,
    and changing a kernel env knob invalidates the cached lane."""
    cache_file = tmp_path / "kernel_selfchecks.json"
    for key in (
        "MTPLX_NAX_VERIFY",
        "MTPLX_QWEN_ROW_OWNED_ROUTER",
        "MTPLX_QWEN_COMBINE_TAIL",
        "MTPLX_NAX_FLASH_ROUTE",
        "MTPLX_NAX_TILE_ROUTE",
        "MTPLX_FUSE_POST_NORM_RESIDUAL",
        "MTPLX_FUSE_GDN_NORM_GATE",
        "MTPLX_FUSE_GDN_POST_CONV",
        "MTPLX_GQA_PACKED_SDPA_BLOCKS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv(CACHE_PATH_ENV_VAR, str(cache_file))
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)

    kernel_selfcheck._reset_for_tests()
    try:
        # 1) Cold run: probes GPU, writes disk cache.
        r1 = kernel_selfcheck.run_kernel_selfcheck(mx.bfloat16, 4, 64)
        assert r1["lanes"]["gqa_packed_sdpa"] == "ok"
        assert "gqa_packed_sdpa" not in r1["cache_hits"]
        assert cache_file.exists()

        # 2) Warm run: hits disk cache, preserves dmax, reports cache_hits in health.
        kernel_selfcheck._reset_for_tests()
        r2 = kernel_selfcheck.run_kernel_selfcheck(mx.bfloat16, 4, 64)
        assert r2["lanes"]["gqa_packed_sdpa"] == "ok"
        assert "gqa_packed_sdpa" in r2["cache_hits"]
        assert r2["dmax"]["gqa_packed_sdpa"] == pytest.approx(
            r1["dmax"]["gqa_packed_sdpa"]
        )
        health = kernel_selfcheck.report_for_health()
        assert health["cache_hits"] >= 1
        json.dumps(health)

        # 3) Changing a kernel env knob invalidates the cached lane.
        monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_BLOCKS", "64")
        kernel_selfcheck._reset_for_tests()
        r3 = kernel_selfcheck.run_kernel_selfcheck(mx.bfloat16, 4, 64)
        assert r3["lanes"]["gqa_packed_sdpa"] == "ok"
        assert "gqa_packed_sdpa" not in r3["cache_hits"]

        # 4) Bypass env skips cache completely.
        monkeypatch.setenv(CACHE_ENV_VAR, "0")
        kernel_selfcheck._reset_for_tests()
        r4 = kernel_selfcheck.run_kernel_selfcheck(mx.bfloat16, 4, 64)
        assert r4["lanes"]["gqa_packed_sdpa"] == "ok"
        assert r4["cache_hits"] == []
    finally:
        kernel_selfcheck._reset_for_tests()
