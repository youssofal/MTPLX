"""Three-surface preset parity gate: bare ``mtplx serve``, ``mtplx start``, and ``MTPLXCommandBuilder.swift``.

Verifies across all 7 primary harnesses (``chat``, ``pi``, ``openCode``,
``hermes``, ``claudeCode``, ``codex``, ``deepseekHarness``):
1. All 7 harnesses are wired in ``LaunchTarget.swift``, ``MTPLXCommandBuilder.swift``,
   and ``mtplx.launch_lane``.
2. ``app``, ``start``, and ``serve`` resolve identical lanes for Qwen4 families
   (``qwen4_moe``, ``qwen4``, ``qwen4_exp``).
3. Zero private opt-in / lossy ``MTPLX_*`` env vars leak into default lossless
   launche configurations.
4. Qwen4 native sampler is ``(temperature=1.0, top_p=0.95, top_k=20)`` (never ``0.6``),
   and Swift Qwen4 preset adapters clear inherited client sampler overrides.
5. Zero ``expected_value`` adaptive depth default on Qwen4 families (prevents
   silent eager draft fallback when launching via app presets).
6. Zero ``MTPLX_QWEN4_HC_VERIFY_Q8=1`` default on lossless (Class-C cap check).
7. ``qwen4_moe`` and ``qwen4`` are listed in ``mtplx.engine.coverage.SERVED_BACKENDS``.
8. ``MTPLX_THERMALFORGE_FORBID_LIVE=1`` is active inside pytest.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from mtplx import launch_lane as ll
from mtplx.backends import descriptors, family_settings
from mtplx.engine import coverage

ROOT = Path(__file__).resolve().parents[1]
SWIFT_CMD_BUILDER = (
    ROOT
    / "apps"
    / "MTPLXApp"
    / "Sources"
    / "MTPLXAppCore"
    / "Services"
    / "MTPLXCommandBuilder.swift"
)
SWIFT_LAUNCH_TARGET = (
    ROOT
    / "apps"
    / "MTPLXApp"
    / "Sources"
    / "MTPLXAppCore"
    / "Models"
    / "LaunchTarget.swift"
)

# Canonical 7 harnesses: (swift_case_name, python_launch_lane_client_name)
HARNESS_PAIRS: tuple[tuple[str, str], ...] = (
    ("chat", "chat"),
    ("pi", "pi"),
    ("openCode", "opencode"),
    ("hermes", "hermes"),
    ("claudeCode", "claude-code"),
    ("codex", "codex"),
    ("deepseekHarness", "deepseek-harness"),
)

QWEN4_FAMILIES: tuple[str, ...] = ("qwen4_moe", "qwen4", "qwen4_exp")

# Private opt-in / lossy env vars that MUST NEVER be injected into default lossless launches.
FORBIDDEN_DEFAULT_LOSSLESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "MTPLX_BLOCK_DRAFTER",
        "MTPLX_QWEN4_HC_VERIFY_Q4",
        "MTPLX_COMPUTE_MODE",
        "MTPLX_ADAPTIVE_EV_DEPTH",
        "MTPLX_NATIVE_ENGINE_ENCODE_EARLY",
        "MTPLX_VLLM_METAL_PAGED_KV_QUANT",
    }
)


def _swift_source(path: Path) -> str:
    assert path.is_file(), f"missing Swift source: {path}"
    return path.read_text(encoding="utf-8")


def _extract_swift_func_body(source: str, signature_prefix: str) -> str:
    idx = source.find(signature_prefix)
    assert idx != -1, f"could not locate {signature_prefix!r} in Swift source"
    brace_start = source.index("{", idx)
    depth = 0
    for pos in range(brace_start, len(source)):
        ch = source[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace_start : pos + 1]
    raise AssertionError(f"unbalanced braces parsing {signature_prefix!r}")


def _extract_swift_preset_block(source: str, swift_case: str) -> str:
    preset_fn = _extract_swift_func_body(source, "static func preset(")
    pattern = re.compile(rf"case\s+[^\n:]*\.{re.escape(swift_case)}\b[^\n:]*:")
    m = pattern.search(preset_fn)
    assert m is not None, f"LaunchTarget.{swift_case} missing from TargetPreset.preset(for:)"
    start = m.start()
    next_case = re.search(r"\n\s*case\s+\.", preset_fn[m.end() :])
    end = m.end() + next_case.start() if next_case else len(preset_fn)
    return preset_fn[start:end]


def _extract_swift_target_preset_field(block: str, field: str) -> str | None:
    m = re.search(rf"\b{re.escape(field)}\s*:\s*(\"[^\"]+\"|TargetPreset\.[A-Za-z0-9_]+)", block)
    if not m:
        return None
    raw = m.group(1)
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]
    if raw == "TargetPreset.piSchedulerMode":
        return ll.PI_SCHEDULER_MODE
    if raw == "TargetPreset.piBatchingPreset":
        return ll.PI_BATCHING_PRESET
    return raw


def test_pytest_forbids_live_thermalforge_by_default() -> None:
    assert os.environ.get("MTPLX_THERMALFORGE_FORBID_LIVE") == "1"


@pytest.mark.parametrize(("swift_case", "py_client"), HARNESS_PAIRS)
def test_all_seven_harnesses_declared_in_swift_and_python(
    swift_case: str, py_client: str
) -> None:
    lt_src = _swift_source(SWIFT_LAUNCH_TARGET)
    assert re.search(rf"\bcase\s+{re.escape(swift_case)}\b", lt_src), (
        f"LaunchTarget.{swift_case} missing from LaunchTarget.swift"
    )
    assert py_client in ll.CLIENTS, f"{py_client!r} missing from launch_lane.CLIENTS"

    cb_src = _swift_source(SWIFT_CMD_BUILDER)
    block = _extract_swift_preset_block(cb_src, swift_case)

    swift_sched = _extract_swift_target_preset_field(block, "schedulerMode")
    swift_batch = _extract_swift_target_preset_field(block, "batchingPreset")
    swift_ssd = _extract_swift_target_preset_field(block, "ssdSessionCache")

    py_lane = ll.resolve_launch_lane(
        client=py_client, family="qwen4_moe", memory_bytes=128 * ll.GIB, entry_point="app"
    )
    assert swift_sched == py_lane["choices"]["scheduler_mode"]["value"], (
        f"{swift_case}: Swift schedulerMode={swift_sched!r} != launch_lane={py_lane['choices']['scheduler_mode']['value']!r}"
    )
    assert swift_batch == py_lane["choices"]["batching_preset"]["value"], (
        f"{swift_case}: Swift batchingPreset={swift_batch!r} != launch_lane={py_lane['choices']['batching_preset']['value']!r}"
    )
    assert swift_ssd == py_lane["choices"]["ssd_session_cache"]["value"], (
        f"{swift_case}: Swift ssdSessionCache={swift_ssd!r} != launch_lane={py_lane['choices']['ssd_session_cache']['value']!r}"
    )


@pytest.mark.parametrize("family", QWEN4_FAMILIES)
@pytest.mark.parametrize(("swift_case", "py_client"), HARNESS_PAIRS)
def test_three_surface_lane_parity_for_qwen4(
    family: str, swift_case: str, py_client: str
) -> None:
    del swift_case
    lanes = {
        entry: ll.comparable_lane(
            ll.resolve_launch_lane(
                client=py_client,
                family=family,
                memory_bytes=128 * ll.GIB,
                entry_point=entry,
            )
        )
        for entry in ll.ENTRY_POINTS
    }
    ref = lanes["app"]
    for entry in ("start", "serve"):
        assert lanes[entry] == ref, (
            f"3-surface drift for client={py_client} family={family} entry={entry}: "
            f"{lanes[entry]} != {ref}"
        )


def test_qwen4_native_sampler_contract_and_swift_clear() -> None:
    sampler = descriptors.QWEN4_EXP_SAMPLER_DEFAULTS
    assert sampler.temperature == 1.0, f"Qwen4 native temperature must be 1.0, got {sampler.temperature}"
    assert sampler.top_p == 0.95, f"Qwen4 native top_p must be 0.95, got {sampler.top_p}"
    assert sampler.top_k == 20, f"Qwen4 native top_k must be 20, got {sampler.top_k}"

    for fam in QWEN4_FAMILIES:
        assert fam in ll.SAMPLER_OWNING_FAMILIES, f"{fam} must own its sampler in launch_lane"

    cb_src = _swift_source(SWIFT_CMD_BUILDER)
    for fn_name in (
        "private func applyingQwen4ReleasedDefaults()",
        "private func applyingFlashNextDefaults()",
    ):
        body = _extract_swift_func_body(cb_src, fn_name)
        if "applyingEngineOwnedSampler()" in body:
            body += "\n" + _extract_swift_func_body(
                cb_src, "private func applyingEngineOwnedSampler()"
            )
        for slot in (
            "preset.temperature = nil",
            "preset.topP = nil",
            "preset.topK = nil",
            "preset.draftTemperature = nil",
            "preset.draftTopP = nil",
            "preset.draftTopK = nil",
        ):
            assert slot in body, f"{fn_name} must clear {slot!r} so 0.6 coding presets cannot leak"


@pytest.mark.parametrize(("swift_case", "py_client"), HARNESS_PAIRS)
def test_zero_private_lossy_mtplx_env_leaks_on_default_lossless(
    swift_case: str, py_client: str
) -> None:
    for seat_gib in (36, 64, 128):
        env_block = ll.agent_env_block(py_client, seat_gib * ll.GIB)
        leaked = sorted(FORBIDDEN_DEFAULT_LOSSLESS_ENV_KEYS & set(env_block))
        assert not leaked, f"{py_client} ({seat_gib} GiB) leaked forbidden lossless env: {leaked}"

    cb_src = _swift_source(SWIFT_CMD_BUILDER)
    coding_env_body = _extract_swift_func_body(
        cb_src, "private static func codingAgentRuntimeEnvironment"
    )
    preset_block = _extract_swift_preset_block(cb_src, swift_case)
    for key in FORBIDDEN_DEFAULT_LOSSLESS_ENV_KEYS:
        assert f'"{key}"' not in coding_env_body, f"Swift codingAgentRuntimeEnvironment leaks {key}"
        assert f'"{key}"' not in preset_block, f"Swift LaunchTarget.{swift_case} preset leaks {key}"


def test_swift_kv_quant_uses_cli_flag_not_env_only() -> None:
    cb_src = _swift_source(SWIFT_CMD_BUILDER)
    body = _extract_swift_func_body(cb_src, "public func buildServeCommand(")
    assert "--kv-quant" in body or "MTPLX_VLLM_METAL_PAGED_KV_QUANT" not in body, (
        "MTPLXCommandBuilder.buildServeCommand must emit '--kv-quant <val>' instead of "
        "env-only MTPLX_VLLM_METAL_PAGED_KV_QUANT (INTERFACE.md section 1)"
    )


@pytest.mark.parametrize("family", QWEN4_FAMILIES)
@pytest.mark.parametrize("entry", ll.ENTRY_POINTS)
@pytest.mark.parametrize(("swift_case", "py_client"), HARNESS_PAIRS)
def test_no_expected_value_default_on_qwen4_python(
    family: str, entry: str, swift_case: str, py_client: str
) -> None:
    del swift_case
    lane = ll.resolve_launch_lane(
        client=py_client,
        family=family,
        memory_bytes=128 * ll.GIB,
        entry_point=entry,
    )
    policy = lane["choices"]["adaptive_policy"]["value"]
    assert policy in (None, "none"), (
        f"Qwen4 default adaptive_policy must be 'none'/None (INTERFACE.md section 1), "
        f"got {policy!r} for family={family} client={py_client} entry={entry}"
    )


def test_no_expected_value_default_on_qwen4_swift() -> None:
    cb_src = _swift_source(SWIFT_CMD_BUILDER)
    q4_body = _extract_swift_func_body(cb_src, "private func applyingQwen4ReleasedDefaults()")
    clears_in_preset = "preset.adaptivePolicy = nil" in q4_body or 'preset.adaptivePolicy = "none"' in q4_body
    # Also accept ResolvedDaemonArgs gating qwen4/qwen4_moe out of familyKeepsPresetPolicy.
    old_bug_pattern = re.search(
        r"let\s+familyKeepsPresetPolicy\s*=\s*MTPLXModelOption\.modelFamily\(for:\s*configuration\.model\)\s*!=\s*Qwen4Family\.flashNext\b",
        cb_src,
    )
    assert clears_in_preset or old_bug_pattern is None, (
        "MTPLXCommandBuilder.swift still keeps expected_value preset policy for released "
        "Qwen4 (qwen4 / qwen4_moe), causing parity drift and silent draft fallback (R1-02)"
    )


@pytest.mark.parametrize("family", QWEN4_FAMILIES)
def test_no_hc_verify_q8_default_on_lossless(family: str) -> None:
    for caps in ((), (family_settings.TENSOR_UNIT_GPU,)):
        stamp = family_settings.fast_lane_env_stamp(family, capabilities=caps)
        val = stamp.get("MTPLX_QWEN4_HC_VERIFY_Q8")
        assert val != "1", (
            f"family_settings.fast_lane_env_stamp({family!r}, capabilities={caps!r}) stamps "
            f"MTPLX_QWEN4_HC_VERIFY_Q8='1' by default on lossless (exceeds Class-C 0.002 nats cap, R1-06)"
        )
        leaked = sorted(FORBIDDEN_DEFAULT_LOSSLESS_ENV_KEYS & set(stamp))
        assert not leaked, f"fast_lane_env_stamp({family!r}) leaked forbidden lossless env: {leaked}"


def test_qwen4_backends_registered_for_native_v3_coverage() -> None:
    for backend in ("qwen4_moe", "qwen4", "qwen4_exp", "inkling2_loop"):
        assert backend in coverage.SERVED_BACKENDS, (
            f"{backend!r} missing from mtplx.engine.coverage.SERVED_BACKENDS (R1-07)"
        )
