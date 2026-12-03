"""Qwen3.8 family contract: official sampler, reasoning effort, preserved thinking.

Qwen3.8-27B shares the qwen3_next lane with Qwen3.6/3.5 but ships its own
inference contract (model card, 2026-08-14): thinking-mode sampler
temperature=1.0/top_p=0.95/top_k=20, reasoning_effort levels
xhigh/medium/low, and preserve_thinking on by default for all workloads.
Upstream defaults to xhigh; MTPLX's measured coding default is medium. These
tests pin that family-scoped resolution and — just as deliberately — that the
qwen3_5/qwen3_6 behavior is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx.backends.descriptors import (
    QWEN3_NEXT_DESCRIPTOR,
    descriptor_for_model,
    draft_semantics_for_model,
    model_controls_for_descriptor,
    model_family_from_inspection,
    reasoning_policy_for_model,
    sampler_defaults_for_model,
    tune_policy_for_model,
)
from mtplx.default_models import public_model_id_for_ref
from mtplx.reasoning_effort import REASONING_EFFORT_CHOICES
from mtplx.profiles import (
    FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    QWEN38_BARE_SPEED_HF_MODEL_ID,
    QWEN38_BARE_SPEED_PUBLIC_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_HF_MODEL_ID,
    QWEN38_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
)

BARE_SPEED = QWEN38_BARE_SPEED_HF_MODEL_ID
OFFICIAL = "Qwen/Qwen3.8-27B"
V2_36 = "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2"


# ---------------------------------------------------------------- family sniff


@pytest.mark.parametrize(
    "ref",
    [
        BARE_SPEED,
        QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID,
        QWEN38_OPTIMIZED_QUALITY_HF_MODEL_ID,
        OFFICIAL,
        "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed",
        "mtplx-qwen38-27b-bare-speed",
    ],
)
def test_qwen38_family_detected(ref: str) -> None:
    assert (
        model_family_from_inspection(
            model_ref=ref, descriptor=QWEN3_NEXT_DESCRIPTOR
        )
        == "qwen3_8"
    )


def test_qwen36_family_unchanged() -> None:
    assert (
        model_family_from_inspection(
            model_ref=V2_36, descriptor=QWEN3_NEXT_DESCRIPTOR
        )
        == "qwen3_6"
    )


# ------------------------------------------------------------- family policies


def test_qwen38_official_thinking_sampler() -> None:
    sampler = sampler_defaults_for_model(BARE_SPEED, None, QWEN3_NEXT_DESCRIPTOR)
    assert sampler.temperature == 1.0
    assert sampler.top_p == 0.95
    assert sampler.top_k == 20


def test_qwen36_sampler_unchanged() -> None:
    sampler = sampler_defaults_for_model(V2_36, None, QWEN3_NEXT_DESCRIPTOR)
    assert (sampler.temperature, sampler.top_p, sampler.top_k) == (0.6, 0.95, 20)


def test_qwen38_reasoning_effort_levels_and_product_default() -> None:
    codec = reasoning_policy_for_model(BARE_SPEED, None, QWEN3_NEXT_DESCRIPTOR)
    assert codec.effort_levels == ("xhigh", "medium", "low")
    assert codec.default_effort == "medium"
    assert codec.parser == "qwen3"


def test_qwen36_reasoning_codec_unchanged() -> None:
    codec = reasoning_policy_for_model(V2_36, None, QWEN3_NEXT_DESCRIPTOR)
    assert codec.effort_levels == ()
    assert codec.default_effort is None


def test_qwen38_draft_range_capped_at_d3_dropday() -> None:
    semantics = draft_semantics_for_model(BARE_SPEED, None, QWEN3_NEXT_DESCRIPTOR)
    assert semantics.default == 3
    assert semantics.maximum == 3  # capped drop-day: D4 live lane crash (see QWEN3_8_DRAFT_SEMANTICS)
    tune = tune_policy_for_model(BARE_SPEED, None, QWEN3_NEXT_DESCRIPTOR)
    assert tune.supported
    assert tune.candidates == ("AR", "D1", "D2", "D3")  # drop-day cap


def test_qwen38_public_depth_and_tune_validation_follow_model_controls() -> None:
    from mtplx.commands import public

    qwen38_args = SimpleNamespace(model=BARE_SPEED, model_id=None)
    qwen38_support = public._tune_support_payload(BARE_SPEED)
    assert public._public_depth_ceiling(qwen38_args) == 3  # drop-day cap, D4 crash receipt
    assert public._parse_tune_candidate_values(
        "1,3", support_payload=qwen38_support
    ) == [1, 3]
    with pytest.raises(ValueError, match="one of 1,2,3"):
        public._parse_tune_candidate_values(
            "6", support_payload=qwen38_support
        )

    qwen36_args = SimpleNamespace(model=V2_36, model_id=None)
    qwen36_support = public._tune_support_payload(V2_36)
    assert public._public_depth_ceiling(qwen36_args) == 3
    with pytest.raises(ValueError, match="one of 1,2,3"):
        public._parse_tune_candidate_values(
            "4", support_payload=qwen36_support
        )


def test_qwen38_tune_sampling_uses_family_defaults_unless_explicit() -> None:
    from mtplx.commands import public

    support = public._tune_support_payload(BARE_SPEED)
    args = SimpleNamespace(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        _cli_flags=set(),
    )
    public._apply_tune_sampling_defaults(args, support)
    assert (args.temperature, args.top_p, args.top_k) == (1.0, 0.95, 20)

    explicit = SimpleNamespace(
        temperature=0.7,
        top_p=0.8,
        top_k=10,
        _cli_flags={"temperature", "top-p", "top-k"},
    )
    public._apply_tune_sampling_defaults(explicit, support)
    assert (explicit.temperature, explicit.top_p, explicit.top_k) == (
        0.7,
        0.8,
        10,
    )


def test_qwen38_serve_defaults_use_official_template_and_sampler() -> None:
    from mtplx.commands import public

    args = SimpleNamespace(
        model=BARE_SPEED,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        draft_temperature=0.6,
        draft_top_p=None,
        draft_top_k=20,
        depth=3,
        reasoning=None,
        reasoning_parser="qwen3",
        reasoning_effort=None,
        tool_prompt_mode="hybrid",
        chat_template_profile="local_qwen36",
        chat_template_path=None,
        adaptive_policy="none",
        _cli_flags=set(),
    )
    inspection = {
        "model_dir": BARE_SPEED,
        "recommended_backend": "qwen3_next",
    }

    public._apply_backend_serve_defaults(args, inspection)

    assert (args.temperature, args.top_p, args.top_k) == (1.0, 0.95, 20)
    assert (args.draft_temperature, args.draft_top_p, args.draft_top_k) == (
        1.0,  # QWEN3_8_DRAFT_TEMPERATURE, strict max-fan A/B winner
        0.95,
        20,
    )
    assert args.reasoning_effort == "medium"
    assert args.chat_template_profile == "tokenizer"


def test_qwen36_draft_range_unchanged() -> None:
    assert draft_semantics_for_model(V2_36, None, QWEN3_NEXT_DESCRIPTOR).maximum == 3


def test_qwen38_model_controls_payload() -> None:
    controls = model_controls_for_descriptor(
        QWEN3_NEXT_DESCRIPTOR, model_ref=BARE_SPEED
    )
    assert controls["model_family"] == "qwen3_8"
    assert controls["sampling"]["temperature"] == 1.0
    assert controls["reasoning"]["effort_levels"] == ["xhigh", "medium", "low"]
    assert controls["reasoning"]["default_effort"] == "medium"
    assert controls["draft_control"]["maximum"] == 3  # drop-day cap


def test_qwen38_resolved_descriptor_matches_model_controls() -> None:
    descriptor = descriptor_for_model(QWEN3_NEXT_DESCRIPTOR, model_ref=BARE_SPEED)
    assert descriptor.sampler_defaults.temperature == 1.0
    assert descriptor.reasoning_codec.default_effort == "medium"
    assert descriptor.draft_semantics.maximum == 3  # drop-day cap
    assert descriptor.tune_policy.candidates[-1] == "D3"  # drop-day cap

    legacy = descriptor_for_model(QWEN3_NEXT_DESCRIPTOR, model_ref=V2_36)
    assert legacy == QWEN3_NEXT_DESCRIPTOR


# ------------------------------------------------------- public id resolution


@pytest.mark.parametrize(
    ("ref", "public_id"),
    [
        (QWEN38_BARE_SPEED_HF_MODEL_ID, QWEN38_BARE_SPEED_PUBLIC_MODEL_ID),
        (QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID, QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID),
        (
            QWEN38_OPTIMIZED_QUALITY_HF_MODEL_ID,
            QWEN38_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID,
        ),
        (QWEN38_BARE_SPEED_PUBLIC_MODEL_ID, QWEN38_BARE_SPEED_PUBLIC_MODEL_ID),
        (
            "~/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed",
            QWEN38_BARE_SPEED_PUBLIC_MODEL_ID,
        ),
        # Flash-Next serve packs (2026-08-27 promotion): HF id, public id,
        # and released folder name all resolve to the canonical id the
        # turbo allowlist gates on.
        (FLASH_NEXT_BARE_SPEED_HF_MODEL_ID, FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID),
        (
            FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
            FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        ),
        (
            FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
            FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
        ),
        (
            "~/.mtplx/models/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
            FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
        ),
        (
            "~/.mtplx/models/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        ),
    ],
)
def test_qwen38_public_model_id_resolution(ref: str, public_id: str) -> None:
    assert public_model_id_for_ref(ref) == public_id


def test_qwen38_derivative_names_fall_through() -> None:
    # The V3-RC lesson: name extensions must NOT inherit a first-party id.
    assert (
        public_model_id_for_ref("Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-RC1")
        != QWEN38_BARE_SPEED_PUBLIC_MODEL_ID
    )
    # Flash-Next derivative packs (hc8 kernel donor, superseded v1a) keep
    # falling through to sanitized names — no first-party id inheritance.
    for derivative in (
        "Qwen3.8-Flash-Next-MTPLX-Bare-Speed-hc8",
        "Qwen3.8-Flash-Next-MTPLX-OS-v1a",
    ):
        assert public_model_id_for_ref(derivative) not in {
            FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
            FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        }


def test_qwen38_turbo_default_promotion() -> None:
    from mtplx.commands.public import (
        _TURBO_DEFAULT_PUBLIC_MODEL_IDS,
        _apply_model_default_profile,
    )

    for public_id in (
        QWEN38_BARE_SPEED_PUBLIC_MODEL_ID,
        QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        QWEN38_OPTIMIZED_QUALITY_PUBLIC_MODEL_ID,
        # Flash-Next serve packs promoted 2026-08-27 (family fast lane
        # under turbo; two-boot-triple GDN-step receipt).
        FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID,
        FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
    ):
        assert public_id in _TURBO_DEFAULT_PUBLIC_MODEL_IDS
    args = SimpleNamespace(profile="sustained", _cli_flags=set())
    assert _apply_model_default_profile(args, QWEN38_BARE_SPEED_PUBLIC_MODEL_ID)
    assert args.profile == "turbo"
    fn_args = SimpleNamespace(profile="sustained", _cli_flags=set())
    assert _apply_model_default_profile(fn_args, FLASH_NEXT_BARE_SPEED_PUBLIC_MODEL_ID)
    assert fn_args.profile == "turbo"
    # An explicit --profile flag still wins.
    pinned = SimpleNamespace(profile="sustained", _cli_flags={"profile"})
    assert not _apply_model_default_profile(pinned, QWEN38_BARE_SPEED_PUBLIC_MODEL_ID)
    assert pinned.profile == "sustained"


def test_forged_qwen38_artifact_honors_its_profile_and_family(tmp_path: Path) -> None:
    from mtplx.commands.public import (
        _apply_model_default_profile,
        _fast_mtplx_tune_inspection,
        resolved_default_profile_name_for_ref,
    )

    model = tmp_path / "3.8 Bare Speed Beta"
    model.mkdir()
    (model / "mtplx_runtime.json").write_text(
        json.dumps(
            {
                "arch_id": "qwen3-next-mtp",
                "public_model_id": "mtplx-qwen38-27b-bare-speed-beta",
                "recommended_profile": "turbo",
            }
        ),
        encoding="utf-8",
    )

    args = SimpleNamespace(profile="sustained", model=str(model), _cli_flags=set())
    assert _apply_model_default_profile(args, "mtplx-qwen38-27b-bare-speed-beta")
    assert args.profile == "turbo"
    assert resolved_default_profile_name_for_ref(model) == "turbo"
    assert _fast_mtplx_tune_inspection(str(model))["model_type"] == "qwen3_8"


def test_qwen38_no_silent_sustained_side_doors() -> None:
    # 2026-08-16 redp314 board lesson: serve resolved turbo but `mtplx run`
    # and the no-flag bench actions fell back to the raw sustained default,
    # so exactly the people producing public numbers hit the slow profile.
    from mtplx.commands.public import (
        _bench_run_profile_name,
        _bench_suite_tasks,
        _resolved_default_profile_name,
    )
    from mtplx.prefill_bench import _ladder_profile

    flagship = QWEN38_BARE_SPEED_PUBLIC_MODEL_ID
    args = SimpleNamespace(profile=None, _cli_flags=set(), model=flagship)
    assert _resolved_default_profile_name(args) == "turbo"
    # Speed suites follow the launch rule for the flagship...
    assert _bench_run_profile_name(args, suite="long_code") == "turbo"
    # ...and so do context suites (founder order 2026-08-16: our models
    # default turbo across every feature).
    assert _bench_run_profile_name(args, suite="python_modules_long") == "turbo"
    # ...while the deliberate memory-safe context defaults stay sustained
    # and an explicit flag always wins.
    pinned = SimpleNamespace(
        profile="sustained", _cli_flags={"profile"}, model=flagship
    )
    assert _bench_run_profile_name(pinned, suite="long_code") == "sustained"

    # EVERY suite builder (quick and nightly, client contracts included)
    # follows the launch rule: the builders set child.profile explicitly,
    # which bypasses serve-time resolution, so a task built without an
    # explicit --profile must already carry the resolved default. The
    # deliberate strict-cold lane stays performance-cold by design.
    for quick in (False, True):
        suite_args = SimpleNamespace(
            profile=None, _cli_flags=set(), model=flagship, quick=quick
        )
        tasks = _bench_suite_tasks(suite_args, model=flagship)
        assert tasks, "suite builder returned no tasks"
        for task in tasks:
            expected = "performance-cold" if task["strict_cold"] else "turbo"
            assert task["profile"] == expected, (quick, task["label"])
        # An explicit --profile pins every non-cold task.
        pinned_suite = SimpleNamespace(
            profile="sustained", _cli_flags={"profile"}, model=flagship, quick=quick
        )
        for task in _bench_suite_tasks(pinned_suite, model=flagship):
            if not task["strict_cold"]:
                assert task["profile"] == "sustained", (quick, task["label"])
        # Non-flagship models keep the memory-safe sustained defaults.
        other = SimpleNamespace(
            profile=None, _cli_flags=set(), model="someone/custom", quick=quick
        )
        for task in _bench_suite_tasks(other, model="someone/custom"):
            if not task["strict_cold"]:
                assert task["profile"] == "sustained", (quick, task["label"])

    # The prefill ladder was the last raw bench-lane fallback.
    assert _ladder_profile(args).name == "turbo"
    assert (
        _ladder_profile(
            SimpleNamespace(profile="sustained", _cli_flags={"profile"})
        ).name
        == "sustained"
    )


def test_model_identity_survives_renamed_dirs(tmp_path) -> None:
    # Issue #268: family and served id were resolved from the path STRING,
    # so a symlink or neutral dir name silently flipped preserve -> scoped
    # (agentic prefix cache collapse) and turbo -> sustained.
    # NOTE: no family marker in this test's name — pytest bakes the test
    # name into tmp_path, and a "qwen38" in it would taint every path.
    import json

    from mtplx.backends.descriptors import model_family_from_inspection

    qwen_descriptor = SimpleNamespace(
        model_family="qwen", backend_id="qwen3_next_mtp"
    )

    # Hyphen marker parity: Qwen3-8 refs resolved qwen3_6 before.
    assert (
        model_family_from_inspection(
            model_ref="/models/Qwen3-8-27B", descriptor=qwen_descriptor
        )
        == "qwen3_8"
    )

    # A neutral-named dir still declares its family via forge provenance.
    neutral = tmp_path / "neutral-model-dir"
    neutral.mkdir()
    (neutral / "mtplx_runtime.json").write_text(
        json.dumps(
            {
                "arch_id": "qwen3-next-mtp",
                "base_trunk": "/models/Qwen--Qwen3.8-27B",
                "forge_provenance": {
                    "forge_inputs": {"trunk_path": "/models/Qwen--Qwen3.8-27B"}
                },
            }
        )
    )
    assert (
        model_family_from_inspection(
            model_ref=str(neutral), descriptor=qwen_descriptor
        )
        == "qwen3_8"
    )

    # Symlinks are identity-preserving for family AND served id.
    real = tmp_path / "Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed"
    real.mkdir()
    link = tmp_path / "qwen-control"
    link.symlink_to(real)
    assert (
        model_family_from_inspection(
            model_ref=str(link), descriptor=qwen_descriptor
        )
        == "qwen3_8"
    )
    assert public_model_id_for_ref(str(link)) == public_model_id_for_ref(str(real))
    assert public_model_id_for_ref(str(link)) == QWEN38_BARE_SPEED_PUBLIC_MODEL_ID

    # A bare copy with no provenance keeps both fences: family falls back
    # to the descriptor default, and the first-party id is NOT claimed.
    bare = tmp_path / "some-model"
    bare.mkdir()
    assert (
        model_family_from_inspection(
            model_ref=str(bare), descriptor=qwen_descriptor
        )
        == "qwen3_6"
    )
    assert public_model_id_for_ref(str(bare)) != QWEN38_BARE_SPEED_PUBLIC_MODEL_ID


# ------------------------------------------------------------- server behavior


def _state(model_ref: str, **arg_overrides: object) -> SimpleNamespace:
    args = SimpleNamespace(
        model=model_ref,
        reasoning_effort=None,
        preserve_thinking="auto",
        strip_assistant_reasoning_history=False,
        enable_thinking=True,
        reasoning_parser="qwen3",
    )
    for key, value in arg_overrides.items():
        setattr(args, key, value)
    return SimpleNamespace(
        args=args,
        backend_descriptor=QWEN3_NEXT_DESCRIPTOR,
        model_id=model_ref,
        reasoning_history_scoped_capable=True,
    )


def test_reasoning_effort_resolves_for_qwen38_state() -> None:
    from mtplx.server import openai as srv

    state = _state(BARE_SPEED)
    assert (
        srv._reasoning_effort_for_state(state, thinking_enabled=True) == "medium"
    )
    assert (
        srv._reasoning_effort_for_state(
            state, thinking_enabled=True, request_effort="low"
        )
        == "low"
    )
    assert (
        srv._reasoning_effort_for_state(state, thinking_enabled=False) is None
    )


def test_qwen38_server_descriptor_and_request_validation_reach_d3_cap() -> None:
    from mtplx.server import openai as srv

    state = _state(BARE_SPEED, depth=3, generation_mode="mtp")
    descriptor = srv._backend_descriptor(state)
    assert descriptor.draft_semantics.maximum == 3  # drop-day cap
    assert descriptor.sampler_defaults.temperature == 1.0
    request = srv.ChatCompletionRequest(model="m", messages=[], depth=3)
    assert srv._request_depth_for_generation(
        state, request, generation_mode="mtp"
    ) == 3
    # Depth 4+ live serving killed the daemon on drop day (memory-kill
    # signature); the family cap rejects it until the deep lane is fixed.
    rejected = srv.ChatCompletionRequest(model="m", messages=[], depth=4)
    with pytest.raises(srv.HTTPException, match="between 1 and 3"):
        srv._request_depth_for_generation(
            state, rejected, generation_mode="mtp"
        )


def test_reasoning_effort_still_none_for_qwen36_state() -> None:
    from mtplx.server import openai as srv

    state = _state(V2_36)
    assert srv._reasoning_effort_for_state(state, thinking_enabled=True) is None


def test_flash_next_family_reasoning_codec() -> None:
    """qwen4_exp shipped effort-blind: reasoning_policy_for_model had no
    family branch, so reasoning_effort=low was dropped before the request
    field was read and the template's own xhigh fallback burned 8k+
    thinking tokens (showdown receipt 2026-08-27). The template is
    byte-identical to the 27B's, so the declared triple must match it —
    it raise_exceptions on anything else."""

    for ref in (
        FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
        FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
    ):
        codec = reasoning_policy_for_model(model_ref=ref)
        assert codec.supported and codec.parser == "qwen3", ref
        assert codec.effort_levels == ("xhigh", "medium", "low"), ref
        assert codec.default_effort == "xhigh", ref


def test_reasoning_effort_resolves_for_flash_next_state() -> None:
    from mtplx.server import openai as srv

    state = _state(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID)
    # Family default (founder call 2026-08-28): xhigh, unlike the 27B's
    # receipted medium.
    assert (
        srv._reasoning_effort_for_state(state, thinking_enabled=True) == "xhigh"
    )
    assert (
        srv._reasoning_effort_for_state(
            state, thinking_enabled=True, request_effort="low"
        )
        == "low"
    )
    # "high" is shared vocabulary but outside the template triple: nearest
    # declared tier UP, never a template crash.
    assert (
        srv._reasoning_effort_for_state(
            state, thinking_enabled=True, request_effort="high"
        )
        == "xhigh"
    )
    assert (
        srv._reasoning_effort_for_state(state, thinking_enabled=False) is None
    )


def test_server_defaults_stamp_flash_next_reasoning() -> None:
    """The daemon twin of _apply_backend_serve_defaults stamped the lane
    descriptor's codec (native_mtp -> parser "none", no effort), so a child
    daemon served Flash-Next with reasoning disabled while the CLI parent
    resolved the family correctly."""

    from mtplx.server import openai as srv

    args = srv.parse_args(["--model", FLASH_NEXT_BARE_SPEED_HF_MODEL_ID])
    srv._apply_backend_server_defaults(args, explicit_flags={"model"})
    assert args.reasoning_parser == "qwen3"
    assert args.reasoning_effort == "xhigh"

    args27 = srv.parse_args(["--model", BARE_SPEED])
    srv._apply_backend_server_defaults(args27, explicit_flags={"model"})
    assert args27.reasoning_parser == "qwen3"
    assert args27.reasoning_effort == "medium"  # 27B keeps its own receipt

    # A DEFAULT model ref must never override an explicitly chosen lane:
    # the daemon's default --model is the 27B HF id, and a ref-only
    # override stamped qwen3 onto the Laguna lane (2026-08-28).
    laguna = srv.parse_args(["--backend-id", "laguna_ar", "--no-load-mtp"])
    srv._apply_backend_server_defaults(
        laguna, explicit_flags={"backend-id", "no-load-mtp"}
    )
    assert laguna.reasoning_parser == "poolside_v1"


def test_one_shot_cli_reasoning_effort_matches_server_semantics() -> None:
    from types import SimpleNamespace as NS

    from mtplx.commands.public import _one_shot_reasoning_effort

    flash = FLASH_NEXT_BARE_SPEED_HF_MODEL_ID
    assert _one_shot_reasoning_effort(NS(), True, flash) == "xhigh"  # auto
    assert (
        _one_shot_reasoning_effort(NS(reasoning_effort="low"), True, flash)
        == "low"
    )
    assert (
        _one_shot_reasoning_effort(NS(reasoning_effort="high"), True, flash)
        == "xhigh"  # nearest declared tier up
    )
    assert _one_shot_reasoning_effort(NS(), False, flash) is None
    assert _one_shot_reasoning_effort(NS(reasoning_effort="xhigh"), True, V2_36) is None
    assert _one_shot_reasoning_effort(NS(), True, BARE_SPEED) == "medium"


def test_run_and_chat_parsers_accept_reasoning_effort() -> None:
    from mtplx.cli import build_parser

    parser = build_parser()
    for command in ("run", "chat"):
        args = parser.parse_args(
            [command, "--prompt", "hi", "--reasoning-effort", "xhigh"]
        )
        assert args.reasoning_effort == "xhigh"
        assert parser.parse_args([command, "--prompt", "hi"]).reasoning_effort == "auto"


def test_normalize_reasoning_effort_accepts_xhigh() -> None:
    from mtplx.server import openai as srv

    assert srv._normalize_reasoning_effort("xhigh") == "xhigh"
    with pytest.raises(ValueError):
        srv._normalize_reasoning_effort("ultra")


def test_normalize_reasoning_effort_maps_openai_off_values() -> None:
    """OpenAI's off-ish effort values resolve instead of 400-ing the request.

    Clients hardcode them and do not expose a picker: Cherry Studio's
    translate pane sends one on every call, so the whole pane failed against
    a server whose vocabulary starts at `low`. None of them can mean "no
    reasoning" here -- that is `reasoning: off` or
    chat_template_kwargs.enable_thinking -- so the lowest level is the
    closest answer this field can give.
    """

    from mtplx.reasoning_effort import REASONING_EFFORT_LEVELS
    from mtplx.server import openai as srv

    lowest = REASONING_EFFORT_LEVELS[0]
    for alias in ("minimal", "none", "off", "disable", "disabled", "NONE", " none "):
        assert srv._normalize_reasoning_effort(alias) == lowest, alias
    for level in REASONING_EFFORT_CHOICES:
        assert srv._normalize_reasoning_effort(level) == level, level
    with pytest.raises(ValueError):
        srv._normalize_reasoning_effort("banana")


def test_reasoning_effort_vocabulary_covers_every_family() -> None:
    """No family may advertise a level the writing surfaces would reject.

    The app renders ReasoningCodec.effort_levels verbatim into its picker, so
    a level outside the shared vocabulary is one the user can select and no
    validator will accept. 2.7.0 shipped exactly that: the request path knew
    `xhigh`, the live-settings POST and `mtplx config set` did not, and
    because the settings POST is all-or-nothing the app's whole payload 400'd
    and the picker snapped back to medium.
    """

    from mtplx.backends import descriptors

    codecs = [
        value
        for value in vars(descriptors).values()
        if isinstance(value, descriptors.ReasoningCodec)
    ] + [
        value.reasoning_codec
        for value in vars(descriptors).values()
        if isinstance(value, descriptors.BackendDescriptor)
    ]
    assert codecs, "found no ReasoningCodec — this walk stopped covering anything"
    # Inkling 2 Mini declares three levels outside the shared vocabulary. 2.13 ships them per request only: the
    # server takes them from a client (Pi and OpenCode send them), the app's effort picker shows the shared levels
    # alone (it keeps low to xhigh), and `--reasoning-effort`, `mtplx config set` and the live settings cannot make
    # them a default. Widening the shared vocabulary to them is the first item after 2.13 (release list line 23,
    # decided 21 November); this exception goes with it.
    inkling_per_request_only = {"none", "minimal", "max"}
    qwen4_off_level = {"off"}
    for codec in codecs:
        declared = set(codec.effort_levels)
        if codec.default_effort is not None:
            declared.add(codec.default_effort)
        allowed = set(REASONING_EFFORT_CHOICES)
        if codec is descriptors.INKLING_DESCRIPTOR.reasoning_codec:
            assert inkling_per_request_only <= declared, "the exception names a level Inkling no longer declares"
            allowed |= inkling_per_request_only
        if codec is descriptors.QWEN4_REASONING_CODEC:
            assert qwen4_off_level <= declared
            allowed |= qwen4_off_level
        assert declared <= allowed, codec


def test_every_effort_writing_surface_accepts_the_whole_vocabulary() -> None:
    from mtplx.commands import public
    from mtplx.server import openai as srv

    def config_set(value: str) -> int:
        return public.cmd_config_public(
            SimpleNamespace(
                config=None,
                config_action="set",
                key="reasoning_effort",
                value=value,
                dry_run=True,
            )
        )

    for effort in REASONING_EFFORT_CHOICES:
        assert srv._coerce_setting("reasoning_effort", effort) == effort
        assert config_set(effort) == 0

    with pytest.raises(ValueError, match="reasoning_effort must be one of"):
        srv._coerce_setting("reasoning_effort", "ultra")
    with pytest.raises(SystemExit, match="reasoning_effort must be"):
        config_set("ultra")


def test_reasoning_history_auto_preserves_for_flash_next() -> None:
    # Flash-Next ships the byte-identical Qwen3.8 template and the same
    # preserve-by-default trained contract. The scoped fallback made every
    # agent round's postcommit abort (reasoning_history_scoping_mismatch)
    # and re-prefill the assistant turn (2026-08-28 wall-clock receipts).
    from mtplx.server import openai as srv

    assert (
        srv._reasoning_history_mode(_state(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID))
        == "preserve"
    )
    assert (
        srv._reasoning_history_mode(_state(FLASH_NEXT_OPTIMIZED_SPEED_PUBLIC_MODEL_ID))
        == "preserve"
    )
    # An operator's explicit scoped/off still wins.
    assert (
        srv._reasoning_history_mode(
            _state(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID, preserve_thinking="scoped")
        )
        == "scoped"
    )
    assert (
        srv._reasoning_history_mode(
            _state(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID, preserve_thinking="off")
        )
        == "strip"
    )


def test_reasoning_history_auto_preserves_for_qwen38() -> None:
    from mtplx.server import openai as srv

    assert srv._reasoning_history_mode(_state(BARE_SPEED)) == "preserve"
    # 3.6 keeps its scoped rolling-checkpoint resolution.
    assert srv._reasoning_history_mode(_state(V2_36)) == "scoped"
    # An operator's explicit choice always wins.
    assert (
        srv._reasoning_history_mode(_state(BARE_SPEED, preserve_thinking="scoped"))
        == "scoped"
    )
    assert (
        srv._reasoning_history_mode(_state(BARE_SPEED, preserve_thinking="off"))
        == "strip"
    )


def test_chat_template_kwargs_enable_thinking_shim() -> None:
    from mtplx.server import openai as srv

    state = _state(BARE_SPEED)
    card_style = srv.ChatCompletionRequest(
        model="m", messages=[], chat_template_kwargs={"enable_thinking": False}
    )
    assert srv._thinking_enabled_for_request(state, card_style) is False
    plain = srv.ChatCompletionRequest(model="m", messages=[])
    assert srv._thinking_enabled_for_request(state, plain) is True
    # Top-level field wins over the template-kwargs spelling.
    both = srv.ChatCompletionRequest(
        model="m",
        messages=[],
        enable_thinking=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    assert srv._thinking_enabled_for_request(state, both) is True


def test_anthropic_translation_carries_chat_template_kwargs() -> None:
    from mtplx.server import openai as srv

    request = srv.AnthropicMessagesRequest(
        model="m",
        max_tokens=64,
        messages=[{"role": "user", "content": "hi"}],
        chat_template_kwargs={"enable_thinking": False},
    )
    translated = srv._anthropic_to_chat_request(request)
    assert srv._request_chat_template_kwargs(translated) == {
        "enable_thinking": False
    }
    state = _state(BARE_SPEED)
    assert srv._thinking_enabled_for_request(state, translated) is False
