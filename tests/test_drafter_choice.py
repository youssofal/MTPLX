# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Walks the whole drafter table, and every place that asks it, so they can never drift apart.

CPU only, no model, no network. A new default belongs in ``mtplx/drafter_choice.py`` and in
``EXPECTED`` below; every other surface follows by itself or this file fails.
"""

from __future__ import annotations

import io
import itertools
import json
import re
import struct
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import cli, drafter_choice, generation, memory_plan, model_catalog, model_updates, nax_detect
from mtplx.block_draft import serve_loop
from mtplx.block_draft.depth import default_depth_candidates
from mtplx.commands import public
from mtplx.drafter_choice import BLOCK, HEADS, OFF, block_rows, choose_drafter
from mtplx.engine.contracts import ComputeMode
from mtplx.models.inkling.dflash2 import config as inkling
from mtplx.server import openai, served_drafter

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
CHIPS = {"M1": False, "M2": False, "M3": False, "M4": False, "M5": True, "M5 on an old macOS": False}
MEMORY = (8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
CONFIGS = {
    "qwen4_moe": {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}},
    "inkling2_loop": {"model_type": "inkling2_loop"},
    "nemochonk": {"model_type": "nemochonk"},
    "qwen3_8": {"model_type": "qwen3_8", "num_hidden_layers": 64},
    "qwen4_exp": {"model_type": "qwen4_exp"},
    "qwen3_5": {"model_type": "qwen3_5"},
    # Ternary Bonsai 27B calls itself Qwen 3.8, but that model's block drafter does not fit it.
    "bonsai": {
        "model_type": "prism_hadamard_qwen35",
        "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64},
    },
}
# family: (Default mode uses the block drafter from this many GB, S-Mode uses it, head drafts).
EXPECTED = {
    "qwen4_moe": (36, True, 2),
    "inkling2_loop": (32, True, 3),
    "nemochonk": (None, False, 2),
    "qwen3_8": (None, True, 3),
    "qwen4_exp": (None, False, 3),
    "qwen3_5": (None, False, 3),
    "bonsai": (None, False, 3),
}


def expected(family: str, gib: int, s_mode: bool) -> str:
    floor, block_in_s_mode, _drafts = EXPECTED[family]
    uses_block = block_in_s_mode if s_mode else floor is not None and gib >= floor
    return BLOCK if uses_block else HEADS


def weights(path: Path) -> None:
    head = json.dumps({"a": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + bytes(8))


def make_pack(root: Path, family: str, drafter: str = "missing") -> Path:
    pack = root / f"{family}-{drafter}"
    pack.mkdir(parents=True)
    (pack / "config.json").write_text(json.dumps(CONFIGS[family]))
    if family == "bonsai":
        (pack / "mtplx_runtime.json").write_text('{"arch_id": "qwen3-next-mtp", "model_family": "qwen3_8"}')
    spec = model_updates._OPTIONAL_DRAFTER_REGISTRY.get(family)
    if spec is not None and drafter != "missing":
        folder = pack / spec.target_subdir
        folder.mkdir()
        (folder / "config.json").write_text('{"architectures": ["DFlash2DraftModel"]}')
        if drafter == "installed":
            weights(folder / "model.safetensors")
        elif drafter == "half":
            (folder / "model.safetensors.incomplete").write_bytes(b"x")
        elif drafter == "damaged":
            (folder / "model.safetensors").write_bytes(b"\xff" * 64)
        elif drafter == "cut":
            weights(folder / "model.safetensors")
            with (folder / "model.safetensors").open("r+b") as file:
                file.truncate(file.seek(0, 2) - 4)
    return pack


@pytest.fixture(autouse=True)
def clean_mac(monkeypatch, tmp_path):
    """No MTPLX switches, no shared model cache, no network."""
    import os

    for key in [k for k in os.environ if k.startswith("MTPLX_") and k != "MTPLX_THERMALFORGE_FORBID_LIVE"]:
        monkeypatch.delenv(key)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    generation._pack_drafter_family.cache_clear()


def on(monkeypatch, tensor_units: bool, gib: int) -> None:
    monkeypatch.setattr(nax_detect, "nax_hardware_available", lambda: tensor_units)
    monkeypatch.setattr(memory_plan, "detect_total_ram_bytes", lambda: gib * GIB)


def test_every_family_chip_memory_and_mode() -> None:
    for family, (chip, tensor), gib, s_mode in itertools.product(EXPECTED, CHIPS.items(), MEMORY, (False, True)):
        choice = choose_drafter(family, s_mode=s_mode, memory_bytes=gib * GIB, tensor_units=tensor)
        assert choice.drafter == expected(family, gib, s_mode), (family, chip, gib, s_mode)
        assert choice.why and not choice.pinned


def test_a_saved_choice_always_wins() -> None:
    for family, tensor, gib, s_mode in itertools.product(EXPECTED, (False, True), MEMORY, (False, True)):
        for said, meant in (("mtp", HEADS), ("block-drafter", BLOCK), ("block_drafter", BLOCK), ("off", OFF)):
            choice = choose_drafter(family, speculation=said, s_mode=s_mode, memory_bytes=gib * GIB, tensor_units=tensor)
            assert (choice.drafter, choice.pinned) == (meant, True)
    with pytest.raises(ValueError):
        choose_drafter("qwen4_moe", speculation="bogus")


def test_every_published_pack_gets_its_familys_answer() -> None:
    seen = set()
    for pack in model_catalog.ALL_CATALOG_MODELS:
        family = model_updates._detect_optional_drafter_family(Path("missing"), repo_id=pack.hf_model_id)
        named = next((f for f, name in (("qwen4_moe", "Qwen4-35B"), ("inkling2_loop", "Inkling-2-Mini"),
                                        ("nemochonk", "Mistral-5-Nano"), ("qwen3_8", "Qwen3.8-27B"))
                      if name in pack.hf_model_id), None)
        assert family == named, pack.id
        seen.add(family)
    assert seen >= set(drafter_choice.DRAFTER_RULES)


@pytest.mark.parametrize("family", EXPECTED)
def test_everyone_who_asks_gets_the_same_answer(family: str, monkeypatch, tmp_path) -> None:
    ready, missing = make_pack(tmp_path, family, "installed"), make_pack(tmp_path, family)
    monkeypatch.setattr("mtplx.hf_loader._query_repo_snapshot", lambda *a, **k: ("sha", {}))
    fetched: list[int] = []
    monkeypatch.setattr(model_updates, "install_optional_drafter", lambda *a, **k: fetched.append(1) or {})
    for (chip, tensor), gib, s_mode in itertools.product(CHIPS.items(), (16, 24, 32, 36, 48, 128), (False, True)):
        on(monkeypatch, tensor, gib)
        want, where = expected(family, gib, s_mode), (family, chip, gib, s_mode)
        backend = "inkling2_loop" if family == "inkling2_loop" else family
        runtime = SimpleNamespace(config=CONFIGS[family], model_path=ready, mtp_enabled=True, backend_id=backend)
        state = SimpleNamespace(
            args=SimpleNamespace(model=str(ready), speculation="auto", generation_mode="mtp"),
            runtime=runtime, compute_mode="smode_std" if s_mode else "lossless",
        )
        # The server at start-up, and every request.
        assert openai._drafter_choice_for_state(state, runtime).drafter == want, where
        assert generation._block_drafter_requested(runtime, "auto", smode_active=s_mode) is (want == BLOCK), where
        if family == "inkling2_loop":
            asked, _why = inkling.dflash2_load_requested(compute_mode=state.compute_mode)
            assert asked is (want == BLOCK), where
        else:
            lane = generation.resolve_block_drafter_request_lane(runtime, smode_active=s_mode)
            assert lane.executed_speculation_mode == want and lane.fallback_reason is None, where
            # What /health and the app name before the first answer.
            shown = openai._build_smode_runtime_payload(state, resolved_mode=state.compute_mode)
            assert shown["speculation_active"] == want, where
        # The start receipt, the download that comes with a pack, and the row the app reads.
        mode = ComputeMode.SMODE_STANDARD if s_mode else ComputeMode.LOSSLESS
        receipt = cli._build_cli_runtime_receipt_fields(compute_mode=mode, model=str(ready))
        assert receipt["smode_runtime"]["speculation_active"] == want, where
        fetched.clear()
        with redirect_stderr(io.StringIO()):
            public._maybe_auto_fetch_optional_drafter(missing, include_smode_only=s_mode, speculation="auto")
        assert bool(fetched) is (want == BLOCK), where
        row = model_updates.optional_drafter_status(missing)
        if row is not None:
            assert row["default_in_s_mode" if s_mode else "default_in_lossless"] is (want == BLOCK), where


def test_head_depth_and_block_rows_come_from_the_table() -> None:
    from mtplx.backends import descriptors

    for family, model_type in (("qwen4_moe", "qwen4_moe"), ("inkling2_loop", "inkling2_loop"), ("nemochonk", "nemochonk")):
        inspection = {"model_type": model_type, "config": CONFIGS[family]}
        descriptor = {"inkling2_loop": descriptors.INKLING_DESCRIPTOR, "nemochonk": descriptors.NEMOCHONK_DESCRIPTOR}.get(family)
        semantics = descriptor.draft_semantics if descriptor else descriptors.QWEN4_MOE_DRAFT_SEMANTICS
        assert semantics.default == EXPECTED[family][2], (family, inspection)
    assert descriptors.QWEN3_8_DRAFT_SEMANTICS.default == EXPECTED["qwen3_8"][2]

    assert block_rows("qwen4_moe", tensor_units=True) == default_depth_candidates(8) == (4, 8)
    for family in ("qwen4_moe", "nemochonk", "qwen3_8", None):
        assert block_rows(family, tensor_units=False) == (4,)
    assert block_rows("nemochonk", tensor_units=True) == (4,)


def test_nothing_else_decides() -> None:
    """The rules this table replaced must not come back, in the engine or in the app."""
    gone = re.compile(
        r"lossless_default_dflash2_eligible|auto_prefers_embedded_mtp|LOSSLESS_DFLASH2_"
        r"|default_drafter\b|drafter_modes|defaultDrafter|drafterModes|defaultModeMinimum"
    )
    for folder, pattern in ((ROOT / "mtplx", "*.py"), (ROOT / "apps/MTPLXApp/Sources", "*.swift")):
        for path in folder.rglob(pattern):
            hit = gone.search(path.read_text(encoding="utf-8"))
            assert hit is None, f"{path.relative_to(ROOT)} decides the drafter itself: {hit.group(0)}"
    app = (ROOT / "apps/MTPLXApp/Sources/MTPLXAppCore/Onboarding/DrafterAutoFetch.swift").read_text(encoding="utf-8")
    for rule in ("<< 30", "minimumMemory", "#available", "chipGeneration,", "chipGeneration >="):
        assert rule not in app, "the app must read the engine's answer"


# --- the drafter that should run cannot -------------------------------------------------------


@pytest.mark.parametrize(
    ("drafter", "says"),
    [
        ("missing", "is not on this Mac yet"),
        ("half", "did not finish downloading"),
        ("damaged", "is damaged"),
        ("cut", "is damaged"),
    ],
)
def test_a_drafter_that_cannot_run_is_said_once_and_fetched(drafter: str, says: str, monkeypatch, tmp_path) -> None:
    pack = make_pack(tmp_path, "qwen4_moe", drafter)
    served = served_drafter.ServedDrafter(choose_drafter("qwen4_moe", memory_bytes=64 * GIB), pack)
    served.look()
    assert says in served.note() and "own draft heads" in served.note()
    assert served.report(HEADS)["wanted"] == BLOCK and served.report(HEADS)["using"] == HEADS

    tries, said, arrived = [], [], []

    def install(target, *, progress_callback, **_kw):
        tries.append(target)
        if len(tries) < 3:
            raise OSError("no connection")
        progress_callback({"size_bytes": 5, "total_bytes": 10})

    monkeypatch.setattr(model_updates, "install_optional_drafter", install)
    monkeypatch.setattr(served_drafter, "RETRY_S", 0.0)
    served.fetch(arrived=lambda: arrived.append(1), say=said.append).join(10)
    assert len(tries) == 3 and arrived == [1]
    assert len(said) == 2 and "tried again" in said[0] and "from now on" in said[1]
    assert served.note() is None and served.report(BLOCK)["download"] == "done"


def test_no_download_without_a_connection_or_against_the_users_wish(monkeypatch, tmp_path) -> None:
    pack = make_pack(tmp_path, "qwen4_moe")
    for name, value in (("HF_HUB_OFFLINE", "1"), ("MTPLX_AUTO_FETCH_DRAFTER", "0")):
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            served = served_drafter.ServedDrafter(choose_drafter("qwen4_moe", memory_bytes=64 * GIB), pack)
            served.look()
            assert served.fetch(arrived=lambda: None, say=lambda _line: None) is None
            assert "mtplx models --install-drafter" in served.note()


def test_a_file_that_would_not_load_is_not_tried_again_by_every_request(tmp_path) -> None:
    pack = make_pack(tmp_path, "qwen4_moe", "installed")
    runtime = SimpleNamespace(config=CONFIGS["qwen4_moe"], model_path=pack, mtp_enabled=True)
    ask = lambda: generation.resolve_block_drafter_request_lane(runtime, speculation_mode="block-drafter")
    assert ask().active is True
    runtime.block_drafter_refused = str(serve_loop.resolve_block_drafter_path(pack))
    assert (ask().active, ask().fallback_reason) == (False, "block_draft_load_failed")


@pytest.mark.parametrize("drafter", ["missing", "half", "damaged", "cut"])
def test_a_request_without_a_usable_drafter_says_so_in_both_modes(drafter: str, monkeypatch, tmp_path) -> None:
    on(monkeypatch, True, 128)
    pack = make_pack(tmp_path, "qwen4_moe", drafter)
    runtime = SimpleNamespace(config=CONFIGS["qwen4_moe"], model_path=pack, mtp_enabled=True)
    for s_mode in (False, True):
        lane = generation.resolve_block_drafter_request_lane(runtime, smode_active=s_mode)
        assert (lane.active, lane.fallback_reason) == (False, "block_draft_no_drafter")


@pytest.mark.parametrize(
    ("family", "drafter", "launch", "fetches"),
    [
        ("qwen4_moe", "missing", {}, True),
        ("qwen4_moe", "cut", {}, True),
        ("qwen4_moe", "installed", {}, False),
        ("qwen4_moe", "missing", {"no_drafter": True}, False),
        ("qwen4_moe", "missing", {"offline": True}, False),
        ("qwen4_moe", "missing", {"speculation": "mtp"}, False),
        ("qwen4_moe", "missing", {"generation_mode": "ar"}, False),
        ("qwen3_8", "missing", {}, False),
        ("qwen3_8", "missing", {"s_mode": "smode_std"}, True),
    ],
)
def test_the_terminal_chat_has_its_drafter_before_it_loads(
    family: str, drafter: str, launch: dict, fetches: bool, monkeypatch, tmp_path
) -> None:
    """``mtplx start cli`` loads the model itself, so no server fetches the file later."""
    on(monkeypatch, True, 128)
    pack = make_pack(tmp_path, family, drafter)
    steps: list[str] = []

    class Loaded(Exception):
        pass

    def load(*_args) -> None:
        steps.append("load")
        raise Loaded

    monkeypatch.setattr("mtplx.hf_loader._query_repo_snapshot", lambda *a, **k: ("sha", {}))
    monkeypatch.setattr(model_updates, "install_optional_drafter", lambda *a, **k: steps.append("fetch") or {})
    monkeypatch.setattr(openai, "apply_memory_caps_preflight", lambda **_kw: None)
    monkeypatch.setattr(public, "_apply_in_process_profile", lambda *_args: None)
    monkeypatch.setattr(public, "_load_in_process", load)
    args = SimpleNamespace(**{"profile": "stable", "generation_mode": "mtp", "load_mtp": True, "speculation": "auto", **launch})
    with pytest.raises(Loaded), redirect_stderr(io.StringIO()) as said:
        public._quickstart_run_terminal_chat_body(args, runtime_model=str(pack), inspection={})
    assert steps == (["fetch", "load"] if fetches else ["load"])
    assert ("fetching block drafter" in said.getvalue()) is fetches


def test_a_request_that_ran_on_the_heads_always_says_why() -> None:
    from mtplx.server.openai import _extract_request_speculation_override as ran

    def of(**stats):
        return ran(stats, configured="block-drafter", mtp_enabled=True)

    # Two agents at once share their rounds, and those draft with the model's own heads.
    assert of(executed_speculation_mode="mtp", scheduler_lane="v3_continuous_batch") == (
        "mtp",
        "block_draft_shared_rounds",
    )
    # A recorded reason stays, a missing one is named as missing.
    assert of(executed_speculation_mode="mtp", decline_counters={"block_draft_no_drafter": 1}) == (
        "mtp",
        "block_draft_no_drafter",
    )
    assert of(executed_speculation_mode="mtp") == ("mtp", "block_draft_unexplained")
    # Nothing to explain: the block drafter ran, or the heads were the choice.
    assert of(executed_speculation_mode="block-drafter") == ("block-drafter", None)
    assert ran({"executed_speculation_mode": "mtp"}, configured="mtp", mtp_enabled=True) == ("mtp", None)


def test_the_server_starts_on_the_heads_and_switches_when_the_file_arrives(monkeypatch, tmp_path) -> None:
    """The whole path but the weights: start, /health, download, switch, and a file that will not load."""
    from concurrent.futures import Future

    from fastapi.testclient import TestClient

    from mtplx.server.openai import ServerState, create_app
    from tests.test_server_openai import _fake_state

    on(monkeypatch, True, 128)
    pack = make_pack(tmp_path, "qwen4_moe")
    state = _fake_state()
    state.runtime.config, state.runtime.model_path = CONFIGS["qwen4_moe"], str(pack)
    state.args.speculation = "auto"
    state.served_drafter = served_drafter.ServedDrafter(choose_drafter("qwen4_moe"), pack)
    loads = []

    def submit(fn, *args, **_kw):
        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def load(_runtime, path):
        loads.append(path)
        if len(loads) == 1:
            raise ValueError("bad header")
        return SimpleNamespace(resident_bytes=7)

    state.model_scheduler = SimpleNamespace(submit_foreground=submit)
    monkeypatch.setattr(serve_loop, "load_or_cached_block_drafter", load)
    client = TestClient(create_app(state))
    health = lambda: client.get("/health").json()["drafter"]

    # No file: the model's own heads answer, and /health says why.
    ServerState.load_block_drafter(state)
    assert not loads and (health()["wanted"], health()["using"]) == (BLOCK, HEADS)
    assert "is not on this Mac yet" in health()["note"]

    # A file arrives that will not load: said, and no request tries it again.
    good = make_pack(tmp_path / "good", "qwen4_moe", "installed")
    (good / "block_drafter").rename(pack / "block_drafter")
    ServerState.load_block_drafter(state)
    assert "could not be loaded (ValueError: bad header)" in health()["note"] and health()["using"] == HEADS
    lane = lambda: generation.resolve_block_drafter_request_lane(state.runtime, speculation_mode="auto")
    assert (lane().active, lane().fallback_reason) == (False, "block_draft_load_failed")

    # The repaired file: the next answer uses it, and there is nothing left to say.
    state.served_drafter.problem = None
    ServerState.load_block_drafter(state)
    assert len(loads) == 2 and state.block_drafter_loaded_bytes == 7
    assert (health()["using"], health()["note"]) == (BLOCK, None) and lane().active
