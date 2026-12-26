"""The app and the command line start the same engine.

Every main pack is started the way the app does it for each client (``fixtures/app_launches.json``, written by the app's own
launch builder), with ``mtplx start CLIENT`` and with bare ``mtplx serve``. All three run the real command line up to the
moment the server process would take over (``launch_ways.py``), and what the server is given has to be the same: every
setting it knows and every variable set for it, so lane, drafter, depth and depth policy, copy lane, samplers, caches,
memory limit, context window and groups. The rest the server works out from the pack and the Mac, which are the same too.

A difference is a fault to cure, or it stands below with the value on either side and its reason. A line below that no
longer happens fails as well.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import launch_ways
from mtplx.batching.state import _PRESETS, SchedulerPreset
from mtplx.launch_lane import agent_env_block

FIXTURES = Path(__file__).parent / "fixtures"
PACKS = json.loads((FIXTURES / "main_packs.json").read_text())
APP = json.loads((FIXTURES / "app_launches.json").read_text())

#: The app's launch targets, and what `mtplx start` calls them.
START = {
    "chat": "web",
    "openWebUI": "web",
    "pi": "pi",
    "openCode": "opencode",
    "hermes": "hermes",
    "claudeCode": "claude-code",
    "codex": "codex",
    "deepseekHarness": "deepseek-harness",
}
PAGES = {"chat", "openWebUI"}
AGENTS = START.keys() - PAGES
NANO = {"Mistral-5-Nano-MTPLX-Bare-Speed"}
#: The packs whose Pi and Hermes launches run the expected-value depth policy.
POLICY = {
    "Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
    "Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
    "Qwen3.8-27B-MTPLX-Optimized-Speed",
    "Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
}


class _Something:
    """Stands for a value that is there but changes from run to run or pack to pack."""

    def __eq__(self, other: object) -> bool:
        return bool(other)

    def __repr__(self) -> str:
        return "(something)"


SOMETHING = _Something()

# (setting, or $VARIABLE; its value on one side; on the other; the clients it concerns; its packs, None for all; why)
APP_ALONE = [
    ("app_launch_id", "a-launch", None, START, None, "the app finds its own server again by this name"),
    ("$MTPLX_APP_LAUNCH_ID", "a-launch", None, START, None, "the same name"),
    ("$MTPLX_APP_PARENT_PID", SOMETHING, None, START, None, "the server ends when the app does"),
    ("$MTPLX_MANAGED_CLIENT_CONTROLS", "app", None, START, None,
     "the app's Settings page decides the sampler and thinking of its clients; without the app the client's own picker does"),
    ("$MTPLX_DISABLE_FAST_MLX_AUTODISCOVERY", "1", None, START, None, "no code of ours reads it"),
    ("batching_preset", "solo", "latency", PAGES, None, "two names for the same numbers, see the test below"),
]
APP_AND_START = [
    *APP_ALONE,
    ("open_browser", False, True, PAGES, None, "`start web` opens the page in the browser; the app shows it itself"),
    ("port", 8000, 18083, {"openCode"}, None, "`start` keeps a port for this client; the app sends the one it is set to"),
    ("port", 8000, 18085, {"hermes"}, None, "the same"),
    ("api_key", None, "mtplx-local", {"pi", "hermes"}, None,
     "`start` writes these two clients' settings with a key and gives the server the same one; the app's server asks for none"),
    ("api_key_source", "none", "flag", {"pi", "hermes"}, None, "the same key"),
    # `start` opens the client in this terminal; the app opens it itself.
    ("server_console", False, True, AGENTS, None, "`start` shows the server's lines in its terminal"),
    ("launch_pi", False, True, {"pi"}, None, "who opens the client"),
    ("pi_launch_command", "", SOMETHING, {"pi"}, None, "who opens the client"),
    ("launch_opencode", False, True, {"openCode"}, None, "who opens the client"),
    ("launch_hermes", False, True, {"hermes"}, None, "who opens the client"),
    ("hermes_launch_command", "", SOMETHING, {"hermes"}, None, "who opens the client"),
    ("launch_agent_client", None, "claude-code", {"claudeCode"}, None, "who opens the client"),
    ("launch_agent_client", None, "codex", {"codex"}, None, "who opens the client"),
    ("launch_agent_client", None, "deepseek-harness", {"deepseekHarness"}, None, "who opens the client"),
    ("agent_client_workspace", "", "$HOME", {"claudeCode", "codex", "deepseekHarness"}, None, "the folder `start` was called in"),
    # Two variables that only fill in for a missing flag, and `start` passes Nano's own values as flags.
    ("$MTPLX_TOOL_PROMPT_MODE", None, "hybrid", AGENTS, NANO, "without effect: the setting itself is the same"),
    ("$MTPLX_CHAT_TEMPLATE_PROFILE", None, "local_qwen36", AGENTS, NANO, "without effect: the setting itself is the same"),
]
CHAT_AND_SERVE = [
    *(line for line in APP_ALONE if "chat" in line[3]),
    ("stats_footer", False, True, {"chat"}, None, "the page of a bare server writes the speed under an answer; the app has its own display"),
]
# `mtplx start` against bare `mtplx serve`, which does not know who will call it.
START_AND_SERVE = [
    *((setting, start, app, clients, packs, why)
      for setting, app, start, clients, packs, why in APP_AND_START[len(APP_ALONE):] if packs is None),
    *(("$" + name, value, None, {client}, None, "a coding agent's block (launch_lane.agent_env_block)")
      for client in AGENTS for name, value in agent_env_block(START[client], None).items()),
    ("adaptive_policy", "expected_value", "none", {"pi", "hermes"}, POLICY, "these two clients' depth policy (launch_lane)"),
    ("stats_footer", False, True, START, None, "the page of a bare server writes the speed under an answer"),
]


@pytest.fixture(scope="module")
def given(tmp_path_factory) -> dict:
    """What the server gets, by (way, client, pack)."""

    home = tmp_path_factory.mktemp("home")
    folders = launch_ways.lay_down(PACKS, home / ".mtplx/models")
    launches = {}
    for row in APP:
        for pack in row["packs"]:
            def here(text: str) -> str:
                return text.replace("$PACK", str(folders[pack])).replace("$HOME", str(home))

            launches["app", row["target"], pack] = {
                "argv": [here(word) for word in row["argv"].split()],
                "environment": {"MTPLX_APP_PARENT_PID": str(os.getpid()), **{name: here(value) for name, value in row["environment"].items()}},
            }
    for pack, folder in folders.items():
        launches["serve", "", pack] = {"argv": ["serve", "--model", str(folder)], "environment": {}}
        for client in sorted(set(START.values())):
            launches["start", client, pack] = {"argv": ["start", client, "--model", str(folder), "--yes"], "environment": {}}
    environment = {name: value for name, value in os.environ.items() if not name.startswith("MTPLX_")}
    environment |= {"HOME": str(home), "HF_HUB_OFFLINE": "1", "MTPLX_THERMALFORGE_FORBID_LIVE": "1"}

    def run(part: list) -> list:
        done = subprocess.run(
            [sys.executable, launch_ways.__file__], input=json.dumps([launches[key] for key in part]),
            env=environment, cwd=home, text=True, capture_output=True, timeout=300,
        )
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout.replace(str(home), "$HOME"))

    keys = list(launches)
    parts = [keys[::2], keys[1::2]]
    with ThreadPoolExecutor(2) as pool:
        answers = {key: answer for part, back in zip(parts, pool.map(run, parts)) for key, answer in zip(part, back)}
    errors = {key: answer["error"] for key, answer in answers.items() if "error" in answer}
    assert not errors
    return {
        key: {**answer["settings"], **{f"${name}": value for name, value in answer["environment"].items()}}
        for key, answer in answers.items()
    }


def _compare(given: dict, pairs: list, allowed: list) -> None:
    """``pairs`` are (client, pack, one launch, the other); everything they differ in stands in ``allowed``, and the other way round."""

    unexpected, met = defaultdict(list), set()
    for client, pack, one, other in pairs:
        one, other = given[one], given[other]
        for setting in sorted(one.keys() | other.keys()):
            a, b = one.get(setting), other.get(setting)
            if a == b:
                continue
            if setting.startswith("adaptive_") and setting != "adaptive_policy" and one["adaptive_policy"] != other["adaptive_policy"]:
                continue  # the numbers of a depth policy that only one of them runs
            lines = [
                n for n, (name, left, right, clients, packs, _why) in enumerate(allowed)
                if name == setting and client in clients and (packs is None or pack in packs) and left == a and right == b
            ]
            met.update((n, client, pack) for n in lines)
            if not lines:
                unexpected[f"{setting}: {a!r} against {b!r}"].append(f"{client} with {pack}")
    assert not unexpected, json.dumps(unexpected, indent=1)
    places = {(client, pack) for client, pack, *_ in pairs}
    gone = [
        f"{line[0]} ({client} with {pack}): {line[5]}"
        for n, line in enumerate(allowed)
        for client, pack in sorted(places)
        if client in line[3] and (line[4] is None or pack in line[4]) and (n, client, pack) not in met
    ]
    assert not gone, "listed as different, but the same: " + "; ".join(gone[:10])


def test_every_client_gets_the_same_engine_from_the_app_and_from_start(given):
    pairs = [(client, pack, ("app", client, pack), ("start", start, pack)) for client, start in START.items() for pack in PACKS]
    _compare(given, pairs, APP_AND_START)


def test_the_apps_chat_gets_the_same_engine_as_bare_serve(given):
    _compare(given, [("chat", pack, ("app", "chat", pack), ("serve", "", pack)) for pack in PACKS], CHAT_AND_SERVE)


def test_start_and_bare_serve_differ_in_the_clients_own_lines_only(given):
    pairs = [(client, pack, ("start", start, pack), ("serve", "", pack)) for client, start in START.items() for pack in PACKS]
    _compare(given, pairs, START_AND_SERVE)


def test_solo_and_latency_are_the_same_numbers():
    solo, latency = _PRESETS[SchedulerPreset.SOLO], _PRESETS[SchedulerPreset.LATENCY]
    assert {**vars(solo), "name": None} == {**vars(latency), "name": None}
