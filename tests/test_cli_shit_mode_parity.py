"""Pure-CPU regression tests for --s-mode / --shit-mode CLI and server parity."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from mtplx import cli
from mtplx.engine.contracts import ComputeMode, parse_compute_mode

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENAI_PATH = REPO_ROOT / "mtplx" / "server" / "openai.py"


_MLX_PRESENT_AT_START = "mlx" in sys.modules


class _BlockMlxFinder:
    """Guarantee zero transitive mlx import during pure-CPU parity tests."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ImportError(f"mlx import blocked in pure-CPU test: {fullname}")
        return None


@pytest.fixture(scope="module", autouse=True)
def _block_mlx_for_module():
    finder = _BlockMlxFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)


def _load_server_s_mode_helpers() -> dict[str, Any]:
    """Load real server s-mode functions directly from openai.py AST without importing mlx."""
    source = OPENAI_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(OPENAI_PATH))
    wanted = {
        "_parse_s_mode_flag_value",
        "_reject_per_request_compute_mode_mutation",
        "_normalize_server_s_mode_argv",
    }
    selected_nodes: list[ast.stmt] = []
    parse_args_node: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in wanted:
                selected_nodes.append(node)
            elif node.name == "parse_args":
                parse_args_node = node
    assert len(selected_nodes) == len(wanted)
    assert parse_args_node is not None

    ns: dict[str, Any] = {
        "Any": Any,
        "HTTPException": HTTPException,
        "Mapping": Mapping,
        "argparse": argparse,
        "sys": sys,
    }
    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(OPENAI_PATH), "exec"), ns)

    s_mode_type_node: ast.FunctionDef | None = None
    s_mode_add_arg_node: ast.Expr | None = None
    for stmt in parse_args_node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "_s_mode_cli_arg":
            s_mode_type_node = stmt
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "add_argument"
            and stmt.value.args
            and isinstance(stmt.value.args[0], ast.Constant)
            and stmt.value.args[0].value == "--s-mode"
        ):
            s_mode_add_arg_node = stmt
    assert s_mode_type_node is not None
    assert s_mode_add_arg_node is not None

    def parse_server_s_mode(argv: list[str]) -> argparse.Namespace:
        normalized = ns["_normalize_server_s_mode_argv"](list(argv))
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", default="default-model")
        parser.add_argument("extra", nargs="*")
        local_ns = {**ns, "parser": parser}
        snippet = ast.Module(body=[s_mode_type_node, s_mode_add_arg_node], type_ignores=[])
        ast.fix_missing_locations(snippet)
        exec(compile(snippet, str(OPENAI_PATH), "exec"), local_ns)
        return parser.parse_args(normalized)

    ns["parse_server_s_mode"] = parse_server_s_mode
    return ns


@pytest.fixture(scope="module")
def server_helpers() -> dict[str, Any]:
    return _load_server_s_mode_helpers()


def _parse_cli(argv: list[str]) -> argparse.Namespace:
    parser = cli.build_parser()
    return parser.parse_args(cli._normalize_s_mode_argv(list(argv)))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("s-mode", ComputeMode.SMODE_STANDARD),
        ("s_mode", ComputeMode.SMODE_STANDARD),
        (" S-Mode ", ComputeMode.SMODE_STANDARD),
        ("std", ComputeMode.SMODE_STANDARD),
        ("STD", ComputeMode.SMODE_STANDARD),
        ("standard", ComputeMode.SMODE_STANDARD),
        ("smode", ComputeMode.SMODE_STANDARD),
        ("smode_std", ComputeMode.SMODE_STANDARD),
        ("smode_standard", ComputeMode.SMODE_STANDARD),
        ("shit-mode", ComputeMode.SMODE_STANDARD),
        ("shit_mode", ComputeMode.SMODE_STANDARD),
        ("shitmode", ComputeMode.SMODE_STANDARD),
        ("SHIT-MODE", ComputeMode.SMODE_STANDARD),
        ("off", ComputeMode.LOSSLESS),
        ("lossless", ComputeMode.LOSSLESS),
        ("exact", ComputeMode.LOSSLESS),
        ("extreme", ComputeMode.SMODE_EXTREME),
        ("smode_extreme", ComputeMode.SMODE_EXTREME),
        (None, ComputeMode.LOSSLESS),
    ],
)
def test_parse_compute_mode_aliases(raw: str | None, expected: ComputeMode) -> None:
    assert parse_compute_mode(raw) is expected


@pytest.mark.parametrize("bad", ["", "turbo", "bogus", "shit"])
def test_parse_compute_mode_rejects_unknown(bad: str) -> None:
    with pytest.raises(ValueError, match="unknown ComputeMode"):
        parse_compute_mode(bad)


@pytest.mark.parametrize(
    ("raw_shit", "raw_canonical"),
    [
        (["start", "--shit-mode", "pi"], ["start", "--s-mode", "pi"]),
        (["serve", "--model", "X", "--shit-mode"], ["serve", "--model", "X", "--s-mode"]),
        (["run", "--shit-mode", "hello world"], ["run", "--s-mode", "hello world"]),
        (["ask", "--shit-mode", "hello world"], ["ask", "--s-mode", "hello world"]),
        (["chat", "--prompt", "hi", "--shit-mode"], ["chat", "--prompt", "hi", "--s-mode"]),
        (["quickstart", "--model", "X", "--shit-mode"], ["quickstart", "--model", "X", "--s-mode"]),
        (["bench", "--shit-mode", "run"], ["bench", "--s-mode", "run"]),
        (["serve", "--shit-mode=off"], ["serve", "--s-mode=off"]),
        (["serve", "--shit-mode=standard"], ["serve", "--s-mode=standard"]),
        (["serve", "--shit-mode=extreme"], ["serve", "--s-mode=extreme"]),
        (["serve", "--shit-mode", "off"], ["serve", "--s-mode", "off"]),
        (["serve", "--shit-mode", "standard"], ["serve", "--s-mode", "standard"]),
        (["serve", "--shit-mode", "std"], ["serve", "--s-mode", "std"]),
        (["serve", "--shit-mode", "s_mode"], ["serve", "--s-mode", "s_mode"]),
        (["serve", "--shit-mode", "shit-mode"], ["serve", "--s-mode", "shit-mode"]),
        (["serve", "--shit-mode", "shit_mode"], ["serve", "--s-mode", "shit_mode"]),
        (["serve", "--shit-mode", "shitmode"], ["serve", "--s-mode", "shitmode"]),
    ],
)
def test_normalize_s_mode_argv_exact_parity(
    raw_shit: list[str], raw_canonical: list[str]
) -> None:
    assert cli._normalize_s_mode_argv(raw_shit) == cli._normalize_s_mode_argv(raw_canonical)


def test_normalize_s_mode_argv_stops_after_double_dash() -> None:
    assert cli._normalize_s_mode_argv(["run", "--", "--shit-mode"]) == [
        "run",
        "--",
        "--shit-mode",
    ]
    assert cli._normalize_s_mode_argv(["run", "--", "--s-mode", "off"]) == [
        "run",
        "--",
        "--s-mode",
        "off",
    ]
    assert cli._normalize_s_mode_argv(["run", "--shit-mode", "--", "--shit-mode=off"]) == [
        "run",
        "--s-mode=smode_std",
        "--",
        "--shit-mode=off",
    ]
    parsed_literal = _parse_cli(["run", "--", "--shit-mode"])
    assert parsed_literal.s_mode is None
    assert parsed_literal.prompt_arg == "--shit-mode"

    parsed_ask = _parse_cli(["ask", "--", "--shit-mode"])
    assert parsed_ask.s_mode is None
    assert parsed_ask.prompt_arg == "--shit-mode"


@pytest.mark.parametrize(
    ("base_argv", "tail_argv"),
    [
        (["start"], ["pi"]),
        (["serve", "--model", "X"], []),
        (["run"], ["hello world"]),
        (["quickstart", "--model", "X"], []),
        (["chat", "--prompt", "hi"], []),
        (["ask"], ["hello world"]),
        (["bench"], ["run"]),
    ],
)
@pytest.mark.parametrize(
    ("s_tokens", "shit_tokens", "expected_mode"),
    [
        (["--s-mode"], ["--shit-mode"], "smode_std"),
        (["--s-mode=off"], ["--shit-mode=off"], "lossless"),
        (["--s-mode=standard"], ["--shit-mode=standard"], "smode_std"),
        (["--s-mode=extreme"], ["--shit-mode=extreme"], "smode_extreme"),
        (["--s-mode", "off"], ["--shit-mode", "off"], "lossless"),
        (["--s-mode", "standard"], ["--shit-mode", "standard"], "smode_std"),
        (["--s-mode", "std"], ["--shit-mode", "std"], "smode_std"),
        (["--s-mode", "s-mode"], ["--shit-mode", "shit-mode"], "smode_std"),
        (["--s-mode", "s_mode"], ["--shit-mode", "shit_mode"], "smode_std"),
        (["--s-mode", "smode"], ["--shit-mode", "shitmode"], "smode_std"),
    ],
)
def test_all_subcommands_parse_s_mode_and_shit_mode_identically(
    base_argv: list[str],
    tail_argv: list[str],
    s_tokens: list[str],
    shit_tokens: list[str],
    expected_mode: str,
) -> None:
    ns_s = _parse_cli([*base_argv, *s_tokens, *tail_argv])
    ns_shit = _parse_cli([*base_argv, *shit_tokens, *tail_argv])
    assert ns_s.s_mode == expected_mode
    assert ns_shit.s_mode == expected_mode
    dict_s = {k: v for k, v in vars(ns_s).items() if k != "_raw_argv"}
    dict_shit = {k: v for k, v in vars(ns_shit).items() if k != "_raw_argv"}
    assert dict_s == dict_shit
    if s_tokens[1:] == shit_tokens[1:]:
        assert ns_s._raw_argv == ns_shit._raw_argv


@pytest.mark.parametrize(
    "base_argv",
    [
        ["start", "pi"],
        ["serve", "--model", "X"],
        ["run", "hello"],
        ["quickstart", "--model", "X"],
        ["chat", "--prompt", "hi"],
        ["ask", "hello"],
        ["bench", "run"],
    ],
)
def test_compare_shit_mode_alias_parity(base_argv: list[str]) -> None:
    ns_s = _parse_cli([*base_argv, "--compare-s-mode"])
    ns_shit = _parse_cli([*base_argv, "--compare-shit-mode"])
    assert ns_s.compare_s_mode is True
    assert ns_shit.compare_s_mode is True
    assert ns_s.s_mode == ns_shit.s_mode is None

    # Direct parser call without pre-normalization also resolves --shit-mode and --compare-shit-mode.
    parser = cli.build_parser()
    direct = parser.parse_args([*base_argv, "--shit-mode=standard", "--compare-shit-mode"])
    assert direct.s_mode == "smode_std"
    assert direct.compare_s_mode is True


def test_chat_ask_bench_wire_compute_mode_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import mtplx.commands.public as public_cmd

    monkeypatch.delenv("MTPLX_COMPUTE_MODE", raising=False)
    seen: list[tuple[str, str | None, str | None]] = []

    def _rec(name: str):
        def _handler(args: argparse.Namespace) -> int:
            seen.append((name, os.environ.get("MTPLX_COMPUTE_MODE"), getattr(args, "s_mode", None)))
            return 0

        return _handler

    monkeypatch.setattr(public_cmd, "cmd_chat_public", _rec("chat"))
    monkeypatch.setattr(public_cmd, "cmd_run_public", _rec("ask"))
    monkeypatch.setattr(public_cmd, "cmd_bench_public", _rec("bench"))
    monkeypatch.setattr(cli, "_cmd_bench_profile", _rec("bench_profile"))

    assert cli.main(["chat", "--prompt", "hi", "--shit-mode"]) == 0
    assert "MTPLX_COMPUTE_MODE" not in os.environ

    assert cli.main(["ask", "--shit-mode=off", "hi"]) == 0
    assert "MTPLX_COMPUTE_MODE" not in os.environ

    assert cli.main(["bench", "--shit-mode", "run"]) == 0
    assert "MTPLX_COMPUTE_MODE" not in os.environ

    assert cli.main(["bench", "--profile", "performance-cold", "--shit-mode=standard"]) == 0
    assert "MTPLX_COMPUTE_MODE" not in os.environ

    assert seen == [
        ("chat", "smode_std", "smode_std"),
        ("ask", "lossless", "lossless"),
        ("bench", "smode_std", "smode_std"),
        ("bench_profile", "smode_std", "smode_std"),
    ]


def test_chat_and_bench_compare_shit_mode_runs_sequential_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mtplx.commands.public as public_cmd

    arms: list[tuple[str, str | None]] = []

    def _fake_chat(args: argparse.Namespace) -> int:
        arms.append(("chat", os.environ.get("MTPLX_COMPUTE_MODE")))
        print(json.dumps({"ok": True}))
        return 0

    def _fake_bench(args: argparse.Namespace) -> int:
        arms.append(("bench", os.environ.get("MTPLX_COMPUTE_MODE")))
        print(json.dumps({"ok": True}))
        return 0

    monkeypatch.setattr(public_cmd, "cmd_chat_public", _fake_chat)
    monkeypatch.setattr(public_cmd, "cmd_bench_public", _fake_bench)

    assert cli.main(["chat", "--prompt", "hi", "--compare-shit-mode", "--json"]) == 0
    assert cli.main(["bench", "run", "--compare-shit-mode", "--json"]) == 0
    assert arms == [
        ("chat", "lossless"),
        ("chat", "smode_std"),
        ("bench", "lossless"),
        ("bench", "smode_std"),
    ]


def test_dry_run_json_parity_without_mlx(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import mtplx.commands.public as public_cmd

    def _stub_dry_run(args: argparse.Namespace) -> int:
        payload = {
            "dry_run": True,
            "model": str(getattr(args, "model", "") or "toy-model"),
            "target": getattr(args, "target", None),
            "s_mode_arg": getattr(args, "s_mode", None),
            "argv": ["mtplx", "serve", "--model", "toy-model"],
            "server_command": "mtplx serve --model toy-model",
            "env": {"MTPLX_COMPUTE_MODE": os.environ.get("MTPLX_COMPUTE_MODE")},
            "pi": {"server_command": "mtplx serve --model toy-model"},
        }
        print(json.dumps(payload))
        return 0

    monkeypatch.setattr(public_cmd, "cmd_quickstart_public", _stub_dry_run)
    monkeypatch.setattr(public_cmd, "cmd_serve_public", _stub_dry_run)

    def answer(*argv: str) -> dict[str, Any]:
        assert cli.main(list(argv)) == 0
        payload = json.loads(capsys.readouterr().out)
        # The chip's energy counter runs on between two calls, like a clock.
        for part in (payload, payload["runtime_receipt"]):
            part.pop("energy_joules")
        return payload

    cases = (
        (["start", "--model", "toy-model"], ["pi", "--dry-run", "--json"]),
        (["serve", "--model", "toy-model"], ["--dry-run", "--json"]),
        (["quickstart", "--model", "toy-model"], ["--dry-run", "--json"]),
    )
    flag_pairs = (
        ("--s-mode", "--shit-mode", "smode_std", "--s-mode"),
        ("--s-mode=extreme", "--shit-mode=extreme", "smode_extreme", "--s-mode=extreme"),
        ("--s-mode=off", "--shit-mode=off", "lossless", None),
    )
    for cmd_prefix, tail in cases:
        for s_flag, shit_flag, expected_mode, expected_tok in flag_pairs:
            payload_s = answer(*cmd_prefix, s_flag, *tail)
            payload_shit = answer(*cmd_prefix, shit_flag, *tail)
            assert payload_shit == payload_s
            assert payload_shit["compute_mode"] == expected_mode
            assert payload_shit["env"]["MTPLX_COMPUTE_MODE"] == expected_mode
            assert payload_shit["runtime_receipt"]["compute_mode"] == expected_mode
            if expected_tok is None:
                assert not any(tok.startswith("--s-mode") for tok in payload_shit["argv"])
            else:
                assert expected_tok in payload_shit["argv"]
                assert expected_tok in payload_shit["pi"]["server_command"]

        cmp_s = answer(*cmd_prefix, "--compare-s-mode", *tail)
        cmp_shit = answer(*cmd_prefix, "--compare-shit-mode", *tail)
        assert cmp_shit == cmp_s
        assert cmp_shit["compare_s_mode"]["enabled"] is True


def test_standalone_server_parser_and_double_dash(server_helpers: dict[str, Any]) -> None:
    norm = server_helpers["_normalize_server_s_mode_argv"]
    parse_srv = server_helpers["parse_server_s_mode"]

    assert norm(["--shit-mode", "pos"]) == ["--s-mode=smode_std", "pos"]
    assert norm(["--model", "X", "--shit-mode"]) == ["--model", "X", "--s-mode=smode_std"]
    assert norm(["--shit-mode=off"]) == ["--s-mode=off"]
    assert norm(["--shit-mode=standard"]) == ["--s-mode=standard"]
    assert norm(["--shit-mode", "off"]) == ["--s-mode=off"]
    assert norm(["--shit-mode", "shit-mode"]) == ["--s-mode=shit-mode"]
    assert norm(["--shit-mode", "shit_mode"]) == ["--s-mode=shit_mode"]
    assert norm(["--shit-mode", "shitmode"]) == ["--s-mode=shitmode"]
    assert norm(["--shit-mode", "s_mode"]) == ["--s-mode=s_mode"]
    assert norm(["--", "--shit-mode", "off"]) == ["--", "--shit-mode", "off"]
    assert norm(["--shit-mode", "--", "--shit-mode=off"]) == [
        "--s-mode=smode_std",
        "--",
        "--shit-mode=off",
    ]

    for s_argv, shit_argv, expected in (
        (["--s-mode"], ["--shit-mode"], "smode_std"),
        (["--model", "X", "--s-mode"], ["--model", "X", "--shit-mode"], "smode_std"),
        (["--s-mode", "pos"], ["--shit-mode", "pos"], "smode_std"),
        (["--s-mode=off"], ["--shit-mode=off"], "lossless"),
        (["--s-mode=standard"], ["--shit-mode=standard"], "smode_std"),
        (["--s-mode=extreme"], ["--shit-mode=extreme"], "smode_extreme"),
        (["--s-mode", "off"], ["--shit-mode", "off"], "lossless"),
        (["--s-mode", "std"], ["--shit-mode", "shit_mode"], "smode_std"),
    ):
        ns_s = parse_srv(s_argv)
        ns_shit = parse_srv(shit_argv)
        assert ns_s.s_mode == expected
        assert ns_shit.s_mode == expected
        assert vars(ns_s) == vars(ns_shit)

    after_dd = parse_srv(["--", "--shit-mode"])
    assert after_dd.s_mode is None
    assert after_dd.extra == ["--shit-mode"]


def test_server_http_400_immutability_for_shit_mode(server_helpers: dict[str, Any]) -> None:
    reject = server_helpers["_reject_per_request_compute_mode_mutation"]
    lossless_state = SimpleNamespace(compute_mode=ComputeMode.LOSSLESS)
    smode_state = SimpleNamespace(compute_mode=ComputeMode.SMODE_STANDARD)

    for payload in (
        {"shit_mode": True},
        {"shit_mode": "smode_std"},
        {"shit_mode": "shit-mode"},
        {"shitmode": True},
        SimpleNamespace(model_extra={"shit_mode": True}),
        SimpleNamespace(model_extra={"shitmode": "standard"}),
    ):
        with pytest.raises(HTTPException) as exc_info:
            reject(lossless_state, payload)
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail["error"] == "compute_mode_immutable"

    with pytest.raises(HTTPException) as invalid_exc:
        reject(lossless_state, {"shit_mode": "bogus"})
    assert invalid_exc.value.status_code == 400
    assert invalid_exc.value.detail["error"] == "invalid_compute_mode"

    # Matching active mode is ignored (not 400).
    reject(smode_state, {"shit_mode": True})
    reject(lossless_state, {"shit_mode": False})


def test_help_is_clean_and_lists_shit_mode(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    top_help = capsys.readouterr().out
    assert "mtplx start" in top_help

    parser = cli.build_parser()
    for subcmd in ("start", "serve", "run", "quickstart", "chat", "ask", "bench"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([subcmd, "--help"])
        assert exc_info.value.code == 0
        sub_help = capsys.readouterr().out
        assert "--s-mode" in sub_help
        assert "--shit-mode" in sub_help
        assert "--compare-shit-mode" in sub_help


def test_zero_mlx_imported() -> None:
    if not _MLX_PRESENT_AT_START:
        assert "mlx" not in sys.modules
        assert "mlx.core" not in sys.modules
