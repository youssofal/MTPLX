"""The app starts the engine with a search path that has no /usr/sbin and no /sbin.

A program from there called by its bare name works in every terminal and fails in the app, so nobody
saw it: the app built its kernels one by one at every start and guessed the number of GPU cores.
"""

import ast
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "mtplx"
RUNNERS = ("run", "Popen", "call", "check_call", "check_output", "which", "_text", "_probe", "_output")


def _only_in_sbin() -> set[str]:
    names = {folder: set(os.listdir(folder)) for folder in ("/usr/sbin", "/sbin", "/usr/bin", "/bin")}
    return (names["/usr/sbin"] | names["/sbin"]) - names["/usr/bin"] - names["/bin"]


def test_the_engine_calls_no_sbin_program_by_its_bare_name() -> None:
    hidden, found = _only_in_sbin(), []
    assert "sysctl" in hidden and "ioreg" in hidden
    for path in sorted(PACKAGE.rglob("*.py")):
        for statement in ast.walk(ast.parse(path.read_text())):
            if not isinstance(statement, ast.stmt) or hasattr(statement, "body"):
                continue
            words = {node.value for node in ast.walk(statement) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            for call in ast.walk(statement):
                if not isinstance(call, ast.Call) or not call.args or not ast.unparse(call.func).endswith(RUNNERS):
                    continue
                first = call.args[0]
                if isinstance(first, (ast.List, ast.Tuple)) and first.elts:
                    first = first.elts[0]
                tool = getattr(first, "value", None)
                if isinstance(tool, str) and tool in hidden and not {f"/usr/sbin/{tool}", f"/sbin/{tool}"} & words:
                    found.append(f"{path.relative_to(PACKAGE)}:{call.lineno} {tool}")
    assert found == []
