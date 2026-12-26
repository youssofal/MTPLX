"""The release's test gate: a second start on the same commit runs what was red, twice, once somebody has said why. Nothing else makes it shorter."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SUITE = """
import os, pathlib
seen = pathlib.Path(os.environ["SEEN"])

def note(name):
    seen.write_text(seen.read_text() + name + " " if seen.exists() else name + " ")

def test_steady():
    note("steady")

def test_engine_reaches_the_suite():
    note("engine")
    assert os.environ["INKLING_TEST_ENGINE"] == "the-engine" and os.environ["MTPLX_THERMALFORGE_FORBID_LIVE"] == "1"

def test_moody():
    note("moody")
    mood = pathlib.Path(os.environ["MOOD"]).read_text()
    if mood == "dies":
        os._exit(139)
    assert mood != "bad"
"""
CLOCK = """
import os, pathlib

def test_gpu_fake_speedup():
    seen, mood = pathlib.Path(os.environ["SEEN"]), pathlib.Path(os.environ["MOOD"]).read_text()
    before = seen.read_text().count("clock") if seen.exists() else 0
    seen.write_text((seen.read_text() if seen.exists() else "") + "clock ")
    assert mood != "slow" and not (mood == "slow the second time" and before)
"""


@pytest.fixture
def release(tmp_path):
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "scripts/run_release_suite.sh").write_bytes((SCRIPTS / "run_release_suite.sh").read_bytes())
    (tree / "tests").mkdir()
    (tree / "tests/test_suite.py").write_text(SUITE)
    (tree / "tests/test_smode_int8_nax_and_moe_w4a8.py").write_text(CLOCK)
    (tree / ".gitignore").write_text(".venv/\n__pycache__/\n")
    python = tree / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    env = {**os.environ, "SEEN": str(tmp_path / "seen"), "MOOD": str(tmp_path / "mood"), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTEST_ADDOPTS", None)

    def git(*words):
        who = ("-c", "user.name=t", "-c", "user.email=t@localhost")
        return subprocess.run(["git", *who, *words], cwd=tree, check=True, capture_output=True, text=True).stdout

    def start(mood):
        """(exit code, which tests ran, what the gate said)"""
        (tmp_path / "mood").write_text(mood)
        (tmp_path / "seen").unlink(missing_ok=True)
        done = subprocess.run(["/bin/bash", str(tree / "scripts/run_release_suite.sh"), "the-engine"], cwd=tmp_path, env=env, capture_output=True, text=True)
        ran = (tmp_path / "seen").read_text().split() if (tmp_path / "seen").exists() else []
        assert git("status", "--porcelain") == "", "the gate leaves nothing in the tree"
        start.said = done.stdout + done.stderr
        return done.returncode, sorted(ran)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    start.commit = lambda: git("commit", "-q", "--allow-empty", "-m", "another")
    start.why = lambda line: (tree / ".git/release-suite.why").write_text(line + "\n")
    return start


ALL = ["clock", "engine", "moody", "steady"]
MOODY = "tests/test_suite.py::test_moody"


def test_what_was_red_waits_until_somebody_has_said_why(release):
    assert release("bad") == (1, ALL)
    assert release("good") == (1, []) and f"{MOODY}  (nobody has said why)" in release.said
    for no_reason in (MOODY, "tests/test_suite.py::test_steady the disk was full", f"see {MOODY} the disk was full"):
        release.why(no_reason)
        assert release("good") == (1, []), no_reason
    release.why(f"{MOODY} the disk was full")
    assert release("bad") == (1, ["moody"])
    assert release("good") == (0, ["moody", "moody"]) and f"{MOODY}  (the disk was full)" in release.said
    assert release("bad") == (0, []) and MOODY in release.said, "its name stays in the log of every later start"


def test_a_test_by_the_clock_may_run_again_and_has_to_be_green_twice(release):
    assert release("slow") == (1, ALL)
    assert release("slow the second time") == (1, ["clock", "clock"])
    assert release("slow") == (1, ["clock"])
    assert release("good") == (0, ["clock", "clock"]) and "test_gpu_fake_speedup  (compares two kernels by the clock)" in release.said
    assert release("good") == (0, [])


def test_a_green_suite_is_not_run_twice_on_one_commit(release):
    assert release("good") == (0, ALL)
    assert release("bad") == (0, [])


def test_another_commit_starts_over(release):
    assert release("bad") == (1, ALL)
    release.why(f"{MOODY} the disk was full")
    release.commit()
    assert release("bad") == (1, ALL)
    assert release("good") == (1, []), "a reason counts for its own commit only"
    release.commit()
    assert release("good") == (0, ALL)


def test_a_run_that_died_proves_nothing(release):
    assert release("dies")[0] == 139
    assert release("good") == (0, ALL)


def test_what_was_red_stays_red_when_the_second_start_dies(release):
    assert release("bad") == (1, ALL)
    release.why(f"{MOODY} the disk was full")
    assert release("dies") == (139, ["moody"])
    assert release("bad") == (1, ["moody"])
    assert release("good") == (0, ["moody", "moody"])


def test_only_the_comparisons_by_the_clock_go_without_a_reason():
    pattern = re.search(r"^BY_THE_CLOCK='(.*)'$", (SCRIPTS / "run_release_suite.sh").read_text(), re.M).group(1)
    name, test = pattern.split("::")
    source = (SCRIPTS.parent / name).read_text()
    bodies = dict(re.findall(r"^def (test_\w+)\((.*?)(?=^def |^@|\Z)", source, re.M | re.S))
    free = {n for n in bodies if re.fullmatch(test.replace("*", ".*"), n)}
    assert free == {n for n, body in bodies.items() if "perf_counter" in body} and len(free) == 3


def test_the_release_script_runs_the_suite_through_it_and_no_other_way():
    lines = [line.strip() for line in (SCRIPTS / "release_macos_v1.sh").read_text().splitlines() if not line.lstrip().startswith("#")]
    assert lines.count('"$ROOT/scripts/run_release_suite.sh" "$TEST_ENGINE"') == 1
    assert not [line for line in lines if "-m pytest" in line]
