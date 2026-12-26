"""A thread's class counts: the kernel really schedules it higher than a compiler's."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS scheduling")

# Each in a process of its own, started as a server is: by another program, without a role.
START = "import threading, time\nfrom mtplx import thread_class as tc\n"


def _run(body: str) -> str:
    done = subprocess.run([sys.executable, "-c", START + body], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip()


def test_asking_for_a_class_alone_changes_nothing() -> None:
    """Why the role is needed. If macOS ever counts the class without it, this fails and the role can go."""

    body = "tc._system().pthread_set_qos_class_self_np(tc.CLASSES['user_interactive'], 0)\nprint(tc.priority())"
    assert _run(f"t = threading.Thread(target=lambda: exec({body!r}))\nt.start(); t.join()") == "31"


@pytest.mark.parametrize("name, expected", [("user_initiated", 37), ("user_interactive", 46), ("default", 31)])
def test_a_thread_gets_the_priority_of_its_class(name: str, expected: int) -> None:
    out = _run(f"t = threading.Thread(target=lambda: print(tc.give_this_thread({name!r})))\nt.start(); t.join()")
    assert out == str(expected)


def test_the_app_in_front_stays_above() -> None:
    """The highest class of ours is 46, the front app's own threads run at 47."""

    out = _run("t = threading.Thread(target=lambda: print(tc.give_this_thread('user_interactive')))\nt.start(); t.join()")
    assert int(out) < 47


def test_the_models_thread_ranks_above_a_compiler_and_says_so() -> None:
    out = _run(
        "from mtplx.model_scheduler import ModelWorkScheduler\n"
        "owner = ModelWorkScheduler(name='check')\n"
        "print(owner.submit_foreground(tc.priority).result(20), owner.stats()['owner_priority'])\n"
        "owner.shutdown()"
    )
    assert out == "46 46"
