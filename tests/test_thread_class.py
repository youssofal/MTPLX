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


def test_every_thread_that_shares_pythons_lock_ranks_with_the_models() -> None:
    """A lower one that loses its core while it holds the lock would hold up the model. Pools and the web server's workers too."""

    out = _run(
        "import anyio.to_thread, asyncio\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from mtplx.model_scheduler import ModelWorkScheduler\n"
        "owner = ModelWorkScheduler(name='check')\n"
        "seen = []\n"
        "threading.Thread(target=lambda: seen.append(tc.priority())).start()\n"
        "threading.Timer(0, lambda: seen.append(tc.priority())).start()\n"
        "seen.append(ThreadPoolExecutor(1).submit(tc.priority).result(20))\n"
        "async def web():\n"
        "    return [await anyio.to_thread.run_sync(tc.priority), await asyncio.to_thread(tc.priority)]\n"
        "seen += asyncio.run(web())\n"
        "time.sleep(0.2)\n"
        "print(seen)\n"
        "owner.shutdown()"
    )
    assert out == "[46, 46, 46, 46, 46]"


def test_a_finished_thread_is_not_kept_alive() -> None:
    out = _run(
        "import gc, weakref\n"
        "tc.give_every_new_thread('user_interactive')\n"
        "gc.disable()\n"
        "thread = threading.Thread(target=int)\n"
        "thread.start(); thread.join()\n"
        "gone = weakref.ref(thread)\n"
        "del thread\n"
        "print(gone())"
    )
    assert out == "None"


def test_a_process_that_its_starter_holds_back_says_so() -> None:
    """Such a cap cannot be lifted from inside, so the server must not be slow in silence."""

    code = START + "from mtplx.model_scheduler import ModelWorkScheduler\nModelWorkScheduler(name='check').shutdown()"
    for capped, words in ((["taskpolicy", "-c", "utility"], "at priority 20, below every ordinary program"), ([], "")):
        done = subprocess.run([*capped, sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr[-2000:]
        assert (words in done.stderr) if words else ("priority" not in done.stderr)
