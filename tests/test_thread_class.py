"""A thread's class counts: the kernel really schedules it higher than a compiler's."""

from __future__ import annotations

import subprocess
import sys

import pytest

from mtplx import thread_class

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS scheduling")

# Each in a process of its own, started as a server is: by another program, without a role.
START = "import threading, time\nfrom mtplx import thread_class as tc\n"


def _start(body: str, *front: str) -> subprocess.CompletedProcess[str]:
    done = subprocess.run([*front, sys.executable, "-c", START + body], capture_output=True, text=True, timeout=60)
    if thread_class.priority() < thread_class.ORDINARY:
        pytest.skip("whoever started these tests holds them back, and what they start too")
    assert done.returncode == 0, done.stderr[-2000:]
    return done


def _run(body: str) -> str:
    return _start(body).stdout.strip()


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


def test_every_thread_that_shares_pythons_lock_ranks_right_behind_the_models() -> None:
    """A low one that loses its core while it holds the lock would hold up the model. Pools and the web server's workers too."""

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
    assert out == "[45, 45, 45, 45, 45]"


def test_a_thread_that_macos_refuses_once_still_does_its_work() -> None:
    out = _run(
        "tc.give_every_new_thread('user_interactive')\n"
        "real, tries, seen = threading._start_joinable_thread, [], []\n"
        "def start(*args, **kwargs):\n"
        "    tries.append(1)\n"
        "    if len(tries) == 1: raise RuntimeError('no thread left')\n"
        "    return real(*args, **kwargs)\n"
        "threading._start_joinable_thread = start\n"
        "thread = threading.Thread(target=lambda: seen.append(tc.priority()))\n"
        "try: thread.start()\n"
        "except RuntimeError: pass\n"
        "thread.start(); thread.join()\n"
        "print(seen)"
    )
    assert out == "[45]"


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

    server = "from mtplx.model_scheduler import ModelWorkScheduler\nModelWorkScheduler(name='check').shutdown()"
    assert "at priority 20, below every ordinary program" in _start(server, "taskpolicy", "-c", "utility").stderr
    assert "below every ordinary program" not in _start(server).stderr


def test_a_process_with_a_role_keeps_it() -> None:
    """Whoever uses MTPLX inside an app with a window must not lose the front rank to it."""

    out = _run(
        "import ctypes\n"
        "me, role = ctypes.c_uint32.in_dll(tc._system(), 'mach_task_self_'), ctypes.c_int(1)\n"
        "tc._system().task_policy_set(me, 1, ctypes.byref(role), 1)\n"
        "print(tc.give_this_thread('user_interactive'))"
    )
    assert out == "47"


@pytest.mark.parametrize("switch, expected", [("", "46"), ("user_initiated", "37"), ("off", "31"), ("nonsense", "31")])
def test_the_switch_for_comparisons(switch: str, expected: str) -> None:
    out = _run(
        f"import os; os.environ['MTPLX_GENERATION_QOS'] = {switch!r}\n"
        "from mtplx.model_scheduler import ModelWorkScheduler\n"
        "owner = ModelWorkScheduler(name='check')\n"
        "print(owner.submit_foreground(tc.priority).result(20))\n"
        "owner.shutdown()"
    )
    assert out == expected


def test_a_one_shot_command_ranks_its_own_thread() -> None:
    """``mtplx run`` has no scheduler: the thread that loads the model writes the answer."""

    out = _run(
        "from mtplx import runtime\n"
        "seen = []\n"
        "def nothing_here():\n"
        "    seen.append(tc.priority())\n"
        "    raise RuntimeError('stop')\n"
        "runtime.broken_install = nothing_here\n"
        "def main():\n"
        "    try: runtime.load('nowhere')\n"
        "    except RuntimeError: pass\n"
        "t = threading.Thread(target=main); t.start(); t.join()\n"
        "print(seen)"
    )
    assert out.endswith("[46]")
