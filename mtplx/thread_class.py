"""The processor class of the threads beside a round, so that a build on the same Mac does not slow the model.

macOS lets a thread's class count only in a process that has a role. A process that another program
starts (the app, a terminal, a coding agent) has none, and there the two upper classes are treated like
the ordinary one: the thread that drives the GPU then waits its turn among all the compilers of a build.
So a process that serves a model first says that it is an application. The app in front still ranks
above it, so its display and typing keep the right of way.

The model's thread alone is not enough. Python threads share one lock, and one that loses its core to a
compiler while it holds the lock holds up the model until it runs again: 15 to 90 ms, measured while a
finished chat was being saved. So all of them rank above a compiler, one step behind the model's thread:
on a Mac with four fast cores the threads that save a chat could otherwise take all of them.
"""

from __future__ import annotations

import ctypes
import functools
import os
import sys
import threading

CLASSES = {
    "user_interactive": 0x21,
    "user_initiated": 0x19,
    "default": 0x15,
    "utility": 0x11,
    "background": 0x09,
}
ORDINARY = 31  # what the kernel gives a program that asks for nothing
_ONE_STEP_BEHIND = -3  # of 15 within a class: 45 instead of 46, 36 instead of 37
_TASK_CATEGORY_POLICY = 1
_TASK_UNSPECIFIED, _TASK_DEFAULT_APPLICATION = 0, 7
_PROC_PIDTHREADID64INFO = 15


class _ThreadInfo(ctypes.Structure):  # struct proc_threadinfo, <sys/proc_info.h>
    _fields_ = [
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("cpu_usage", ctypes.c_int32),
        ("policy", ctypes.c_int32),
        ("run_state", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("sleep_time", ctypes.c_int32),
        ("current_priority", ctypes.c_int32),
        ("priority", ctypes.c_int32),
        ("max_priority", ctypes.c_int32),
        ("name", ctypes.c_char * 64),
    ]


@functools.cache
def _system() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)


@functools.cache
def _become_application() -> None:
    """A process that has a role, like a window's own, keeps it."""

    system = _system()
    this_process = ctypes.c_uint32.in_dll(system, "mach_task_self_")
    role, words, default = ctypes.c_int(0), ctypes.c_uint32(1), ctypes.c_int(0)
    system.task_policy_get(
        this_process, _TASK_CATEGORY_POLICY, ctypes.byref(role), ctypes.byref(words), ctypes.byref(default)
    )
    if role.value == _TASK_UNSPECIFIED:
        role = ctypes.c_int(_TASK_DEFAULT_APPLICATION)
        system.task_policy_set(this_process, _TASK_CATEGORY_POLICY, ctypes.byref(role), 1)


def chosen() -> str | None:
    """The class for the thread that runs the model and for all that share the interpreter with it.

    ``MTPLX_GENERATION_QOS`` names another one or says off, to compare. Nobody has to set it.
    """

    name = os.environ.get("MTPLX_GENERATION_QOS", "").strip().lower() or "user_interactive"
    return name if name in CLASSES else None


def priority(thread_id: int | None = None) -> int | None:
    """What the kernel schedules a thread of this process at: 31 ordinary, 37 and 46 the upper classes."""

    if sys.platform != "darwin":
        return None
    info = _ThreadInfo()
    thread = threading.get_native_id() if thread_id is None else int(thread_id)
    got = _system().proc_pidinfo(
        os.getpid(), _PROC_PIDTHREADID64INFO, ctypes.c_uint64(thread), ctypes.byref(info), ctypes.sizeof(info)
    )
    return int(info.priority) if got == ctypes.sizeof(info) else None


def give_this_thread(name: str, *, behind: bool = False) -> int | None:
    """Put the calling thread into class ``name``, or one step behind it. Returns the priority it really has now."""

    if sys.platform != "darwin":
        return None
    _become_application()
    _system().pthread_set_qos_class_self_np(CLASSES[name], _ONE_STEP_BEHIND if behind else 0)
    return priority()


@functools.cache
def give_every_new_thread(name: str) -> None:
    """From now on every Python thread of this process starts one step behind class ``name``, a library's too."""

    start = threading.Thread.start

    def start_in_class(thread: threading.Thread) -> None:
        run = thread.run

        def run_in_class() -> None:
            thread.__dict__.pop("run", None)  # or the thread would keep itself alive
            give_this_thread(name, behind=True)
            run()

        thread.run = run_in_class
        start(thread)

    threading.Thread.start = start_in_class


__all__ = ["CLASSES", "ORDINARY", "chosen", "give_every_new_thread", "give_this_thread", "priority"]
