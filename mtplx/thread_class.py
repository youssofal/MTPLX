"""The processor class of the threads beside a round, so that a build on the same Mac does not slow the model.

macOS lets a thread's class count only in a process that has a role. A process that another program
starts (the app, a terminal, a coding agent) has none, and there the two upper classes are treated like
the ordinary one: the thread that drives the GPU then waits its turn among all the compilers of a build.
So a process that serves a model first says that it is an application. The app in front still ranks
above it, so its display and typing keep the right of way.

The model's thread alone is not enough. Python threads share one lock, and one that loses its core to a
compiler while it holds the lock holds up the model until it runs again: 15 to 90 ms, measured while a
finished chat was being saved. So all of them rank alike.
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
ROUND = "user_interactive"
ORDINARY = 31  # what the kernel gives a program that asks for nothing
_TASK_CATEGORY_POLICY = 1
_TASK_DEFAULT_APPLICATION = 7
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
def _become_application() -> bool:
    system = _system()
    role = ctypes.c_int(_TASK_DEFAULT_APPLICATION)
    this_process = ctypes.c_uint32.in_dll(system, "mach_task_self_")
    return system.task_policy_set(this_process, _TASK_CATEGORY_POLICY, ctypes.byref(role), 1) == 0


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


def give_this_thread(name: str) -> int | None:
    """Put the calling thread into class ``name``. Returns the priority it really has now."""

    if sys.platform != "darwin":
        return None
    _become_application()
    _system().pthread_set_qos_class_self_np(CLASSES[name], 0)
    return priority()


@functools.cache
def give_every_new_thread(name: str) -> None:
    """From now on every Python thread of this process starts in class ``name``, a library's too."""

    start = threading.Thread.start

    def start_in_class(thread: threading.Thread) -> None:
        run = thread.run

        def run_in_class() -> None:
            del thread.run  # or the thread would keep itself alive
            give_this_thread(name)
            run()

        thread.run = run_in_class
        start(thread)

    threading.Thread.start = start_in_class


__all__ = ["CLASSES", "ORDINARY", "ROUND", "give_every_new_thread", "give_this_thread", "priority"]
