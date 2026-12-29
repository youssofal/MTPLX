"""What the rest of the Mac has left: memory the kernel can hand out without compressing.

The allocator guard measures the engine against its own Metal limit. That limit
is sized from total RAM when the daemon starts, so it says nothing about the
other apps on the desktop. A long cold prefill adds 10 to 15 GiB on top of the
resident weights. When an editor and two browsers already hold the rest, macOS
compresses and swaps the desktop until the UI stops answering, and nothing in
the engine notices: the engine itself is still under its limit.

Receipt (2026-09-19): a 129,050-token Pi compaction prompt, fresh daemon, 128 GB
Mac with a game editor open. The Mac froze about a minute into the prefill and
needed a hard power-off. The same prefill on a quiet desktop wires about 100 GB.

The supply figure is read from ``host_statistics64(HOST_VM_INFO64)``: free pages
(the kernel's free count already includes speculative pages), purgeable pages,
and the file-backed pages that are not speculative. Speculative pages are
counted in both the free and the file-backed counters, so they are taken
once. File-backed pages are credited in full: the kernel reclaims clean file
pages without compressing anything, and ``vm_statistics64`` has no counter for
the dirty ones, which must be written back first (the unified buffer cache
flushes them within about 30 s, and the pages MTPLX itself maps, weights and
the n-gram table, are read-only and clean). The floors below are the margin
for that dirty or busy share, and the death signature catches a Mac whose
file cache is large while its reclaim stalls anyway.
``kern.memorystatus_level`` is kept only as a coarse, reported signal: on macOS
it is ``(total - wired - compressor) / total`` (this Mac, 2026-09-27: level 96
with 3.85 GiB wired and 0.02 GiB compressed; the 2026-09-26 field report: 28
percent at 88 GiB wired + 3.7 GiB compressed, 17 percent at 92.2 + 14.7), so it
counts every app's anonymous memory as available. In that report it read 17
percent while free pages sat at 0.1 to 0.5 GiB and the compressor grew 10 GiB
in 30 s; the Macs that froze had the same shape.

The floor the Mac needs scales with what is wired: wired pages cannot be
compressed or paged, so the more the GPU holds, the less room the kernel has to
absorb a burst. A 128 GB Mac with 83 GiB wired did not recover from 3 GiB free
(the field report's freezes), and its last recorded state before freeze 3 had
5.7 GiB free two seconds before the machine stopped.

Everything here degrades to "unknown" and never to a refusal: a guard that
cannot read the machine takes no action.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

GIB = 1024**3
MIB = 1024**2

# Below the abort floor the desktop is one allocation away from a swap storm.
# On Macs >= 48 GiB three terms race (the largest wins): 1 GiB minimum, 2.5
# percent of RAM (the shipped 2026-09-20 rule), and a sixteenth of what is
# wired system-wide (83 GiB wired did not recover from 3 GiB free, and a
# sixteenth of it is 5.2 GiB; 48 GB Mac with the 27B: 1.3 GiB; 128 GB Mac
# with Flash-Next: 5.5 GiB). Below 48 GiB the admission/supply floor eases
# smoothly from ``512 MiB + wired // 48`` (at <= 16 GiB) up to the >= 48 GiB
# rule at 48 GiB, eliminating any step cliff while keeping ``wired_bytes`` and
# ``admission_floors(..., growth_bytes)`` strictly responsive at every RAM tier.
# In-flight crash detectors (``thrashing_base`` and ``compressor_full``) read
# ``crash_guard_floors``, which keeps the full ``max(1 GiB, 2.5% RAM, wired // 16)``
# ceiling intact so tightening admission headroom below 48 GiB never blinds
# swap-thrash or compressor-full aborts. The shed floor is twice the abort
# floor: the engine gives back its own reusable memory (allocator pool, idle
# session snapshots) before anyone is refused.
_ABORT_FLOOR_FRACTION = 0.025
_ABORT_FLOOR_MIN_BYTES = 1 * GIB
_ABORT_FLOOR_WIRED_DIVISOR = 16
_SMALL_MAC_RAM_FLOOR_BYTES = 16 * GIB
_SMALL_MAC_RAM_CUTOFF_BYTES = 48 * GIB
_SMALL_MAC_ABORT_FLOOR_MIN_BYTES = 512 * MIB
_SMALL_MAC_WIRED_DIVISOR = 64
_SHED_FLOOR_MULTIPLE = 2

# The death signature from the machine's own crash receipts (2026-09-03 and
# 2026-09-23): free pages near zero while the compressor or swap grows, with
# the pressure level still reading normal. Between two readings, free pages
# under the abort floor together with compressor growth at 256 MiB/s or swap
# growth at 64 MiB/s is treated as critical. Growth under 256 MiB between two
# readings (compressor or swap) is never counted, so a single page-out burst
# cannot trip it. The compaction the report's Mac survived compressed about
# 10 GiB in 30 to 60 s (170 to 340 MiB/s) at free pages of 0.1 to 0.5 GiB: at
# this line. It reads net occupancy: churn that compresses and decompresses at
# a steady total is not seen here, and falls to the supply floors instead.
# The rates come from that one Mac; other sizes are not calibrated.
_THRASH_COMPRESSOR_BYTES_PER_S = 256 * MIB
_THRASH_SWAP_BYTES_PER_S = 64 * MIB
_THRASH_MIN_GROWTH_BYTES = 256 * MIB
# Compressor growth alone is not the signature while the kernel still has a
# large clean file cache to drop (supply at or above the shed floor) and its
# free pages are not starved. macOS 27 compresses other apps' idle pages
# early and runs with few free pages: on 2026-09-29 (128 GB, Flash-Next,
# macOS 27.0.1) healthy cold prefills were aborted as "death_signature" at
# 2.4 and 1.45 GB free with 23 to 25 GB of file-backed pages (E1, 65K), and
# at 0.16 and 0.58 GB free with 17.6 to 18.2 GB of file-backed pages and swap
# flat (the E2d agent replay, 32K and 61K), the compressor growing 0.5 GB in
# 1.3 to 2.9 s. The replay's lowest healthy free reading was 109 MiB. The
# kernel defends its own free-page target (vm_page_free_target, 4,000 pages
# = 62.5 MiB on a 16 KiB-page Mac): above it the pageout daemon keeps up.
# Every recorded death was under it: the 2026-09-23 panic at 878 free pages
# (13.7 MiB), the 09-03 freeze at 0.0 GB free; the field-report freezes had
# little file cache (supply under the shed floor, where compressor growth
# counts as before), swap growth counts at the abort floor whatever the file
# cache, and runaway compression is stopped by its own line below.
_KERNEL_FREE_TARGET_FALLBACK_PAGES = 4000
_KERNEL_PAGE_SIZE_FALLBACK_BYTES = 16 * 1024
# Runaway compression during one prefill, whatever the supply reads: macOS 27
# can compress other apps' memory by tens of GB while clean file pages keep
# the supply looking healthy. 2026-09-29, 128 GB, 2.12.0, a 131,072-token
# cold prefill: the compressor grew 27 GB (32.5 GB total) with 20.6 GB still
# reading available and swap flat, the 2026-09-23 crash's pattern (57.7 GB
# compressed at the panic). The same Mac served 64K cold prefills with the
# compressor stepping about 0.3 GB/s in bursts (E1: 0.85 GB in 2.9 s) and
# ending each boot of cold 4K, 16K and 64K prefills at 4.5 to 7.5 GB
# compressed (E3, 2026-09-29), and the 128K run crossed an eighth of RAM
# (16 GiB on 128 GB) about a minute in, well before the 27 GB it reached.
# Compression that happened before the first request (a model load
# compresses 5 to 8 GB of idle pages on macOS 27) is not charged to it.
_RUNAWAY_COMPRESSOR_RAM_DIVISOR = 8
_RUNAWAY_COMPRESSOR_MIN_BYTES = 4 * GIB
# The line holds across a burst of requests, not per prefill (the
# 2026-09-29 review of 4c9da1ba: five requests that each compressed 10 GiB
# in 32 s at 1 GiB free and 16 GiB of file cache reached 55 GiB compressed
# with no check firing, because every prefill measured from its own first
# reading). The growth is measured from the lowest compressor reading of the
# current run of prefills (``CompressorEpisode``): a run ends when no prefill
# has read the Mac for five minutes, so a desktop that compresses more over
# an afternoon is never charged to one request, and compression the kernel
# gives back lowers the mark. The healthy 2026-09-29 replays (48 agent turns,
# cold 4K/16K/64K boots on Flash-Next) held the compressor at 4.5 to 7.9 GB
# from first request to teardown.
_RUNAWAY_EPISODE_QUIET_S = 300.0
# A Mac that already holds a quarter of its RAM compressed, with free pages
# under the abort floor, is past the point where another prefill is safe
# while it is still losing ground, however slowly it got there (the same
# review: 878 free pages and 58 GB compressed, swap creeping 160 MiB in
# 10 s, passed both checks because nothing grew fast). The healthy macOS 27
# readings of 2026-09-29 held 4.5 to 7.9 GB compressed on 128 GB; 2.12.0's
# 128K runaway reached 32.5 GB and the 2026-09-23 panic sat at 57.7 GB. A
# quarter is 32 GiB on 128 GB, and never under 8 GiB, so a 16 GB Mac is not
# refused for the few GB its desktop normally keeps compressed; a desktop
# that holds that much and is steady (no growth, free pages above the
# kernel's target) is not refused either (compressor_full).
_FULL_COMPRESSOR_RAM_DIVISOR = 4
_FULL_COMPRESSOR_MIN_BYTES = 8 * GIB
# At free pages under the kernel's own target, swap growth counts at any
# rate once it reaches 64 MiB within the window: the kernel is writing
# compressed memory to disk because it has nowhere else to put it (the same
# review's 160 MiB in 10 s at 878 free pages). None of the healthy replays
# read free pages under the target or grew swap.
_STARVED_SWAP_MIN_GROWTH_BYTES = 64 * MIB
# Growth is measured from every reading of the last ten seconds (and the
# newest one before them), not only from the previous reading: the per-chunk
# check reads every 0.2 s, and 320 MiB/s arriving in 80 MiB steps never grew
# 256 MiB between two adjacent readings (the 2026-09-27 review of this
# change). Ten seconds holds the guard loop's own 10 s tick.
_THRASH_WINDOW_S = 10.0


# Strictly bounded reclaimable-inactive admission credit for large Macs (>= 96 GiB)
# serving flagship models such as Flash-Next: macOS reports idle desktop apps'
# inactive anonymous pages outside free + file-backed, which falsely refused
# healthy turns (HTTP 507) or downgraded wide prefill chunks even when the
# compressor was nearly empty and swap was calm. Credited ONLY for pre-turn
# admission (NEVER for in-flight crash detectors thrashing_base / compressor_full
# / compressor_runaway / system_pressure_level), strictly disjoint from
# file-backed + purgeable pages, at 25% capped at 4 GiB and half the remaining
# safe compressor headroom, and automatically zero when free pages are starved,
# swap is heavy, or compressor occupancy reaches half of compressor_full_bytes.
_INACTIVE_CREDIT_MIN_RAM_BYTES = 96 * GIB
_INACTIVE_CREDIT_DIVISOR = 4
_INACTIVE_CREDIT_MAX_BYTES = 4 * GIB
_INACTIVE_CREDIT_MAX_SWAP_BYTES = 8 * GIB
_INACTIVE_CREDIT_ENV = "MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT"


@dataclass(frozen=True)
class SystemMemory:
    """One reading of the kernel's memory accounting.

    ``available_bytes`` is the supply: what the kernel can hand out without
    compressing or swapping (free, purgeable and file-backed pages).
    ``free_bytes`` is the part that needs no reclaim at all (free, which
    includes speculative, plus purgeable). ``level_percent`` is
    ``kern.memorystatus_level``, reported for comparison only.
    Optional ``inactive_bytes``, ``purgeable_bytes``, ``speculative_bytes``,
    and ``internal_bytes`` carry the underlying ``vm_statistics64`` breakdown
    for observability and Law-5-bounded reclaimable-inactive admission credit.
    """

    available_bytes: int
    total_bytes: int
    level_percent: int
    free_bytes: int | None = None
    file_backed_bytes: int | None = None
    wired_bytes: int | None = 0
    compressor_bytes: int | None = None
    swap_used_bytes: int | None = None
    monotonic_s: float = 0.0
    inactive_bytes: int | None = None
    purgeable_bytes: int | None = None
    speculative_bytes: int | None = None
    internal_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "available_bytes": int(self.available_bytes),
            "free_bytes": None if self.free_bytes is None else int(self.free_bytes),
            "file_backed_bytes": (
                None if self.file_backed_bytes is None else int(self.file_backed_bytes)
            ),
            "wired_bytes": None if self.wired_bytes is None else int(self.wired_bytes),
            "compressor_bytes": (
                None if self.compressor_bytes is None else int(self.compressor_bytes)
            ),
            "swap_used_bytes": (
                None if self.swap_used_bytes is None else int(self.swap_used_bytes)
            ),
            "total_bytes": int(self.total_bytes),
            "memorystatus_level": int(self.level_percent),
        }
        if self.inactive_bytes is not None:
            payload["inactive_bytes"] = int(self.inactive_bytes)
        if self.purgeable_bytes is not None:
            payload["purgeable_bytes"] = int(self.purgeable_bytes)
        if self.speculative_bytes is not None:
            payload["speculative_bytes"] = int(self.speculative_bytes)
        if self.internal_bytes is not None:
            payload["internal_bytes"] = int(self.internal_bytes)
        credit = reclaimable_inactive_credit_bytes(self)
        if credit > 0:
            payload["reclaimable_inactive_credit_bytes"] = int(credit)
        return payload


def system_memory_guard_enabled() -> bool:
    raw = os.environ.get("MTPLX_SYSTEM_MEMORY_GUARD", "1").strip().lower()
    return raw not in {"0", "off", "false", "no"}


@functools.cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    libc.mach_host_self.restype = ctypes.c_uint32
    return libc


_HOST_PORT_LOCK = threading.Lock()
_HOST_PORT: int | None = None


def _host_port() -> int:
    # One send right for the process's lifetime: every mach_host_self() call
    # adds a user reference to the host port, and the guard reads the machine
    # every few seconds for as long as the daemon runs. The lock keeps two
    # first calls on different threads from taking two.
    global _HOST_PORT
    with _HOST_PORT_LOCK:
        if _HOST_PORT is None:
            _HOST_PORT = int(_libc().mach_host_self())
        return _HOST_PORT


def _sysctl_int(name: bytes, width: int) -> int | None:
    value = ctypes.c_uint64(0) if width == 8 else ctypes.c_int32(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    rc = _libc().sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0)
    if rc != 0:
        return None
    return int(value.value)


@functools.cache
def starved_free_bytes() -> int:
    """The kernel's free-page target in bytes (vm_page_free_target pages of
    hw.pagesize): free pages under it mean the pageout daemon is not keeping
    up, which is when compressor growth is the death signature even with a
    large file cache. Read once; 4,000 pages of 16 KiB when unreadable."""

    pages = None
    page_size = None
    try:
        pages = _sysctl_int(b"vm.vm_page_free_target", 4)
        page_size = _sysctl_int(b"hw.pagesize", 8)
    except Exception:
        pass
    if not pages or pages <= 0:
        pages = _KERNEL_FREE_TARGET_FALLBACK_PAGES
    if not page_size or page_size <= 0:
        page_size = _KERNEL_PAGE_SIZE_FALLBACK_BYTES
    return int(pages) * int(page_size)


class _VMStatistics64(ctypes.Structure):
    """``struct vm_statistics64`` from ``<mach/vm_statistics.h>`` (rev2, 160 bytes).

    ``host_statistics64`` is told the buffer size in 32-bit words, so a
    shorter struct is filled only as far as it reaches, never past its end.
    """

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ("swapped_count", ctypes.c_uint64),
    ]


class _XswUsage(ctypes.Structure):
    """``struct xsw_usage`` behind ``sysctl vm.swapusage``."""

    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_int32),
    ]


_HOST_VM_INFO64 = 4
#: An answer whose wired and file pages are this near the kernel's counters was made this moment.
_FRESH_ANSWER_PAGES = 2048
#: The last answer, and what ``free_count`` held in the last fresh one that no counter shows: the unused tag memory of an M5,
#: else next to nothing.
_last_answer = b""
_uncounted_free_pages = 0
#: Whether the last reading came from the kernel's own counters (/health, ``memory_guard``). None before the first one.
live_counters: bool | None = None


def _live_pages() -> tuple[int | None, ...]:
    """Free, read ahead, purgeable, file and wired pages from the kernel's own counters. None: this macOS lacks that one."""

    def count(name: bytes) -> int | None:
        return _sysctl_int(b"vm.page_" + name, 8)  # some are four bytes wide and some eight, not the same ones everywhere

    wired = count(b"wire_count")
    if wired is None:  # macOS 27
        wired = count(b"wired_count")
    return (*map(count, (b"free_count", b"speculative_count", b"purgeable_count", b"pageable_external_count")), wired)


def _use_live_counters(info: _VMStatistics64) -> None:
    """Replace what the supply and its floors are made of by the kernel's own counters, which are never old.

    macOS answers ``host_statistics64`` afresh two to ten times a second, for all programs together, then it repeats its
    last answer until that second is over (XNU, ``rate_limit_host_statistics``; on 29 December 2026 422 questions in three
    seconds brought 26 answers, one of them for 690 ms). Whoever makes room asks several times in a row: the engine gave
    back gigabytes, saw nothing of them, let the next chat go too, and in the end refused a prompt that had the room."""

    global _last_answer, _uncounted_free_pages, live_counters
    live, before = _live_pages(), live_counters
    live_counters = None not in live
    if not live_counters:
        if before is not False:
            logger.warning(
                "This macOS lacks a memory counter (free, read ahead, purgeable, file, wired pages: %s). Free memory is read from "
                "an answer up to a second old, and a prompt can be refused that has the room.", live
            )
        return
    free, ahead, purgeable, files, wired = live
    answer = bytes(info)
    if answer != _last_answer and abs(info.wire_count - wired) + abs(info.external_page_count - files) < _FRESH_ANSWER_PAGES:
        _uncounted_free_pages = max(0, info.free_count - free - ahead)
    _last_answer = answer
    info.free_count = free + ahead + _uncounted_free_pages
    info.speculative_count, info.purgeable_count = ahead, purgeable
    info.external_page_count, info.wire_count = files, wired


def _read_vm_statistics() -> tuple[_VMStatistics64, int] | None:
    libc = _libc()
    host = _host_port()
    info = _VMStatistics64()
    count = ctypes.c_uint32(ctypes.sizeof(_VMStatistics64) // 4)
    rc = libc.host_statistics64(
        ctypes.c_uint32(host),
        _HOST_VM_INFO64,
        ctypes.byref(info),
        ctypes.byref(count),
    )
    if rc != 0:
        return None
    _use_live_counters(info)
    page = ctypes.c_size_t(0)
    if libc.host_page_size(ctypes.c_uint32(host), ctypes.byref(page)) != 0:
        return None
    if int(page.value) <= 0:
        return None
    return info, int(page.value)


def _read_swap_used_bytes() -> int | None:
    usage = _XswUsage()
    size = ctypes.c_size_t(ctypes.sizeof(usage))
    rc = _libc().sysctlbyname(
        b"vm.swapusage", ctypes.byref(usage), ctypes.byref(size), None, 0
    )
    if rc != 0:
        return None
    return int(usage.xsu_used)


def _supply_from_statistics(info: _VMStatistics64, page: int) -> tuple[int, int]:
    """(free_bytes, file_backed_bytes) from one ``vm_statistics64`` reading.

    ``free_count`` already includes the speculative pages, and so does
    ``external_page_count`` (a speculative page is a file page read ahead):
    the file-backed credit leaves them out so they count once.
    """

    speculative = int(info.speculative_count)
    free = (int(info.free_count) + int(info.purgeable_count)) * int(page)
    file_backed = max(0, int(info.external_page_count) - speculative) * int(page)
    return free, file_backed


def _read_kernel() -> SystemMemory | None:
    total = _sysctl_int(b"hw.memsize", 8)
    if total is None or total <= 0:
        return None
    stats = _read_vm_statistics()
    if stats is None:
        return None
    info, page = stats
    free, file_backed = _supply_from_statistics(info, page)
    level = _sysctl_int(b"kern.memorystatus_level", 4)
    return SystemMemory(
        available_bytes=min(int(total), free + file_backed),
        total_bytes=int(total),
        level_percent=int(level) if level is not None and 0 <= level <= 100 else -1,
        free_bytes=free,
        file_backed_bytes=file_backed,
        wired_bytes=int(info.wire_count) * page,
        compressor_bytes=int(info.compressor_page_count) * page,
        swap_used_bytes=_read_swap_used_bytes(),
        monotonic_s=time.monotonic(),
        inactive_bytes=int(info.inactive_count) * page,
        purgeable_bytes=int(info.purgeable_count) * page,
        speculative_bytes=int(info.speculative_count) * page,
        internal_bytes=int(info.internal_page_count) * page,
    )


# Swappable for tests and for the rehearsal switch below; production reads the
# kernel.
_reader: Callable[[], SystemMemory | None] = _read_kernel


def _parse_bytes(raw: str) -> int | None:
    text = raw.strip().upper()
    if not text:
        return None
    scale = 1
    for suffix, factor in (("K", 1024), ("M", 1024**2), ("G", GIB)):
        if text.endswith(suffix + "IB"):
            text, scale = text[:-3], factor
            break
        if text.endswith(suffix + "B"):
            text, scale = text[:-2], factor
            break
        if text.endswith(suffix):
            text, scale = text[:-1], factor
            break
    try:
        return int(float(text) * scale)
    except ValueError:
        return None


def read_system_memory() -> SystemMemory | None:
    """The kernel's reading, or None when it cannot be read or the guard is off.

    ``MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES`` replaces the supply
    figure with a fixed value (free pages are capped at it too) so the shed,
    refuse and abort paths can be exercised on a machine that is not actually
    short of memory.
    """

    if not system_memory_guard_enabled():
        return None
    try:
        reading = _reader()
    except Exception:
        return None
    if reading is None:
        return None
    rehearsal = _parse_bytes(
        os.environ.get("MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES", "")
    )
    if rehearsal is not None:
        available = max(0, min(int(rehearsal), reading.total_bytes))
        free = reading.free_bytes
        return SystemMemory(
            available_bytes=available,
            total_bytes=reading.total_bytes,
            level_percent=int(available * 100 // reading.total_bytes),
            free_bytes=None if free is None else min(int(free), available),
            file_backed_bytes=reading.file_backed_bytes,
            wired_bytes=reading.wired_bytes,
            compressor_bytes=reading.compressor_bytes,
            swap_used_bytes=reading.swap_used_bytes,
            monotonic_s=reading.monotonic_s,
        )
    return reading


def system_memory_floors(total_bytes: int, wired_bytes: int | None = 0) -> tuple[int, int]:
    """(shed_floor_bytes, abort_floor_bytes) for a machine of this size and wiring.

    Macs at or above 48 GiB use ``max(1 GiB, 2.5% RAM, wired // 16)``. Smaller
    Macs ease smoothly (quadratic ease-in) from ``512 MiB + wired // 64`` (at
    <= 16 GiB) up to the 48 GiB curve without any step cliff, preserving
    headroom on 24–36 GiB Macs while keeping wired growth strictly reflected
    on every 8–36 GiB tier.
    """

    wired = max(0, int(wired_bytes or 0))
    abort = _parse_bytes(os.environ.get("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", ""))
    if abort is None or abort <= 0:
        total = max(0, int(total_bytes))
        large_abort = max(
            _ABORT_FLOOR_MIN_BYTES,
            int(total * _ABORT_FLOOR_FRACTION),
            wired // _ABORT_FLOOR_WIRED_DIVISOR,
        )
        if total >= _SMALL_MAC_RAM_CUTOFF_BYTES:
            abort = large_abort
        else:
            small_abort = _SMALL_MAC_ABORT_FLOOR_MIN_BYTES + wired // _SMALL_MAC_WIRED_DIVISOR
            if total <= _SMALL_MAC_RAM_FLOOR_BYTES:
                abort = small_abort
            else:
                span = _SMALL_MAC_RAM_CUTOFF_BYTES - _SMALL_MAC_RAM_FLOOR_BYTES
                offset = total - _SMALL_MAC_RAM_FLOOR_BYTES
                abort = small_abort + (large_abort - small_abort) * (offset * offset) // (span * span)
    shed = _parse_bytes(os.environ.get("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", ""))
    if shed is None or shed <= 0:
        # Sub-48 GiB Macs ease abort_floor below wired // 16 so valid fits are
        # not refused with 507, while proactive shedding still engages at
        # wired // 8 so MLX's pool and idle SessionBank entries yield BEFORE
        # macOS starts compressing and swapping.
        shed = max(
            abort * _SHED_FLOOR_MULTIPLE,
            wired // (_ABORT_FLOOR_WIRED_DIVISOR // _SHED_FLOOR_MULTIPLE),
        )
    return int(max(shed, abort)), int(abort)


def crash_guard_floors(total_bytes: int, wired_bytes: int | None = 0) -> tuple[int, int]:
    """(shed_ceiling_bytes, free_ceiling_bytes) for in-flight crash detectors
    (``thrashing_base`` and ``compressor_full``).

    Decoupled from the lowered sub-48 GiB admission/supply floor so smaller
    Macs never blind swap-out thrashing or full-compressor aborts in the
    ``512 MiB .. wired // 16`` danger zone. Always at least as high as both
    ``system_memory_floors`` and ``max(1 GiB, 2.5% RAM, wired // 16)``.
    """

    shed_floor, abort_floor = system_memory_floors(total_bytes, wired_bytes)
    total = max(0, int(total_bytes))
    wired = max(0, int(wired_bytes or 0))
    guard_abort = max(
        abort_floor,
        _ABORT_FLOOR_MIN_BYTES,
        int(total * _ABORT_FLOOR_FRACTION),
        wired // _ABORT_FLOOR_WIRED_DIVISOR,
    )
    guard_shed = max(shed_floor, guard_abort * _SHED_FLOOR_MULTIPLE)
    return int(guard_shed), int(guard_abort)


def reading_floors(reading: SystemMemory) -> tuple[int, int]:
    """The floors that apply to one reading (its RAM and its wired memory)."""

    return system_memory_floors(reading.total_bytes, reading.wired_bytes)


def admission_floors(reading: SystemMemory, growth_bytes: int) -> tuple[int, int]:
    """The floors a request is admitted against: the reading's, with the
    request's own growth counted as wired.

    What the engine allocates is wired memory in the kernel's accounting
    (2026-09-27 validation, 128 GB, Flash-Next: wired went from 4.4 GB to
    83.6 GB with the model loaded, swung between 85.9 and 93.2 GB across the
    turns, and fell back to 4.4 GB when the server stopped), and the floors
    grow with what is wired. By the end of a prefill the floor the per-chunk
    check reads has risen with the newly wired memory, so the admission holds
    the same line across every RAM tier: a request admitted within that
    distance of the abort floor would otherwise trip late in its own prefill.
    Even when the reading omits a baseline wired figure (``None`` or ``0``),
    the request's own ``growth_bytes`` will become wired memory and must still
    be counted against the floor (especially on sub-48 GiB Macs where wired
    growth always raises the abort floor).
    """

    wired = max(0, int(reading.wired_bytes or 0)) + max(0, int(growth_bytes))
    return system_memory_floors(reading.total_bytes, wired)


def _grew_fast(now: int | None, then: int | None, elapsed: float, rate: float) -> bool:
    if now is None or then is None or elapsed <= 0:
        return False
    growth = int(now) - int(then)
    return growth >= _THRASH_MIN_GROWTH_BYTES and growth / elapsed >= rate


def thrashing_base(
    reading: SystemMemory | None,
    previous: SystemMemory | Sequence[SystemMemory | None] | None,
) -> SystemMemory | None:
    """The earlier reading the death signature is measured from, or None.

    The signature: free pages under the crash-guard free ceiling while swap
    grew fast since one of the ``previous`` readings (one reading, or several
    from a ``ReadingWindow``), or while the compressor grew fast and either
    the supply is under the crash-guard shed ceiling or free pages are
    starved; and free pages under the kernel's target while swap grew 64 MiB
    at any rate. Needs the page counters; anything missing reads as not
    thrashing.
    """

    if reading is None or previous is None:
        return None
    if reading.free_bytes is None:
        return None
    guard_shed, guard_abort = crash_guard_floors(
        reading.total_bytes, reading.wired_bytes
    )
    free = int(reading.free_bytes)
    if free >= guard_abort:
        return None
    starved = free < starved_free_bytes()
    # Compression counts when the kernel has little else to reclaim or its
    # free pages are under its own target; with a large clean file cache and
    # free pages above the target it is the kernel's own choice (see
    # starved_free_bytes), bounded by the runaway line. Swap always does.
    compression_counts = int(reading.available_bytes) < guard_shed or starved
    earlier = [previous] if isinstance(previous, SystemMemory) else list(previous)
    for base in earlier:
        if base is None or base is reading:
            continue
        elapsed = float(reading.monotonic_s) - float(base.monotonic_s)
        if (
            compression_counts
            and _grew_fast(
                reading.compressor_bytes,
                base.compressor_bytes,
                elapsed,
                _THRASH_COMPRESSOR_BYTES_PER_S,
            )
        ) or _grew_fast(
            reading.swap_used_bytes,
            base.swap_used_bytes,
            elapsed,
            _THRASH_SWAP_BYTES_PER_S,
        ):
            return base
        if (
            starved
            and elapsed > 0
            and reading.swap_used_bytes is not None
            and base.swap_used_bytes is not None
            and int(reading.swap_used_bytes) - int(base.swap_used_bytes)
            >= _STARVED_SWAP_MIN_GROWTH_BYTES
        ):
            return base
    return None


def compressor_runaway_bytes(total_bytes: int) -> int:
    """Compressor growth within one prefill that stops it (an eighth of RAM)."""

    return max(
        _RUNAWAY_COMPRESSOR_MIN_BYTES,
        int(total_bytes) // _RUNAWAY_COMPRESSOR_RAM_DIVISOR,
    )


def compressor_runaway(
    reading: SystemMemory | None, baseline: SystemMemory | None
) -> bool:
    """Whether the compressor grew past the runaway line since ``baseline``
    (the run of prefills' lowest reading, ``CompressorEpisode``). Missing
    counters read as no runaway."""

    if reading is None or baseline is None or reading is baseline:
        return False
    if reading.compressor_bytes is None or baseline.compressor_bytes is None:
        return False
    growth = int(reading.compressor_bytes) - int(baseline.compressor_bytes)
    return growth >= compressor_runaway_bytes(reading.total_bytes)


class CompressorEpisode:
    """The lowest compressor reading of the current run of prefills.

    Every prefill's per-chunk check adds its readings (``note``); the one
    returned is what the runaway line measures from. A reading more than
    ``quiet_s`` after the previous one starts a new run, so what the desktop
    compresses between bursts of work (or while a model loads) is never
    charged to a request, and compression the kernel gives back lowers the
    mark. One per server; thread-safe."""

    def __init__(self, quiet_s: float = _RUNAWAY_EPISODE_QUIET_S) -> None:
        self.quiet_s = float(quiet_s)
        self._lock = threading.Lock()
        self._base: SystemMemory | None = None
        self._last_s: float | None = None

    def note(self, reading: SystemMemory | None) -> SystemMemory | None:
        if reading is None or reading.compressor_bytes is None:
            with self._lock:
                return self._base
        now_s = float(reading.monotonic_s)
        with self._lock:
            base = self._base
            if (
                base is None
                or base.compressor_bytes is None
                or self._last_s is None
                or now_s - self._last_s > self.quiet_s
                or int(reading.compressor_bytes) < int(base.compressor_bytes)
            ):
                self._base = reading
            # Two prefills can note out of order by a few milliseconds; the
            # run's clock only moves forward.
            self._last_s = now_s if self._last_s is None else max(self._last_s, now_s)
            return self._base

    def restart(self, reading: SystemMemory | None) -> None:
        """Start a new run at ``reading``: a request the runaway line refused
        ends the run it measured. Otherwise a client retrying within five
        minutes would be refused at its first chunk for as long as the
        compressed pages stay compressed, whatever the Mac gave back; its
        retries are measured from here, and a Mac that keeps compressing
        meets the line again or the quarter-of-RAM line."""

        if reading is None or reading.compressor_bytes is None:
            return
        with self._lock:
            self._base = reading
            now_s = float(reading.monotonic_s)
            self._last_s = now_s if self._last_s is None else max(self._last_s, now_s)


def compressor_full_bytes(total_bytes: int) -> int:
    """Compressed memory that, with free pages under the abort floor, is
    already too much for another prefill (a quarter of RAM, at least 8 GiB)."""

    return max(
        _FULL_COMPRESSOR_MIN_BYTES,
        int(total_bytes) // _FULL_COMPRESSOR_RAM_DIVISOR,
    )


def compressor_full(
    reading: SystemMemory | None,
    previous: SystemMemory | Sequence[SystemMemory | None] | None = None,
) -> bool:
    """Whether the Mac already holds ``compressor_full_bytes`` compressed,
    with free pages under the crash-guard free ceiling, and is still losing
    ground: free pages under the kernel's target, or the compressor (256 MiB)
    or swap (64 MiB) grew since one of the ``previous`` readings, at any rate.
    A desktop that holds that much compressed and is steady is not refused (a
    heavy 64 GB desktop can keep 16 GB compressed); one a request keeps
    compressing is, however slowly it got there. Missing counters read as
    not full."""

    if reading is None or reading.free_bytes is None:
        return False
    if reading.compressor_bytes is None:
        return False
    _guard_shed, guard_abort = crash_guard_floors(
        reading.total_bytes, reading.wired_bytes
    )
    free = int(reading.free_bytes)
    if free >= guard_abort or int(reading.compressor_bytes) < compressor_full_bytes(
        reading.total_bytes
    ):
        return False
    if free < starved_free_bytes():
        return True
    if previous is None:
        return False
    earlier = [previous] if isinstance(previous, SystemMemory) else list(previous)
    for base in earlier:
        if base is None or base is reading:
            continue
        if float(reading.monotonic_s) <= float(base.monotonic_s):
            continue
        if (
            base.compressor_bytes is not None
            and int(reading.compressor_bytes) - int(base.compressor_bytes)
            >= _THRASH_MIN_GROWTH_BYTES
        ):
            return True
        if (
            reading.swap_used_bytes is not None
            and base.swap_used_bytes is not None
            and int(reading.swap_used_bytes) - int(base.swap_used_bytes)
            >= _STARVED_SWAP_MIN_GROWTH_BYTES
        ):
            return True
    return False


def memory_thrashing(
    reading: SystemMemory | None,
    previous: SystemMemory | Sequence[SystemMemory | None] | None,
) -> bool:
    """Whether ``reading`` shows the death signature (``thrashing_base``)."""

    return thrashing_base(reading, previous) is not None


class ReadingWindow:
    """The readings of the last ``window_s`` seconds, plus the newest one
    before them, for ``memory_thrashing``. One per reader: the guard loop
    keeps one, and each prefill's per-chunk check keeps its own."""

    def __init__(self, window_s: float = _THRASH_WINDOW_S) -> None:
        self.window_s = float(window_s)
        self._readings: list[SystemMemory] = []

    def readings(self) -> list[SystemMemory]:
        return list(self._readings)

    def add(self, reading: SystemMemory | None) -> None:
        if reading is None:
            return
        self._readings.append(reading)
        now_s = float(reading.monotonic_s)
        # Keep the newest reading older than the window: at the loop's 10 s
        # tick it is the only earlier one.
        while (
            len(self._readings) > 2
            and now_s - float(self._readings[1].monotonic_s) >= self.window_s
        ):
            self._readings.pop(0)


def system_pressure_level(
    reading: SystemMemory | None,
    previous: SystemMemory | Sequence[SystemMemory | None] | None = None,
) -> int:
    """Map a reading onto the guard's scale: 1 normal, 2 warning, 4 critical."""

    if reading is None:
        return 1
    shed_floor, abort_floor = reading_floors(reading)
    if memory_thrashing(reading, previous) or compressor_full(reading, previous):
        return 4
    if reading.available_bytes < abort_floor:
        return 4
    if reading.available_bytes < shed_floor:
        return 2
    return 1


def reclaimable_inactive_credit_bytes(reading: SystemMemory | None) -> int:
    """Law-5-bounded admission credit for strictly disjoint idle inactive pages.

    On >= 96 GiB Macs (e.g. 128 GiB M5 Max serving Flash-Next with ~84-88 GiB
    wired), idle desktop apps can leave 10-20 GiB in ``inactive_count`` that
    are anonymous (not file-backed) and compressible by macOS without swapping.
    Crediting zero of that memory falsely refuses valid turns (HTTP 507) or
    downgrades 4,096-row wide prefill chunks when the Mac is completely calm.

    Strict Law-5 invariants (returns ``0`` if ANY fails):
    1. ``MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT`` is enabled (default on).
    2. ``reading.total_bytes >= 96 GiB`` (small 8-64 GiB Macs stay untouched).
    3. ``inactive_bytes``, ``free_bytes``, and ``compressor_bytes`` are present.
    4. ``free_bytes >= starved_free_bytes()`` (pageout daemon is keeping up).
    5. ``compressor_bytes < compressor_full_bytes(total) // 2`` (compressor has
       ample headroom — < 16 GiB on 128 GiB).
    6. ``swap_used_bytes`` (if present) is ``< 8 GiB`` (no heavy swap).
    7. Only strictly disjoint inactive anonymous bytes are eligible:
       ``max(0, inactive_bytes - file_backed_bytes - purgeable_bytes)`` (zero
       double-counting with ``available_bytes``).
    8. Credited at 25%, capped at ``min(4 GiB, compressor_headroom // 2)``.

    NEVER used by ``thrashing_base``, ``compressor_runaway``, ``compressor_full``,
    ``crash_guard_floors``, or ``system_pressure_level``.
    """

    if reading is None:
        return 0
    raw = os.environ.get(_INACTIVE_CREDIT_ENV, "1").strip().lower()
    if raw in {"0", "off", "false", "no"}:
        return 0
    if int(reading.total_bytes) < _INACTIVE_CREDIT_MIN_RAM_BYTES:
        return 0
    if (
        reading.inactive_bytes is None
        or reading.free_bytes is None
        or reading.compressor_bytes is None
    ):
        return 0
    if int(reading.inactive_bytes) <= 0:
        return 0
    if int(reading.free_bytes) < starved_free_bytes():
        return 0
    if (
        reading.swap_used_bytes is not None
        and int(reading.swap_used_bytes) >= _INACTIVE_CREDIT_MAX_SWAP_BYTES
    ):
        return 0
    safe_comp_ceiling = compressor_full_bytes(int(reading.total_bytes)) // 2
    comp = max(0, int(reading.compressor_bytes))
    if comp >= safe_comp_ceiling:
        return 0
    file_backed = max(0, int(reading.file_backed_bytes or 0))
    purgeable = max(0, int(reading.purgeable_bytes or 0))
    inactive_anon_min = max(0, int(reading.inactive_bytes) - file_backed - purgeable)
    if inactive_anon_min <= 0:
        return 0
    comp_headroom = safe_comp_ceiling - comp
    return int(
        min(
            inactive_anon_min // _INACTIVE_CREDIT_DIVISOR,
            _INACTIVE_CREDIT_MAX_BYTES,
            comp_headroom // 2,
        )
    )


def effective_admission_available_bytes(reading: SystemMemory | None) -> int:
    """Supply used by pre-turn admission: ``available_bytes`` plus bounded inactive credit."""

    if reading is None:
        return 0
    return int(
        min(
            int(reading.total_bytes),
            max(0, int(reading.available_bytes)) + reclaimable_inactive_credit_bytes(reading),
        )
    )


def admission_shortfall_bytes(
    reading: SystemMemory | None, *, growth_bytes: int, floor: str
) -> int:
    """How far a request's growth would take the Mac's supply under a floor.

    ``floor="shed"``: a request that would leave less than the shed floor
    runs only after the engine gives back its own reusable memory (the
    allocator pool, then idle session state) and the Mac is read again.
    ``floor="abort"``: one that would still leave less than the abort floor
    after that is refused. The request is charged once, for its own growth:
    the per-chunk supply check and the death signature are what catch an
    estimate that was wrong, not a second copy of the request held in
    reserve (2026-09-27 validation, 128 GB, Flash-Next, 12 GB of apps open:
    a request-sized margin refused an 18K turn that left 9.4 GB free after
    its growth, over a 6.0 GB abort floor). The floors are the ones the Mac
    will have once the growth is wired (``admission_floors``). On >= 96 GiB
    Macs with a calm compressor and healthy free pages, strictly disjoint
    idle inactive anonymous pages receive a bounded credit
    (``reclaimable_inactive_credit_bytes``) so valid Flash-Next turns are not
    falsely refused with HTTP 507. Zero means it fits, and an unreadable
    machine never reports a shortfall.
    """

    if floor not in {"shed", "abort"}:
        raise ValueError(f"floor must be 'shed' or 'abort', not {floor!r}")
    if reading is None:
        return 0
    growth = max(0, int(growth_bytes))
    shed_floor, abort_floor = admission_floors(reading, growth)
    line = shed_floor if floor == "shed" else abort_floor
    return max(0, growth + int(line) - effective_admission_available_bytes(reading))


__all__ = [
    "CompressorEpisode",
    "ReadingWindow",
    "SystemMemory",
    "admission_floors",
    "admission_shortfall_bytes",
    "compressor_full",
    "compressor_full_bytes",
    "compressor_runaway",
    "compressor_runaway_bytes",
    "crash_guard_floors",
    "effective_admission_available_bytes",
    "memory_thrashing",
    "read_system_memory",
    "reclaimable_inactive_credit_bytes",
    "thrashing_base",
    "reading_floors",
    "starved_free_bytes",
    "system_memory_floors",
    "system_memory_guard_enabled",
    "system_pressure_level",
]
