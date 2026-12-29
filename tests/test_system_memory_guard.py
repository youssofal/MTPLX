"""The desktop's share of memory: the guard that looks past the engine's own limit.

Receipt (2026-09-19): a 129,050-token Pi compaction prompt on a fresh daemon,
128 GB Mac, a game editor and two browsers open. The engine stayed under its
Metal limit the whole time, macOS reported "normal" pressure, and the Mac froze
about a minute into the prefill. These tests pin the three places the kernel's
available-memory figure now acts: the reading itself, prefill admission, and the
guard loop's level.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import mtplx.server.openai as srv
import mtplx.system_memory as sm
from ctypes import sizeof as ctypes_sizeof

GIB = 1024**3
MIB = 1024**2
RAM = 128 * GIB
LIMIT = 96 * GIB
KV_PER_TOKEN = 24576
AUX_PER_TOKEN = 7872
PER_TOKEN = KV_PER_TOKEN + AUX_PER_TOKEN


@pytest.fixture(autouse=True)
def _served_prefill_is_chunked(monkeypatch):
    # The admission prices the rows each prefill forward runs. The served
    # profiles (sustained, turbo) prefill in chunks; without the flag a
    # prompt is one forward and is priced as one.
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")


def _reading(available_gib: float, total: int = RAM) -> sm.SystemMemory:
    available = int(available_gib * GIB)
    return sm.SystemMemory(
        available_bytes=available,
        total_bytes=total,
        level_percent=int(available * 100 // total),
    )


def _install(monkeypatch, available_gib: float | None, total: int = RAM) -> None:
    monkeypatch.setattr(
        sm,
        "_reader",
        (lambda: None)
        if available_gib is None
        else (lambda: _reading(available_gib, total)),
    )


class TestReading:
    def test_the_real_kernel_answers_on_this_mac(self):
        reading = sm._read_kernel()
        assert reading is not None
        assert reading.total_bytes >= 8 * GIB
        assert 0 <= reading.available_bytes <= reading.total_bytes
        # The supply is what the kernel hands out without compressing:
        # free (speculative included) and purgeable pages plus file cache.
        assert reading.free_bytes is not None
        assert reading.file_backed_bytes is not None
        assert reading.available_bytes == min(
            reading.total_bytes, reading.free_bytes + reading.file_backed_bytes
        )
        assert reading.wired_bytes > 0
        assert reading.compressor_bytes is not None
        assert reading.swap_used_bytes is not None

    def test_the_level_is_not_free_memory(self):
        """kern.memorystatus_level is (total - wired - compressor) / total.

        It counts every app's anonymous pages as available, which is why the
        guard no longer reads its supply from it (the old test asserted that
        available == total x level / 100, the defect this replaces).
        """

        reading = sm._read_kernel()
        assert reading is not None
        unwired = reading.total_bytes - reading.wired_bytes - int(reading.compressor_bytes)
        assert abs(reading.level_percent - unwired * 100 / reading.total_bytes) <= 3

    def test_kill_switch_reads_unknown(self, monkeypatch):
        _install(monkeypatch, 40)
        monkeypatch.setenv("MTPLX_SYSTEM_MEMORY_GUARD", "0")
        assert sm.read_system_memory() is None

    def test_the_struct_matches_apples_rev2_layout(self):
        """``struct vm_statistics64`` (mach/vm_statistics.h, rev2): 160 bytes,
        aligned to 8, and the offsets the supply reads."""

        layout = sm._VMStatistics64
        assert ctypes_sizeof(layout) == 160
        offsets = {
            "free_count": 0,
            "active_count": 4,
            "inactive_count": 8,
            "wire_count": 12,
            "zero_fill_count": 16,
            "purges": 80,
            "purgeable_count": 88,
            "speculative_count": 92,
            "decompressions": 96,
            "swapouts": 120,
            "compressor_page_count": 128,
            "throttled_count": 132,
            "external_page_count": 136,
            "internal_page_count": 140,
            "total_uncompressed_pages_in_compressor": 144,
            "swapped_count": 152,
        }
        for name, offset in offsets.items():
            assert getattr(layout, name).offset == offset, name
        # host_statistics64 is told the buffer size in 32-bit words.
        assert ctypes_sizeof(layout) // 4 == 40

    @pytest.mark.parametrize("wired", [b"vm.page_wire_count", b"vm.page_wired_count"])  # macOS 12 to 26, and 27
    def test_memory_given_back_shows_while_macos_repeats_its_last_answer(self, monkeypatch, caplog, wired):
        """macOS answers two to ten questions a second afresh, then repeats its last answer until the second is over. On 29
        December 2026 1.5 GB were given back: the kernel's counters showed them at once, the answer 900 ms later."""

        page = 16384

        def pages(gib):
            return int(gib * GIB) // page

        counters = {
            b"vm.page_free_count": pages(2), b"vm.page_speculative_count": pages(1), b"vm.page_purgeable_count": pages(0.5),
            b"vm.page_pageable_external_count": pages(8), wired: pages(80),
        }  # fmt: skip
        monkeypatch.setattr(sm, "_sysctl_int", lambda name, width: counters.get(name))
        monkeypatch.setattr(sm, "_uncounted_free_pages", 0)
        monkeypatch.setattr(sm, "_last_answer", b"")
        monkeypatch.setattr(sm, "live_counters", None)

        def supply():
            answer = sm._VMStatistics64()  # as the counters stood at first; "free" also holds 0.25 GiB no counter shows
            answer.free_count, answer.speculative_count, answer.purgeable_count = pages(3.25), pages(1), pages(0.5)
            answer.external_page_count, answer.wire_count = pages(8), pages(80)
            sm._use_live_counters(answer)
            return *sm._supply_from_statistics(answer, page), answer.wire_count * page

        assert supply() == (3.75 * GIB, 7 * GIB, 80 * GIB)
        counters[b"vm.page_free_count"] += pages(4)
        counters[wired] -= pages(4)
        assert supply() == (7.75 * GIB, 7 * GIB, 76 * GIB)
        counters[b"vm.page_free_count"] -= pages(5)  # and what other programs take shows as soon
        assert supply()[0] == 2.75 * GIB
        counters[wired] += pages(4)  # also where neither the wired nor the file pages have moved since the answer
        counters[b"vm.page_free_count"] += pages(3)
        assert supply()[0] == 5.75 * GIB
        assert sm.live_counters is True and not caplog.records
        del counters[b"vm.page_purgeable_count"]  # a macOS without one of them: its answer as it is, and the log says so once
        assert supply() == supply() == (3.75 * GIB, 7 * GIB, 80 * GIB)
        assert sm.live_counters is False and len(caplog.records) == 1

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS's own counters")
    def test_this_macos_tells_every_counter(self):
        """Their width differs: on macOS 27 the purgeable pages have eight bytes, and asked for four it said nothing."""

        info, page = sm._read_vm_statistics()
        assert sm.live_counters is True
        free, ahead, purgeable, files, wired = live = sm._live_pages()
        assert min(live) >= 0 and free + files + wired > 0
        assert abs(info.external_page_count - files) * page < 2 * GIB and abs(info.wire_count - wired) * page < 8 * GIB

    def test_speculative_pages_count_once(self):
        """The 2026-09-27 review: free_count and external_page_count both
        include the speculative pages, so adding them counted those twice.
        4 GiB free (3 GiB of it speculative) and 8 GiB of file pages is
        9 GiB the kernel can hand out, not 12."""

        page = 16384
        stats = sm._VMStatistics64()
        stats.free_count = 4 * GIB // page
        stats.speculative_count = 3 * GIB // page
        stats.external_page_count = 8 * GIB // page
        stats.purgeable_count = 0
        free, file_backed = sm._supply_from_statistics(stats, page)
        assert free == 4 * GIB
        assert file_backed == 5 * GIB
        # At 88 GiB wired the 11 GiB shed floor is short by 2 GiB: WARNING,
        # where the double count read normal.
        reading = sm.SystemMemory(
            available_bytes=free + file_backed,
            total_bytes=RAM,
            level_percent=30,
            free_bytes=free,
            file_backed_bytes=file_backed,
            wired_bytes=88 * GIB,
        )
        assert sm.system_pressure_level(reading) == 2
        # An 8 GiB request is held to the 12 GiB shed floor the Mac will
        # have once those 8 GiB are wired.
        assert sm.admission_shortfall_bytes(
            reading, growth_bytes=8 * GIB, floor="shed"
        ) == 8 * GIB + 12 * GIB - 9 * GIB

    def test_purgeable_pages_are_free(self):
        page = 16384
        stats = sm._VMStatistics64()
        stats.free_count = GIB // page
        stats.purgeable_count = 2 * GIB // page
        free, file_backed = sm._supply_from_statistics(stats, page)
        assert (free, file_backed) == (3 * GIB, 0)

    def test_a_reader_that_raises_reads_unknown(self, monkeypatch):
        def boom():
            raise OSError("sysctl refused")

        monkeypatch.setattr(sm, "_reader", boom)
        assert sm.read_system_memory() is None

    def test_rehearsal_replaces_the_available_figure_only(self, monkeypatch):
        _install(monkeypatch, 40)
        monkeypatch.setenv("MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES", "2G")
        reading = sm.read_system_memory()
        assert reading is not None
        assert reading.available_bytes == 2 * GIB
        assert reading.total_bytes == RAM

    @pytest.mark.parametrize(
        "raw, expected",
        [("1073741824", GIB), ("2G", 2 * GIB), ("2GiB", 2 * GIB), ("512M", 512 * 1024**2),
         ("1.5g", int(1.5 * GIB)), ("", None), ("lots", None)],
    )
    def test_byte_sizes_parse(self, raw, expected):
        assert sm._parse_bytes(raw) == expected


class TestFloorsAndLevel:
    def test_floors_scale_with_the_machine_and_never_vanish(self):
        shed, abort = sm.system_memory_floors(128 * GIB)
        assert abort == int(128 * GIB * 0.025)
        assert shed == 2 * abort
        shed_small, abort_small = sm.system_memory_floors(16 * GIB)
        assert abort_small == 512 * MIB
        assert shed_small == 1 * GIB

    def test_floor_overrides(self, monkeypatch):
        monkeypatch.setenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", "4G")
        assert sm.system_memory_floors(RAM) == (8 * GIB, 4 * GIB)
        monkeypatch.setenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", "5G")
        assert sm.system_memory_floors(RAM) == (5 * GIB, 4 * GIB)

    def test_level_ladder(self):
        assert sm.system_pressure_level(None) == 1
        assert sm.system_pressure_level(_reading(30)) == 1
        assert sm.system_pressure_level(_reading(6.3)) == 2
        assert sm.system_pressure_level(_reading(3.1)) == 4

    def test_unknown_never_reports_a_shortfall(self):
        for floor in ("shed", "abort"):
            assert sm.admission_shortfall_bytes(None, growth_bytes=50 * GIB, floor=floor) == 0

    def test_the_request_is_charged_once_against_each_floor(self):
        """The shed line says when the engine gives back its own memory
        first, the abort line when the request is refused. The request is
        counted once: the old rule also held a margin as large as the
        request, and refused an 18K turn that would have left 9.4 GB
        free over a 6.0 GB abort floor (2026-09-27 validation)."""

        shed, abort = sm.system_memory_floors(RAM)
        reading = _reading(10)
        assert sm.admission_shortfall_bytes(reading, growth_bytes=8 * GIB, floor="shed") == (
            8 * GIB + shed - 10 * GIB
        )
        assert sm.admission_shortfall_bytes(reading, growth_bytes=8 * GIB, floor="abort") == (
            8 * GIB + abort - 10 * GIB
        )
        assert sm.admission_shortfall_bytes(reading, growth_bytes=5 * GIB, floor="abort") == 0
        with pytest.raises(ValueError):
            sm.admission_shortfall_bytes(reading, growth_bytes=GIB, floor="margin")


def _machine(
    *,
    free_gib: float,
    file_gib: float = 0.0,
    wired_gib: float = 0.0,
    compressor_gib: float = 0.0,
    swap_gib: float = 0.0,
    at_s: float = 0.0,
    total: int = RAM,
) -> sm.SystemMemory:
    free = int(free_gib * GIB)
    file_backed = int(file_gib * GIB)
    wired = int(wired_gib * GIB)
    compressor = int(compressor_gib * GIB)
    return sm.SystemMemory(
        available_bytes=free + file_backed,
        total_bytes=total,
        level_percent=int((total - wired - compressor) * 100 // total),
        free_bytes=free,
        file_backed_bytes=file_backed,
        wired_bytes=wired,
        compressor_bytes=compressor,
        swap_used_bytes=int(swap_gib * GIB),
        monotonic_s=at_s,
    )


class TestWiredFloorsAndDeathSignature:
    """The field report (M5 Max 128 GB, Flash-Next, 2026-09-26): compactions
    that survived sat at 12-17 percent memorystatus_level with free pages at
    0.1-0.5 GiB and the compressor growing 10 GiB; the ones that froze had
    the same shape. 83 GiB wired did not recover from 3 GiB free."""

    def test_the_floor_scales_with_what_is_wired(self):
        shed, abort = sm.system_memory_floors(128 * GIB, wired_bytes=88 * GIB)
        assert abort == 88 * GIB // 16  # 5.5 GiB
        assert shed == 2 * abort  # 11 GiB
        # 83 GiB wired: the abort floor is above the 3 GiB that did not recover.
        assert sm.system_memory_floors(128 * GIB, wired_bytes=83 * GIB)[1] > 3 * GIB
        # 48 GB Mac with the 27B wired: barely above the old 2.5 percent line.
        _shed48, abort48 = sm.system_memory_floors(48 * GIB, wired_bytes=21 * GIB)
        assert abort48 == 21 * GIB // 16
        # Below 48 GiB (including 16 GB): smooth curve still accounts for wired bytes
        # (512 MiB + wired // 64 at <= 16 GiB, never dropping wired to zero).
        expected_16 = 512 * MIB + 10 * GIB // 64
        assert sm.system_memory_floors(16 * GIB, wired_bytes=10 * GIB) == (
            2 * expected_16,
            expected_16,
        )
        # No wired reading: the shipped 2.5 percent rule, unchanged.
        assert sm.system_memory_floors(128 * GIB) == (
            2 * int(128 * GIB * 0.025),
            int(128 * GIB * 0.025),
        )

    def test_seventeen_percent_level_with_no_free_pages_is_critical(self):
        # The surviving compaction's trough: 92.2 GiB wired, 14.7 GiB
        # compressed (level 16.5 percent, reported 17), free pages 0.3 GiB.
        reading = _machine(
            free_gib=0.3, file_gib=2.0, wired_gib=92.2, compressor_gib=14.7
        )
        assert 15 <= reading.level_percent <= 17
        assert sm.system_pressure_level(reading) == 4

    def test_a_healthy_flash_next_desktop_stays_normal(self):
        # Julian's ordinary moment plus the n-gram table's file cache:
        # 88 GiB wired, 3.5 GiB free, 12 GiB of file-backed pages.
        reading = _machine(free_gib=3.5, file_gib=12.0, wired_gib=88.0, compressor_gib=3.7)
        assert sm.system_pressure_level(reading) == 1

    # Free pages under the kernel's own free-page target (4,000 x 16 KiB =
    # 62.5 MiB, system_memory.starved_free_bytes), where the recorded deaths
    # sat (09-03 at 0.0 GB free, the 09-23 panic at 878 pages). With 20 GiB
    # of file cache, 0.2 GiB free is healthy on macOS 27: the 2026-09-29
    # agent replay ran 0.1 to 0.6 GB free with the compressor stepping 0.3 to
    # 0.5 GB/s and swap flat (b15ddcfb), so the mechanism tests below read a
    # starved Mac.
    STARVED_FREE_GIB = 16 / 1024

    def test_death_signature_between_two_readings_is_critical(self):
        before = _machine(
            free_gib=self.STARVED_FREE_GIB, file_gib=20, wired_gib=88,
            compressor_gib=10, at_s=100.0,
        )
        after = _machine(
            free_gib=self.STARVED_FREE_GIB, file_gib=20, wired_gib=88,
            compressor_gib=11.2, at_s=102.0,
        )
        # Plenty of file cache: the supply alone reads normal ...
        assert sm.system_pressure_level(after) == 1
        # ... but free pages under the floor while the compressor grew
        # 1.2 GiB in 2 s is the crash receipts' death signature.
        assert sm.memory_thrashing(after, before)
        assert sm.system_pressure_level(after, previous=before) == 4

    def test_swap_growth_under_the_floor_is_the_same_signature(self):
        before = _machine(free_gib=0.1, file_gib=20, wired_gib=88, swap_gib=1.0, at_s=0.0)
        after = _machine(free_gib=0.1, file_gib=20, wired_gib=88, swap_gib=1.5, at_s=2.0)
        assert sm.memory_thrashing(after, before)

    def test_swap_growth_under_the_minimum_is_not_the_signature(self):
        # 128 MiB in 2 s is 64 MiB/s, the rate line, but under the 256 MiB
        # a reading pair must show (the review found the swap branch
        # skipped that minimum).
        before = _machine(free_gib=0.1, file_gib=20, wired_gib=88, swap_gib=1.0, at_s=0.0)
        after = _machine(
            free_gib=0.1, file_gib=20, wired_gib=88, swap_gib=1.0 + 0.125, at_s=2.0
        )
        assert not sm.memory_thrashing(after, before)

    def test_compression_with_free_pages_to_spare_is_not_the_signature(self):
        before = _machine(free_gib=9.0, file_gib=5, wired_gib=88, compressor_gib=4, at_s=0.0)
        after = _machine(free_gib=9.0, file_gib=5, wired_gib=88, compressor_gib=6, at_s=2.0)
        assert not sm.memory_thrashing(after, before)

    def test_growth_is_measured_over_the_window_not_one_step(self):
        """320 MiB/s arriving in 80 MiB steps a quarter second apart: no two
        adjacent readings grew 256 MiB, and the reading a second back did."""

        window = sm.ReadingWindow()
        tripped_at = None
        for i in range(8):
            reading = _machine(
                free_gib=self.STARVED_FREE_GIB,
                file_gib=20,
                wired_gib=88,
                compressor_gib=10 + i * 80 / 1024,
                at_s=i * 0.25,
            )
            earlier = window.readings()
            if earlier:
                assert not sm.memory_thrashing(reading, earlier[-1])
            if tripped_at is None and sm.memory_thrashing(reading, earlier):
                tripped_at = i
            window.add(reading)
        assert tripped_at == 4
        assert sm.system_pressure_level(reading, previous=window.readings()[:-1]) == 4

    def test_the_window_keeps_the_newest_reading_before_it(self):
        """The guard loop reads every 10 s: the reading one tick back is the
        only earlier one, and it stays the base."""

        window = sm.ReadingWindow(window_s=10.0)
        first = _machine(free_gib=0.2, file_gib=20, wired_gib=88, at_s=0.0)
        second = _machine(free_gib=0.2, file_gib=20, wired_gib=88, at_s=10.0)
        third = _machine(free_gib=0.2, file_gib=20, wired_gib=88, at_s=20.0)
        window.add(first)
        window.add(second)
        assert window.readings() == [first, second]
        window.add(third)
        assert window.readings() == [second, third]
        # Readings every quarter second, a one-second window: the last
        # second's readings plus the one exactly a second back.
        many = sm.ReadingWindow(window_s=1.0)
        for i in range(20):
            many.add(_machine(free_gib=0.2, file_gib=20, wired_gib=88, at_s=i * 0.25))
        assert [r.monotonic_s for r in many.readings()] == [3.75, 4.0, 4.25, 4.5, 4.75]

    def test_small_or_slow_growth_is_not_the_signature(self):
        before = _machine(free_gib=0.2, file_gib=20, wired_gib=88, compressor_gib=10, at_s=0.0)
        small = _machine(free_gib=0.2, file_gib=20, wired_gib=88, compressor_gib=10.2, at_s=0.5)
        slow = _machine(free_gib=0.2, file_gib=20, wired_gib=88, compressor_gib=11, at_s=30.0)
        assert not sm.memory_thrashing(small, before)
        assert not sm.memory_thrashing(slow, before)
        assert not sm.memory_thrashing(small, None)

    def test_a_512gb_seat_keeps_floors_proportional_to_what_it_wires(self):
        # Intended, not yet measured: the GPU's transient wiring during a
        # command buffer grew 88 -> 92.2 GiB (4.8 percent) on the report's
        # Mac, and it scales with what is wired. 400 GiB wired: 25 / 50 GiB.
        assert sm.system_memory_floors(512 * GIB, wired_bytes=400 * GIB) == (
            50 * GIB,
            25 * GIB,
        )

    def test_a_request_between_the_floors_is_short_of_the_shed_line_only(self):
        reading = _machine(free_gib=4, file_gib=2, wired_gib=88)  # 6 GiB supply
        shed, abort = sm.admission_floors(reading, GIB // 4)
        assert (shed, abort) == (2 * (88.25 * GIB // 16), 88.25 * GIB // 16)
        # 0.25 GiB of growth leaves 5.75 GiB: over the 5.52 GiB abort floor,
        # under the 11.03 GiB shed floor.
        assert sm.admission_shortfall_bytes(reading, growth_bytes=GIB // 4, floor="abort") == 0
        assert sm.admission_shortfall_bytes(
            reading, growth_bytes=GIB // 4, floor="shed"
        ) == GIB // 4 + shed - 6 * GIB
        # 1 GiB leaves 5 GiB: 0.56 GiB under the 5.56 GiB abort floor (the
        # old margin rule said 1.5).
        _shed, abort = sm.admission_floors(reading, GIB)
        assert sm.admission_shortfall_bytes(
            reading, growth_bytes=GIB, floor="abort"
        ) == GIB + abort - 6 * GIB == int(0.5625 * GIB)

    def test_the_admission_holds_the_floor_the_prefill_will_read(self):
        """What the engine allocates is wired, and the floors grow with what
        is wired: after an 8 GiB prefill at 88 GiB wired the per-chunk check
        reads a 6 GiB abort floor, not 5.5. A request that would leave 5.75
        GiB was admitted against 5.5 and tripped late in its own prefill; it
        is now short by 0.25 GiB before it starts."""

        reading = _machine(free_gib=4, file_gib=9.75, wired_gib=88)  # 13.75 GiB
        assert sm.reading_floors(reading)[1] == int(5.5 * GIB)
        assert sm.admission_floors(reading, 8 * GIB) == (12 * GIB, 6 * GIB)
        assert sm.admission_shortfall_bytes(
            reading, growth_bytes=8 * GIB, floor="abort"
        ) == GIB // 4
        # A reading with no wired figure keeps its RAM-share floors.
        unwired = _machine(free_gib=4, file_gib=9.75)
        assert sm.admission_floors(unwired, 8 * GIB) == sm.reading_floors(unwired)

    def test_admission_counts_the_wired_floor(self):
        reading = _machine(free_gib=4, file_gib=10, wired_gib=88)
        shed, _abort = sm.admission_floors(reading, 8 * GIB)
        assert shed == 2 * (96 * GIB // 16)
        assert sm.admission_shortfall_bytes(
            reading, growth_bytes=8 * GIB, floor="shed"
        ) == 8 * GIB + shed - 14 * GIB

    def test_rehearsal_caps_the_free_pages_too(self, monkeypatch):
        monkeypatch.setattr(sm, "_reader", lambda: _machine(free_gib=40, file_gib=20, wired_gib=10))
        monkeypatch.setenv("MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES", "2G")
        reading = sm.read_system_memory()
        assert reading.available_bytes == 2 * GIB
        assert reading.free_bytes == 2 * GIB
        assert reading.wired_bytes == 10 * GIB


class _Bank:
    def __init__(self, nbytes: int):
        self.nbytes = int(nbytes)
        self.shrink_calls: list[tuple[int, str, bool]] = []
        self.cleared_sessions: list[str | None] = []

    @property
    def total_nbytes(self):
        return self.nbytes

    def longest_prefix(self, token_ids):
        return None

    def longest_shared_prefix_tokens(self, token_ids, *, session_id=None):
        return 0

    def clear(self, *, session_id=None):
        self.cleared_sessions.append(session_id)
        return 0

    def touch_sessions(self, session_ids):
        pass

    def shrink_to_bytes(
        self,
        target_bytes,
        *,
        reason="",
        protect_active=False,
        protect_keys=None,
        protect_session_ids=None,
        cancel_queued_persistence=True,
    ):
        self.shrink_calls.append((int(target_bytes), reason, protect_active))
        evicted = 1 if self.nbytes > int(target_bytes) else 0
        self.nbytes = min(self.nbytes, int(target_bytes))
        return evicted


def _state(allow_swap: bool = False):
    return SimpleNamespace(
        metal_memory_caps={"memory_limit_bytes": LIMIT},
        memory_plan=SimpleNamespace(
            kv_bytes_per_token_effective=KV_PER_TOKEN,
            aux_bytes_per_token=AUX_PER_TOKEN,
            prefill_transient_bytes_per_token=0,
        ),
        dashboard=SimpleNamespace(),
        allow_swap=allow_swap,
    )


def _pin_engine(monkeypatch, *, active_gib: float, cache_gib: float) -> None:
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": int(active_gib * GIB),
            "cache_memory_bytes": int(cache_gib * GIB),
        },
    )
    monkeypatch.setattr(srv, "_record_guard_event", lambda state, payload: None)
    # Isolate admission tests from leftover native-engine Metal pool bytes
    # allocated by earlier tests in the same pytest process.
    monkeypatch.setattr(srv, "_engine_idle_temporaries_bytes", lambda _state: 0)
    monkeypatch.setattr(srv, "_release_engine_idle_temporaries", lambda _state: 0)


PROMPT = list(range(129_050))


class TestAdmission:
    """The engine is healthy against its own limit in every case here."""

    def test_a_quiet_desktop_admits_the_saturday_prompt_untouched(self, monkeypatch):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        _install(monkeypatch, 40)
        bank = _Bank(0)
        assert srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=bank, session_id="pi"
        ) is None
        assert bank.shrink_calls == []

    def test_a_quiet_desktop_reports_reclaimed_engine_idle_temporaries_untouched_bank(
        self, monkeypatch
    ):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=0)
        _install(monkeypatch, 40)
        released: list[int] = []
        monkeypatch.setattr(srv, "_engine_idle_temporaries_bytes", lambda _state: 4_795_084)

        def _release(_state):
            released.append(4_795_084)
            return 4_795_084

        monkeypatch.setattr(srv, "_release_engine_idle_temporaries", _release)
        bank = _Bank(7 * GIB)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=bank, session_id="pi"
        )
        assert released == [4_795_084]
        assert receipt is not None
        assert receipt["action"] == "prefill_admission_idle_temporaries"
        assert receipt["prompt_tokens"] == len(PROMPT)
        assert receipt["reclamation_steps"] == ["engine_idle_temporaries"]
        assert receipt["idle_temporaries_released_bytes"] == 4_795_084
        assert receipt.get("refused") is not True
        assert bank.shrink_calls == []

    @pytest.mark.parametrize("free_gib, returns", [(40, []), (12, ["pool", "wait"])])
    def test_the_pool_goes_back_only_to_a_mac_that_is_short(self, monkeypatch, free_gib, returns):
        """Every turn after an answer finds the engine's scratch idle. On a Mac with
        room it stays in MLX's pool for this read, and the turn waits for nothing."""

        _pin_engine(monkeypatch, active_gib=78, cache_gib=3)
        _install(monkeypatch, free_gib)
        monkeypatch.setattr(srv, "_engine_idle_temporaries_bytes", lambda _state: 31 * MIB)
        monkeypatch.setattr(srv, "_release_engine_idle_temporaries", lambda _state: 31 * MIB)
        done: list[str] = []

        def give_back():
            done.append("pool")
            _install(monkeypatch, 40)  # what the pool held is the Mac's again
            return {"pool_bytes": 3 * GIB}

        monkeypatch.setattr(srv, "_release_allocator_pool", give_back)
        monkeypatch.setattr(srv, "_settle_released_memory", lambda _steady: done.append("wait"))
        bank = _Bank(7 * GIB)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=bank, session_id="pi"
        )
        assert done == returns
        assert receipt["action"] == "prefill_admission_idle_temporaries"
        assert receipt["idle_temporaries_released_bytes"] == 31 * MIB
        assert bank.shrink_calls == []

    def test_an_unreadable_machine_changes_nothing(self, monkeypatch):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        _install(monkeypatch, None)
        assert srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=_Bank(0), session_id="pi"
        ) is None

    def test_a_full_desktop_refuses_before_prefill(self, monkeypatch):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        _install(monkeypatch, 9)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=_Bank(0), session_id="pi"
        )
        assert receipt is not None
        assert receipt["refused"] is True
        assert receipt["refusal_reason"] == "system_memory_short_after_reclamation"
        # The request's growth is its largest moment: prefill end (the rows
        # and one chunk's scratch) or decode start (the rows and the copy of
        # the banked prompt snapshot). This test used to add both copies and
        # the scratch, as if all three were resident at once.
        rows = len(PROMPT) * PER_TOKEN
        growth = max(rows + srv_transients(), 2 * rows)
        shed_floor, abort_floor = sm.system_memory_floors(RAM)
        # The shed line starts reclamation; the abort line refuses. The
        # allocator pool is not credited: it is cleared first, and what it
        # gives back is in the next reading.
        assert receipt["system_shortfall_bytes"] == growth + shed_floor - 9 * GIB
        assert receipt["cache_cleared"] is True
        # The banked copy of the prompt gave way (it was what made decode
        # start the largest moment); the prefill end is still short of the
        # abort floor.
        assert receipt["prompt_publish_skipped"] is True
        after = rows + srv_transients()
        assert receipt["growth_bytes_after"] == after
        assert receipt["system_shortfall_bytes_after"] == after + abort_floor - 9 * GIB
        detail = srv._prefill_admission_refusal(_state(), receipt).detail
        message = detail["message"]
        assert "other apps" in message and "9.0 GiB free" in message
        assert "--allow-swap" in message
        assert detail["code"] == "insufficient_memory"
        assert detail["memory"]["retry_can_succeed"] is True
        assert detail["memory"]["retry_when"] == "after_other_apps_free_memory"

    def test_the_bank_is_shed_for_the_desktop_too(self, monkeypatch):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        _install(monkeypatch, 9)
        bank = _Bank(7 * GIB)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=bank, session_id="pi"
        )
        assert receipt is not None
        # No superseded clear since 2026-09-30: the LRU pass is the bank step.
        assert bank.cleared_sessions == []
        assert bank.shrink_calls and bank.shrink_calls[0][1] == "prefill_admission"

    def test_a_desktop_that_recovers_after_the_shed_is_admitted(self, monkeypatch):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        readings = iter([_reading(9), _reading(30)])
        last = [_reading(30)]

        def reader():
            try:
                last[0] = next(readings)
            except StopIteration:
                pass
            return last[0]

        monkeypatch.setattr(sm, "_reader", reader)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=_Bank(7 * GIB), session_id="pi"
        )
        assert receipt is not None
        assert receipt.get("refused") is not True
        assert receipt["system_shortfall_bytes_after"] == 0

    def test_allow_swap_keeps_the_operators_choice(self, monkeypatch):
        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        _install(monkeypatch, 9)
        receipt = srv._prefill_admission_shed(
            _state(allow_swap=True), prompt_ids=PROMPT, session_bank=_Bank(0), session_id="pi"
        )
        assert receipt is not None
        assert receipt.get("refused") is not True

    def test_the_receipt_reports_the_floors_it_enforced(self, monkeypatch):
        """The review's defect 7: the receipt printed the 2.5 percent floor
        (6.4 GiB on 128 GB) while the wired-aware one (11 GiB at 88 GiB
        wired) decided the refusal."""

        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        monkeypatch.setattr(
            sm, "_reader", lambda: _machine(free_gib=2, file_gib=4, wired_gib=88)
        )
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=PROMPT, session_bank=_Bank(0), session_id="pi"
        )
        # The Mac's floors once the request's growth is wired: at the
        # requested chunk first, then at the chunk it runs.
        first = receipt["growth_by_chunk"][str(receipt["prefill_chunk_requested"])]
        assert receipt["system_abort_floor_bytes"] == (88 * GIB + first) // 16
        assert receipt["system_shed_floor_bytes"] == 2 * ((88 * GIB + first) // 16)
        after = receipt["growth_bytes_after"]
        assert receipt["system_abort_floor_bytes_after"] == (88 * GIB + after) // 16
        assert receipt["system_shed_floor_bytes_after"] == 2 * ((88 * GIB + after) // 16)
        assert receipt["system_memory"]["wired_bytes"] == 88 * GIB

    def test_a_short_prompt_between_the_floors_runs_after_reclamation(self, monkeypatch):
        """This test used to pin that a prompt under 4,096 tokens was never
        refused, however little the Mac had left. Every request is projected
        now. One that would leave the Mac between its floors runs after the
        engine gives back what it can; one that would take it under the
        abort floor is refused."""

        _pin_engine(monkeypatch, active_gib=78, cache_gib=1)
        prompt = list(range(512))
        # 5 GiB free: between the 3.2 GiB abort floor and the 6.4 GiB shed
        # floor of a 128 GB Mac with nothing wired in this reading.
        _install(monkeypatch, 5)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=prompt, session_bank=_Bank(0), session_id="pi"
        )
        assert receipt["reclamation_steps"][0] == "allocator_pool"
        assert receipt.get("refused") is not True
        _install(monkeypatch, 1)
        receipt = srv._prefill_admission_shed(
            _state(), prompt_ids=prompt, session_bank=_Bank(0), session_id="pi"
        )
        assert receipt["refused"] is True
        assert receipt["refusal_reason"] == "system_memory_short_after_reclamation"

    def test_the_pool_is_cleared_only_when_the_macs_line_needs_it(self, monkeypatch):
        """The engine line leaves the allocator pool out (MLX releases pooled
        buffers before it passes its own limit), so a request the Mac has
        room for is admitted without clearing a warm allocator."""

        import mlx.core as mx

        cleared = []
        monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))
        # 85 GiB in use and 4 GiB pooled: with the pool, the 40K prompt's
        # 4.2 GiB of growth crosses the 93.1 GiB line; without it, it does
        # not, and the Mac has 40 GiB to give.
        _pin_engine(monkeypatch, active_gib=85, cache_gib=4)
        _install(monkeypatch, 40)
        assert srv._prefill_admission_shed(
            _state(), prompt_ids=list(range(40_000)), session_bank=_Bank(0), session_id="pi"
        ) is None
        assert cleared == []


def srv_transients() -> int:
    from mtplx.memory_plan import RUNTIME_TRANSIENTS_BYTES

    return int(RUNTIME_TRANSIENTS_BYTES)


class _LoopBank:
    def __init__(self, total, max_bytes):
        self.total_nbytes = total
        self.max_bytes = max_bytes
        self.calls = []

    def shrink_to_bytes(
        self, target, *, reason, protect_active=False, protect_session_ids=None
    ):
        # The real bank's keywords: the trim names the sessions generating.
        self.calls.append((target, reason))
        self.total_nbytes = min(self.total_nbytes, target)
        return 1


def _loop_state(bank):
    return SimpleNamespace(
        sessions=SimpleNamespace(bank=bank),
        dashboard=SimpleNamespace(last_memory_pressure_level=0),
    )


def _run_loop(state, monkeypatch, *, seconds: float):
    import asyncio

    monkeypatch.setattr(srv, "_memory_pressure_level", lambda: 1)
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"ok": True, "active_memory_bytes": 0, "cache_memory_bytes": 0},
    )

    async def run():
        task = asyncio.ensure_future(srv._memory_pressure_loop(state, interval_s=3600))
        await asyncio.sleep(seconds)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())


class TestGuardLoop:
    """macOS says normal and the allocator is far from its limit in every case."""

    def test_a_short_desktop_raises_the_level_and_names_itself(self, monkeypatch):
        _install(monkeypatch, 5)
        bank = _LoopBank(total=8 * GIB, max_bytes=8 * GIB)
        state = _loop_state(bank)
        _run_loop(state, monkeypatch, seconds=0.05)
        assert state.dashboard.last_memory_pressure_level == 2
        assert state.dashboard.last_memory_pressure_source == "system_available"
        assert state.dashboard.last_system_available_bytes == 5 * GIB
        assert bank.calls == [(4 * GIB, "memory_pressure_warning")]
        event = list(state.dashboard.memory_guard_events)[-1]
        assert event["level_source"] == "system_available"
        assert event["system_available_bytes"] == 5 * GIB

    def test_under_the_abort_floor_is_critical_and_empties_the_bank(self, monkeypatch):
        _install(monkeypatch, 2)
        bank = _LoopBank(total=8 * GIB, max_bytes=8 * GIB)
        state = _loop_state(bank)
        _run_loop(state, monkeypatch, seconds=0.05)
        assert state.dashboard.last_memory_pressure_level == 4
        assert bank.calls == [(0, "memory_pressure_critical")]

    def test_a_busy_engine_under_the_abort_floor_is_aborted_within_seconds(self, monkeypatch):
        _install(monkeypatch, 2)
        monkeypatch.setattr(srv, "_SYSTEM_SHORT_INTERVAL_S", 0.01)
        monkeypatch.setattr(srv, "_engine_busy_signal", lambda state: True)
        state = _loop_state(_LoopBank(total=0, max_bytes=8 * GIB))
        _run_loop(state, monkeypatch, seconds=0.3)
        assert srv._pressure_abort_requested(state)
        actions = [e["action"] for e in state.dashboard.memory_guard_events]
        assert "pressure_abort_armed" in actions

    def test_a_roomy_desktop_keeps_the_slow_tick_and_does_nothing(self, monkeypatch):
        _install(monkeypatch, 40)
        bank = _LoopBank(total=8 * GIB, max_bytes=8 * GIB)
        state = _loop_state(bank)
        _run_loop(state, monkeypatch, seconds=0.05)
        assert state.dashboard.last_memory_pressure_level == 1
        assert state.dashboard.last_system_available_bytes == 40 * GIB
        assert bank.calls == []



class TestSmallMacGuardFloors:
    def test_smooth_monotone_floor_curve_across_all_ram_tiers_without_48gb_cliff(self, monkeypatch):
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

        tiers_gib = (8, 16, 24, 32, 36, 48, 64, 128)
        prev_unwired = 0
        prev_wired = 0
        wired_aborts: dict[int, int] = {}

        for ram in tiers_gib:
            total = ram * GIB
            shed0, abort0 = sm.system_memory_floors(total, wired_bytes=0)
            assert shed0 == 2 * abort0
            assert abort0 >= prev_unwired, ram
            prev_unwired = abort0

            wired = int(total * 0.75)
            shed_w, abort_w = sm.system_memory_floors(total, wired_bytes=wired)
            assert shed_w >= 2 * abort_w
            if ram >= 48:
                assert shed_w == 2 * abort_w
            elif ram in (24, 32, 36):
                assert shed_w == max(2 * abort_w, wired // 8)
            assert abort_w > abort0, ram
            assert abort_w >= prev_wired, ram
            prev_wired = abort_w
            wired_aborts[ram] = abort_w

        # No 2.5x step cliff at 48 GiB: 36 -> 48 GiB rises smoothly (~1.84x for 1.33x RAM),
        # and 47.99 GiB joins 48 GiB continuously while restoring 24–36 GiB headroom.
        assert wired_aborts[48] / wired_aborts[36] < 1.9
        near_48 = sm.system_memory_floors(48 * GIB - 64 * MIB, wired_bytes=36 * GIB)[1]
        exact_48 = sm.system_memory_floors(48 * GIB, wired_bytes=36 * GIB)[1]
        assert abs(exact_48 - near_48) < 16 * MIB

        # Sub-48 GiB Macs still save meaningful headroom compared to raw wired // 16.
        assert wired_aborts[24] < 900 * MIB
        assert wired_aborts[32] < 1100 * MIB
        assert wired_aborts[36] < (27 * GIB) // 16

    def test_macs_48gb_and_above_keep_wired_divisor_and_1gib_min(self, monkeypatch):
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

        assert sm.system_memory_floors(48 * GIB, wired_bytes=24 * GIB) == (
            3 * GIB,
            24 * GIB // 16,
        )
        assert sm.system_memory_floors(64 * GIB, wired_bytes=48 * GIB) == (
            6 * GIB,
            3 * GIB,
        )
        assert sm.system_memory_floors(128 * GIB, wired_bytes=88 * GIB) == (11 * GIB, int(5.5 * GIB))

    @pytest.mark.parametrize("ram_gib, wired_gib", [(8, 5), (16, 10), (24, 18), (32, 24), (36, 27), (48, 36), (64, 48), (128, 88)])
    def test_admission_floors_always_reflect_growth_bytes_across_all_tiers(
        self, monkeypatch, ram_gib, wired_gib
    ):
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

        reading = _machine(
            free_gib=2.0,
            file_gib=1.0,
            wired_gib=wired_gib,
            total=ram_gib * GIB,
        )
        base_shed, base_abort = sm.admission_floors(reading, 0)
        g1_shed, g1_abort = sm.admission_floors(reading, 1 * GIB)
        g2_shed, g2_abort = sm.admission_floors(reading, 2 * GIB)
        assert base_abort < g1_abort < g2_abort, (ram_gib, base_abort, g1_abort, g2_abort)
        assert base_shed < g1_shed < g2_shed, (ram_gib, base_shed, g1_shed, g2_shed)

    @pytest.mark.parametrize("wired_missing", [None, 0])
    def test_admission_floors_24gib_unavailable_wired_reflects_growth_bytes(
        self, monkeypatch, wired_missing
    ):
        """Regression: on a 24 GiB Mac when wired_bytes is None/unavailable,
        growth_bytes (e.g. 4 GiB) MUST increase the abort and shed floors
        rather than being silently ignored."""
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

        reading = sm.SystemMemory(
            available_bytes=8 * GIB,
            total_bytes=24 * GIB,
            level_percent=50,
            free_bytes=4 * GIB,
            file_backed_bytes=4 * GIB,
            wired_bytes=wired_missing,
        )
        base_shed, base_abort = sm.reading_floors(reading)
        zero_shed, zero_abort = sm.admission_floors(reading, 0)
        grow_shed, grow_abort = sm.admission_floors(reading, 4 * GIB)

        assert (zero_shed, zero_abort) == (base_shed, base_abort)
        assert grow_abort > base_abort, (base_abort, grow_abort)
        assert grow_shed > base_shed, (base_shed, grow_shed)
        assert (grow_shed, grow_abort) == sm.system_memory_floors(24 * GIB, 4 * GIB)
        # Crash-guard floors and to_dict must also tolerate wired_bytes=None cleanly.
        assert sm.crash_guard_floors(24 * GIB, wired_missing)[1] >= 1 * GIB
        assert reading.to_dict()["wired_bytes"] == wired_missing

    def test_hard_crash_guards_still_fire_above_lowered_abort_floor_on_small_macs(self, monkeypatch):
        """Decoupled crash-guard ceiling catches swap thrashing and compressor-full states
        in the danger zone between the lowered sub-48 GiB admission floor and the full
        ``max(1 GiB, 2.5% RAM, wired // 16)`` safety ceiling."""
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
        monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

        # 24 GiB Mac counterexample: 18 GiB wired, 800 MiB free, 3 GiB available, +512 MiB/s swap.
        # Even when free pages are near/above a lowered small-Mac floor, swap thrashing MUST trip.
        before_24 = sm.SystemMemory(
            available_bytes=3 * GIB,
            total_bytes=24 * GIB,
            level_percent=25,
            free_bytes=900 * MIB,
            file_backed_bytes=3 * GIB - 900 * MIB,
            wired_bytes=18 * GIB,
            compressor_bytes=8 * GIB,
            swap_used_bytes=100 * MIB,
            monotonic_s=100.0,
        )
        thrashing_24 = sm.SystemMemory(
            available_bytes=3 * GIB,
            total_bytes=24 * GIB,
            level_percent=22,
            free_bytes=800 * MIB,
            file_backed_bytes=3 * GIB - 800 * MIB,
            wired_bytes=18 * GIB,
            compressor_bytes=9 * GIB,
            swap_used_bytes=612 * MIB,
            monotonic_s=101.0,
        )
        assert sm.thrashing_base(thrashing_24, before_24) is before_24
        assert sm.compressor_full(thrashing_24, before_24) is True
        assert sm.system_pressure_level(thrashing_24, before_24) == 4

        # Healthy 24 GiB desktop at the same 800 MiB free + 3 GiB available with flat swap/compressor
        # must stay normal (level 1).
        healthy_24 = sm.SystemMemory(
            available_bytes=3 * GIB,
            total_bytes=24 * GIB,
            level_percent=25,
            free_bytes=800 * MIB,
            file_backed_bytes=3 * GIB - 800 * MIB,
            wired_bytes=18 * GIB,
            compressor_bytes=2 * GIB,
            swap_used_bytes=100 * MIB,
            monotonic_s=101.0,
        )
        assert sm.thrashing_base(healthy_24, before_24) is None
        assert sm.compressor_full(healthy_24, before_24) is False
        assert sm.system_pressure_level(healthy_24, before_24) == 1

        # Verify every small tier (8, 16, 24, 32, 36 GiB) fires BOTH thrashing_base and
        # compressor_full in the exact band ABOVE admission abort_floor and BELOW crash_guard_floors!
        for ram_gib, wired_gib in ((8, 6), (16, 10), (24, 19), (32, 24), (36, 27)):
            total = ram_gib * GIB
            wired = wired_gib * GIB
            _shed, abort_floor = sm.system_memory_floors(total, wired)
            _guard_shed, guard_abort = sm.crash_guard_floors(total, wired)
            assert guard_abort > abort_floor, ram_gib
            # Pick free_bytes strictly above admission abort_floor and strictly below crash guard ceiling.
            danger_free = (abort_floor + guard_abort) // 2
            assert abort_floor < danger_free < guard_abort, ram_gib
            comp_full = sm.compressor_full_bytes(total)
            prev = sm.SystemMemory(
                available_bytes=danger_free + 2 * GIB,
                total_bytes=total,
                level_percent=25,
                free_bytes=danger_free + 100 * MIB,
                file_backed_bytes=2 * GIB,
                wired_bytes=wired,
                compressor_bytes=comp_full,
                swap_used_bytes=100 * MIB,
                monotonic_s=50.0,
            )
            now = sm.SystemMemory(
                available_bytes=danger_free + 2 * GIB,
                total_bytes=total,
                level_percent=20,
                free_bytes=danger_free,
                file_backed_bytes=2 * GIB,
                wired_bytes=wired,
                compressor_bytes=comp_full + 512 * MIB,
                swap_used_bytes=612 * MIB,
                monotonic_s=51.0,
            )
            assert sm.thrashing_base(now, prev) is prev, ram_gib
            assert sm.compressor_full(now, prev) is True, ram_gib
            assert sm.system_pressure_level(now, prev) == 4, ram_gib
