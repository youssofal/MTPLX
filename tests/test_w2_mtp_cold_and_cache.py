"""CPU-only unit tests for W2-MTP2:
- Immediate ReplaySite live-family promotion & double bit-check retention
- ReplaySite & sites dispatch / command-buffer accounting (Metric #9)
- gdn_wide_recurrence "wy_calls" telemetry key
- prewarm_qwen4_draft_programs & _BackgroundWarmup integration
- Non-Inkling post-restart BPE splice recovery & fail-closed mismatch guard
- _q8_nax_smode_identity_active without stale qwen4_qproduct guard
- RuntimeReceipt dispatch wiring
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

from mtplx import generation
from mtplx.engine import site as site_mod
from mtplx.engine import sites as sites_mod
from mtplx.engine.contracts import ComputeMode
from mtplx.server import openai as openai_mod


class _FakeIr:
    def __init__(self, kernel_names: list[str]) -> None:
        self.steps = [SimpleNamespace(kernel_name=k, indirect_grid=None) for k in kernel_names]
        self.buffers = ()

    def launches(self) -> int:
        return len(self.steps)


def test_replay_site_notes_live_family_immediately_on_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rs = site_mod.ReplaySite("test.family_immediate")
    fake_engine = SimpleNamespace()
    monkeypatch.setattr(rs, "_resolve_engine", lambda: fake_engine)
    monkeypatch.setattr(site_mod, "enabled", lambda: True, raising=False)
    rs._engine = fake_engine
    fam = ("qwen4_draft", "sampled", 2, 1, False)
    geom_b = (*fam, (8192,))

    # Unseen family uses full WARM_CALLS (2) before plan() returns True.
    unseen_fam = ("qwen4_draft", "sampled", 2, 0, False)
    geom_u = (*unseen_fam, (8192,))
    assert rs.plan(geom_u, family=unseen_fam) is False
    assert rs.plan(geom_u, family=unseen_fam) is False
    assert rs.plan(geom_u, family=unseen_fam) is True

    # Transition an entry from recorded -> live via _finish, and verify
    # _note_live_family runs immediately without waiting for another plan() on the old cap.
    entry = site_mod._Entry("deadbeef0001")
    entry.state = "recorded"
    entry.checks_left = 2  # copy-settled double bit-check
    entry.family = fam
    entry.ir, entry.program = _FakeIr(["mlx_op"] * 12), SimpleNamespace()
    monkeypatch.setattr(rs, "_compare_in_place", lambda t, o: None)

    def _run_verify_once() -> None:
        ticket = site_mod.Ticket(rs, entry, "verify", "")
        ticket._started = 0.0
        ticket._described = None
        ticket._in_place = object()
        rs._open = ticket
        rs._finish(ticket, [])

    # First check decrements checks_left 2 -> 1 and stays recorded (double bit-check preserved!).
    _run_verify_once()
    assert entry.state == "recorded"
    assert entry.checks_left == 1
    assert fam not in rs._live_families

    # Second check transitions to live AND immediately promotes family into _live_families.
    _run_verify_once()
    assert entry.state == "live"
    assert fam in rs._live_families

    # A brand-new capacity in the same family now waits only _FAMILY_WARM_CALLS (1)!
    assert rs.plan(geom_b, family=fam) is False
    assert rs.plan(geom_b, family=fam) is True


def test_replay_site_dispatch_counters_and_sites_delta() -> None:
    rs_a = site_mod.ReplaySite("test.dispatch_a")
    rs_b = site_mod.ReplaySite("test.dispatch_b")

    # Exercise _begin_native directly for both engine.last_run() present and the program's own count.
    ea = site_mod._Entry("aaaa0001")
    ea.state = "live"
    ea.custom_launches = 15
    ea.program = SimpleNamespace(split=40, launches=100)
    engine_a = SimpleNamespace(
        try_run=lambda prog, ins, extra_refs=0: ([], ""),
        last_run=lambda: {
            "launches": 100,
            "command_buffers": 3,
            "encode_ns": 1000,
            "gpu_ns": 5000,
            "cpu_ns": 500,
            "wall_ns": 7000,
        },
    )

    eb = site_mod._Entry("bbbb0002")
    eb.state = "live"
    eb.custom_launches = 4
    eb.program = SimpleNamespace(split=10, launches=20)
    # Omit launches/command_buffers from last_run -> must fall back to the program and its split.
    engine_b = SimpleNamespace(
        try_run=lambda prog, ins, extra_refs=0: ([], ""),
        last_run=lambda: None,
    )

    before = sites_mod.dispatch_totals([rs_a, rs_b])
    assert before["native_program_launches"] == 0

    snap_a = rs_a.snapshot()
    for _ in range(2):
        t = rs_a._begin_native(engine_a, ea, [], extra_refs=0, started=0.0, entered=0.0, inputs_s=0.0)
        assert t is not None and t.native is True
    tb = rs_b._begin_native(engine_b, eb, [], extra_refs=0, started=0.0, entered=0.0, inputs_s=0.0)
    assert tb is not None and tb.native is True

    dc_a = rs_a.dispatch_counters()
    assert dc_a["native_runs"] == 2
    assert dc_a["launches"] == 200
    assert dc_a["custom_launches"] == 30
    assert dc_a["mlx_recorded_launches"] == 170
    assert dc_a["command_buffers"] == 6

    rep_a = rs_a.report(since=snap_a)
    assert rep_a["launches_total"] == 200
    assert rep_a["custom_launches_total"] == 30
    assert rep_a["mlx_recorded_launches_total"] == 170
    assert rep_a["command_buffers_total"] == 6
    assert rep_a["launches_per_run"] == 100.0
    assert rep_a["command_buffers_per_run"] == 3.0

    delta = sites_mod.delta_dispatch_totals(before, [rs_a, rs_b])
    assert delta["native_runs"] == 3
    assert delta["native_program_launches"] == 220
    assert delta["custom_metal_dispatches"] == 34
    assert delta["mlx_recorded_dispatches"] == 186
    assert delta["native_command_buffers"] == 8
    assert delta["per_site"]["test.dispatch_a"]["launches"] == 200
    assert delta["per_site"]["test.dispatch_b"]["launches"] == 20
    assert delta["per_site"]["test.dispatch_b"]["command_buffers"] == 2

    site_src = Path(site_mod.__file__).read_text(encoding="utf-8")
    assert "checks_left = max(entry.checks_left, 2)" in site_src
    assert "custom_kernel_" in site_src


def test_gdn_wide_counter_keys_include_wy_calls() -> None:
    assert "wy_calls" in generation._GDN_WIDE_COUNTER_KEYS
    from mtplx.kernels import gdn_recurrence_wide

    raw = gdn_recurrence_wide.stats()
    assert "wy_calls" in raw
    snap = generation._snapshot_gdn_wide_recurrence()
    assert "wy_calls" in snap
    before = {k: 0 for k in generation._GDN_WIDE_COUNTER_KEYS}
    delta = generation._delta_gdn_wide_recurrence(before)
    assert "wy_calls" in delta and delta["wy_calls"] >= 0


def test_parse_qwen4_draft_prewarm_buckets_and_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTPLX_WARMUP_DRAFT_BUCKETS", raising=False)
    default_b = list(generation._parse_qwen4_draft_prewarm_buckets(context_window=65536))
    assert 1024 in default_b and 4096 in default_b and 32768 in default_b

    clamped = list(generation._parse_qwen4_draft_prewarm_buckets(context_window=8192))
    assert clamped == [1024, 2048, 4096, 8192]

    monkeypatch.setenv("MTPLX_WARMUP_DRAFT_BUCKETS", "off")
    assert list(generation._parse_qwen4_draft_prewarm_buckets(context_window=65536)) == []

    monkeypatch.setenv("MTPLX_WARMUP_DRAFT_BUCKETS", "0")
    assert list(generation._parse_qwen4_draft_prewarm_buckets(context_window=65536)) == []

    monkeypatch.setenv("MTPLX_WARMUP_DRAFT_BUCKETS", "4096,1024,16384,128")
    assert list(generation._parse_qwen4_draft_prewarm_buckets(context_window=32768)) == [
        1024,
        4096,
        16384,
    ]

    assert generation._default_draft_prewarm_budget_bytes(64 << 30) == 128 << 20
    assert generation._default_draft_prewarm_budget_bytes(24 << 30) == 32 << 20
    assert generation._default_draft_prewarm_budget_bytes(8 << 30) == 8 << 20


def test_prewarm_qwen4_draft_programs_lifecycle_cancel_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import qwen4_draft_program as qdp

    class _FakeCacheEntry:
        def __init__(self, ratio: int = 4) -> None:
            self.ratio = ratio
            self.kv = SimpleNamespace(offset=0, step=256, keys=None, values=None)
            self.raw_keys = None
            self.pooled = None
            self.pooled_len = 0

    seen_calls: list[tuple[int, int, int, int | None, int]] = []
    call_counts: dict[tuple[int, int, int, int | None], int] = {}
    fake_site = SimpleNamespace(last_decline="", declined=lambda: False)
    hs = qdp._history_step()

    class _FakeMtp:
        def named_modules(self):
            sub = SimpleNamespace(
                hc_count=4,
                hidden_size=8,
                hc_norm=SimpleNamespace(weight=mx.zeros((8,), dtype=mx.bfloat16)),
            )
            return [("proj", sub)]

    class _FakeDraftProg:
        def __init__(
            self,
            depth: int,
            *,
            refuse_key: tuple[int, int, int, int | None] | None = None,
        ) -> None:
            self._depth = depth
            self._refuse_key = refuse_key
            self._mtp = _FakeMtp()
            self._layers = [
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        n_kv_heads=2,
                        head_dim=16,
                        indexer=SimpleNamespace(head_dim=16, ratio=4),
                        _mrope_axes=(0, 1, 2),
                    )
                )
            ]

        def run_chain(
            self,
            widened: Any,
            tok_id: int,
            mtp_cache: list[_FakeCacheEntry],
            *,
            uniforms: Any = None,
            committed: Any = None,
            rope_delta: int | None = None,
            advance_tokens: tuple[int, ...] | None = None,
            hidden_window: Any = None,
        ) -> Any:
            off = int(mtp_cache[0].kv.offset)
            adv_rows = len(advance_tokens) if advance_tokens else 0
            cap = qdp._choose_capacity(
                off + adv_rows + self._depth,
                0,
                ratio=4,
                kv_step=256,
                history_step=hs,
            )
            if adv_rows > 0:
                assert hidden_window is not None
                assert tuple(hidden_window.shape[:2]) == (1, adv_rows + 1)
            key = (cap, self._depth, adv_rows, rope_delta)
            c = call_counts.get(key, 0) + 1
            call_counts[key] = c
            seen_calls.append((cap, self._depth, adv_rows, rope_delta, off))
            if self._refuse_key == key:
                fake_site.last_decline = "refused:grid_differs"
                return SimpleNamespace(native_used=False)
            fake_site.last_decline = ""
            return SimpleNamespace(native_used=(c >= 3))

    released: list[Any] = []
    monkeypatch.setattr(generation._qwen4_draft_program, "enabled", lambda: True)
    monkeypatch.setattr(generation._qwen4_draft_program, "native_enabled", lambda: True)
    monkeypatch.setattr(generation._qwen4_draft_program, "draft_site", lambda rt: fake_site)
    monkeypatch.setattr(
        generation._qwen4_draft_program,
        "for_request",
        lambda rt, depth, draft_sampler, chain_plan: _FakeDraftProg(
            depth, refuse_key=(4096, 1, 0, None)
        ),
    )
    monkeypatch.setattr(
        generation._qwen4_sampled_chain,
        "claim",
        lambda rt, sampler: ("plan_token", None),
    )
    monkeypatch.setattr(
        generation._qwen4_sampled_chain,
        "release",
        lambda plan: released.append(plan),
    )

    rt = SimpleNamespace(mtp_enabled=True, make_mtp_cache=lambda: [_FakeCacheEntry(ratio=4)])
    sampler = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=20)
    res = generation.prewarm_qwen4_draft_programs(
        rt,
        depth=2,
        sampler=sampler,
        buckets=(1024, 4096, 8192),
        memory_budget_bytes=64 << 30,
        include_vision_delta=True,
        include_tail_depth1=True,
    )
    assert res["ran"] is True, res
    assert res["buckets_warmed"] == [1024, 4096, 8192]
    assert res["refused"] == 1
    assert released == ["plan_token"]

    # Vision rope_delta=0 warmed on cap<=4096 only (not cap=8192).
    assert any(c[0] == 1024 and c[3] == 0 for c in seen_calls)
    assert any(c[0] == 4096 and c[3] == 0 for c in seen_calls)
    assert not any(c[0] == 8192 and c[3] == 0 for c in seen_calls)

    # A trial has made sure of the memory: every depth down to the one an answer's last round has, for its kind of chat.
    earlier = list(seen_calls)
    for picture, shift in ((False, None), (True, 0)):
        seen_calls.clear()
        res = generation.prewarm_qwen4_draft_programs(
            rt, depth=3, sampler=sampler, buckets=(8192,), memory_budget_bytes=1, picture=picture)
        assert res["keys_live"] == res["keys_total"] == 12
        assert {c[1:4] for c in seen_calls} == {(d, a, shift) for d in (1, 2, 3) for a in range(4)}
    seen_calls[:] = earlier

    # Alternating distinct ratio-aligned offsets on repeated calls for the same key.
    offsets_1024_d2_a0 = [c[4] for c in seen_calls if c[:4] == (1024, 2, 0, None)]
    assert len(offsets_1024_d2_a0) == 3
    assert offsets_1024_d2_a0[0] != offsets_1024_d2_a0[1]
    assert offsets_1024_d2_a0[0] % 4 == 0 and offsets_1024_d2_a0[1] % 4 == 0

    # Verify cancellation stops immediately.
    cancel = threading.Event()
    cancel.set()
    res_cancel = generation.prewarm_qwen4_draft_programs(
        rt,
        depth=2,
        sampler=sampler,
        buckets=(1024, 4096),
        memory_budget_bytes=64 << 30,
        cancel_event=cancel,
    )
    assert res_cancel["cancelled"] is True
    assert res_cancel["calls"] == 0

    # Verify small-Mac budget skip.
    monkeypatch.setattr(
        generation,
        "_estimate_mtp_qsa_bucket_bytes",
        lambda layers, cap, db: cap * 4096,
    )
    res_budget = generation.prewarm_qwen4_draft_programs(
        rt,
        depth=2,
        sampler=sampler,
        buckets=(1024, 4096),
        memory_budget_bytes=8 << 30,  # 8 MiB cap
    )
    assert res_budget["buckets_skipped_budget"] == [4096]
    assert res_budget["buckets_warmed"] == [1024]


def test_prewarm_qwen4_draft_programs_clears_stale_last_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import qwen4_draft_program as qdp

    class _FakeCacheEntry:
        def __init__(self, ratio: int = 4) -> None:
            self.ratio = ratio
            self.kv = SimpleNamespace(offset=0, step=256, keys=None, values=None)
            self.raw_keys = None
            self.pooled = None
            self.pooled_len = 0

    call_counts: dict[tuple[int, int, int], int] = {}
    fake_site = SimpleNamespace(last_decline="refused:stale_prior", declined=lambda: False)
    hs = qdp._history_step()

    class _FakeMtp:
        def named_modules(self):
            sub = SimpleNamespace(
                hc_count=4,
                hidden_size=8,
                hc_norm=SimpleNamespace(weight=mx.zeros((8,), dtype=mx.bfloat16)),
            )
            return [("proj", sub)]

    class _FakeDraftProg:
        def __init__(self, depth: int) -> None:
            self._depth = depth
            self._mtp = _FakeMtp()
            self._layers = [
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        n_kv_heads=2,
                        head_dim=16,
                        indexer=SimpleNamespace(head_dim=16, ratio=4),
                        _mrope_axes=None,
                    )
                )
            ]

        def run_chain(
            self,
            widened: Any,
            tok_id: int,
            mtp_cache: list[_FakeCacheEntry],
            *,
            uniforms: Any = None,
            committed: Any = None,
            rope_delta: int | None = None,
            advance_tokens: tuple[int, ...] | None = None,
            hidden_window: Any = None,
        ) -> Any:
            # Verify prewarm cleared stale last_decline before calling run_chain.
            assert fake_site.last_decline == ""
            off = int(mtp_cache[0].kv.offset)
            adv_rows = len(advance_tokens) if advance_tokens else 0
            cap = qdp._choose_capacity(
                off + adv_rows + self._depth,
                0,
                ratio=4,
                kv_step=256,
                history_step=hs,
            )
            key = (cap, self._depth, adv_rows)
            c = call_counts.get(key, 0) + 1
            call_counts[key] = c
            if key == (1024, 2, 0):
                fake_site.last_decline = "refused:grid_differs"
                return SimpleNamespace(native_used=False)
            # Intentionally do NOT reset fake_site.last_decline here, mirroring
            # ReplaySite.plan() returning True on an already-warmed geometry.
            return SimpleNamespace(native_used=(c >= 2))

    monkeypatch.setattr(generation._qwen4_draft_program, "enabled", lambda: True)
    monkeypatch.setattr(generation._qwen4_draft_program, "native_enabled", lambda: True)
    monkeypatch.setattr(generation._qwen4_draft_program, "draft_site", lambda rt: fake_site)
    monkeypatch.setattr(
        generation._qwen4_draft_program,
        "for_request",
        lambda rt, depth, draft_sampler, chain_plan: _FakeDraftProg(depth),
    )
    monkeypatch.setattr(
        generation._qwen4_sampled_chain,
        "claim",
        lambda rt, sampler: ("plan_token", None),
    )
    monkeypatch.setattr(generation._qwen4_sampled_chain, "release", lambda plan: None)

    rt = SimpleNamespace(mtp_enabled=True, make_mtp_cache=lambda: [_FakeCacheEntry(ratio=4)])
    sampler = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=20)
    res = generation.prewarm_qwen4_draft_programs(
        rt,
        depth=2,
        sampler=sampler,
        buckets=(1024,),
        memory_budget_bytes=64 << 30,
        include_vision_delta=False,
        include_tail_depth1=False,
    )
    assert res["ran"] is True
    assert res["keys_total"] == 3
    assert res["refused"] == 1
    assert res["keys_live"] == 2
    assert res["buckets_warmed"] == [1024]


def test_prewarm_qwen4_draft_for_state_guards_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def _fake_prewarm(rt, *, depth, sampler, context_window, memory_budget_bytes, cancel_event):
        captured.append(
            {
                "depth": depth,
                "temp": sampler.temperature,
                "top_p": sampler.top_p,
                "top_k": sampler.top_k,
                "ctx": context_window,
            }
        )
        return {"ran": True, "keys_live": 3}

    monkeypatch.setattr(generation, "prewarm_qwen4_draft_programs", _fake_prewarm)

    # Skips when block_drafter active (S-Mode).
    st_smode = SimpleNamespace(
        args=SimpleNamespace(speculation="auto", depth=2, temperature=None, top_p=None, top_k=None),
        runtime=SimpleNamespace(mtp_enabled=True, block_drafter=object()),
        lock=threading.Lock(),
    )
    out_sm = openai_mod._prewarm_qwen4_draft_for_state(st_smode)
    assert out_sm["ran"] is False
    assert out_sm["reason"] == "block_drafter_active"

    # Skips when dflash2 is loaded/enabled.
    st_d2 = SimpleNamespace(
        args=SimpleNamespace(speculation="auto", depth=2),
        runtime=SimpleNamespace(mtp_enabled=True, block_drafter=None, dflash2_status={"enabled": True}),
        lock=threading.Lock(),
    )
    assert openai_mod._prewarm_qwen4_draft_for_state(st_d2)["reason"] == "block_drafter_active"

    # Skips when speculation=off or generation_mode=ar.
    st_off = SimpleNamespace(
        args=SimpleNamespace(speculation="off", depth=2),
        runtime=SimpleNamespace(mtp_enabled=True, block_drafter=None),
        lock=threading.Lock(),
    )
    assert openai_mod._prewarm_qwen4_draft_for_state(st_off)["reason"] == "speculation_off"

    st_ar = SimpleNamespace(
        args=SimpleNamespace(generation_mode="ar", speculation="auto", depth=2),
        runtime=SimpleNamespace(mtp_enabled=True, block_drafter=None),
        lock=threading.Lock(),
    )
    assert openai_mod._prewarm_qwen4_draft_for_state(st_ar)["reason"] == "ar_mode"
    assert not captured

    # Explicit None sampler args default cleanly to Qwen4 native 1.0 / 0.95 / 20 (NOT 0.0).
    st_ok = SimpleNamespace(
        args=SimpleNamespace(
            speculation="auto",
            depth=None,
            temperature=None,
            top_p=None,
            top_k=None,
        ),
        runtime=SimpleNamespace(
            mtp_enabled=True,
            block_drafter=None,
            _mtplx_block_drafter_cache=None,
        ),
        context_window=65536,
        metal_memory_caps={"memory_limit_bytes": 64 << 30},
        lock=threading.Lock(),
    )
    out_ok = openai_mod._prewarm_qwen4_draft_for_state(st_ok)
    assert out_ok["ran"] is True
    assert captured == [
        {"depth": 2, "temp": 1.0, "top_p": 0.95, "top_k": 20, "ctx": 65536}
    ]


def test_non_inkling_answer_floor_and_post_restart_bpe_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab: dict[str, list[int]] = {
        "<|im_start|>assistant\n": [101, 102],
        "<|im_start|>assistant": [101],
        "<|im_end|>": [109],
        "<|turn>model\n": [201, 202],
        "<|turn>model": [201],
        "<turn|>": [209],
    }
    id_to_str: dict[int, str] = {
        1: "<|im_start|>user\nhi<|im_end|>\n",
        101: "<|im_start|>assistant",
        102: "\n",
        10: "hello",
        11: " world",
        12: "hello world",
        13: "DIFFERENT",
        109: "<|im_end|>",
        20: "\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n",
        201: "<|turn>model",
        202: "\n",
        209: "<turn|>",
    }

    class _FakeTok:
        inkling_protocol = False

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(vocab.get(text, []))

        def decode(self, ids: list[int] | tuple[int, ...]) -> str:
            return "".join(id_to_str.get(int(i), f"<{i}>") for i in ids)

    tok = _FakeTok()

    # Turn-1 prompt without a closed assistant turn MUST return None.
    assert openai_mod._non_inkling_answer_floor([1, 101, 102], tok) is None
    # Turn-2 Qwen & Gemma4 prompts with closed assistant turns return body_start.
    t2_qwen = [1, 101, 102, 12, 109, 20]
    assert openai_mod._non_inkling_answer_floor(t2_qwen, tok) == 3
    assert openai_mod._non_inkling_answer_floor([1, 201, 202, 12, 209, 20], tok) == 3

    banked_stream = (1, 101, 102, 10, 11, 109)
    fake_state = SimpleNamespace(
        args=SimpleNamespace(
            prompt_cache_mode="on",
            strip_assistant_reasoning_history=False,
        ),
        runtime=SimpleNamespace(tokenizer=tok, model=None, model_type="qwen4"),
        sessions=SimpleNamespace(peek=lambda sid: None),
        session_bank=object(),
    )
    fake_req = SimpleNamespace(model="test-model", messages=[], extra={})

    monkeypatch.setattr(openai_mod, "_committed_reasoning_canonicalization_enabled", lambda: True)
    monkeypatch.setattr(openai_mod, "_reasoning_history_scoped_active", lambda st: False)
    monkeypatch.setattr(openai_mod, "_reasoning_parser_for_state", lambda st: "qwen4")
    monkeypatch.setattr(openai_mod, "_session_stream_from_bank", lambda st, sid, ids: banked_stream)
    monkeypatch.setattr(openai_mod, "_shared_streams_from_bank", lambda st, ids: [])
    monkeypatch.setattr(openai_mod, "_decodable_ids", lambda st, ids: list(ids))
    monkeypatch.setattr(openai_mod, "_scrub_inbound_committed_reasoning", lambda m: m)

    def _fake_splice(st, messages, compare_ids, committed, cp_raw, outcome):
        if list(compare_ids[:5]) == [1, 101, 102, 12, 109] and tuple(committed[:6]) == banked_stream:
            out_ids = [1, 101, 102, 10, 11, 109] + list(compare_ids[5:])
            outcome["applied"] = True
            outcome["cp_spliced"] = 6
            return (messages, out_ids)
        outcome["applied"] = False
        outcome["refused_reason"] = "text_mismatch"
        return None

    monkeypatch.setattr(openai_mod, "_splice_prompt_onto_committed", _fake_splice)

    msgs = [
        SimpleNamespace(role="user", content="hi"),
        SimpleNamespace(role="assistant", content="hello world"),
        SimpleNamespace(role="user", content="next"),
    ]
    # 1) Exact session_id recovery ("bank") splices text-identical BPE drift [12] -> [10, 11].
    tpl_obs: dict[str, Any] = {}
    req_obs: dict[str, Any] = {}
    res = openai_mod._maybe_canonicalize_committed_reasoning(
        fake_state,
        messages=msgs,
        prompt_ids=t2_qwen,
        headers={},
        metadata={},
        request=fake_req,
        thinking_enabled=True,
        reasoning_effort="high",
        tools=None,
        tool_choice=None,
        tool_prompt_mode="default",
        template_observability=tpl_obs,
        request_observability=req_obs,
        session_id="sess-after-restart",
    )
    assert res is not None and res[1] == [1, 101, 102, 10, 11, 109, 20]
    assert req_obs["committed_reasoning_canonicalization"]["committed_source"] == "bank"

    # 2) Content mismatch fails closed (returns None, does not mutate prompt).
    bad_res = openai_mod._maybe_canonicalize_committed_reasoning(
        fake_state,
        messages=msgs,
        prompt_ids=[1, 101, 102, 13, 109, 20],
        headers={},
        metadata={},
        request=fake_req,
        thinking_enabled=True,
        reasoning_effort="high",
        tools=None,
        tool_choice=None,
        tool_prompt_mode="default",
        template_observability={},
        request_observability={},
        session_id="sess-after-restart",
    )
    assert bad_res is None

    # 3) Anonymous post-restart ("bank_prefix"): strict splice ONLY; NEVER substitutes reasoning.
    monkeypatch.setattr(openai_mod, "_session_stream_from_bank", lambda st, sid, ids: ())
    monkeypatch.setattr(
        openai_mod,
        "_shared_streams_from_bank",
        lambda st, ids: [(1, 101, 102, 99, 109), banked_stream],
    )

    def _forbid_sub(*args, **kwargs):
        raise AssertionError("Cross-session reasoning substitution must NOT run on bank_prefix!")

    monkeypatch.setattr(openai_mod, "_substitute_committed_reasoning_messages", _forbid_sub)
    anon_obs: dict[str, Any] = {}
    anon_res = openai_mod._maybe_canonicalize_committed_reasoning(
        fake_state,
        messages=msgs,
        prompt_ids=t2_qwen,
        headers={},
        metadata={},
        request=fake_req,
        thinking_enabled=True,
        reasoning_effort="high",
        tools=None,
        tool_choice=None,
        tool_prompt_mode="default",
        template_observability={},
        request_observability=anon_obs,
        session_id="anon-new-session",
    )
    assert anon_res is not None and anon_res[1] == [1, 101, 102, 10, 11, 109, 20]
    assert anon_obs["committed_reasoning_canonicalization"]["committed_source"] == "bank_prefix"


def test_non_inkling_post_restart_vision_splice_parity_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx.vision.splice import VisionSplice, is_image_key, vision_bank_key_ids

    pad_id = 47
    digest_a = 0x1111_2222_3333_4444
    digest_b = 0x9999_8888_7777_6666
    splice_a = VisionSplice(
        image_pad_token_id=pad_id,
        embeddings=mx.zeros((1, 1)),
        image_digests=(digest_a,),
        pad_counts=(1,),
    )
    splice_b = VisionSplice(
        image_pad_token_id=pad_id,
        embeddings=mx.zeros((1, 1)),
        image_digests=(digest_b,),
        pad_counts=(1,),
    )

    raw_ids = [1, 32, pad_id, 33, 101, 102, 12, 109, 20]
    raw_keyed = vision_bank_key_ids(raw_ids, splice_a)
    img_key_a = raw_keyed[2]
    assert is_image_key(img_key_a)
    banked_a = (1, 32, img_key_a, 33, 101, 102, 10, 11, 109)
    raw_keyed_b = vision_bank_key_ids(raw_ids, splice_b)
    img_key_b = raw_keyed_b[2]
    banked_other = (1, 32, img_key_b, 33, 101, 102, 99, 109)

    tok = SimpleNamespace(
        inkling_protocol=False,
        decode=lambda ids: "hello world",
    )
    bank_holder: dict[str, tuple[int, ...]] = {"stream": banked_a}
    fake_state = SimpleNamespace(
        _vision_spec_cache=SimpleNamespace(image_token_id=pad_id),
        args=SimpleNamespace(
            prompt_cache_mode="on",
            strip_assistant_reasoning_history=False,
        ),
        runtime=SimpleNamespace(tokenizer=tok, model=None, model_type="qwen4", model_path="/m"),
        sessions=SimpleNamespace(
            peek=lambda sid: None,
            bank=SimpleNamespace(
                session_stream=lambda sid, *, model_path, prompt: bank_holder["stream"],
            ),
        ),
    )
    fake_req = SimpleNamespace(model="test-model", messages=[], extra={})
    msgs = [
        SimpleNamespace(role="user", content="look"),
        SimpleNamespace(role="assistant", content="hello world"),
        SimpleNamespace(role="user", content="next"),
    ]

    monkeypatch.setattr(openai_mod, "_committed_reasoning_canonicalization_enabled", lambda: True)
    monkeypatch.setattr(openai_mod, "_reasoning_history_scoped_active", lambda st: False)
    monkeypatch.setattr(openai_mod, "_reasoning_parser_for_state", lambda st: "qwen4")
    monkeypatch.setattr(openai_mod, "_decodable_ids", lambda st, ids: [i for i in ids if not is_image_key(i)])
    monkeypatch.setattr(openai_mod, "_scrub_inbound_committed_reasoning", lambda m: m)
    monkeypatch.setattr(openai_mod, "_committed_assistant_turns", lambda txt, **_kwargs: [])
    monkeypatch.setattr(openai_mod, "_shared_streams_from_bank", lambda st, ids: [])

    def _fake_splice(st, messages, compare_ids, committed, cp_raw, outcome):
        if tuple(committed) == banked_a and list(compare_ids[:8]) == raw_keyed[:8]:
            outcome["applied"] = True
            outcome["cp_spliced"] = len(banked_a)
            return (messages, list(banked_a) + list(compare_ids[8:]))
        outcome["applied"] = False
        return None

    monkeypatch.setattr(openai_mod, "_splice_prompt_onto_committed", _fake_splice)

    # 1) Exact session_id bank recovery sets compared_stream for non-Inkling vision turns
    #    and passes _vision_gate_canonicalization for a BPE splice after shared Image 1.
    compared: list[tuple[int, ...]] = []
    canon_obs: dict[str, Any] = {}
    canon = openai_mod._maybe_canonicalize_committed_reasoning(
        fake_state,
        messages=msgs,
        prompt_ids=raw_ids,
        headers={},
        metadata={},
        request=fake_req,
        thinking_enabled=True,
        reasoning_effort="high",
        tools=None,
        tool_choice=None,
        tool_prompt_mode="default",
        template_observability=canon_obs,
        session_id="sess-vision-restart",
        prompt_view=lambda ids: list(raw_keyed),
        compared_stream=compared,
    )
    assert compared == [banked_a]
    assert canon is not None
    receipt: dict[str, Any] = {"enabled": True, "canonicalized": False, "refused": None}
    served = openai_mod._vision_gate_canonicalization(
        fake_state,
        raw_keyed=raw_keyed,
        canonicalized=canon,
        splice=splice_a,
        canon_observability=canon_obs,
        template_observability={},
        receipt=receipt,
        session_id="sess-vision-restart",
        compared_stream=compared,
    )
    assert served is not None
    assert served[1] == [1, 32, pad_id, 33, 101, 102, 10, 11, 109, 20]
    assert receipt["canonicalized"] is True
    assert receipt["refused"] is None

    # 2) Anonymous bank_prefix winning via shared_others updates compared_stream to the winner.
    bank_holder["stream"] = ()
    monkeypatch.setattr(
        openai_mod,
        "_shared_streams_from_bank",
        lambda st, ids: [banked_other, banked_a],
    )
    compared_shared: list[tuple[int, ...]] = []
    canon_obs_shared: dict[str, Any] = {}
    canon_shared = openai_mod._maybe_canonicalize_committed_reasoning(
        fake_state,
        messages=msgs,
        prompt_ids=raw_ids,
        headers={},
        metadata={},
        request=fake_req,
        thinking_enabled=True,
        reasoning_effort="high",
        tools=None,
        tool_choice=None,
        tool_prompt_mode="default",
        template_observability=canon_obs_shared,
        session_id="anon-vision-restart",
        prompt_view=lambda ids: list(raw_keyed),
        compared_stream=compared_shared,
    )
    assert compared_shared == [banked_a]
    assert canon_shared is not None
    receipt_shared: dict[str, Any] = {"enabled": True, "canonicalized": False, "refused": None}
    served_shared = openai_mod._vision_gate_canonicalization(
        fake_state,
        raw_keyed=raw_keyed,
        canonicalized=canon_shared,
        splice=splice_a,
        canon_observability=canon_obs_shared,
        template_observability={},
        receipt=receipt_shared,
        session_id="anon-vision-restart",
        compared_stream=compared_shared,
    )
    assert served_shared is not None
    assert receipt_shared["canonicalized"] is True
    assert receipt_shared["refused"] is None

    # 3) Direct _vision_gate_canonicalization without compared_stream uses bank lookup.
    bank_holder["stream"] = banked_a
    receipt_direct: dict[str, Any] = {"enabled": True, "canonicalized": False, "refused": None}
    served_direct = openai_mod._vision_gate_canonicalization(
        fake_state,
        raw_keyed=raw_keyed,
        canonicalized=canon,
        splice=splice_a,
        canon_observability=canon_obs,
        template_observability={},
        receipt=receipt_direct,
        session_id="sess-vision-restart",
    )
    assert served_direct is not None
    assert receipt_direct["canonicalized"] is True

    # 4) Fail-closed mismatch guard: splice after an unshared image (digest_b != digest_a) refuses.
    crossed_b = [1, 32, img_key_b, 33, 101, 102, 10, 11, 109, 20]
    receipt_bad: dict[str, Any] = {"enabled": True, "canonicalized": False, "refused": None}
    tpl_obs_bad: dict[str, Any] = {}
    refused = openai_mod._vision_gate_canonicalization(
        fake_state,
        raw_keyed=raw_keyed_b,
        canonicalized=(msgs, crossed_b),
        splice=splice_b,
        canon_observability={"committed_reasoning_canonicalization": {"applied": True}},
        template_observability=tpl_obs_bad,
        receipt=receipt_bad,
        session_id="sess-vision-restart",
        compared_stream=[banked_a],
    )
    assert refused is None
    assert receipt_bad["canonicalized"] is False
    assert receipt_bad["refused"] == "canonicalization_crossed_an_image_not_in_the_session"
    assert tpl_obs_bad["committed_reasoning_canonicalization"]["applied"] is False


def test_q8_nax_smode_identity_active_without_qproduct_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx import nax_detect
    from mtplx.kernels import nax_q8_matmul, qwen4_qproduct

    monkeypatch.delenv(qwen4_qproduct.ENV_VAR, raising=False)
    monkeypatch.delenv(nax_q8_matmul.ENV_SMODE_ENABLE, raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(nax_detect, "gpu_family_fallback_forced", lambda: False)

    assert openai_mod._q8_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is True
    assert openai_mod._q8_nax_smode_identity_active(ComputeMode.LOSSLESS) is False

    monkeypatch.setenv(nax_q8_matmul.ENV_SMODE_ENABLE, "0")
    assert openai_mod._q8_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is False


def test_extract_dispatch_receipt_metrics_and_clamp() -> None:
    direct = openai_mod._extract_dispatch_receipt_metrics(
        {
            "native_program_launches": 1006,
            "custom_metal_dispatches": 140,
            "mlx_recorded_dispatches": 866,
            "native_command_buffers": 16,
            "native_site_dispatches": {"block_draft.verify": {"launches": 881}},
        }
    )
    assert direct["native_program_launches"] == 1006
    assert direct["custom_metal_dispatches"] == 140
    assert direct["mlx_recorded_dispatches"] == 866
    assert direct["native_command_buffers"] == 16
    assert direct["python_crossings"] == 0

    from_v3 = openai_mod._extract_dispatch_receipt_metrics(
        {
            "v3_runtime_receipt": {
                "native_program_launches": 250,
                "custom_metal_dispatches": 50,
                "mlx_recorded_dispatches": 200,
                "native_command_buffers": 4,
            }
        }
    )
    assert from_v3["native_program_launches"] == 250
    assert from_v3["custom_metal_dispatches"] == 50

    nested = openai_mod._extract_dispatch_receipt_metrics(
        {
            "compiled_verify": {
                "native_engine": {
                    "site": "qwen4.verify",
                    "native": 10,
                    "launches_per_run": 80.0,
                    "command_buffers_per_run": 2.0,
                },
                "qwen4_draft_program": {
                    "native_engine": {
                        "site": "qwen4.draft",
                        "native": 10,
                        "launches_total": 1400,
                        "custom_launches_total": 300,
                        "mlx_recorded_launches_total": 1100,
                        "command_buffers_total": 20,
                    }
                },
            }
        }
    )
    assert nested["native_program_launches"] == 2200
    assert nested["custom_metal_dispatches"] == 300
    assert nested["mlx_recorded_dispatches"] == 1900
    assert nested["native_command_buffers"] == 40

    receipt = openai_mod.build_runtime_receipt(
        compute_mode=ComputeMode.SMODE_STANDARD,
        stats={
            "native_program_launches": 1 << 40,
            "custom_metal_dispatches": 1 << 40,
            "mlx_recorded_dispatches": 500,
            "native_command_buffers": 12,
        },
    )
    assert receipt.custom_metal_dispatches == 0xFFFFFFFF
    assert receipt.mlx_recorded_dispatches == 500
    assert receipt.python_crossings == 0
