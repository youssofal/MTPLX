from unittest import TestCase

from mtplx.commands.trace_dips import analyze_dips, format_dips


class TraceDips(TestCase):
    def test_engine_time_and_request_scoped_power(self):
        events = []
        for t in range(31):
            rounds = 20 * t - 10 * max(0, t - 15)
            drafts = rounds - 2 * t
            events.append(dict(ev="s", rid="a", ts=t + 1, gen=t * 30, ctx=100 + t * 30, rc=t + 1,
                               engine_sample_ts=t, counter_gen=2 * rounds, vc=rounds, vt=.8 * t, dt=.1 * t,
                               drf=[drafts], acc=[drafts], lookup_rounds=2 * t, draft_native_rounds=drafts,
                               verify_native_rounds=rounds, native_program_launches=3 * rounds))
            events.append(dict(ev="mem", ts=t + 1, active=[{"rid": "a"}], active_count=1 if t < 20 else 2,
                               package_w=20, cpu_power_w=3, own_cpu_w=.6, gpu_freq_mhz=900, thermal="moderate"))
            events.append(dict(ev="mem", ts=t + 1, active=[{"rid": "b"}], package_w=99, gpu_freq_mhz=10))
        result = analyze_dips({"request_id": "a", "joules_per_token": 99}, events)
        w, = result["windows"]
        a, b = w["before"], w["after"]
        self.assertEqual((w["phase"], a["end_ts"], a["end_ctx"]), ("reasoning", 15, 700))
        self.assertEqual((a["tok_s"], b["tok_s"], b["verify_ms"], b["draft_ms"]), (40, 20, 80, 10))
        self.assertEqual((a["mtp_accept_pct"], a["reuse_pct"], a["draft_native_pct"]), ([100], 10, 100))
        self.assertEqual((b["verify_native_pct"], b["native_program_launches"]), (100, 450))
        self.assertEqual((a["gpu_freq_mhz"], a["package_joules_per_token"]), (900, .5))
        self.assertTrue(b["shared"])
        self.assertNotIn("package_joules_per_token", b)
        text = format_dips(result)
        self.assertIn("Verification took longer", text)
        self.assertIn("3.0 CPU W  0.6 MTPLX server W", text)
        self.assertIn("not all other programs", text)

    def test_sparse_legacy_counters_and_phase_boundary(self):
        events = []
        for t in range(62):
            j = max(0, t - 31)
            gen = 80 * min(31, t) + 40 * j - 20 * max(0, j - 15)
            vc = 10 * (t - t % 2)
            events.append(dict(ev="s", ts=t, gen=gen, rc=1, cc=j, vc=vc, drf=[vc], thermal="heavy"))
        w, = analyze_dips({}, events)["windows"]
        self.assertEqual(w["phase"], "content")
        self.assertEqual(w["before"]["end_ts"], 46)
        self.assertIn("Fewer tokens per round", w["diagnosis"])
        for side in (w["before"], w["after"]):
            self.assertNotIn("verify_ms", side)
            self.assertNotIn("reuse_pct", side)
            self.assertNotIn("mtp_accept_pct", side)

    def test_reset_and_transient_are_not_sustained_drops(self):
        reset = [dict(ev="s", ts=t, gen=40 * t - 20 * max(0, t - 15), vc=t % 16) for t in range(31)]
        brief = [dict(ev="s", ts=t, gen=40 * t - 38 * min(3, max(0, t - 15))) for t in range(40)]
        for events in (reset, brief, []):
            self.assertFalse(analyze_dips({}, events)["windows"])
