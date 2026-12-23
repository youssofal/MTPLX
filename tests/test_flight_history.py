"""Offline checks for the writer-side flight index."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from mtplx.server.flight_history import FlightHistory, load_events, load_history


class FlightHistoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "metrics" / "flight-8000.jsonl")
        self.writer = FlightHistory(self.path)
        self.addCleanup(self.writer.close)

    def test_lazy_and_write_errors_reach_recorder(self):
        self.writer.append([])
        self.assertEqual(load_history(self.path), [])
        self.assertEqual(load_events(self.path, "missing"), [])
        self.assertFalse(Path(self.path).parent.exists())
        Path(self.path).parent.touch()
        with self.assertRaises(OSError):
            self.writer.append([{"ev": "begin", "ts": 1, "rid": "r"}])

    def test_shared_samples_and_replayed_batches(self):
        memory = {
            "ev": "mem", "ts": 3, "gpu_freq_mhz": 1550, "gpu_power_w": 24,
            "package_w": 30, "thermal": "heavy", "sys_available_bytes": 9000,
            "active": [{"rid": "a", "phase": "decode", "gen": 7, "ctx": 17, "prompt": 10},
                       {"rid": "b", "phase": "prefill"}],
        }
        sample = {"ev": "s", "ts": 2, "rid": "a", "dt": 0.1, "vt": 0.3, "vc": 4,
                  "acc": [3, 1], "drf": [4, 4], "lookup_rounds": 1, "counter_gen": 7,
                  "engine_sample_ts": 1.99, "native_command_buffers": 20}
        batch = [memory, sample, {"ev": "begin", "ts": 1, "rid": "a"}]
        self.writer.append(batch)
        self.writer.append(batch)
        self.assertEqual(load_events(self.path, "a"), [batch[-1], sample, memory])
        self.assertEqual(load_events(self.path, "b"), [memory])
        self.assertEqual(load_events(self.path, "unrelated"), [])
        with closing(sqlite3.connect(self.path + ".sqlite3")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory").fetchone(), (1,))

    def test_receipt_privacy_and_lookup_after_rotation(self):
        keep = {
            "served_model_id": "nano-quality", "compute_mode": "lossless", "ttft_s": 0.1,
            "completion_tokens": 8, "energy_source": "ioreport", "energy_joules": 12,
            "joules_per_token": 1.5, "native_engine_version": "0.7.0", "reasoning_tokens": 6,
            "answer_tokens": 2, "first_answer_s": 0.9, "producer_tokens_by_second": {"77": 8},
            "draft_native_pct": 75, "native_program_launches": 900, "effective_temperature": 1,
            "decline_counters": {"native_site:recording": 1}, "v3_lookup_chain": {"rounds": 3},
            "round_phases_ms": {"native": {"gpu": 9.3}}, "native_rounds": {"rounds": 4, "native": 3},
            "runtime_receipt": {"total_rounds": 4, "engine_version": "0.7.0", "native_rounds": 3},
        }
        private = {"session_id": "private", "request_last_user_preview": "private",
                   "args": ["private"], "text_path": "/Users/private", "api_key": "private",
                   "completion": "private", "token_ids": [73019], "reason": "private message"}
        receipt = {**keep, **private, "runtime_receipt": {**keep["runtime_receipt"], **private}}
        row = {"ev": "end", "rid": "req-abc", "ts": 5, **private, "_receipt": receipt}
        batch = [row, {"ev": "end", "rid": "req-old", "ts": 1, "_receipt": {"served_model_id": "other"}},
                 {"ev": "end", "rid": "warm", "ts": 7, "_receipt": {"warmup": True}}]
        self.writer.append(batch)
        self.writer.append(batch)
        self.writer.close()
        self.assertEqual([r["request_id"] for r in load_history(self.path)], ["req-abc", "req-old"])
        latest = load_history(self.path, request="latest")
        self.assertEqual(latest, [dict(keep, request_id="req-abc", logged_at_s=5)])
        self.assertEqual(load_history(self.path, request="-ab"), latest)
        self.assertEqual(load_history(self.path, model="NANO"), latest)
        self.assertEqual(load_history(self.path, limit=1), latest)
        self.assertEqual(load_history(self.path, request="%"), [])
        self.assertNotIn("private", json.dumps(load_events(self.path, "req-abc")))
