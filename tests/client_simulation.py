"""Real clients at MTPLX without a GPU: how much of what they send is found again, and why not all of it.

The server's own routes, prompt code, scheduler, both lanes, page pool, bank and SSD store run around a tiny model whose
arithmetic is a stand-in and whose words are given. ``fixtures/client_shapes.json.gz`` holds sessions recorded with the
real clients (December 2026: Claude Code 2.1.358, also with five agents of a workflow, OpenCode 2.6.7 with its background
summary, Codex 0.180.0, Hermes 0.21.6, Pi 1.12.0) as shapes: who asks when, which parts come again, how long each text is
and how much of its beginning an earlier one had. The texts are made up here; none of a client's own words is in it.

So whatever a client sends again is really compared, saved, found or read again by the engine's own code, and ``Judge``
knows for every request how much of it had been read or written before.

By hand: ``python -m tests.client_simulation opencode 3`` plays three OpenCodes at once and names the largest losses.
"""

from __future__ import annotations

import functools
import gzip
import http.client
import json
import re
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

SHAPES = Path(__file__).parent / "fixtures" / "client_shapes.json.gz"
VOCAB = 131072
BLOCK = 32  # words a round of the group writes
PATIENCE = 600  # seconds: a busy Mac is slow, not wrong
STATE = 16, 64, 122  # a recurrent state is as large as 2,400 tokens of a chat, as on Qwen 4 35B


# ---------------------------------------------------------------- what the clients send


class Words:
    """A tokenizer for which a word, a mark or a control token is one token, with Qwen 4's chat layout."""

    CONTROL = (
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
    )
    PIECES = re.compile("|".join(map(re.escape, CONTROL)) + r"| ?\w+|\s|[^\w\s]")
    chat_template = "{# Qwen 4's layout: tools, reasoning_effort, enable_thinking, preserve_thinking #}"

    def __init__(self):
        self.names, self.ids, self.lock = list(self.CONTROL), {n: i for i, n in enumerate(self.CONTROL)}, threading.Lock()
        self.eos_token_id, self.eos_token_ids = 2, {0, 2}

    def encode(self, text, add_special_tokens=False):
        return [self.ids[p] if p in self.ids else self._new(p) for p in self.PIECES.findall(text)]

    def _new(self, piece):
        with self.lock:
            if piece not in self.ids:
                self.names.append(piece)
                self.ids[piece] = len(self.names) - 1
            return self.ids[piece]

    def decode(self, tokens, **_):
        return "".join(self.names[int(t)] for t in tokens)

    def convert_tokens_to_ids(self, name):
        return self.ids.get(name)

    def convert_ids_to_tokens(self, token):
        return self.names[int(token)]

    def apply_chat_template(
        self, messages, *, tools=None, add_generation_prompt=False, tokenize=True, enable_thinking=None,
        reasoning_effort=None, preserve_thinking=True, **_,
    ):
        effort = "off" if enable_thinking is False else reasoning_effort or "high"
        out = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
        if tools:
            out += ["\n\n# Tools\n<tools>\n", *(json.dumps(tool) + "\n" for tool in tools), "</tools>"]
        out.append("<|im_end|>\n")
        for m in messages:
            said = m.get("content") or ""
            said = said if isinstance(said, str) else "".join(p if isinstance(p, str) else p.get("text", "") for p in said)
            if m["role"] == "assistant":
                out.append(f"<|im_start|>assistant\n<think>{(m.get('reasoning_content') or '').strip()}</think>{said.strip()}")
                for call in m.get("tool_calls") or ():
                    call = call.get("function", call)
                    given = call.get("arguments") or {}
                    given = json.loads(given) if isinstance(given, str) else given
                    rows = (f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in given.items())
                    out.append(f"<tool_call>\n<function={call['name']}>\n{''.join(rows)}</function>\n</tool_call>")
                out.append("<|im_end|>\n")
            else:
                role = "system" if m["role"] == "developer" else m["role"]
                out.append(f"<|im_start|>{role}\n{said}{chr(10) if role == 'tool' else ''}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
        return self.encode("".join(out)) if tokenize else "".join(out)


@functools.lru_cache
def shapes():
    return json.loads(gzip.decompress(SHAPES.read_bytes()))


class Client:
    """One recorded client. ``copy`` is another person with the same client: a folder and sessions of their own."""

    def __init__(self, name, copy=0):
        shape = shapes()[name]
        self.name, self.home = f"{name}-{copy}", f"/work/{name}-{copy}"
        self.begin = threading.Event()  # nothing is asked before
        self.begin.set()
        self.texts = [" ".join(f"{self.home}/project" if r == 0 else " ".join(f"w{i}" for i in range(r[0], r[0] + r[1])) for r in runs) for runs in shape["texts"]]
        parts = [self._fill(part) for part in shape["parts"]]
        sessions = {
            word for ask in shape["asks"] for key, value in shape["parts"][ask["headers"]].items()
            if re.search("session|thread|agent-id|parent|metadata", key) for word in re.findall(r"[0-9A-Za-z-]{16,}", value)
        }

        def own(text):
            for name in sessions:
                text = text.replace(name, f"{name[:-3]}{copy:03d}")
            return text

        self.asks = []
        for ask in shape["asks"]:
            body = {k: [parts[i] for i in v] if k in ("messages", "input", "tools", "system") and isinstance(v, list) else self._fill(v) for k, v in ask["body"].items()}
            self.asks.append({
                "path": ask["path"], "after": ask["after"], "share": ask["share"], "body": own(json.dumps(body)),
                "headers": {k: own(v) for k, v in parts[ask["headers"]].items()}, "answer": own("".join(map(self._fill, shape["parts"][ask["answer"]]))),
            })

    def _fill(self, value):
        if isinstance(value, dict):
            if "TEXT" in value:
                before, number, behind = value["TEXT"]
                return before + self.texts[number] + behind
            return json.dumps(self._fill(value["JSON"])) if "JSON" in value else {k: self._fill(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._fill(v) for v in value]
        return value.replace("FOLDER", self.home + "/project").replace("HOME", self.home) if isinstance(value, str) else value


class Talk:
    """A chat made up for a test. ``turns``: what is asked, what is answered, and which turns end before."""

    def __init__(self, name, *turns):
        self.name, self.begin = name, threading.Event()
        self.begin.set()
        self.asks = [
            {
                "path": "/v1/chat/completions", "headers": {"x-mtplx-session-id": f"{name}-{session}"}, "after": after, "share": 1.0, "answer": answer,
                "body": json.dumps({"model": "m", "messages": messages, "stream": True, "max_tokens": 4000}),
            }
            for session, messages, answer, after in turns
        ]


# ---------------------------------------------------------------- the engine around a stand-in


class Script:
    """What each request is answered, word for word, and how far the lane of a single chat has written its own."""

    def __init__(self, end):
        self.answers, self.end, self.entry, self.own, self.at = {}, end, None, [end], 0

    def of(self, entry):
        return self.answers.get(str(entry or "")) or [self.end]

    def word(self, words, i):
        return words[i] if i < len(words) else self.end


def _entry(slot):
    return ((slot.metadata or {}).get("request_observability") or {}).get("request_client_entry_id")


def _stand_in(swap, script):
    """Replace the arithmetic of the two layers and the draw of the words. Everything that keeps books stays."""

    import mlx_lm.models.gated_delta as stock

    import mtplx.block_draft.serve_loop as loop
    import mtplx.kernels.gdn_recurrence_wide as wide
    from mtplx.batching.layer_slices import LayerCosts
    from mtplx.block_draft.runtime import FastBlockDrafterRuntime
    from mtplx.kernels import sampler_law
    from mtplx.models import qwen4_exp as q4
    from mtplx.server import openai as oa

    def recurrence(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
        rows = k.sum(axis=1).astype(mx.float32).mean(axis=1)[:, None, None, :] + v.sum(axis=1).astype(mx.float32)[:, :, :, None]
        rows = mx.tile(rows, (1, 1, 1, STATE[0] * STATE[1] * STATE[2] // (rows.shape[1] * rows.shape[2] * rows.shape[3])))
        return mx.zeros_like(v), rows if state is None else state + rows

    def only_writes(attend):
        def write(self, x, cache):
            token = q4._QSA_HISTORY_ONLY.set(True)
            try:
                attend(self, x, cache)
            finally:
                q4._QSA_HISTORY_ONLY.reset(token)
            return mx.zeros_like(x)

        return write

    swap(wide, "gated_delta_update", lambda _: recurrence)
    swap(stock, "gated_delta_update", lambda _: recurrence)
    swap(q4.Attention, "__call__", only_writes)
    swap(LayerCosts, "learn", lambda _: lambda self, *_a: None)  # reads stay as wide as on the real model

    # A single chat: the word a row of scores gives, its drafts, and what the check says to them.
    def next_word(*_a, **_k):
        script.at += 1
        return script.word(script.own, script.at - 1)

    def verdict(drafts, *_a):
        kept = 0
        while kept < len(drafts) and int(drafts[kept]) == script.word(script.own, script.at + kept):
            kept += 1
        said = script.word(script.own, script.at + kept)
        script.at += kept + 1
        return loop.ChainOutcome(kept, said, ())

    def drafts(self, ring, anchor, *, block_size_override=None, output_drafts=None, on_submitted=None, **_k):
        rows = int(output_drafts if output_drafts is not None else (block_size_override or self.spec.block_size) - 1)
        if on_submitted is not None:
            on_submitted()
        block = [int(anchor), *(script.word(script.own, script.at + i) for i in range(rows))]
        return mx.array([block], dtype=mx.int32), block, None, None, None  # no odds, and nothing about how sure it is

    def with_its_words(steps):
        def run(state, prompt_ids, **kwargs):
            script.entry = (kwargs.get("request_observability") or {}).get("request_client_entry_id")
            script.own, script.at = script.of(script.entry), 0
            return (yield from steps(state, prompt_ids, **{**kwargs, "temperature": 0.0}))  # the check gets the drafts by hand

        return run

    swap(sampler_law, "draw_word", lambda _: next_word)
    swap(loop, "_accept_greedy", lambda _: verdict)
    swap(loop, "_accept_rows", lambda _: lambda block, *_a: verdict(block[1:]))  # a round with a bias, as in Codex's compaction
    swap(FastBlockDrafterRuntime, "propose_chain", lambda _: drafts)
    swap(oa, "_run_generation_steps", with_its_words)

    # Several together: a round reads up to BLOCK words of every answer and keeps each chat's books as the real one does.
    def draw(self, logits, slots, states, last):
        done = [0 if before is None else len(st.extra["committed_tokens"]) - int(s.prompt_len) + 1 for s, st, before in zip(slots, states, last)]
        return [script.word(script.of(_entry(slot)), n) for slot, n in zip(slots, done)]

    def together(self, states, batch, _depth):
        from mtplx.attention_context import attention_phase
        from mtplx.batching.v3_scheduler import V3DecodeStepResult
        from mtplx.engine.contracts import StopReason

        slots, texts = batch.slots, [script.of(_entry(slot)) for slot in batch.slots]
        at = [len(st.extra["committed_tokens"]) - int(slot.prompt_len) for slot, st in zip(slots, states)]
        left = [min(len(t) - a, int(s.max_tokens) - int(s.tokens_generated)) for t, a, s in zip(texts, at, slots)]
        n = min(BLOCK, *(max(1, rest) for rest in left))
        read = [[script.word(t, a + i) for i in range(n)] for t, a in zip(texts, at)]
        x, before = mx.array(read, dtype=mx.int32), mx.concatenate([st.extra["pending_widened"] for st in states], axis=0)
        with attention_phase("decode"):
            logits = self.model(x, cache=self._active_cache)
            wide = self.lm.model._last_widened
            if self._active_mtp_cache is not None:
                self.lm.mtp.fuse_and_run_history(mx.concatenate([before, wide[:, :-1]], axis=1), self.lm.model.embed_tokens(x), self._active_mtp_cache)
        mx.eval(logits, wide)
        out = []
        for b, (st, slot) in enumerate(zip(states, slots)):
            said, why = [], StopReason.NONE
            for i in range(1, n + 1):
                token = script.word(texts[b], at[b] + i)
                if token in (st.extra.get("stop_token_ids") or ()):
                    why = StopReason.EOS
                    break
                said.append(token)
                if int(slot.tokens_generated) + len(said) >= int(slot.max_tokens):
                    why = StopReason.MAX_TOKENS
                    break
            st.extra["committed_tokens"] += read[b]
            st.extra["pending_token"], st.extra["pending_token_emitted"] = script.word(texts[b], at[b] + n), True
            st.extra["pending_widened"] = mx.contiguous(wide[b : b + 1, -1:, :])
            if why is not StopReason.NONE and st.extra.get("session_bank") is not None:
                st.extra["last_logits"] = mx.contiguous(logits[b : b + 1, -1:, :])
            out.append(V3DecodeStepResult(slot_id=int(slot.slot_id), generated_tokens=len(said), finished=why is not StopReason.NONE, stop_reason=why, emitted_token_ids=tuple(said)))
        return out

    driver = oa._Qwen4BatchedExecutionDriver
    swap(driver, "_sample_batch_gpu", lambda _: draw)
    swap(driver, "_choose_mtp_depth_locked", lambda _: lambda self, states, slots, most: min(1, int(most)))
    swap(driver, "_decode_batched_mtp", lambda _: together)
    swap(driver, "_can_run_native_batched_ar_locked", lambda _: lambda self, *a, **k: False)


class Judge:
    """Every sequence the engine has read or written, and what each request could have used of them."""

    def __init__(self):
        self.seen, self.rows, self.lock = {}, {}, threading.Lock()
        self.strays = []  # answers that were not written as the script has them: then nothing here means anything

    def arrive(self, entry, prompt):
        prompt = np.asarray(prompt, np.int32)
        with self.lock:
            best = max(((self._shared(prompt, other), name) for name, other in self.seen.items()), default=(0, None))
            self.seen[entry] = prompt
            self.rows[entry] = {"entry": entry, "prompt": len(prompt), "possible": best[0], "like": best[1], "reached": 0, "lane": None}

    def answered(self, entry, words):
        with self.lock:
            if entry in self.seen:
                self.seen[entry] = np.concatenate([self.seen[entry], np.asarray(words, np.int32)])

    @staticmethod
    def _shared(a, b):
        n = min(len(a), len(b))
        differ = np.flatnonzero(a[:n] != b[:n])
        return int(differ[0]) if len(differ) else n


class Server:
    """The server's own app around the stand-in, on a port of this Mac. ``patch`` undoes everything at the end."""

    def __init__(self, patch, folder, *, ram_gb=128, lanes=8):
        import mtplx.block_draft as block_draft
        import mtplx.block_draft.serve_loop as loop
        import mtplx.os_memory as own
        import mtplx.system_memory as whole
        import uvicorn
        from mtplx import checkpoint_anchors, demotions, rehearsal, session_bank
        from mtplx.backends import fences
        from mtplx.batching.v3_scheduler import device_work_profile_for_chip
        from mtplx.block_draft.runtime import FastBlockDrafterRuntime
        from mtplx.cache_bank import SessionBankColdTier
        from mtplx.launch_lane import agent_env_block
        from mtplx.models import qwen4_exp as q4
        from mtplx.mtp_patch import MTPContract
        from mtplx.runtime import MTPLXRuntime
        from mtplx.server import openai as oa
        from mtplx.session_bank import SessionBank
        from tests.test_block_draft_serve import _make_drafter
        from tests.test_w3a_server_e2e import _build_synthetic_state

        def swap(owner, name, make):
            real = getattr(owner, name)
            ours = make(real)
            if callable(real) and not isinstance(ours, type):
                ours = functools.update_wrapper(ours, real)  # the engine asks functions which keywords they take
            patch.setattr(owner, name, ours)

        patch.setenv("MTPLX_REQUEST_LOG_JSONL", "off")  # also by hand: never into the log of an app on this Mac
        for name, value in agent_env_block("opencode", ram_gb << 30).items():  # as the app starts it for a coding client
            if not name.startswith("MTPLX_SESSION_BANK_"):  # the store is made below
                patch.setenv(name, value)
        # As in a process of its own: what a server learns from its tokenizer and counts is not there before, and gone afterwards.
        for module, fresh in (
            (checkpoint_anchors, {"_SYSTEM_MARKERS": None, "_TURN_MARKERS": None, "_REPLY_END_MARKERS": None}),
            (demotions, {"_COUNTS": dict.fromkeys(demotions.KINDS, 0), "_REASONS": {}}), (fences, {"_DECLINES": {}}), (rehearsal, {"STEPS": []}),
        ):
            for name, value in fresh.items():
                patch.setattr(module, name, value)
        self.tok, self.judge, self.folder = Words(), Judge(), folder
        self.script = Script(self.tok.eos_token_id)
        # Requests on their way to a lane, how many of them their own chat's running answer holds back, how many never came.
        self.coming, self.held, self.late, self.moved = set(), 0, 0, threading.Condition()
        self._on_the_processor(patch)
        _stand_in(swap, self.script)
        self._look_at_pictures(swap, oa)
        self._reads_take_time(swap, oa)
        model = self._tiny_model(q4)
        drafter = _make_drafter(
            "pairwise", seed=3, vocab_size=VOCAB, hidden_size=16, intermediate_size=16, num_heads=1, num_kv_heads=1, head_dim=16,
            num_target_layers=2, tap_layers=[0, 1], block_size=16, window=16, is_causal=True, candidates=4,
        )
        drafter = FastBlockDrafterRuntime(drafter, loop.TargetHead(model))
        swap(block_draft, "resolve_block_drafter_path", lambda _: lambda *_a, **_k: "tiny")
        swap(block_draft, "load_or_cached_block_drafter", lambda _: lambda *_a, **_k: drafter)
        runtime = MTPLXRuntime(
            model=model, tokenizer=self.tok, model_path=Path("models/synthetic-test"), mtp_enabled=True, contract=MTPContract(),
            backend_id="qwen4_exp", config={"model_type": "qwen4_moe"},
        )
        runtime.qwen4_fixed_m4_compiled_verify = True  # as on Qwen 4 35B: one copy of a chat, saved as it was written
        self.state = state = _build_synthetic_state(
            model_type="qwen4_moe", ram_gb=ram_gb, model_weights_gb=38, context_window=262144, use_model_scheduler=True,
            max_lanes_override=lanes, extra_runtime_attrs={"model": model, "make_cache": model.make_cache, "make_mtp_cache": model.make_mtp_cache},
        )
        state.runtime = runtime
        state.args.reasoning_effort, state.block_drafter_active = "high", True
        state.template_hash, state.reasoning_history_scoped_capable = oa._template_hash(self.tok), False

        # A Mac of its own: nothing here depends on what the real one does meanwhile.
        swap(whole, "_reader", lambda _: lambda: whole.SystemMemory(
            available_bytes=3 << 40, total_bytes=4 << 40, level_percent=90, free_bytes=3 << 40, file_backed_bytes=0, wired_bytes=0,
            compressor_bytes=0, swap_used_bytes=0, monotonic_s=time.monotonic(),
        ))
        for module in (own, oa):
            swap(module, "phys_footprint_bytes", lambda _: lambda *_a: int(mx.get_active_memory() + mx.get_cache_memory()))
        state.metal_memory_caps = {"applied": True, "memory_limit_bytes": 1 << 45}
        swap(oa, "_shutdown_flush_timeout_s", lambda _: lambda: 0.0)  # stopped, its folder is thrown away
        # A chat of 12 MB has one second to reach the SSD before it must go. A crowded Mac took longer and lost it.
        swap(session_bank, "_release_write_out_max_s", lambda _: lambda _entry: PATIENCE)

        self.tier = SessionBankColdTier(base_dir=folder, mode="on")
        self.bank = bank = SessionBank(max_entries=256, max_bytes=8 << 30, per_session_max_bytes=4 << 30, cold_tier=self.tier)
        state.sessions, state.session_bank_cold_tier, jobs = oa.EngineSessionManager(bank=bank), self.tier, state.model_scheduler
        oa._wire_saves_to_scheduler(bank, jobs)
        oa._wire_cold_tier_to_scheduler(self.tier, jobs)
        shape = {
            "model_type": "qwen4_moe", "num_hidden_layers": 2, "full_attention_interval": 2, "num_attention_heads": 1, "num_key_value_heads": 1,
            "head_dim": 8, "hidden_size": 16, "vocab_size": VOCAB, "linear_num_key_heads": 4, "linear_num_value_heads": STATE[0],
            "linear_key_head_dim": STATE[2], "linear_value_head_dim": STATE[1], "linear_conv_kernel_dim": 4, "indexer_n_heads": 1,
            "indexer_kv_heads": 1, "indexer_head_dim": 8, "indexer_budget": 8, "indexer_compress_ratio": 4, "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 262144,
        }
        state.v3_scheduler = oa._init_v3_scheduler_adapter(
            state, ram_bytes=ram_gb << 30, model_config=shape, model_weights_bytes=38 << 30, context_len=262144, max_lanes_override=lanes,
            device_profile=device_work_profile_for_chip("M5 Max"),
        )
        state.v3_prefix_waiter, state.v3_cow_prefix_store = state.v3_scheduler.prefix_waiter, state.v3_scheduler.cow_store
        self._listen_in(swap, oa, block_draft, loop)

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self.web = uvicorn.Server(uvicorn.Config(oa.create_app(state), log_level="error"))
        self.web_thread = threading.Thread(target=self.web.run, kwargs={"sockets": [sock]}, daemon=True)
        self.web_thread.start()
        while not self.web.started:
            time.sleep(0.01)

    def _look_at_pictures(self, swap, oa):
        """Pictures without an image model: each is 1,064 rows, as a screenshot of 1,216 x 896, placed as Qwen 4 places them. The
        engine tells them apart by their bytes, whatever they are."""

        start, pad, end = map(self.tok.convert_tokens_to_ids, ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
        spec = SimpleNamespace(
            model_type="qwen4_exp", image_token_id=pad, video_token_id=-1, vision_start_token_id=start, vision_end_token_id=end,
            spatial_merge_size=2, mrope_section=[2, 1, 1], model_dir=self.folder,
        )
        (Path(self.folder) / "preprocessor_config.json").write_text("{}")
        swap(oa, "_server_vision_spec", lambda _: lambda _state: spec)
        swap(oa, "_vision_rows_for_image", lambda _: lambda *_a, **_k: (mx.zeros((1064, 16)), 1064, (1, 56, 76)))

    def _reads_take_time(self, swap, oa):
        """A Mac needs half a second and more for a piece of a prompt, and a request 15 ms to its queue: agents that start
        together stand there before the first of them has read that piece. The stand-in reads it in no time. On a Mac with
        a fast processor the first agent had read all they share before the second one stood there, and 2,700 tokens more
        were read again than on a slower one. So a read ends when whoever is on the way has come."""

        from mtplx.engine_session import EngineSession

        def until_all_are_here(read):
            def run(*args, **kwargs):
                out = read(*args, **kwargs)
                self._wait_for_who_is_coming()
                return out

            return run

        def between_two_pieces(step):
            def run(state, **kwargs):
                if kwargs.get("prefill_remaining"):
                    self._wait_for_who_is_coming()
                return step(state, **kwargs)

            return run

        def at_its_chats_door(waits):
            def door(wait):
                def run(session, *args, **kwargs):
                    held = int(waits(session))
                    self._hold(held)
                    try:
                        return wait(session, *args, **kwargs)
                    finally:
                        self._hold(-held)

                return run

            return door

        swap(oa._Qwen4BatchedExecutionDriver, "prefill_fn", until_all_are_here)
        swap(oa._Qwen4BatchedExecutionDriver, "prefill_packed_fn", until_all_are_here)
        swap(oa, "_maybe_yield_serial_to_v3_step", between_two_pieces)  # the lane of a single chat
        # Whoever comes alone would be priced like the real model, gigabytes for any prompt. Here it needs what its rows take.
        swap(oa, "_prefill_forward_bill", lambda real: lambda *a, **k: {**real(*a, **k), "scratch": int(k["new_tokens"] * getattr(self, "_token", 0))})
        for name, waits in (  # a request that its own chat holds back is not on its way: this read may be what the chat waits for
            ("wait_for_running_turn", lambda s: not s._no_turn_runs.is_set()), ("wait_for_response_tail", lambda s: s._response_tail is not None),
            ("wait_for_pending_postcommit", lambda s: s._pending_postcommit is not None), ("wait_for_cancelled_holder", lambda s: s.in_flight),
        ):
            swap(EngineSession, name, at_its_chats_door(waits))

    def _wait_for_who_is_coming(self):
        with self.moved:
            if not self.moved.wait_for(lambda: len(self.coming) <= self.held, timeout=10):
                self.late += len(self.coming) - self.held
                self.coming.clear()  # they wait for something else, maybe for this read

    def _hold(self, change):
        with self.moved:
            self.held += change
            self.moved.notify_all()

    def _has_come(self, entry):
        with self.moved:
            self.coming.discard(entry)
            self.moved.notify_all()

    @staticmethod
    def _on_the_processor(patch):
        """No Metal, in this thread and in every one the server starts: MLX keeps the default device by thread."""

        def no_kernel(*_a, **_k):
            def launch(*_a, **_k):
                raise RuntimeError("the simulation has no GPU")

            return launch

        begin, before = threading.Thread._bootstrap_inner, mx.default_device()

        def started(thread):
            mx.set_default_device(mx.cpu)
            return begin(thread)

        patch.setattr(threading.Thread, "_bootstrap_inner", started)
        patch.setattr(mx.fast, "metal_kernel", no_kernel)
        mx.set_default_device(mx.cpu)
        mx.disable_compile()
        Server.undo = lambda: (mx.set_default_device(before), mx.enable_compile())

    @staticmethod
    def _tiny_model(q4):
        mx.random.seed(7)
        args = q4.TextArgs(
            model_type="qwen4_moe", vocab_size=VOCAB, hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=1,
            num_key_value_heads=1, head_dim=8, layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=1, linear_num_value_heads=4, hc_count=4, hc_lowrank=4,
            indexer_n_heads=1, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=4, partial_rotary_factor=1.0,
            mrope_section=[2, 1, 1], ple_layer_ids=[], ple_embed_dim=None, ngram_vocab_size_base=64, eos_token_id=0, num_experts=0,
            mtp_num_hidden_layers=1, tie_word_embeddings=False,
        )
        model = q4.TextModel(args)
        model.mtp = q4.Qwen4ExpMTP(args)
        model.lm_head = type(model.lm_head)(16, 64, bias=False)  # nobody reads what it says
        model.eval()
        mx.eval(model.parameters())
        return model

    def _listen_in(self, swap, oa, block_draft, loop):
        """Tell the judge what each request asks and what it found, also when its answer is stopped."""

        rows, script, asking = self.judge.rows, self.script, threading.local()

        def dispatched(send):
            def keep(state, prompt_ids, **kwargs):
                if entry := (kwargs.get("request_observability") or {}).get("request_client_entry_id"):
                    self.judge.arrive(entry, prompt_ids)
                asking.entry = entry
                kwargs["constraint_spec"] = None  # a forced call runs in a lane the stand-in does not have
                return send(state, prompt_ids, **kwargs)

            return keep

        def queued(submit):
            def run(*args, **kwargs):
                out = submit(*args, **kwargs)
                self._has_come(getattr(asking, "entry", None))
                return out

            return run

        def alone(generate):
            def run(rt, prompt_ids, **kwargs):
                if script.entry in rows:
                    rows[script.entry].update(reached=int(kwargs.get("restored_length") or 0), lane="single")
                out = generate(rt, prompt_ids, **kwargs)
                if [int(t) for t in out.tokens] != [script.word(script.own, i) for i in range(len(out.tokens))]:
                    self.judge.strays.append(script.entry)
                return out

            return run

        def in_the_group(prepare):
            def run(driver, slot_state, slot, **kwargs):
                out = prepare(driver, slot_state, slot, **kwargs)
                row = rows.get(_entry(slot))
                if row is not None and row["lane"] is None and out.get("first_prefill") and out.get("early_result") is None:
                    row.update(reached=int(slot.prompt_tokens_done), lane="group")
                return out

            return run

        def noted(note):
            def keep(state, envelope, *args, **kwargs):
                if (row := rows.get(envelope.get("request_client_entry_id"))) is not None and envelope.get("cached_tokens") is not None:
                    row["reached"] = int(envelope["cached_tokens"])
                return note(state, envelope, *args, **kwargs)

            return keep

        swap(oa, "_run_generation_dispatched", dispatched)
        swap(self.state.model_scheduler, "submit_foreground", queued)
        swap(self.state.v3_scheduler, "submit_request", queued)
        swap(block_draft, "generate_block_draft", alone)
        swap(loop, "generate_block_draft", alone)
        swap(oa._Qwen4BatchedExecutionDriver, "_prepare_slot_for_prefill", in_the_group)
        swap(oa, "_record_request_metrics", noted)

    def play(self, clients):
        """All clients at once, each request as soon as those before it have ended. The rows of the judge so far."""

        failed, threads, before = [], [], len(self.judge.rows)
        for client in clients:
            ended, before_it = [threading.Event() for _ in client.asks], [set(ask["after"]) for ask in client.asks]
            if client.begin.is_set():
                self.coming |= {f"{client.name}.{k}" for k, others in enumerate(before_it) if not others}

            def end(k, client=client, ended=ended, before_it=before_it):
                with self.moved:
                    self.coming |= {f"{client.name}.{j}" for j, others in enumerate(before_it) if others == {k}}
                    for others in before_it:
                        others.discard(k)
                self._has_come(f"{client.name}.{k}")
                ended[k].set()

            def run(client=client, k=0, ended=ended, end=end):
                try:
                    if client.begin.wait(PATIENCE) and all(ended[j].wait(PATIENCE) for j in client.asks[k]["after"]):
                        self._ask(client.asks[k], f"{client.name}.{k}")
                    else:
                        failed.append(f"{client.name}.{k} waited in vain")
                except Exception as error:  # noqa: BLE001
                    failed.append(f"{client.name}.{k}: {type(error).__name__} {error}")
                finally:
                    end(k)

            threads += [threading.Thread(target=run, kwargs={"k": k}, daemon=True) for k in range(len(client.asks))]
        for step in (threading.Thread.start, threading.Thread.join):
            for thread in threads:
                step(thread)
        asked, came = sum(len(client.asks) for client in clients), len(self.judge.rows) - before
        assert not failed and came == asked, f"{asked - came} of {asked} requests refused; {failed[:3]}"
        assert not self.judge.strays, f"the engine wrote other words than it was given: {self.judge.strays[:5]}"
        refused = [entry for entry, row in self.judge.rows.items() if row["lane"] is None]  # told inside a stream that began with 200
        assert not refused, f"no lane took {refused[:5]}"
        return list(self.judge.rows.values())

    def tokens_in_memory(self, peak=False):
        """All that is held now, or at most since the last question, as tokens of a chat: its rows and its draft history's."""
        if not hasattr(self, "_token"):
            layers = self.state.runtime.model.make_cache()
            self.state.runtime.model(mx.zeros((1, 1024), dtype=mx.int32), cache=layers)
            self._token = 2 * sum(leaf.nbytes for leaf in layers[1].state if leaf is not None) / 1024
        held = mx.get_peak_memory() if peak else mx.get_active_memory()
        mx.reset_peak_memory()
        return int(held / self._token)

    def room_for(self, tokens):
        """From now on a group has memory for so many more tokens of chats. None: for any."""
        from mtplx.server import openai as oa

        room = 1 << 45 if tokens is None else (self.tokens_in_memory() + tokens) * self._token / oa._PREFILL_ADMISSION_PRESSURE_FRACTION
        self.state.metal_memory_caps["memory_limit_bytes"] = int(room)

    def _ask(self, ask, entry):
        words = self.tok.encode(ask["answer"])
        self.script.answers[entry] = words
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=PATIENCE)
        connection.request("POST", ask["path"], ask["body"].encode(), {**ask["headers"], "content-type": "application/json", "x-mtplx-client-entry-id": entry})
        reply = connection.getresponse()
        assert reply.status == 200, reply.read()[:300]
        if (whole := ask["share"] >= 0.999):
            reply.read()
        else:  # the person stops this answer in the middle
            size, stop = 0, max(40, int(ask["share"] * len(ask["answer"])))
            while size < stop and (line := reply.readline()):
                size += _said(line)
            reply.close()
        connection.close()
        self.judge.answered(entry, [*words, self.script.end] if whole else words[: int(ask["share"] * len(words))])

    def stop(self):
        self.web.should_exit = True
        self.web_thread.join(20)  # it ends the scheduler, as the real one does
        self.state.model_scheduler.shutdown(wait=False, cancel_futures=True)
        self.tier.close()
        Server.undo()


def _said(line):
    """Characters of the answer in one line of a stream, in any of the three wire formats."""

    if not line.startswith(b"data: {"):
        return 0
    event = json.loads(line[6:])
    parts = [event.get("delta"), *[choice.get("delta") for choice in event.get("choices") or ()]]
    texts = [p if isinstance(p, str) else "".join(v for k, v in (p or {}).items() if k in ("content", "reasoning_content", "text", "thinking", "partial_json") and v) for p in parts]
    return sum(map(len, texts))


def lost(rows):
    """Tokens read again. Net: of two that come in the same moment the engine may read the later one first."""
    return sum(row["possible"] - row["reached"] for row in rows)


def report(rows, most=8):
    possible = sum(row["possible"] for row in rows)
    out = [f"{len(rows)} requests, {sum(r['prompt'] for r in rows):,} tokens, {possible:,} of them known, {lost(rows):,} read again ({100 - 100 * lost(rows) / max(1, possible):.2f}% found)"]
    for row in sorted(rows, key=lambda r: r["reached"] - r["possible"])[:most]:
        out.append(f"  {row['entry']}: {row['possible'] - row['reached']:,} read again, shares {row['possible']:,} of {row['prompt']:,} with {row['like']}, went on from {row['reached']:,} ({row['lane']})")
    return "\n".join(out)


def main(name, count=1):
    import tempfile

    import pytest

    with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        server, began = Server(patch, folder), time.time()
        try:
            rows = server.play([Client(name, k) for k in range(int(count))])
        finally:
            server.stop()
        print(report(rows), f"\n{time.time() - began:.1f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
