"""Where a conversation's next prompt leaves this one, and the checkpoint there.

A hybrid model resumes only at a saved recurrent state. The prompt read put
one 64 tokens before the end, a guess, and a warm turn of a few hundred tokens
put none at all. So a request that repeats a prompt and changes its ending
resumed far back:

* Claude Code asks for a safety check of every action: the whole transcript
  so far, the action, then the same closing instructions. Each check read
  1,100 to 2,400 tokens again for about 100 new ones (25 December 2026, 41
  checks of one session).
* A client's side question sends the current prompt with one more message of
  its own in place of the opened answer (GitHub #808).

The prompt itself says where that is: at the end of the part the client marked
with ``cache_control``, or where the answer opens.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

import mtplx.block_draft as block_draft
from mtplx import checkpoint_anchors, generation, session_bank, token_ids
from mtplx.block_draft.runtime import FastBlockDrafterRuntime
from mtplx.block_draft.serve_loop import TargetHead
from mtplx.checkpoint_anchors import AnchorPlan, last_prompt_left_at, next_prompt_leaves_at, retain_checkpoints
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from mtplx.server import openai
from mtplx.session_bank import SessionBank
from tests.test_block_draft_serve import _build_widened_qwen4_runtime, _make_drafter

START, SYSTEM, USER, ASSISTANT, NEWLINE, THINK, END, TOOL = range(50, 58)
OPEN_ANSWER = [START, ASSISTANT, NEWLINE, THINK]
MARKERS = (START, (USER, NEWLINE), (ASSISTANT, NEWLINE), TOOL)


class _ChatTokenizer:
    words = {"<|im_start|>": START, "<|im_end|>": END, "<tool_response>": TOOL}
    roles = {"system": [SYSTEM], "user\n": [USER, NEWLINE], "assistant\n": [ASSISTANT, NEWLINE]}

    def convert_tokens_to_ids(self, word):
        return self.words.get(word)

    def convert_ids_to_tokens(self, token):
        return next((word for word, known in self.words.items() if known == token), "")

    def encode(self, text, add_special_tokens=False):
        return self.roles.get(text) or [ord(char) % 40 for char in text]

    def decode(self, tokens, **_):
        return " ".join(map(str, tokens))


def _words(count: int, salt: int) -> list[int]:
    return [2 + (index * 7 + salt * 13 + index // 11) % 46 for index in range(count)]


def _message(role: int, body: list[int]) -> list[int]:
    return [START, role, NEWLINE, *body, END, NEWLINE]


@pytest.fixture(autouse=True)
def _chat_markers():
    known = checkpoint_anchors.turn_markers()
    checkpoint_anchors.configure_turn_markers(MARKERS)
    yield
    checkpoint_anchors.configure_turn_markers(known)


# ---------------------------------------------------------------------------
# The position, the plan, the retention
# ---------------------------------------------------------------------------


def test_the_next_prompt_leaves_where_the_answer_opens():
    chat = _message(SYSTEM, _words(30, 1)) + _message(USER, _words(20, 2))
    prompt = chat + OPEN_ANSWER
    assert next_prompt_leaves_at(prompt) == len(chat) + 1
    # The entry that holds the answer too names the same place.
    assert next_prompt_leaves_at((*prompt, *_words(200, 3), END)) == len(chat) + 1
    # A side question shares exactly that much with the prompt.
    side = chat + _message(USER, _words(5, 4)) + OPEN_ANSWER
    shared = next(i for i, (a, b) in enumerate(zip(prompt, side)) if a != b)
    assert shared == next_prompt_leaves_at(prompt)
    checkpoint_anchors.configure_turn_markers(None)
    assert next_prompt_leaves_at(prompt) is None


def _plan(tokens: int, *, inforward: bool, edge: int | None, mandatory=()):
    return generation._prefill_boundary_plan(
        tokens,
        capture_boundaries=True,
        inforward=inforward,
        tail_interval=256,
        mandatory_edges=mandatory,
        chunk_size=4096,
        next_prompt_edge=edge,
    )


def test_a_short_turn_records_the_edge_inside_its_one_forward():
    assert _plan(120, inforward=True, edge=None) == ([(0, 120)], ())
    assert _plan(120, inforward=True, edge=116) == ([(0, 120)], (116,))
    # A family that cannot record inside a forward gets no second one for it.
    assert _plan(120, inforward=False, edge=116) == ([(0, 120)], ())


def test_a_long_read_puts_its_last_checkpoint_at_the_edge_instead_of_the_guess():
    guessed, _ = _plan(4000, inforward=False, edge=None)
    known, _ = _plan(4000, inforward=False, edge=3996)
    assert guessed[-1] == (3936, 4000)
    assert known[-1] == (3996, 4000)
    assert len(known) == len(guessed)
    assert _plan(4000, inforward=True, edge=3996)[1][-1] == 3996


def _records(*positions: int):
    return [(position, None, None) for position in positions]


def test_a_checkpoint_at_the_edge_is_the_prompt_end_anchor():
    positions = (1024, 9000, 17000, 40000, 40972, 40996, 41000)
    plan = AnchorPlan(record_count=3, prompt_end=40999, stable_prefix=40996)
    assert [r[0] for r in retain_checkpoints(_records(*positions), plan)] == [1024, 40996, 41000]
    # Nothing recorded there: the newest one 64 tokens before the end, as before.
    without = tuple(position for position in positions if position != 40996)
    assert [r[0] for r in retain_checkpoints(_records(*without), plan)] == [1024, 40000, 41000]


def test_a_long_chat_over_its_budget_keeps_the_edge_in_the_bank():
    """A chat of 90,000 tokens has more grid points than its budget holds, and
    the edge shares its grid cell with an earlier checkpoint: the bank must
    know it, or the next side question reads the last turn again."""

    from tests.test_checkpoint_anchors import _boundary, _KV, _Recurrent, _runtime

    prompt = _words(89_996, 1) + OPEN_ANSWER
    edge = len(prompt) - len(OPEN_ANSWER) + 1
    grid = [*range(8192, 89_000, 8192), 89_800]
    for tokens in (prompt, prompt + _words(300, 2)):
        entry = SessionBank().put(
            runtime=_runtime(), token_ids=tokens,
            cache=[_KV(len(tokens)), _Recurrent(len(tokens))],
            logits=mx.zeros((1, 4)), hidden=None, mtp_history_policy="cycle",
            gdn_boundaries=[_boundary(p) for p in (*grid, edge, len(prompt))],
        )
        assert len(entry.gdn_boundaries) == 8
        assert entry.recurrent_boundary_at_or_below(edge)[0] == edge


def test_a_chat_keeps_where_its_last_prompt_ended():
    """OpenCode has its chat summed up from where it stood a prompt ago, when the chat has gone on already. That place
    shares its grid cell with others and went first: 16,500 tokens again for one summary (29 December 2026)."""

    from tests.test_checkpoint_anchors import _boundary, _KV, _Recurrent, _runtime

    before = _words(60_000, 1) + OPEN_ANSWER
    left = len(before) - len(OPEN_ANSWER) + 1
    prompt = before + _words(150, 2) + [END, NEWLINE, START, USER, NEWLINE, TOOL] + _words(4_000, 3) + [END, NEWLINE] + OPEN_ANSWER
    edge, bank = len(prompt) - len(OPEN_ANSWER) + 1, SessionBank()
    assert next_prompt_leaves_at(before) == last_prompt_left_at(prompt) == last_prompt_left_at(prompt + _words(90, 4)) == left
    assert last_prompt_left_at(before) is None
    entry = bank.put(
        runtime=_runtime(), token_ids=prompt, cache=[_KV(len(prompt)), _Recurrent(len(prompt))],
        logits=mx.zeros((1, 4)), hidden=None, mtp_history_policy="cycle",
        gdn_boundaries=[_boundary(p) for p in (*range(8192, 60_000, 8192), left, len(before), len(before) + 150, edge, len(prompt))],
    )
    kept = [record[0] for record in entry.gdn_boundaries]
    assert len(kept) == 8 and {left, edge, len(prompt)} <= set(kept)


# ---------------------------------------------------------------------------
# What the client marked
# ---------------------------------------------------------------------------

MARK = {"cache_control": {"type": "ephemeral"}}


def _text(text: str, **extra):
    return {"type": "text", "text": text, **extra}


def _after_mark(*blocks) -> str:
    request = openai.AnthropicMessagesRequest(
        model="m", max_tokens=8, messages=[{"role": "user", "content": list(blocks)}]
    )
    return openai._anthropic_to_chat_request(request).text_after_cache_mark


def test_the_text_after_the_last_mark_is_what_the_next_request_changes():
    closing = (_text("</transcript>\n"), _text("\nAnswer with <block>."))
    transcript = (_text("<transcript>\n"), _text("User: go\n", **MARK), _text("Bash ls\n", **MARK))
    assert _after_mark(*transcript, *closing) == "</transcript>\n\nAnswer with <block>."
    # Claude Code's own turns end at the mark; other clients set none.
    assert _after_mark(*transcript) == ""
    assert _after_mark(_text("<transcript>\n"), *closing) == ""
    result = {"type": "tool_result", "tool_use_id": "t", "content": "done"}
    assert _after_mark(_text("a", **MARK), result, *closing) == ""


def test_a_body_field_cannot_name_the_text_after_the_mark():
    request = openai.ChatCompletionRequest(messages=[], text_after_cache_mark="x", _text_after_cache_mark="x")
    assert request.text_after_cache_mark == ""


def test_the_marked_part_ends_one_token_before_the_closing_text():
    tokenizer = _ChatTokenizer()
    closing = "</transcript>\nJudge the last action."
    ending = tokenizer.encode(closing)
    marked = _message(SYSTEM, _words(40, 1)) + [START, USER, NEWLINE] + _words(60, 2)
    prompt = marked + ending + [END, NEWLINE] + OPEN_ANSWER
    assert openai._marked_part_end(tokenizer, prompt, closing) == len(marked) - 1
    # A template that wrote the ending in any other way: no edge.
    assert openai._marked_part_end(tokenizer, prompt[: -len(OPEN_ANSWER) - 4], closing) is None
    assert openai._marked_part_end(tokenizer, ending, closing) is None


# ---------------------------------------------------------------------------
# Tokens read again: the tiny model, the real bank and both single-chat loops
# ---------------------------------------------------------------------------


@pytest.fixture(params=["block", "autoregressive"])
def chat(request, tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_anchors, "SYSTEM_SEGMENT_MIN_TOKENS", 64)
    monkeypatch.setenv("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", "32")
    monkeypatch.setenv("MTPLX_SESSION_PREFIX_BLOCK_SIZE", "8")
    lane = request.param
    with mx.stream(mx.cpu):
        small = _build_widened_qwen4_runtime(tmp_path, seed=313, hc_count=4)
        runtime = MTPLXRuntime(
            model=small.model,
            tokenizer=_ChatTokenizer(),
            model_path=tmp_path,
            mtp_enabled=lane == "block",
            contract=MTPContract(),
        )
        runtime.config = {"model_type": "qwen4_moe"}
        runtime.one_copy_store = True
        if lane == "block":
            drafter = FastBlockDrafterRuntime(
                _make_drafter(
                    "pairwise", seed=314, hidden_size=64, intermediate_size=128, num_heads=4,
                    num_kv_heads=2, head_dim=16, num_target_layers=4, tap_layers=[0, 2],
                    block_size=8, window=16, is_causal=True, candidates=4,
                ),
                TargetHead(small.model),
            )
            monkeypatch.setattr(block_draft, "resolve_block_drafter_path", lambda *_: "tiny")
            monkeypatch.setattr(block_draft, "load_or_cached_block_drafter", lambda *_: drafter)
        yield _Chat(runtime, lane)


class _Chat:
    def __init__(self, runtime, lane):
        self.runtime, self.lane = runtime, lane
        self.bank = SessionBank(max_entries=32, max_bytes=1 << 28, per_session_max_bytes=1 << 28)

    def ask(self, prompt, *, session, marked=None, out=4, bank=True, save=True):
        """The answer's tokens and how much of the prompt was read for them."""

        shared = dict(
            max_tokens=out,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            seed=0,
            stop_token_ids=set(),
            token_callback=None,
            session_bank=self.bank if bank else None,
            session_id=session,
            session_restore_mode="reference",
            capture_final_state=bank,
            commit_prompt_state_to_bank=bank,
        )
        if self.lane == "block":
            result = generation._maybe_generate_block_draft(
                self.runtime, list(prompt), mode="mtp", prefill_callback=None, vision_splice=None,
                smode_session=None, constraint=None, first_token_logprobs_top_k=None,
                speculation_mode="block-drafter", stable_prefix_len=marked, **shared,
            )
        else:
            result = generation.generate_ar(
                self.runtime, list(prompt), trace_metadata={"stable_prefix_len": marked}, **shared
            )
        if bank and save:
            self.unread = result.final_state.unread_tail_tokens
            tokens = [*prompt, *result.tokens]
            values = openai._generation_final_bank_values(
                SimpleNamespace(runtime=self.runtime), result.final_state,
                prompt_ids=list(prompt), final_token_ids=tokens,
            )
            assert self.bank.put(
                runtime=self.runtime, **values, session_id=session, keep_live_ref=True,
                mtp_history_policy="cycle", snapshot_epoch=len(values["token_ids"]),
                hidden_variant=generation._resolve_runtime_base_hidden_variant(self.runtime, None),
            ) is not None
        return list(result.tokens), len(prompt) - int(result.stats.cached_tokens or 0)


def test_a_safety_check_reads_only_its_new_part(chat):
    transcript = _message(SYSTEM, _words(80, 1)) + [START, USER, NEWLINE] + _words(60, 2)
    closing = _words(70, 9) + [END, NEWLINE, *OPEN_ANSWER]
    for number in range(4):
        prompt = transcript + closing
        answer, read = chat.ask(prompt, session="s::aux", marked=len(transcript) - 1)
        if number:
            assert read == 1 + 12 + len(closing)
        assert answer == chat.ask(prompt, session=None, bank=False)[0]
        transcript = transcript + _words(12, 20 + number)


def test_a_side_question_reads_only_its_own_message(chat):
    history = _message(SYSTEM, _words(80, 5)) + _message(USER, _words(60, 6))
    for number in range(4):
        prompt = history + OPEN_ANSWER
        answer, read = chat.ask(prompt, session="main", out=6)
        assert answer == chat.ask(prompt, session=None, bank=False, out=6)[0]
        if number:  # the block drafter leaves the last word of its answer to this turn
            assert read == added + len(OPEN_ANSWER) + (chat.lane == "block")
        assert chat.unread == (chat.lane == "block")
        question = _message(USER, _words(9, 40 + number))
        side = history + question + OPEN_ANSWER
        answer_aside, read = chat.ask(side, session=f"side-{number}")
        assert read == len(question) + len(OPEN_ANSWER) - 1
        assert answer_aside == chat.ask(side, session=None, bank=False)[0]
        result = [END, NEWLINE, START, USER, NEWLINE, TOOL, *_words(30, 30 + number), END, NEWLINE]
        history, added = prompt + answer + result, len(result)


def test_a_new_session_goes_on_from_where_the_last_one_left_the_others(chat, monkeypatch):
    """Sessions in different folders share their rules and tools up to a place inside the system prompt. The second one
    shows it, and from the third on only the own part is read (26 December 2026: each new OpenCode read 5,839 tokens
    again, each Hermes 4,611). The place stays in a chat that goes on, and across a compaction."""
    monkeypatch.setattr(session_bank, "PARTING_MIN_TOKENS", 32)
    monkeypatch.setattr(session_bank, "PARTING_MARGIN", 8)
    rules, reads = _words(300, 1), []

    def session(number, question):
        return _message(SYSTEM, rules + _words(40, 20 + number)) + _message(USER, question) + OPEN_ANSWER

    for number in range(4):
        prompt = session(number, _words(20, 30 + number))
        answer, read = chat.ask(prompt, session=f"s{number}")
        assert answer == chat.ask(prompt, session=None, bank=False)[0]
        reads.append(read)
    place = 3 + len(rules) - 8
    assert reads[2:] == [len(prompt) - place] * 2 and min(reads[:2]) > reads[2]
    for turn in range(3):
        prompt = prompt + answer + [END, NEWLINE] + _message(USER, _words(200, 50 + turn)) + OPEN_ANSWER
        answer, _read = chat.ask(prompt, session="s3")
    chat.bank._entries = {ids: e for ids, e in chat.bank._entries.items() if ids[: len(prompt)] == tuple(prompt)}
    answer, read = chat.ask(session(9, _words(20, 60)), session="s9")
    assert read == reads[3]


def test_only_a_full_clear_forgets_where_waiting_prompts_part():
    from tests.test_checkpoint_anchors import _boundary, _KV, _Recurrent, _runtime

    bank = SessionBank()
    shared = _words(1024, 1)
    prompt = _message(USER, shared + [2]) + OPEN_ANSWER
    other = _message(USER, shared + [3]) + OPEN_ANSWER

    # Two waiting prompts can teach the bank a boundary before it stores any entry.
    places = bank.learn_parting_place(prompt, 0, [other])
    assert places
    assert bank.clear() == 0
    assert bank.parting_places(prompt) == ()
    assert bank.learn_parting_place(prompt, 0, [other]) == places

    for name, tokens in (("a", prompt), ("b", other)):
        assert bank.put(
            runtime=_runtime(), token_ids=tokens, cache=[_KV(len(tokens)), _Recurrent(len(tokens))],
            logits=mx.zeros((1, 4)), hidden=None, mtp_history_policy="cycle", session_id=name,
            gdn_boundaries=[_boundary(places[0])],
        )
    assert bank.clear(session_id="a") == 1
    assert bank.parting_places(other) == places
    assert bank.clear() == 1
    assert bank.parting_places(other) == ()


def test_a_place_is_remembered_only_where_it_saves_something(monkeypatch):
    from tests.test_checkpoint_anchors import _boundary, _KV, _Recurrent, _runtime

    bank = SessionBank()
    rules = [START, SYSTEM, NEWLINE, *_words(3000, 1)]

    def prompt(salt, question=20):
        return rules + _words(300, salt) + [END, NEWLINE] + _message(USER, _words(question, salt)) + OPEN_ANSWER

    def save(tokens, *points):
        return bank.put(
            runtime=_runtime(), token_ids=tokens, cache=[_KV(len(tokens)), _Recurrent(len(tokens))], logits=mx.zeros((1, 4)),
            hidden=None, mtp_history_policy="cycle", gdn_boundaries=[_boundary(p) for p in points],
        )

    assert bank.learn_parting_place(prompt(2), 0) == ()  # nobody else is here
    save(prompt(2), 1024)
    place = len(rules) - session_bank.PARTING_MARGIN
    assert bank.learn_parting_place(prompt(3), place - 511) == ()  # too little to gain
    assert bank.learn_parting_place(prompt(2) + _words(9, 9), len(prompt(2)) - 3) == ()  # the same conversation goes on
    assert bank.learn_parting_place(prompt(2), 1024) == ()  # the same first message again: the opened answer has a point
    assert bank.learn_parting_place(prompt(3), 1024) == (place,)
    assert bank.learn_parting_place(prompt(4), 1024) == (place,) and len(bank._parting_places) == 1
    assert SessionBank().learn_parting_place(prompt(3), 0, [prompt(4)]) == (place,)  # nothing saved, but somebody waits
    assert bank.parting_places(prompt(5)) == (place,) and bank.parting_places(_words(4000, 7)) == ()
    # A chat with more checkpoints than its budget holds keeps the one there.
    long = prompt(3, question=80_000)
    kept = save(long, place, place + 300, *range(8192, 80_000, 8192), len(long) - 3, len(long))
    assert len(kept.gdn_boundaries) == 8 and kept.recurrent_boundary_at_or_below(len(rules))[0] == place
    for salt in range(40):  # it never grows without end
        save([START, SYSTEM, NEWLINE, *_words(2000 + salt, 10 + salt), *_words(50, 3)] + OPEN_ANSWER, 5)
        bank.learn_parting_place([START, SYSTEM, NEWLINE, *_words(2000 + salt, 10 + salt), *_words(50, 4)] + OPEN_ANSWER, 5)
    assert len(bank._parting_places) == session_bank.PARTING_PLACES_KEPT


def test_of_several_chats_with_the_same_beginning_the_one_with_the_nearest_checkpoint_serves():
    """Five agents share their rules with every other one, so all of them match the same tokens. The longest chat was taken,
    also when its last checkpoint before the place where they part lay far below another one's."""
    from tests.test_checkpoint_anchors import _boundary, _KV, _Recurrent, _runtime

    bank, rules = SessionBank(), _words(3000, 1)
    for salt, length, points in ((2, 900, (1024, 3400)), (3, 300, (1024, 2900, 3100)), (4, 600, (2048,))):
        tokens = rules + _words(length, salt)
        assert bank.put(
            runtime=_runtime(), token_ids=tokens, cache=[_KV(len(tokens)), _Recurrent(len(tokens))], logits=mx.zeros((1, 4)),
            hidden=None, mtp_history_policy="cycle", gdn_boundaries=[_boundary(p) for p in points],
        )
    plan = bank.restore_plan(rules + _words(400, 5))
    assert (plan["reuse_tokens"], plan["source"].prefix_len) == (2900, 3300)


def test_a_warm_turn_turns_its_prompt_into_numbers_once(chat, monkeypatch):
    """The turn's scans, hashes and comparisons all read one array of the
    prompt. Each used to make its own: 70 ms before the first word at 200,000
    tokens, although only a hundred of them were new."""

    history = _message(SYSTEM, _words(80, 5)) + _message(USER, _words(60, 6)) + OPEN_ANSWER
    answer, _ = chat.ask(history, session="main")
    prompt = history + answer + [END, NEWLINE] + _message(USER, _words(20, 7)) + OPEN_ANSWER
    whole = []
    real = token_ids.array

    def counting(typecode, values=()):
        if hasattr(values, "__len__") and len(values) >= len(prompt):
            whole.append(len(values))
        return real(typecode, values)

    monkeypatch.setattr(token_ids, "array", counting)
    chat.ask(prompt, session="main", save=False)
    assert whole == [len(prompt)]
