"""Clean-room Tekken v15 (n4-v6) tokenizer and Mistral 5 chat encoder.

Implements the official ``tekken.json`` v15 specification used by Mistral 5 Nano
(``NemoChonk-Nano-95B-A7B-Preview``):
- 262,144-token vocabulary: 1,000 special/control slots (0..999) + 261,144 byte-level
  BPE merge ranks (1000..262143).
- Safe binary content-hash cache (no pickle) under ``~/.mtplx/cache/tekken/`` plus
  in-memory LRU cache to avoid re-parsing the 33.5 MB ``tekken.json`` repeatedly.
- Control-token injection safety: untrusted user/system/tool text is encoded strictly
  through byte-level BPE with control-token matching disabled; protocol delimiters
  (``[INST]``, ``[SYSTEM_PROMPT]``, ``[AVAILABLE_TOOLS]``, ``[MODEL_SETTINGS]``,
  ``[TOOL_CALLS]``, ``[ARGS]``, ``[CALL_ID]``, ``[TOOL_RESULTS]``, ``[TOOL_CONTENT]``,
  ``[THINK]``, ``[/THINK]``, ``[IMG]``, ``[IMG_BREAK]``, ``[IMG_END]``) are emitted
  exclusively by typed chat segments.
- Native sampling defaults: ``temperature=1.0, top_p=1.0, min_p=0.005, top_k=0``.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    import regex as _regex_mod  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - fallback when regex package absent
    _regex_mod = None

from mtplx.chat_encode_cache import PieceMemo, remembering

TEKKEN_V15_VERSION = "v15"
TEKKEN_V15_PROFILE = "n4-v6"
TEKKEN_V15_DEFAULT_VOCAB_SIZE = 262144
TEKKEN_V15_DEFAULT_NUM_SPECIAL = 1000

# Verified Tekken v15 special token IDs from official tekken.json
TOK_UNK = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_INST_OPEN = 3
TOK_INST_CLOSE = 4
TOK_AVAILABLE_TOOLS_OPEN = 5
TOK_AVAILABLE_TOOLS_CLOSE = 6
TOK_TOOL_RESULTS_OPEN = 7
TOK_TOOL_RESULTS_CLOSE = 8
TOK_TOOL_CALLS = 9
TOK_IMG = 10
TOK_PAD = 11
TOK_IMG_BREAK = 12
TOK_IMG_END = 13
TOK_PREFIX = 14
TOK_MIDDLE = 15
TOK_SUFFIX = 16
TOK_SYSTEM_PROMPT_OPEN = 17
TOK_SYSTEM_PROMPT_CLOSE = 18
TOK_TOOL_CONTENT = 19
TOK_AUDIO = 24
TOK_BEGIN_AUDIO = 25
TOK_ARGS = 32
TOK_CALL_ID = 33
TOK_THINK_OPEN = 34
TOK_THINK_CLOSE = 35
TOK_MODEL_SETTINGS_OPEN = 36
TOK_MODEL_SETTINGS_CLOSE = 37

TEKKEN_V15_SPECIAL_TOKENS: dict[int, tuple[str, bool]] = {
    TOK_UNK: ("<unk>", True),
    TOK_BOS: ("<s>", True),
    TOK_EOS: ("</s>", True),
    TOK_INST_OPEN: ("[INST]", True),
    TOK_INST_CLOSE: ("[/INST]", True),
    TOK_AVAILABLE_TOOLS_OPEN: ("[AVAILABLE_TOOLS]", True),
    TOK_AVAILABLE_TOOLS_CLOSE: ("[/AVAILABLE_TOOLS]", True),
    TOK_TOOL_RESULTS_OPEN: ("[TOOL_RESULTS]", True),
    TOK_TOOL_RESULTS_CLOSE: ("[/TOOL_RESULTS]", True),
    TOK_TOOL_CALLS: ("[TOOL_CALLS]", True),
    TOK_IMG: ("[IMG]", True),
    TOK_PAD: ("<pad>", True),
    TOK_IMG_BREAK: ("[IMG_BREAK]", True),
    TOK_IMG_END: ("[IMG_END]", True),
    TOK_PREFIX: ("[PREFIX]", True),
    TOK_MIDDLE: ("[MIDDLE]", True),
    TOK_SUFFIX: ("[SUFFIX]", True),
    TOK_SYSTEM_PROMPT_OPEN: ("[SYSTEM_PROMPT]", True),
    TOK_SYSTEM_PROMPT_CLOSE: ("[/SYSTEM_PROMPT]", True),
    TOK_TOOL_CONTENT: ("[TOOL_CONTENT]", True),
    TOK_AUDIO: ("[AUDIO]", True),
    TOK_BEGIN_AUDIO: ("[BEGIN_AUDIO]", True),
    TOK_ARGS: ("[ARGS]", True),
    TOK_CALL_ID: ("[CALL_ID]", True),
    TOK_THINK_OPEN: ("[THINK]", False),
    TOK_THINK_CLOSE: ("[/THINK]", False),
    TOK_MODEL_SETTINGS_OPEN: ("[MODEL_SETTINGS]", True),
    TOK_MODEL_SETTINGS_CLOSE: ("[/MODEL_SETTINGS]", True),
}

NEMOCHONK_NATIVE_SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "top_k": 0,
}

TEKKEN_V15_EFFORT_VALUES: tuple[str, ...] = ("low", "high", "max")
_EFFORT_ALIASES: dict[str, str] = {
    "low": "low",
    "minimal": "low",
    "medium": "high",
    "high": "high",
    "max": "max",
    "xhigh": "max",
}

_CACHE_MAGIC = b"MTK15\x00\x01\x00"
_MEM_CACHE_MAX = 4
_MEM_CACHE: "collections.OrderedDict[str, TekkenV15Tokenizer]" = collections.OrderedDict()


def _default_disk_cache_dir() -> Path:
    return Path.home() / ".mtplx" / "cache" / "tekken"


def _compile_pretokenizer(pattern: str):
    if _regex_mod is not None:
        return _regex_mod.compile(pattern)
    # Minimal stdlib fallback when optional `regex` package is unavailable.
    return re.compile(r"\s+|\w+|[^\w\s]+", re.UNICODE)


def _bpe_encode_piece(piece: bytes, mergeable_ranks: Mapping[bytes, int]) -> list[int]:
    """Byte-pair encode one pre-tokenized UTF-8 byte piece using rank-ordered merges."""
    direct = mergeable_ranks.get(piece)
    if direct is not None:
        return [direct]
    n = len(piece)
    if n == 0:
        return []
    if n == 1:
        return [mergeable_ranks[piece]]

    parts: list[bytes] = [piece[i : i + 1] for i in range(n)]
    while len(parts) > 1:
        best_rank: Optional[int] = None
        best_idx = -1
        for i in range(len(parts) - 1):
            rank = mergeable_ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
        del parts[best_idx + 1]
    return [mergeable_ranks[p] for p in parts]


def resolve_tekken_reasoning_effort(
    effort: Optional[str],
    *,
    enable_thinking: Optional[bool] = None,
) -> Optional[str]:
    """Resolve requested reasoning effort onto Tekken v15's ``low|high|max`` enum; None is a request without thinking."""
    key = "" if effort is None else str(effort).strip().lower()
    if enable_thinking is False or key in ("none", "off", "disabled", "false", "0"):
        return None
    if key in ("", "auto"):
        return "high"
    mapped = _EFFORT_ALIASES.get(key)
    if mapped is None:
        raise ValueError(
            f"Unsupported Tekken v15 reasoning_effort={effort!r}; "
            f"expected one of {TEKKEN_V15_EFFORT_VALUES} or None"
        )
    return mapped


@dataclass(frozen=True)
class TekkenV15EncodedChat:
    """Result of structured Tekken v15 chat encoding."""

    token_ids: list[int]
    reasoning_effort: Optional[str]
    image_token_positions: tuple[int, ...] = ()
    sampling_defaults: dict[str, Any] = field(
        default_factory=lambda: dict(NEMOCHONK_NATIVE_SAMPLING_DEFAULTS)
    )
    # What PieceMemo copied of this prompt and what it tokenized.
    reuse: dict[str, int] = field(default_factory=dict)


class TekkenV15Tokenizer:
    """Self-contained Tekken v15 (n4-v6) byte-level BPE tokenizer and chat encoder."""

    has_tool_calling: bool = True

    def __init__(
        self,
        *,
        pattern: str,
        vocab_bytes: list[bytes],
        special_tokens: Mapping[int, tuple[str, bool]],
        num_special_tokens: int = TEKKEN_V15_DEFAULT_NUM_SPECIAL,
        vocab_size: Optional[int] = None,
        version: str = TEKKEN_V15_VERSION,
        image_config: Optional[Mapping[str, Any]] = None,
        model_settings_builder: Optional[Mapping[str, Any]] = None,
    ):
        self.pattern = str(pattern)
        self._pretok = _compile_pretokenizer(self.pattern)
        self.version = str(version)
        self.num_special_tokens = int(num_special_tokens)
        self.image_config = dict(image_config or {})
        self.model_settings_builder = dict(model_settings_builder or {})

        self._id_to_special: dict[int, str] = {}
        self._special_to_id: dict[str, int] = {}
        self._control_ids: set[int] = set()
        for tok_id, (tok_str, is_ctrl) in special_tokens.items():
            tid = int(tok_id)
            self._id_to_special[tid] = str(tok_str)
            self._special_to_id[str(tok_str)] = tid
            if is_ctrl:
                self._control_ids.add(tid)

        # Ensure all 0..num_special_tokens-1 slots have names.
        for tid in range(self.num_special_tokens):
            if tid not in self._id_to_special:
                placeholder = f"<SPECIAL_{tid}>"
                self._id_to_special[tid] = placeholder
                self._special_to_id[placeholder] = tid
                self._control_ids.add(tid)

        max_bpe = (
            max(0, int(vocab_size) - self.num_special_tokens)
            if vocab_size is not None
            else len(vocab_bytes)
        )
        self._vocab_bytes: list[bytes] = list(vocab_bytes[:max_bpe])
        self._mergeable_ranks: dict[bytes, int] = {
            b: idx for idx, b in enumerate(self._vocab_bytes)
        }
        self.vocab_size: int = self.num_special_tokens + len(self._vocab_bytes)

        self.unk_token_id: int = self._special_to_id.get("<unk>", TOK_UNK)
        self.bos_token_id: int = self._special_to_id.get("<s>", TOK_BOS)
        self.eos_token_id: int = self._special_to_id.get("</s>", TOK_EOS)
        self.pad_token_id: int = self._special_to_id.get("<pad>", TOK_PAD)
        self.stop_token_ids: frozenset[int] = frozenset({self.eos_token_id})

        # Regex matching explicit special token literals (longest first) for opt-in encoding.
        sorted_specials = sorted(self._special_to_id.keys(), key=len, reverse=True)
        self._special_split_re = re.compile(
            "(" + "|".join(re.escape(s) for s in sorted_specials) + ")"
        )
        self._encode_text = remembering(self._encode_bpe)
        self._prompts = PieceMemo(self.encode_plain)

    @property
    def sampling_defaults(self) -> dict[str, Any]:
        return dict(NEMOCHONK_NATIVE_SAMPLING_DEFAULTS)

    def special_token_id(self, token_str: str) -> int:
        tid = self._special_to_id.get(token_str)
        if tid is None:
            raise KeyError(f"Unknown Tekken v15 special token {token_str!r}")
        return tid

    def get_vocab(self) -> dict[str, int]:
        vocab: dict[str, int] = dict(self._special_to_id)
        for rank, raw in enumerate(self._vocab_bytes):
            s = raw.decode("utf-8", errors="replace")
            if s not in vocab:
                vocab[s] = self.num_special_tokens + rank
        return vocab

    def encode_plain(self, text: str) -> list[int]:
        """Encode untrusted text purely via byte-level BPE (never matches special tokens)."""
        return self._encode_text(text)

    def _encode_bpe(self, text: str) -> list[int]:
        ids: list[int] = []
        offset = self.num_special_tokens
        ranks = self._mergeable_ranks
        for match in self._pretok.finditer(text):
            piece = match.group(0).encode("utf-8")
            for rank in _bpe_encode_piece(piece, ranks):
                ids.append(offset + rank)
        return ids

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        allow_special: bool = False,
    ) -> list[int]:
        """Encode ``text`` into token IDs.

        By default ``allow_special=False`` so literal strings like ``[INST]`` or
        ``[TOOL_CALLS]`` in user content never forge control tokens.
        """
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        if not text:
            return ids
        if not allow_special:
            ids.extend(self.encode_plain(text))
            return ids
        for part in self._special_split_re.split(text):
            if not part:
                continue
            sid = self._special_to_id.get(part)
            if sid is not None:
                ids.append(sid)
            else:
                ids.extend(self.encode_plain(part))
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = False,
        keep_think_tokens: bool = True,
    ) -> str:
        """Decode token IDs back to UTF-8 text.

        Note: In Tekken v15 ``[THINK]`` (34) and ``[/THINK]`` (35) have
        ``is_control=False``, so they survive control-token skipping when
        ``keep_think_tokens=True``.
        """
        out_parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in token_ids:
            tid = int(raw_id)
            if tid < self.num_special_tokens:
                tok_str = self._id_to_special.get(tid, f"<SPECIAL_{tid}>")
                is_ctrl = tid in self._control_ids
                if skip_special_tokens and (
                    is_ctrl or (not keep_think_tokens and tid in (TOK_THINK_OPEN, TOK_THINK_CLOSE))
                ):
                    continue
                _flush_bytes()
                out_parts.append(tok_str)
            else:
                rank = tid - self.num_special_tokens
                if 0 <= rank < len(self._vocab_bytes):
                    byte_buf.extend(self._vocab_bytes[rank])
        _flush_bytes()
        return "".join(out_parts)

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        reasoning_effort: Optional[str] = "high",
        enable_thinking: Optional[bool] = None,
        json_schema: Optional[Mapping[str, Any]] = None,
        add_generation_prompt: bool = True,
        image_placeholders: Optional[Sequence[Sequence[int]]] = None,
    ) -> TekkenV15EncodedChat:
        """Render a multi-turn OpenAI-style conversation into Tekken v15 token IDs.

        Follows the exact publisher v15 control-token ordering:
        ``<s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`` -> before the first user
        ``[INST]``: ``[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`` then
        ``[MODEL_SETTINGS]...[/MODEL_SETTINGS]`` -> ``[INST]...[/INST]`` ->
        assistant ``[THINK]...[/THINK] ... [TOOL_CALLS]name[ARGS]{...} </s>`` ->
        ``[TOOL_RESULTS]<multimodal content>[/TOOL_RESULTS]``.
        Tool call IDs stay in API metadata only (never emitted as ``[CALL_ID]``).
        """
        effort = resolve_tekken_reasoning_effort(
            reasoning_effort, enable_thinking=enable_thinking
        )
        # The model has no level "none": without one it opened a long thought, which nobody saw and
        # which used up a short limit. A request without thinking names the shortest level and gets a
        # thought that is empty and closed; behind that mark the model writes its answer. Earlier
        # answers carry it too, so the next prompt spells the chat as it was written.
        no_thought = [TOK_THINK_OPEN, TOK_THINK_CLOSE] if effort is None else []
        # Control ids and texts in order; the texts are tokenized at the end.
        pieces: list[int | str] = [self.bos_token_id]
        image_pieces: list[int] = []
        img_cursor = 0
        img_lists = list(image_placeholders or [])

        def _encode_multimodal_content(content: Any) -> None:
            nonlocal img_cursor
            if content is None:
                return
            if isinstance(content, str):
                if content:
                    pieces.append(content)
                return
            if isinstance(content, Mapping):
                pieces.append(json.dumps(dict(content), ensure_ascii=False))
                return
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        if part:
                            pieces.append(part)
                        continue
                    if not isinstance(part, Mapping):
                        continue
                    ptype = str(part.get("type", "")).lower()
                    if ptype in ("image", "image_url"):
                        if img_cursor < len(img_lists):
                            for tok in img_lists[img_cursor]:
                                if int(tok) == TOK_IMG:
                                    image_pieces.append(len(pieces))
                                pieces.append(int(tok))
                            img_cursor += 1
                        else:
                            image_pieces.append(len(pieces))
                            pieces.append(TOK_IMG)
                            pieces.append(TOK_IMG_END)
                    elif ptype == "text":
                        txt = str(part.get("text") or "")
                        if txt:
                            pieces.append(txt)
                return
            txt = _extract_text_content(content)
            if txt:
                pieces.append(txt)

        # Partition leading system/developer prompts first.
        idx = 0
        system_chunks: list[str] = []
        while idx < len(messages) and str(messages[idx].get("role", "")).lower() in (
            "system",
            "developer",
        ):
            txt = _extract_text_content(messages[idx].get("content"))
            if txt:
                system_chunks.append(txt)
            idx += 1
        if system_chunks:
            pieces.append(self.special_token_id("[SYSTEM_PROMPT]"))
            pieces.append("\n\n".join(system_chunks))
            pieces.append(self.special_token_id("[/SYSTEM_PROMPT]"))

        # Prepare tools + model settings payload (emitted before the first user [INST]).
        normalized_tools = _normalize_tools_for_tekken(tools) if tools else []
        settings_payload: dict[str, Any] = {"reasoning_effort": effort or "low"}
        if json_schema is not None:
            settings_payload["json_schema"] = dict(json_schema)
        ordered_settings = (
            {k: settings_payload[k] for k in sorted(settings_payload)}
            if settings_payload
            else {}
        )
        prefix_meta_emitted = False

        def _emit_tools_and_settings() -> None:
            nonlocal prefix_meta_emitted
            if prefix_meta_emitted:
                return
            prefix_meta_emitted = True
            if normalized_tools:
                pieces.append(self.special_token_id("[AVAILABLE_TOOLS]"))
                pieces.append(json.dumps(normalized_tools, ensure_ascii=False))
                pieces.append(self.special_token_id("[/AVAILABLE_TOOLS]"))
            if ordered_settings:
                pieces.append(self.special_token_id("[MODEL_SETTINGS]"))
                pieces.append(json.dumps(ordered_settings, ensure_ascii=False))
                pieces.append(self.special_token_id("[/MODEL_SETTINGS]"))

        remaining = list(messages[idx:])
        has_user_msg = any(str(m.get("role", "")).lower() == "user" for m in remaining)
        if not has_user_msg:
            _emit_tools_and_settings()

        for msg in remaining:
            role = str(msg.get("role", "")).lower()
            if role in ("system", "developer"):
                txt = _extract_text_content(msg.get("content"))
                if txt:
                    pieces.append(self.special_token_id("[SYSTEM_PROMPT]"))
                    pieces.append(txt)
                    pieces.append(self.special_token_id("[/SYSTEM_PROMPT]"))
            elif role == "user":
                _emit_tools_and_settings()
                pieces.append(self.special_token_id("[INST]"))
                _encode_multimodal_content(msg.get("content"))
                pieces.append(self.special_token_id("[/INST]"))
            elif role == "assistant":
                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                content_txt = _extract_text_content(msg.get("content"))
                if reasoning:
                    pieces.append(self.special_token_id("[THINK]"))
                    pieces.append(reasoning)
                    pieces.append(self.special_token_id("[/THINK]"))
                else:
                    pieces.extend(no_thought)
                if content_txt:
                    pieces.append(content_txt)
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
                    for tc in tool_calls:
                        if not isinstance(tc, Mapping):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                        name = str(fn.get("name") or "")
                        # As the publisher spells a call, and so as the model wrote it: {"k": "v"}. The
                        # API hands it out as {"k":"v"}; written back like that, no answer with a call
                        # was what the model had generated, and every one was read again.
                        args = fn.get("arguments") or {}
                        try:
                            args_str = json.dumps(json.loads(args) if isinstance(args, str) else args, ensure_ascii=False)
                            args_str.encode()
                        except ValueError:  # no JSON, or half an emoji in it
                            args_str = str(args)
                        # Publisher v15 omits [CALL_ID] from the token stream (metadata only).
                        pieces.append(self.special_token_id("[TOOL_CALLS]"))
                        pieces.append(name)
                        pieces.append(self.special_token_id("[ARGS]"))
                        pieces.append(args_str)
                pieces.append(self.eos_token_id)
            elif role == "tool":
                # Publisher v15 wraps multimodal tool content directly in [TOOL_RESULTS]...[/TOOL_RESULTS].
                pieces.append(self.special_token_id("[TOOL_RESULTS]"))
                _encode_multimodal_content(msg.get("content"))
                pieces.append(self.special_token_id("[/TOOL_RESULTS]"))

        # With thinking, Tekken v15 prompts end directly at [/INST] or [/TOOL_RESULTS] for
        # generation (the model emits [THINK]...[/THINK] on its own).
        if add_generation_prompt:
            pieces.extend(no_thought)
        ids, starts, reuse = self._prompts.encode(pieces)
        return TekkenV15EncodedChat(
            token_ids=ids,
            reasoning_effort=effort,
            image_token_positions=tuple(starts[at] for at in image_pieces),
            reuse=reuse,
        )

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = "high",
        json_schema: Optional[Mapping[str, Any]] = None,
        image_placeholders: Optional[Sequence[Sequence[int]]] = None,
        **_kwargs: Any,
    ) -> str | list[int]:
        """Typed Tekken v15 chat-template entry point compatible with chat_encoding."""
        encoded = self.encode_chat(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            json_schema=json_schema,
            add_generation_prompt=add_generation_prompt,
            image_placeholders=image_placeholders,
        )
        if tokenize:
            return list(encoded.token_ids)
        return self.decode(encoded.token_ids, skip_special_tokens=False)

    # -- Loading & Content-Hash Disk/Memory Caching -------------------------

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TekkenV15Tokenizer":
        cfg = payload.get("config")
        if not isinstance(cfg, Mapping):
            raise ValueError("tekken.json missing 'config' object")
        pattern = str(cfg.get("pattern") or "")
        if not pattern:
            raise ValueError("tekken.json config missing 'pattern'")
        num_special = int(
            cfg.get("default_num_special_tokens", TEKKEN_V15_DEFAULT_NUM_SPECIAL)
        )
        vocab_size = int(
            cfg.get("default_vocab_size", cfg.get("num_vocab_tokens", TEKKEN_V15_DEFAULT_VOCAB_SIZE))
        )
        version = str(cfg.get("version", TEKKEN_V15_VERSION))

        raw_vocab = payload.get("vocab")
        if not isinstance(raw_vocab, list):
            raise ValueError("tekken.json missing 'vocab' list")
        max_bpe = max(0, vocab_size - num_special)
        vocab_bytes: list[bytes] = [b""] * min(len(raw_vocab), max_bpe)
        for entry in raw_vocab[:max_bpe]:
            rank = int(entry["rank"])
            if 0 <= rank < len(vocab_bytes):
                vocab_bytes[rank] = base64.b64decode(entry["token_bytes"])

        special_tokens: dict[int, tuple[str, bool]] = {}
        raw_special = payload.get("special_tokens")
        if isinstance(raw_special, list):
            for entry in raw_special:
                rank = int(entry["rank"])
                special_tokens[rank] = (
                    str(entry["token_str"]),
                    bool(entry.get("is_control", True)),
                )
        else:
            special_tokens.update(TEKKEN_V15_SPECIAL_TOKENS)

        return cls(
            pattern=pattern,
            vocab_bytes=vocab_bytes,
            special_tokens=special_tokens,
            num_special_tokens=num_special,
            vocab_size=vocab_size,
            version=version,
            image_config=payload.get("image") if isinstance(payload.get("image"), Mapping) else None,
            model_settings_builder=(
                payload.get("model_settings_builder")
                if isinstance(payload.get("model_settings_builder"), Mapping)
                else None
            ),
        )

    def _to_cache_bytes(self) -> bytes:
        meta = json.dumps(
            {
                "pattern": self.pattern,
                "version": self.version,
                "num_special_tokens": self.num_special_tokens,
                "vocab_size": self.vocab_size,
                "special_tokens": [
                    [tid, tok_str, tid in self._control_ids]
                    for tid, tok_str in sorted(self._id_to_special.items())
                ],
                "image": self.image_config,
                "model_settings_builder": self.model_settings_builder,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        chunks = [
            _CACHE_MAGIC,
            struct.pack("<II", len(meta), len(self._vocab_bytes)),
            meta,
        ]
        for b in self._vocab_bytes:
            chunks.append(struct.pack("<H", len(b)))
            chunks.append(b)
        return b"".join(chunks)

    @classmethod
    def _from_cache_bytes(cls, blob: bytes) -> Optional["TekkenV15Tokenizer"]:
        if len(blob) < len(_CACHE_MAGIC) + 8 or not blob.startswith(_CACHE_MAGIC):
            return None
        pos = len(_CACHE_MAGIC)
        meta_len, n_vocab = struct.unpack_from("<II", blob, pos)
        pos += 8
        if pos + meta_len > len(blob):
            return None
        meta = json.loads(blob[pos : pos + meta_len].decode("utf-8"))
        pos += meta_len
        vocab_bytes: list[bytes] = []
        for _ in range(n_vocab):
            if pos + 2 > len(blob):
                return None
            blen = struct.unpack_from("<H", blob, pos)[0]
            pos += 2
            if pos + blen > len(blob):
                return None
            vocab_bytes.append(blob[pos : pos + blen])
            pos += blen
        specials = {int(t[0]): (str(t[1]), bool(t[2])) for t in meta["special_tokens"]}
        return cls(
            pattern=meta["pattern"],
            vocab_bytes=vocab_bytes,
            special_tokens=specials,
            num_special_tokens=int(meta["num_special_tokens"]),
            vocab_size=int(meta["vocab_size"]),
            version=str(meta["version"]),
            image_config=meta.get("image"),
            model_settings_builder=meta.get("model_settings_builder"),
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        use_cache: bool = True,
        cache_dir: Optional[str | Path] = None,
    ) -> "TekkenV15Tokenizer":
        """Load ``tekken.json`` (or a model directory containing ``tekken.json``)."""
        p = Path(path)
        tekken_path = p / "tekken.json" if p.is_dir() else p
        raw_bytes = tekken_path.read_bytes()
        digest = hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()

        if use_cache:
            cached = _MEM_CACHE.get(digest)
            if cached is not None:
                _MEM_CACHE.move_to_end(digest)
                return cached
            cdir = Path(cache_dir) if cache_dir is not None else _default_disk_cache_dir()
            cfile = cdir / f"{digest}.tkc"
            if cfile.is_file():
                try:
                    loaded = cls._from_cache_bytes(cfile.read_bytes())
                except (OSError, ValueError, KeyError, struct.error):
                    loaded = None
                if loaded is not None:
                    _remember_mem_cache(digest, loaded)
                    return loaded

        tok = cls.from_dict(json.loads(raw_bytes.decode("utf-8")))
        if use_cache:
            _remember_mem_cache(digest, tok)
            cdir = Path(cache_dir) if cache_dir is not None else _default_disk_cache_dir()
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = cdir / f".{digest}.{os.getpid()}.tmp"
                tmp.write_bytes(tok._to_cache_bytes())
                os.replace(tmp, cdir / f"{digest}.tkc")
            except OSError:
                pass
        return tok


def _remember_mem_cache(digest: str, tok: TekkenV15Tokenizer) -> None:
    _MEM_CACHE[digest] = tok
    _MEM_CACHE.move_to_end(digest)
    while len(_MEM_CACHE) > _MEM_CACHE_MAX:
        _MEM_CACHE.popitem(last=False)


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and str(item.get("type", "")).lower() == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _normalize_tools_for_tekken(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        if "function" in tool and isinstance(tool["function"], Mapping):
            normalized.append(
                {
                    "type": str(tool.get("type", "function")),
                    "function": dict(tool["function"]),
                }
            )
        else:
            normalized.append({"type": "function", "function": dict(tool)})
    return normalized


def build_minimal_tekken_v15_dict(
    extra_merges: Sequence[bytes] = (),
    *,
    vocab_size: Optional[int] = None,
) -> dict[str, Any]:
    """Construct a valid synthetic Tekken v15 JSON dict (all 256 bytes + extras + specials)."""
    vocab: list[dict[str, Any]] = []
    for b in range(256):
        raw = bytes([b])
        vocab.append(
            {
                "rank": b,
                "token_bytes": base64.b64encode(raw).decode("ascii"),
                "token_str": raw.decode("utf-8", errors="replace"),
            }
        )
    for offset, raw in enumerate(extra_merges):
        rank = 256 + offset
        vocab.append(
            {
                "rank": rank,
                "token_bytes": base64.b64encode(raw).decode("ascii"),
                "token_str": raw.decode("utf-8", errors="replace"),
            }
        )
    special_tokens = [
        {
            "rank": tid,
            "token_str": TEKKEN_V15_SPECIAL_TOKENS[tid][0]
            if tid in TEKKEN_V15_SPECIAL_TOKENS
            else f"<SPECIAL_{tid}>",
            "is_control": TEKKEN_V15_SPECIAL_TOKENS[tid][1]
            if tid in TEKKEN_V15_SPECIAL_TOKENS
            else True,
        }
        for tid in range(TEKKEN_V15_DEFAULT_NUM_SPECIAL)
    ]
    total_vocab = (
        int(vocab_size)
        if vocab_size is not None
        else TEKKEN_V15_DEFAULT_NUM_SPECIAL + len(vocab)
    )
    return {
        "config": {
            "pattern": (
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
                r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
            "num_vocab_tokens": total_vocab,
            "default_vocab_size": total_vocab,
            "default_num_special_tokens": TEKKEN_V15_DEFAULT_NUM_SPECIAL,
            "version": TEKKEN_V15_VERSION,
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
        "image": {
            "image_patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
        },
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": list(TEKKEN_V15_EFFORT_VALUES),
            },
            "json_schema": {
                "type": "json_schema",
                "accepts_none": False,
                "default": None,
            },
        },
    }


__all__ = [
    "NEMOCHONK_NATIVE_SAMPLING_DEFAULTS",
    "TEKKEN_V15_DEFAULT_NUM_SPECIAL",
    "TEKKEN_V15_DEFAULT_VOCAB_SIZE",
    "TEKKEN_V15_EFFORT_VALUES",
    "TEKKEN_V15_PROFILE",
    "TEKKEN_V15_SPECIAL_TOKENS",
    "TEKKEN_V15_VERSION",
    "TOK_ARGS",
    "TOK_AUDIO",
    "TOK_AVAILABLE_TOOLS_CLOSE",
    "TOK_AVAILABLE_TOOLS_OPEN",
    "TOK_BEGIN_AUDIO",
    "TOK_BOS",
    "TOK_CALL_ID",
    "TOK_EOS",
    "TOK_IMG",
    "TOK_IMG_BREAK",
    "TOK_IMG_END",
    "TOK_INST_CLOSE",
    "TOK_INST_OPEN",
    "TOK_MIDDLE",
    "TOK_MODEL_SETTINGS_CLOSE",
    "TOK_MODEL_SETTINGS_OPEN",
    "TOK_PAD",
    "TOK_PREFIX",
    "TOK_SUFFIX",
    "TOK_SYSTEM_PROMPT_CLOSE",
    "TOK_SYSTEM_PROMPT_OPEN",
    "TOK_THINK_CLOSE",
    "TOK_THINK_OPEN",
    "TOK_TOOL_CALLS",
    "TOK_TOOL_CONTENT",
    "TOK_TOOL_RESULTS_CLOSE",
    "TOK_TOOL_RESULTS_OPEN",
    "TOK_UNK",
    "TekkenV15EncodedChat",
    "TekkenV15Tokenizer",
    "build_minimal_tekken_v15_dict",
    "resolve_tekken_reasoning_effort",
]
