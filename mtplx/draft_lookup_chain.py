# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room O(1) rolling 4-gram prompt & self-copy lookup chain (Class A Exact).

Proposes candidate continuation chains of up to ``max_draft_len`` (default 8)
tokens directly from the request's prompt and already-committed output with
zero GPU dispatch cost. Every proposed chain is verified losslessly against the
target model's logits (greedy argmax or point-mass speculative residual
sampling), preserving bit-exact / distribution-exact output.

Design invariants:
- Fixed draft depth baseline remains 3; adaptive depth is OFF by default
  (MTPLX v3 Plan §3.3 #1 — ``MTPLX_ADAPTIVE_DRAFT_DEPTH=1`` to opt in).
- Every concurrent slot owns a completely isolated prompt index, intra-turn
  self-copy index, and O(k) rollback journal with bounded memory capacity —
  zero cross-request leakage and zero index rebuild on rejected tokens.
- Hash lookups always verify the exact 4 tokens against the backing token
  buffers so 64-bit hash collisions can never emit a spurious match.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import threading
from typing import Any, Sequence

import numpy as np

#: Fixed 4-gram order for O(1) rolling hash lookups.
NGRAM_ORDER: int = 4

#: Default MTP fixed draft depth baseline (kept default until interleaved GPU A/B wins).
DEFAULT_FIXED_DEPTH: int = 3

#: Default maximum lookup continuation length (tokens) proposed per hit.
DEFAULT_MAX_DRAFT_LEN: int = 8

#: Adaptive draft depth is OFF by default per MTPLX v3 plan.
ADAPTIVE_DEPTH_DEFAULT: bool = False

#: Environment variable to opt into adaptive draft depth (default off).
ADAPTIVE_DEPTH_ENV: str = "MTPLX_ADAPTIVE_DRAFT_DEPTH"

#: Default bounded capacity per hash table (prompt table and self table each).
DEFAULT_MAX_ENTRIES: int = 65_536

#: Maximum recent continuation positions kept per 4-gram bucket.
DEFAULT_MAX_POSITIONS_PER_KEY: int = 8

#: Maximum backward context tokens checked beyond the 4-gram anchor to break ties.
DEFAULT_MAX_BACKWARD_EXT: int = 8

_MASK64: int = (1 << 64) - 1
_PRIME0: int = 0x9E3779B185EBCA87
_PRIME1: int = 0xC2B2AE3D27D4EB4F
_PRIME2: int = 0x165667B19E3779F9
_PRIME3: int = 0x85EBCA77C2B2AE63
_ROLL_BASE: int = 0x517CC1B727220A95


def adaptive_depth_enabled(env: dict[str, str] | None = None) -> bool:
    """Return whether adaptive draft depth is enabled (strictly OFF by default)."""
    source = os.environ if env is None else env
    raw = str(source.get(ADAPTIVE_DEPTH_ENV, "")).strip().lower()
    if not raw:
        return ADAPTIVE_DEPTH_DEFAULT
    return raw in {"1", "true", "yes", "on"}


def rolling_hash_4gram(t0: int, t1: int, t2: int, t3: int) -> int:
    """Compute a fast, deterministic 64-bit hash over four token IDs."""
    x0 = ((int(t0) & _MASK64) * _PRIME0) & _MASK64
    x1 = ((int(t1) & _MASK64) * _PRIME1) & _MASK64
    x2 = ((int(t2) & _MASK64) * _PRIME2) & _MASK64
    x3 = ((int(t3) & _MASK64) * _PRIME3) & _MASK64
    h = (x0 ^ ((x1 << 13) | (x1 >> 51)) ^ ((x2 << 29) | (x2 >> 35)) ^ ((x3 << 47) | (x3 >> 17))) & _MASK64
    h ^= h >> 33
    h = (h * _ROLL_BASE) & _MASK64
    h ^= h >> 29
    return h


class Rolling4GramWindow:
    """O(1) rolling 4-token window that tracks the active trailing 4-gram hash."""

    __slots__ = ("_t0", "_t1", "_t2", "_t3", "_count", "_hash")

    def __init__(self) -> None:
        self._t0 = 0
        self._t1 = 0
        self._t2 = 0
        self._t3 = 0
        self._count = 0
        self._hash = 0

    def reset(self) -> None:
        self._t0 = self._t1 = self._t2 = self._t3 = 0
        self._count = 0
        self._hash = 0

    def push(self, token: int) -> int | None:
        tok = int(token)
        self._t0 = self._t1
        self._t1 = self._t2
        self._t2 = self._t3
        self._t3 = tok
        if self._count < NGRAM_ORDER:
            self._count += 1
        if self._count < NGRAM_ORDER:
            return None
        self._hash = rolling_hash_4gram(self._t0, self._t1, self._t2, self._t3)
        return self._hash

    def sync_tail(self, seq_getter: Any, total_len: int) -> int | None:
        self.reset()
        if total_len <= 0:
            return None
        start = max(0, total_len - NGRAM_ORDER)
        for idx in range(start, total_len):
            self.push(int(seq_getter(idx)))
        return self._hash if self._count == NGRAM_ORDER else None

    @property
    def ready(self) -> bool:
        return self._count == NGRAM_ORDER

    @property
    def current_hash(self) -> int | None:
        return self._hash if self._count == NGRAM_ORDER else None

    @property
    def current_gram(self) -> tuple[int, int, int, int] | None:
        if self._count < NGRAM_ORDER:
            return None
        return (self._t0, self._t1, self._t2, self._t3)


@dataclass(frozen=True)
class LookupProposal:
    """A zero-GPU-cost continuation chain proposed by the 4-gram lookup table."""

    tokens: tuple[int, ...]
    source: str  # "prompt" or "self"
    match_pos: int
    match_len: int
    fixed_depth_baseline: int = DEFAULT_FIXED_DEPTH
    adaptive_depth_active: bool = ADAPTIVE_DEPTH_DEFAULT

    def __len__(self) -> int:
        return len(self.tokens)


class _BoundedHashTable:
    """Bounded LRU-evicting hash bucket table mapping 64-bit hash -> recent positions."""

    __slots__ = ("max_entries", "max_positions", "_buckets", "evictions")

    def __init__(self, max_entries: int, max_positions: int) -> None:
        self.max_entries = max(16, int(max_entries))
        self.max_positions = max(1, int(max_positions))
        self._buckets: OrderedDict[int, list[int]] = OrderedDict()
        self.evictions: int = 0

    def __len__(self) -> int:
        return len(self._buckets)

    def clear(self) -> None:
        self._buckets.clear()

    def add(self, key: int, pos: int) -> None:
        bucket = self._buckets.get(key)
        if bucket is None:
            if len(self._buckets) >= self.max_entries:
                self._buckets.popitem(last=False)
                self.evictions += 1
            self._buckets[key] = [pos]
            return
        self._buckets.move_to_end(key)
        bucket.append(pos)
        if len(bucket) > self.max_positions:
            del bucket[:-self.max_positions]

    def get(self, key: int) -> list[int] | None:
        return self._buckets.get(key)

    def remove_position(self, key: int, pos: int) -> bool:
        bucket = self._buckets.get(key)
        if not bucket:
            return False
        # Rollback removes the newest entries first, so scan from the back.
        for idx in range(len(bucket) - 1, -1, -1):
            if bucket[idx] == pos:
                del bucket[idx]
                if not bucket:
                    del self._buckets[key]
                return True
        return False

    def memory_bytes_estimate(self) -> int:
        # Rough CPython footprint: ~128 B per OrderedDict entry + ~8 B per int ref.
        entries = len(self._buckets)
        total_positions = sum(len(v) for v in self._buckets.values())
        return entries * 128 + total_positions * 36


class _PromptGrams:
    """The prompt's 4-grams sorted by hash: built in one pass, read by binary search.

    It gives the places the table above would after the same tokens, and also the
    old ones that table drops once a long prompt has filled it.
    """

    __slots__ = ("max_positions", "_keys", "_ends")

    evictions = 0

    def __init__(self, tokens: Sequence[int], max_positions: int) -> None:
        self.max_positions = max(1, int(max_positions))
        t, u = np.array(tokens, dtype=np.uint64), np.uint64
        if len(t) < NGRAM_ORDER:
            t = t[:0]
            self._keys = self._ends = t
            return
        x0, x1 = t[:-3] * u(_PRIME0), t[1:-2] * u(_PRIME1)
        x2, x3 = t[2:-1] * u(_PRIME2), t[3:] * u(_PRIME3)
        # ``rolling_hash_4gram`` over all of them at once.
        h = x0 ^ (x1 << u(13) | x1 >> u(51)) ^ (x2 << u(29) | x2 >> u(35)) ^ (x3 << u(47) | x3 >> u(17))
        h ^= h >> u(33)
        h *= u(_ROLL_BASE)
        h ^= h >> u(29)
        order = np.argsort(h, kind="stable")
        self._keys, self._ends = h[order], (order + NGRAM_ORDER).astype(np.int32)

    def __len__(self) -> int:
        return int(np.count_nonzero(self._keys[1:] != self._keys[:-1])) + bool(len(self._keys))

    def get(self, key: int) -> list[int] | None:
        """The newest places that end in this 4-gram, oldest first."""
        last = int(np.searchsorted(self._keys, np.uint64(key), side="right"))
        first = max(last - self.max_positions, int(np.searchsorted(self._keys[:last], np.uint64(key))))
        return self._ends[first:last].tolist() or None

    def memory_bytes_estimate(self) -> int:
        return int(self._keys.nbytes + self._ends.nbytes)


class LookupChainSlot:
    """Per-session isolated 4-gram prompt & self-copy lookup chain.

    Maintains separate bounded hash tables for the prompt and the generated
    stream plus an append-only rollback journal so speculative rejections
    unwind in O(rolled_back_tokens) time with zero stale entries.
    """

    def __init__(
        self,
        slot_id: int | str = 0,
        *,
        max_draft_len: int = DEFAULT_MAX_DRAFT_LEN,
        fixed_depth: int = DEFAULT_FIXED_DEPTH,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_positions_per_key: int = DEFAULT_MAX_POSITIONS_PER_KEY,
        max_backward_ext: int = DEFAULT_MAX_BACKWARD_EXT,
        allow_self_copy: bool = True,
        min_self_gap: int = 4,
    ) -> None:
        self.slot_id = slot_id
        self.max_draft_len = max(1, int(max_draft_len))
        self.fixed_depth = max(1, int(fixed_depth))
        self.max_backward_ext = max(0, int(max_backward_ext))
        self.allow_self_copy = bool(allow_self_copy)
        self.min_self_gap = max(NGRAM_ORDER, int(min_self_gap))

        self._prompt_tokens: list[int] = []
        self._gen_tokens: list[int] = []
        self._prompt_table = _PromptGrams((), max_positions_per_key)
        self._self_table = _BoundedHashTable(max_entries, max_positions_per_key)
        # Journal of (end_pos, hash_key) for generated tokens (end_pos > prompt_len).
        self._self_journal: list[tuple[int, int]] = []
        self._window = Rolling4GramWindow()

        # Telemetry counters
        self.queries: int = 0
        self.hits: int = 0
        self.prompt_hits: int = 0
        self.self_hits: int = 0
        self.misses: int = 0
        self.proposed_tokens: int = 0
        self.accepted_tokens: int = 0
        self.rejected_tokens: int = 0
        self.rollbacks: int = 0
        self.rolled_back_tokens: int = 0

    @property
    def prompt_len(self) -> int:
        return len(self._prompt_tokens)

    @property
    def gen_len(self) -> int:
        return len(self._gen_tokens)

    @property
    def total_len(self) -> int:
        return len(self._prompt_tokens) + len(self._gen_tokens)

    def token_at(self, idx: int) -> int:
        p_len = len(self._prompt_tokens)
        if idx < p_len:
            return self._prompt_tokens[idx]
        return self._gen_tokens[idx - p_len]

    def reset(self) -> None:
        self._prompt_tokens.clear()
        self._gen_tokens.clear()
        self._prompt_table = _PromptGrams((), self._prompt_table.max_positions)
        self._self_table.clear()
        self._self_journal.clear()
        self._window.reset()

    def seed_prompt(self, prompt_ids: Sequence[int]) -> int:
        """Index the prompt once, before the first token."""
        self.reset()
        self._prompt_tokens = [int(t) for t in prompt_ids]
        self._prompt_table = _PromptGrams(self._prompt_tokens, self._prompt_table.max_positions)
        self._window.sync_tail(self.token_at, len(self._prompt_tokens))
        return len(self._prompt_tokens)

    def append_committed(self, tokens: Sequence[int] | int) -> int:
        """Append committed generated token(s) and index newly formed 4-grams in O(k)."""
        if isinstance(tokens, int):
            items = (tokens,)
        else:
            items = tuple(int(t) for t in tokens)
        if not items:
            return self.gen_len

        base = len(self._prompt_tokens) + len(self._gen_tokens)
        win = self._window
        table = self._self_table
        journal = self._self_journal
        gen = self._gen_tokens

        for offset, tok in enumerate(items):
            gen.append(tok)
            key = win.push(tok)
            if key is not None:
                end_pos = base + offset + 1
                table.add(key, end_pos)
                journal.append((end_pos, key))
        return len(gen)

    def rollback(self, keep_gen_len: int) -> int:
        """Instantly roll back generated tokens to ``keep_gen_len`` in O(rolled_back).

        Unwinds every self-copy 4-gram whose end position exceeds
        ``prompt_len + keep_gen_len``, guaranteeing zero stale entries.
        """
        target = max(0, min(int(keep_gen_len), len(self._gen_tokens)))
        removed = len(self._gen_tokens) - target
        if removed <= 0:
            return 0
        del self._gen_tokens[target:]
        cutoff_pos = len(self._prompt_tokens) + target
        journal = self._self_journal
        table = self._self_table
        while journal and journal[-1][0] > cutoff_pos:
            end_pos, key = journal.pop()
            table.remove_position(key, end_pos)
        self._window.sync_tail(self.token_at, self.total_len)
        self.rollbacks += 1
        self.rolled_back_tokens += removed
        return removed

    def rollback_tokens(self, count: int) -> int:
        """Roll back the trailing ``count`` generated tokens."""
        return self.rollback(len(self._gen_tokens) - max(0, int(count)))

    def _matches_4gram_at(self, end_pos: int, gram: tuple[int, int, int, int]) -> bool:
        if end_pos < NGRAM_ORDER:
            return False
        t0, t1, t2, t3 = gram
        return (
            self.token_at(end_pos - 4) == t0
            and self.token_at(end_pos - 3) == t1
            and self.token_at(end_pos - 2) == t2
            and self.token_at(end_pos - 1) == t3
        )

    def _backward_extension(self, cand_pos: int, tail_len: int) -> int:
        ext = 0
        max_ext = self.max_backward_ext
        while (
            ext < max_ext
            and cand_pos - NGRAM_ORDER - 1 - ext >= 0
            and tail_len - NGRAM_ORDER - 1 - ext >= 0
            and self.token_at(cand_pos - NGRAM_ORDER - 1 - ext)
            == self.token_at(tail_len - NGRAM_ORDER - 1 - ext)
        ):
            ext += 1
        return ext

    def _is_degenerate_self_tail(self, tail_len: int, gram: tuple[int, int, int, int]) -> bool:
        if gram[0] == gram[1] == gram[2] == gram[3]:
            return True
        for period in (1, 2, 3):
            if tail_len >= 2 * period:
                if all(
                    self.token_at(tail_len - period + j) == self.token_at(tail_len - 2 * period + j)
                    for j in range(period)
                ):
                    return True
        return False

    def _best_in_table(
        self,
        table: _BoundedHashTable,
        key: int,
        gram: tuple[int, int, int, int],
        tail_len: int,
        *,
        max_pos: int,
        min_gap: int,
    ) -> tuple[int | None, int]:
        cands = table.get(key)
        if not cands:
            return None, -1
        best_pos: int | None = None
        best_ext = -1
        # Most recent candidate wins ties.
        for pos in reversed(cands):
            if pos >= max_pos or (tail_len - pos) < min_gap:
                continue
            if not self._matches_4gram_at(pos, gram):
                continue
            ext = self._backward_extension(pos, tail_len)
            if ext > best_ext:
                best_ext = ext
                best_pos = pos
                if ext == self.max_backward_ext:
                    break
        return best_pos, best_ext

    def propose(
        self,
        max_draft_len: int | None = None,
        *,
        allow_self: bool | None = None,
        prefer_prompt_on_tie: bool = True,
    ) -> LookupProposal | None:
        """Propose a continuation chain in O(1) lookup time, or None on miss."""
        self.queries += 1
        tail_len = self.total_len
        if tail_len < NGRAM_ORDER + 1 or not self._window.ready:
            self.misses += 1
            return None

        key = self._window.current_hash
        gram = self._window.current_gram
        if key is None or gram is None:
            self.misses += 1
            return None

        p_len = len(self._prompt_tokens)
        p_pos, p_ext = (None, -1)
        if p_len > NGRAM_ORDER:
            p_pos, p_ext = self._best_in_table(
                self._prompt_table,
                key,
                gram,
                tail_len,
                max_pos=p_len,
                min_gap=1,
            )

        use_self = self.allow_self_copy if allow_self is None else bool(allow_self)
        s_pos, s_ext = (None, -1)
        if use_self and len(self._gen_tokens) >= self.min_self_gap:
            if not self._is_degenerate_self_tail(tail_len, gram):
                s_pos, s_ext = self._best_in_table(
                    self._self_table,
                    key,
                    gram,
                    tail_len,
                    max_pos=tail_len,
                    min_gap=self.min_self_gap,
                )

        if p_pos is None and s_pos is None:
            self.misses += 1
            return None

        if s_pos is None:
            chosen_pos, chosen_ext, source = p_pos, p_ext, "prompt"
        elif p_pos is None:
            chosen_pos, chosen_ext, source = s_pos, s_ext, "self"
        elif s_ext > p_ext or (s_ext == p_ext and not prefer_prompt_on_tie):
            chosen_pos, chosen_ext, source = s_pos, s_ext, "self"
        else:
            chosen_pos, chosen_ext, source = p_pos, p_ext, "prompt"

        assert chosen_pos is not None
        draft_cap = self.max_draft_len if max_draft_len is None else max(1, int(max_draft_len))
        # Stay strictly within already-indexed source span to avoid reading past current tail.
        avail_end = p_len if source == "prompt" else tail_len
        take = min(draft_cap, avail_end - chosen_pos)
        if take <= 0:
            self.misses += 1
            return None

        chain = tuple(self.token_at(chosen_pos + i) for i in range(take))
        self.hits += 1
        if source == "prompt":
            self.prompt_hits += 1
        else:
            self.self_hits += 1
        self.proposed_tokens += len(chain)
        return LookupProposal(
            tokens=chain,
            source=source,
            match_pos=chosen_pos,
            match_len=NGRAM_ORDER + chosen_ext,
            fixed_depth_baseline=self.fixed_depth,
            adaptive_depth_active=adaptive_depth_enabled(),
        )

    def record_verification(
        self,
        accepted_tokens: Sequence[int],
        *,
        bonus_token: int | None = None,
        rejected_count: int = 0,
    ) -> int:
        """Commit target-verified accepted + bonus tokens and update counters."""
        acc = [int(t) for t in accepted_tokens]
        self.accepted_tokens += len(acc)
        self.rejected_tokens += max(0, int(rejected_count))
        to_commit = list(acc)
        if bonus_token is not None:
            to_commit.append(int(bonus_token))
        return self.append_committed(to_commit)

    def memory_bytes_estimate(self) -> int:
        token_bytes = (len(self._prompt_tokens) + len(self._gen_tokens)) * 28
        journal_bytes = len(self._self_journal) * 64
        return (
            token_bytes
            + journal_bytes
            + self._prompt_table.memory_bytes_estimate()
            + self._self_table.memory_bytes_estimate()
        )

    def stats(self) -> dict[str, Any]:
        hit_rate = (self.hits / self.queries) if self.queries else 0.0
        accept_rate = (
            self.accepted_tokens / (self.accepted_tokens + self.rejected_tokens)
            if (self.accepted_tokens + self.rejected_tokens)
            else 0.0
        )
        return {
            "slot_id": self.slot_id,
            "prompt_len": self.prompt_len,
            "gen_len": self.gen_len,
            "prompt_index_entries": len(self._prompt_table),
            "self_index_entries": len(self._self_table),
            "queries": self.queries,
            "hits": self.hits,
            "prompt_hits": self.prompt_hits,
            "self_hits": self.self_hits,
            "misses": self.misses,
            "hit_rate": round(hit_rate, 6),
            "proposed_tokens": self.proposed_tokens,
            "accepted_tokens": self.accepted_tokens,
            "rejected_tokens": self.rejected_tokens,
            "accept_rate": round(accept_rate, 6),
            "rollbacks": self.rollbacks,
            "rolled_back_tokens": self.rolled_back_tokens,
            "evictions": self._prompt_table.evictions + self._self_table.evictions,
            "memory_bytes": self.memory_bytes_estimate(),
            "fixed_depth_baseline": self.fixed_depth,
            "adaptive_depth_enabled": adaptive_depth_enabled(),
        }


class LookupChainPool:
    """Thread-safe multi-slot manager for concurrent lookup chains.

    Each ``slot_id`` receives an isolated :class:`LookupChainSlot` with its own
    bounded prompt/self indices and rollback journal so concurrent requests can
    never leak tokens or state across sessions.
    """

    def __init__(
        self,
        *,
        max_slots: int = 32,
        max_draft_len: int = DEFAULT_MAX_DRAFT_LEN,
        fixed_depth: int = DEFAULT_FIXED_DEPTH,
        max_entries_per_slot: int = DEFAULT_MAX_ENTRIES,
        max_positions_per_key: int = DEFAULT_MAX_POSITIONS_PER_KEY,
    ) -> None:
        self.max_slots = max(1, int(max_slots))
        self.max_draft_len = max(1, int(max_draft_len))
        self.fixed_depth = max(1, int(fixed_depth))
        self.max_entries_per_slot = max(16, int(max_entries_per_slot))
        self.max_positions_per_key = max(1, int(max_positions_per_key))
        self._lock = threading.RLock()
        self._slots: dict[int | str, LookupChainSlot] = {}

    def open_slot(
        self,
        slot_id: int | str,
        prompt_ids: Sequence[int] = (),
        *,
        max_draft_len: int | None = None,
        allow_self_copy: bool = True,
    ) -> LookupChainSlot:
        with self._lock:
            if slot_id not in self._slots and len(self._slots) >= self.max_slots:
                raise RuntimeError(
                    f"LookupChainPool reached max_slots={self.max_slots}; release an idle slot first"
                )
            slot = LookupChainSlot(
                slot_id=slot_id,
                max_draft_len=self.max_draft_len if max_draft_len is None else max_draft_len,
                fixed_depth=self.fixed_depth,
                max_entries=self.max_entries_per_slot,
                max_positions_per_key=self.max_positions_per_key,
                allow_self_copy=allow_self_copy,
            )
            if prompt_ids:
                slot.seed_prompt(prompt_ids)
            self._slots[slot_id] = slot
            return slot

    def get_slot(self, slot_id: int | str) -> LookupChainSlot | None:
        with self._lock:
            return self._slots.get(slot_id)

    def release_slot(self, slot_id: int | str) -> dict[str, Any] | None:
        with self._lock:
            slot = self._slots.pop(slot_id, None)
            if slot is None:
                return None
            report = slot.stats()
            slot.reset()
            return report

    def propose(
        self,
        slot_id: int | str,
        *,
        max_draft_len: int | None = None,
        allow_self: bool | None = None,
    ) -> LookupProposal | None:
        with self._lock:
            slot = self._slots.get(slot_id)
            if slot is None:
                return None
            return slot.propose(max_draft_len=max_draft_len, allow_self=allow_self)

    def append_committed(self, slot_id: int | str, tokens: Sequence[int] | int) -> int:
        with self._lock:
            slot = self._slots[slot_id]
            return slot.append_committed(tokens)

    def rollback(self, slot_id: int | str, keep_gen_len: int) -> int:
        with self._lock:
            slot = self._slots[slot_id]
            return slot.rollback(keep_gen_len)

    def active_slot_ids(self) -> list[int | str]:
        with self._lock:
            return list(self._slots.keys())

    def total_memory_bytes(self) -> int:
        with self._lock:
            return sum(slot.memory_bytes_estimate() for slot in self._slots.values())

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_slots": len(self._slots),
                "max_slots": self.max_slots,
                "total_memory_bytes": sum(s.memory_bytes_estimate() for s in self._slots.values()),
                "fixed_depth_baseline": self.fixed_depth,
                "adaptive_depth_enabled": adaptive_depth_enabled(),
                "slots": {str(k): v.stats() for k, v in self._slots.items()},
            }


def verify_lookup_chain_greedy(
    proposed_tokens: Sequence[int],
    target_logits: Any,
) -> tuple[list[int], int, int]:
    """Class-A bit-exact greedy verifier for a lookup continuation chain.

    ``target_logits`` has shape ``[L + 1, V]`` (either ``mlx.core.array`` or
    ``numpy.ndarray``) where row ``0`` predicts the first proposed token and
    row ``L`` predicts the bonus token after all ``L`` proposals are accepted.

    Returns ``(emitted_tokens, num_accepted, num_rejected)``. ``emitted_tokens``
    is guaranteed bit-identical to pure autoregressive greedy decoding.
    """
    import numpy as np

    proposed = [int(t) for t in proposed_tokens]
    if hasattr(target_logits, "tolist") and not isinstance(target_logits, np.ndarray):
        # Compute argmax on device when given an MLX array to avoid transferring full vocab logits.
        import mlx.core as mx

        if isinstance(target_logits, mx.array):
            argmax_ids = mx.argmax(target_logits, axis=-1)
            mx.eval(argmax_ids)
            preds = [int(v) for v in argmax_ids.tolist()]
        else:
            preds = np.asarray(target_logits).argmax(axis=-1).astype(int).tolist()
    else:
        preds = np.asarray(target_logits).argmax(axis=-1).astype(int).tolist()

    if len(preds) < len(proposed) + 1:
        raise ValueError(
            f"target_logits rows ({len(preds)}) must be >= len(proposed_tokens) + 1 ({len(proposed) + 1})"
        )

    emitted: list[int] = []
    accepted = 0
    for idx, draft_tok in enumerate(proposed):
        target_tok = preds[idx]
        if target_tok == draft_tok:
            emitted.append(draft_tok)
            accepted += 1
        else:
            emitted.append(target_tok)
            rejected = len(proposed) - accepted
            return emitted, accepted, rejected

    # All proposed tokens matched; emit the target's bonus token at row L.
    emitted.append(preds[len(proposed)])
    return emitted, accepted, 0


def verify_lookup_chain_sampled(
    proposed_tokens: Sequence[int],
    target_probs: Any,
    uniforms: Sequence[float],
    *,
    residual_uniform: float = 0.5,
) -> tuple[list[int], int, int]:
    """Distribution-exact point-mass verifier for sampled lookup chains.

    For a deterministic lookup proposal ``d_i`` (point-mass ``q(d_i) = 1``):
    - Accept ``d_i`` iff ``uniforms[i] < p_i(d_i)``.
    - On first rejection at ``i``, sample from exact residual distribution
      ``p_res(v) = p_i(v) / (1 - p_i(d_i))`` for ``v != d_i``, ``0`` for ``d_i``.
    - If all ``L`` proposals are accepted, sample bonus token from ``p_L``.
    """
    import numpy as np

    proposed = [int(t) for t in proposed_tokens]
    probs = np.asarray(target_probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] < len(proposed) + 1:
        raise ValueError("target_probs must have shape [>= len(proposed) + 1, vocab]")
    if len(uniforms) < len(proposed):
        raise ValueError("uniforms must have at least len(proposed) entries")

    def _draw_from_cdf(dist: np.ndarray, u: float) -> int:
        s = float(dist.sum())
        if s <= 0.0:
            return int(np.argmax(dist))
        cdf = np.cumsum(dist / s)
        idx = int(np.searchsorted(cdf, min(max(float(u), 0.0), 1.0 - 1e-15), side="right"))
        return min(idx, dist.shape[0] - 1)

    emitted: list[int] = []
    accepted = 0
    for idx, draft_tok in enumerate(proposed):
        p_row = probs[idx]
        p_draft = float(p_row[draft_tok]) if 0 <= draft_tok < p_row.shape[0] else 0.0
        if float(uniforms[idx]) < p_draft:
            emitted.append(draft_tok)
            accepted += 1
        else:
            res = p_row.copy()
            if 0 <= draft_tok < res.shape[0]:
                res[draft_tok] = 0.0
            if float(res.sum()) <= 0.0:
                emitted.append(int(np.argmax(p_row)))
            else:
                emitted.append(_draw_from_cdf(res, residual_uniform))
            return emitted, accepted, len(proposed) - accepted

    emitted.append(_draw_from_cdf(probs[len(proposed)], residual_uniform))
    return emitted, accepted, 0


__all__ = [
    "ADAPTIVE_DEPTH_DEFAULT",
    "ADAPTIVE_DEPTH_ENV",
    "DEFAULT_FIXED_DEPTH",
    "DEFAULT_MAX_BACKWARD_EXT",
    "DEFAULT_MAX_DRAFT_LEN",
    "DEFAULT_MAX_ENTRIES",
    "DEFAULT_MAX_POSITIONS_PER_KEY",
    "LookupChainPool",
    "LookupChainSlot",
    "LookupProposal",
    "NGRAM_ORDER",
    "Rolling4GramWindow",
    "adaptive_depth_enabled",
    "rolling_hash_4gram",
    "verify_lookup_chain_greedy",
    "verify_lookup_chain_sampled",
]
