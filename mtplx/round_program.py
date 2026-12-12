"""Whole decode rounds as one program (``MTPLX_ROUND_PROGRAM`` overrides admission).

The sampled 4B BF16 lane replays a checked graph repeatedly in native C++.
It passes the original FP64 draws, commits only confirmed decisions and
returns on a possible copy match, stop, rotary or capacity boundary.

A round of the capture-commit lane is four trips today, each closed by a host
wait: the draft chain (three eager draft steps and their read), the verify
replay, the host's acceptance read, then the target commit and the draft
history append. Here the whole round is one function of arrays: the draft
hidden row, the anchor token, the draft history banks and their offset, and
every state leaf of the target's verify bank (and, for a sampled round, its
seven uniforms). It returns the three drafts, the accepted count, the next
anchor, its hidden and logits rows, the next history banks and the committed
target leaves (and a sampled round's reads). The native engine records it
like the verify step (``ROUND_SITE``) and replays it as one command buffer;
the host reads the drafts, the count and the anchor once a round.

Exactness (class A, greedy and sampled). Every piece is the stock round's own
arithmetic, in the stock order:

* the draft steps are the exact draft step (``kernels.draft_step.program``):
  the eager step's kernels, attending over the live history padded only inside
  its attention class (``draft_step.Step._attention_class`` proves padding
  there gives the stock reduction's bits; the extent here never leaves the
  class of the rows it covers, ``graphbank._dense_lane_rows``);
* the verify is the bank's own step for this bucket, routed and promoted by
  the bank exactly as its dispatch would (``CompiledVerifyBank.round_verify``)
  and traced under the request's exactness scope;
* greedy acceptance and the next anchor are argmaxes of the same logits
  rows; a sampled round draws from the request's own generator first, the
  device predicts every draw in float32 and the host confirms each one with
  the stock law in float64 (``confirm``): a round it draws otherwise is
  undone and the stock round serves it from the same uniforms;
* the target commit keeps the verified prefix with the tape replay's own
  source, the kept row count read on the device
  (``gdn_capture.make_tape_commit_kernel``), held to the stock commit's bits
  at every kept count on this GPU before a request takes the lane
  (``prove_commit``);
* the history projects every possible kept prefix with its own row count (a
  one-row product and a three-row one are different kernels) and writes the
  one the count selects, as the stock append writes exactly the kept rows.

The engine's first-use check holds each recorded program to the MLX round bit
for bit, on the key and value banks in place (the rows the round writes,
``_windows``), any private copy admitted against the memory guard; and the
request's answer to the stock lane's (``tests/engine/test_round_program.py``:
same tokens).

A round the program does not serve is left untouched for the stock round: a
round of another depth, one near ``max_tokens``, a steering guard, a request
whose position mapping cannot use a rotary delta, every bank condition
``round_verify`` names. A round whose
accepted drafts hold a stop token is undone (every row it wrote lies past the
committed length; the offsets, convolution tails and recurrent states it
started from were held) and served by the stock round, which ends the answer
with its own bookkeeping.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from functools import lru_cache
from typing import Any

import mlx.core as mx

SWITCH = "MTPLX_ROUND_PROGRAM"
ROUND_SITE = "qwen35.round"
_SITE_ATTRIBUTE = "_mtplx_native_qwen35_round_site"
DEPTH = 3
WIDTH = DEPTH + 1
MAX_ROUND_DEPTH = 16


def enabled(*, default: bool = False) -> bool:
    value = os.environ.get(SWITCH)
    return default if value is None else value.strip() == "1"


class RoundCoverageTracker:
    """Per-request coverage ledger tracking native vs fallback rounds with zero silent declines.

    Implements the receipt accounting contract in ``mtplx/engine/round_coverage.md``
    and feeds ``GenerationStats.{total_rounds, native_rounds, native_round_pct,
    top_decline_reason, round_decline_counters}``.
    """

    def __init__(self) -> None:
        self.total_rounds: int = 0
        self.native_rounds: int = 0
        self.non_native_rounds: int = 0
        self.decline_counters: Counter[str] = Counter()
        self.route_counts: Counter[str] = Counter()
        self.proposal_source_counts: Counter[str] = Counter()
        self.grammar_masked_native_rounds: int = 0
        self.tree_commit_native_rounds: int = 0
        self.lookup_copy_rounds: int = 0
        self.rope_delta_rounds: int = 0

    def record_round(
        self,
        *,
        native: bool,
        route: str,
        decline_reason: str | None = None,
        proposal_source: str = "mtp",
        grammar_masked_native: bool = False,
        tree_commit_native: bool = False,
        rope_delta_active: bool = False,
    ) -> None:
        self.total_rounds += 1
        self.route_counts[str(route or "unknown")] += 1
        self.proposal_source_counts[str(proposal_source or "mtp")] += 1
        if str(proposal_source) == "lookup_copy":
            self.lookup_copy_rounds += 1
        if rope_delta_active:
            self.rope_delta_rounds += 1
        if native:
            self.native_rounds += 1
            if grammar_masked_native:
                self.grammar_masked_native_rounds += 1
            if tree_commit_native:
                self.tree_commit_native_rounds += 1
        else:
            self.non_native_rounds += 1
            reason = (str(decline_reason).strip() if decline_reason else "") or f"non_native:{route}"
            self.decline_counters[reason] += 1

    def record_decline(self, reason: str) -> None:
        if reason:
            self.decline_counters[str(reason)] += 1

    @property
    def native_round_pct(self) -> float:
        if self.total_rounds <= 0:
            return 0.0
        return 100.0 * float(self.native_rounds) / float(self.total_rounds)

    @property
    def top_decline_reason(self) -> str | None:
        if not self.decline_counters:
            return None
        return self.decline_counters.most_common(1)[0][0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rounds": int(self.total_rounds),
            "native_rounds": int(self.native_rounds),
            "non_native_rounds": int(self.non_native_rounds),
            "native_round_pct": round(self.native_round_pct, 2),
            "top_decline_reason": self.top_decline_reason,
            "decline_counters": dict(self.decline_counters),
            "route_counts": dict(self.route_counts),
            "proposal_source_counts": dict(self.proposal_source_counts),
            "grammar_masked_native_rounds": int(self.grammar_masked_native_rounds),
            "tree_commit_native_rounds": int(self.tree_commit_native_rounds),
            "lookup_copy_rounds": int(self.lookup_copy_rounds),
            "rope_delta_rounds": int(self.rope_delta_rounds),
        }


class V3RoundCoordinator:
    """Direct bridge to the native C++ v0.7.0 ``V3MetalRegistry`` & ``V3RoundBuilder``.

    Provides:
    - Zero-Python on-device C++ grammar bitmask application (``mtplx_v3_apply_grammar_mask``
      via ``V3RoundBuilder.set_grammar_row_masks`` + ``execute_two_cb_round``).
    - Explicit tree/chain ``path_row_indices[32]`` paged/contiguous KV & GDN commit
      via ``RoundSlotInput.to_abi()`` + ``DecisionCommit.to_abi()`` -> ``RuntimeReceiptABI``.
    - Lookup-copy lane execution (``ProposalSource.LOOKUP_COPY``) with zero draft steps.
    """

    def __init__(self) -> None:
        self._mod: Any = None
        self._registry: Any = None
        self._builder: Any = None
        self._available: bool = False
        self._reason: str | None = None
        self._generation: int = 1
        self._init_native()

    def _init_native(self) -> None:
        try:
            from .engine import runtime as engine_runtime

            if not engine_runtime.available():
                self._reason = "native_engine_unavailable"
                return
            mod = engine_runtime.native_module()
            if mod is None or not getattr(mod, "SUPPORTS_V3_ROUND_ENGINE", False):
                self._reason = "v3_round_engine_absent"
                return
            reg = mod.V3MetalRegistry()
            builder = mod.V3RoundBuilder(reg)
            self._mod = mod
            self._registry = reg
            self._builder = builder
            self._available = True
        except Exception as exc:
            self._reason = f"v3_init_error:{type(exc).__name__}"

    @property
    def available(self) -> bool:
        return self._available

    @property
    def unavailable_reason(self) -> str | None:
        return self._reason

    def _next_generation(self) -> int:
        gen = self._generation
        self._generation += 1
        return gen

    @staticmethod
    def _logits_dtype_code(arr: mx.array) -> int:
        # Matches native/engine/v3_round_builder.h:202 & v3_round_builder.mm:40,65-72:
        # 0: BF16 uint16_t (0xFF80), 1: FP16 half (-INFINITY), 2: FP32 float.
        if arr.dtype == mx.bfloat16:
            return 0
        if arr.dtype == mx.float16:
            return 1
        return 2

    def apply_grammar_masks_on_device(
        self,
        logits: mx.array,
        row_bitmasks_u32: list[list[int]] | mx.array | Any,
        *,
        slot_id: int = 0,
        rope_delta: int = 0,
        offset: int = 0,
        capacity: int = 128,
        has_image_history: bool = False,
    ) -> tuple[mx.array, dict[str, Any]]:
        """Apply per-row grammar bitmasks on Metal GPU with zero Python token-id loop.

        Executes the real C++ ``V3RoundBuilder.set_grammar_row_masks`` +
        ``execute_two_cb_round(..., grammar=...)`` Metal kernel directly on a fresh
        contiguous copy of ``logits`` (leaving the caller's raw logits untouched).
        """
        import numpy as np

        from .engine import contracts

        orig_shape = tuple(int(x) for x in logits.shape)
        if logits.ndim == 3:
            b, w, v = orig_shape
            flat_logits = mx.contiguous(logits.reshape(b * w, v))
        else:
            w, v = orig_shape
            flat_logits = mx.contiguous(logits)
            b = 1

        if isinstance(row_bitmasks_u32, np.ndarray):
            arr_u32 = np.ascontiguousarray(row_bitmasks_u32.view(np.uint32))
            if arr_u32.ndim == 1:
                arr_u32 = arr_u32.reshape(1, -1)
            row_masks_list = arr_u32.reshape(-1, int(arr_u32.shape[-1])).tolist()
        elif isinstance(row_bitmasks_u32, mx.array):
            arr_u32 = np.ascontiguousarray(
                np.asarray(row_bitmasks_u32).view(np.uint32)
            )
            if arr_u32.ndim == 1:
                arr_u32 = arr_u32.reshape(1, -1)
            row_masks_list = arr_u32.reshape(-1, int(arr_u32.shape[-1])).tolist()
        else:
            row_masks_list = [[int(x) & 0xFFFFFFFF for x in row] for row in row_bitmasks_u32]

        n_rows = min(int(flat_logits.shape[0]), len(row_masks_list))
        words_per_row = len(row_masks_list[0]) if row_masks_list else 0
        native_receipt: dict[str, Any] = {
            "native_grammar_slot": False,
            "gpu_grammar_masked": False,
            "route": "mlx_vectorized_fallback",
            "rows_masked": int(n_rows),
            "vocab_size": int(v),
            "cb_count": 0,
            "python_crossings": 0,
        }

        if self._available and self._builder is not None and n_rows > 0 and words_per_row > 0:
            try:
                # Copy into an owned contiguous buffer so raw verify_logits is never mutated.
                work_buf = mx.array(flat_logits[:n_rows])
                mx.eval(work_buf)
                dtype_code = self._logits_dtype_code(work_buf)
                self._builder.set_grammar_row_masks(row_masks_list[:n_rows])
                gen = self._next_generation()
                slot = contracts.RoundSlotInput(
                    slot_id=int(slot_id),
                    generation=gen,
                    width=int(n_rows),
                    kept_count=int(n_rows),
                    capacity=max(int(capacity), int(offset) + int(n_rows) + 1),
                    offset=int(offset),
                    committed_base_offset=int(offset),
                    rope_delta=int(rope_delta),
                    batch_size=int(b),
                    grammar_mask_stride=int(words_per_row),
                    grammar_vocab_words=int(words_per_row),
                    has_grammar=True,
                    has_image_history=bool(has_image_history or rope_delta != 0),
                )
                commit = contracts.DecisionCommit(
                    slot_id=int(slot_id),
                    generation=gen,
                    path_row_indices=tuple(range(int(n_rows))),
                    proposal_law=contracts.ProposalLaw(source=contracts.ProposalSource.MTP_CHAIN),
                )
                res = self._builder.execute_two_cb_round(
                    bytes(slot.to_abi()),
                    bytes(commit.to_abi()),
                    cb0_steps=[],
                    cb1_steps=[],
                    grammar={"logits": work_buf, "vocab_size": int(v), "dtype_code": int(dtype_code)},
                )
                if not res.get("error"):
                    flight_abi = contracts.DispatchFlightABI.from_buffer_copy(res["flight_abi"])
                    receipt_abi = contracts.RuntimeReceiptABI.from_buffer_copy(res["receipt_abi"])
                    if n_rows < int(flat_logits.shape[0]):
                        out_flat = mx.concatenate([work_buf, flat_logits[n_rows:]], axis=0)
                    else:
                        out_flat = work_buf
                    native_receipt.update(
                        {
                            "native_grammar_slot": True,
                            "gpu_grammar_masked": True,
                            "route": "v3_round_builder_cb",
                            "cb_count": int(flight_abi.cb_count),
                            "grammar_rows_masked": int(res.get("timing", {}).get("grammar_rows_masked", n_rows)),
                            "native_rounds": int(receipt_abi.native_rounds),
                            "python_crossings": int(receipt_abi.python_crossings),
                        }
                    )
                    return out_flat.reshape(orig_shape), native_receipt
                native_receipt["native_grammar_error"] = str(res.get("error"))
            except Exception as exc:
                native_receipt["native_grammar_error"] = f"{type(exc).__name__}: {exc}"

        # Exact vectorized MLX fallback if native C++ builder is unavailable.
        masks_arr = mx.array(row_masks_list[:n_rows], dtype=mx.uint32)
        tok_idx = mx.arange(v, dtype=mx.uint32)
        word_idx = mx.minimum(
            tok_idx >> mx.array(5, dtype=mx.uint32),
            mx.array(max(0, words_per_row - 1), dtype=mx.uint32),
        )
        bit_shift = tok_idx & mx.array(31, dtype=mx.uint32)
        gathered_words = mx.take(masks_arr, word_idx, axis=1)
        allowed = (
            (gathered_words >> bit_shift[None, :]) & mx.array(1, dtype=mx.uint32)
        ) != mx.array(0, dtype=mx.uint32)
        neg_inf = mx.array(float("-inf"), dtype=flat_logits.dtype)
        masked_rows = mx.where(allowed, flat_logits[:n_rows], neg_inf)
        if n_rows < int(flat_logits.shape[0]):
            out_flat = mx.concatenate([masked_rows, flat_logits[n_rows:]], axis=0)
        else:
            out_flat = masked_rows
        return out_flat.reshape(orig_shape), native_receipt

    def apply_constraint_window_masks(
        self,
        constraint: Any,
        logits: mx.array,
        window_tokens: list[int],
        *,
        slot_id: int = 0,
        rope_delta: int = 0,
        offset: int = 0,
        capacity: int = 128,
        has_image_history: bool = False,
        prefer_native_cb: bool = False,
    ) -> tuple[mx.array, dict[str, Any]]:
        """Apply constrained-decoding window masks on Metal GPU with zero silent fallback.

        When ``prefer_native_cb`` is True (``MTPLX_V3_NATIVE_GRAMMAR_CB=1``) and
        the C++ ``V3RoundBuilder`` is available, runs the C++ 2-CB grammar kernel
        directly via :meth:`apply_grammar_masks_on_device`. Otherwise computes the
        packed bitmask in one C++ ``llguidance`` call and applies it in-stream on
        Metal GPU via ``llguidance.mlx.apply_token_bitmask`` (zero extra host
        eval barrier), falling back to :meth:`apply_grammar_masks_on_device` if
        needed. Custom non-llguidance constraints delegate to
        ``constraint.mask_window_logits`` with an explicit receipt.
        """
        is_llg = bool(
            constraint is not None
            and callable(getattr(constraint, "_bind", None))
            and callable(getattr(constraint, "_check_matcher_error", None))
            and callable(getattr(constraint, "mask_window_logits", None))
        )
        if not is_llg:
            masked = constraint.mask_window_logits(logits, window_tokens)
            return masked, {
                "native_grammar_slot": False,
                "gpu_grammar_masked": False,
                "route": "custom_constraint",
                "rows_masked": int(logits.shape[1]) if logits.ndim >= 2 else 1,
            }

        if not prefer_native_cb:
            masked = constraint.mask_window_logits(logits, window_tokens)
            return masked, {
                "native_grammar_slot": False,
                "gpu_grammar_masked": True,
                "route": "llg_metal_kernel",
                "rows_masked": min(int(logits.shape[1]), len(window_tokens) + 1),
            }

        # Explicit C++ V3RoundBuilder 2-CB grammar masking path.
        try:
            import llguidance.mlx as _llg_mlx

            if constraint._matcher is None:
                constraint._bind(int(logits.shape[-1]))
            if constraint._matcher.is_stopped():
                constraint._check_matcher_error()
                return logits, {
                    "native_grammar_slot": False,
                    "gpu_grammar_masked": False,
                    "route": "matcher_stopped",
                    "rows_masked": 0,
                }
            started = time.perf_counter()
            rows = int(logits.shape[1])
            drafts = [int(t) for t in window_tokens[: max(0, rows - 1)]]
            bitmask = _llg_mlx.allocate_token_bitmask(len(drafts) + 1, int(logits.shape[-1]))
            constraint._matcher.unsafe_compute_mask_ptr_with_draft_token(
                bitmask.ctypes.data,
                bitmask.shape[1] * bitmask.itemsize,
                drafts,
            )
            constraint._check_matcher_error()
            masked, receipt = self.apply_grammar_masks_on_device(
                logits,
                bitmask,
                slot_id=slot_id,
                rope_delta=rope_delta,
                offset=offset,
                capacity=capacity,
                has_image_history=has_image_history,
            )
            constraint.mask_time_s = float(getattr(constraint, "mask_time_s", 0.0)) + (
                time.perf_counter() - started
            )
            constraint.masked_steps = int(getattr(constraint, "masked_steps", 0)) + len(drafts) + 1
            return masked, receipt
        except Exception as exc:
            masked = constraint.mask_window_logits(logits, window_tokens)
            return masked, {
                "native_grammar_slot": False,
                "gpu_grammar_masked": True,
                "route": "llg_metal_kernel_fallback",
                "fallback_error": f"{type(exc).__name__}: {exc}",
                "rows_masked": min(int(logits.shape[1]), len(window_tokens) + 1),
            }

    def execute_two_cb_tree_commit(
        self,
        *,
        slot_id: int = 0,
        compute_mode: Any = None,
        proposal_source: Any = None,
        width: int = WIDTH,
        path_row_indices: list[int] | tuple[int, ...] = (0,),
        offset: int = 0,
        capacity: int = 128,
        rope_delta: int = 0,
        batch_size: int = 1,
        bonus_token_id: int = -1,
        pending_input_token_id: int = -1,
        has_grammar: bool = False,
        has_image_history: bool = False,
        kv_commit: dict[str, Any] | None = None,
        gdn_commit: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a native C++ 2-CB tree/chain commit via ``V3RoundBuilder``.

        Commits explicit ``path_row_indices[32]`` into paged/contiguous KV and/or GDN
        buffers on Metal with atomic epoch publication and zero Python crossings.
        """
        from .engine import contracts

        mode = contracts.parse_compute_mode(compute_mode) if compute_mode is not None else contracts.ComputeMode.LOSSLESS
        src = (
            proposal_source
            if isinstance(proposal_source, contracts.ProposalSource)
            else contracts.ProposalSource.MTP_CHAIN
        )
        path = tuple(int(r) for r in path_row_indices)
        kept = max(1, len(path))
        if not self._available or self._builder is None:
            return {
                "native": False,
                "reason": self._reason or "v3_round_builder_unavailable",
                "kept_count": kept,
                "path_row_indices": list(path),
                "bonus_token_id": int(bonus_token_id),
                "pending_input_token_id": int(pending_input_token_id),
                "has_pending_input": int(pending_input_token_id) >= 0,
            }
        gen = self._next_generation()
        slot = contracts.RoundSlotInput(
            slot_id=int(slot_id),
            generation=gen,
            width=int(width),
            kept_count=int(kept),
            capacity=max(int(capacity), int(offset) + int(width) + 1),
            offset=int(offset),
            committed_base_offset=int(offset),
            rope_delta=int(rope_delta),
            batch_size=max(1, int(batch_size)),
            page_size_tokens=int((kv_commit or {}).get("page_size_tokens", 0)),
            has_grammar=bool(has_grammar),
            has_image_history=bool(has_image_history or rope_delta != 0),
        )
        commit = contracts.DecisionCommit(
            slot_id=int(slot_id),
            generation=gen,
            path_row_indices=path,
            bonus_token_id=int(bonus_token_id),
            pending_input_token_id=int(pending_input_token_id),
            proposal_law=contracts.ProposalLaw(source=src),
        )
        kwargs: dict[str, Any] = {"cb0_steps": [], "cb1_steps": []}
        if kv_commit is not None:
            kwargs["kv_commit"] = kv_commit
        if gdn_commit is not None:
            kwargs["gdn_commit"] = gdn_commit
        res = self._builder.execute_two_cb_round(
            bytes(slot.to_abi()),
            bytes(commit.to_abi()),
            **kwargs,
        )
        if res.get("error"):
            return {
                "native": False,
                "reason": f"v3_two_cb_error:{res.get('error')}",
                "kept_count": kept,
                "path_row_indices": list(path),
                "bonus_token_id": int(bonus_token_id),
                "pending_input_token_id": int(pending_input_token_id),
            }
        flight_abi = contracts.DispatchFlightABI.from_buffer_copy(res["flight_abi"])
        commit_abi = contracts.DecisionCommitABI.from_buffer_copy(res["commit_abi"])
        receipt_abi = contracts.RuntimeReceiptABI.from_buffer_copy(res["receipt_abi"])
        _mode_labels = {
            contracts.ComputeMode.LOSSLESS: "lossless",
            contracts.ComputeMode.SMODE_STANDARD: "smode_std",
            contracts.ComputeMode.SMODE_EXTREME: "smode_extreme",
        }
        return {
            "native": True,
            "status": int(res["status"]),
            "cb_count": int(flight_abi.cb_count),
            "native_rounds": int(receipt_abi.native_rounds),
            "total_rounds": int(receipt_abi.total_rounds),
            "python_crossings": int(receipt_abi.python_crossings),
            "pipelines_created_while_serving": int(receipt_abi.pipelines_created_while_serving),
            "committed_offset_after": int(commit_abi.committed_offset_after),
            "kept_count": int(commit_abi.path_len),
            "path_row_indices": [int(commit_abi.path_row_indices[i]) for i in range(int(commit_abi.path_len))],
            "bonus_token_id": int(bonus_token_id),
            "pending_input_token_id": int(pending_input_token_id),
            "has_pending_input": int(pending_input_token_id) >= 0,
            "atomic_all_leaves": bool(commit_abi.flags & contracts.COMMIT_FLAG_ATOMIC_ALL_LEAVES),
            "proposal_source": src.name.lower(),
            "compute_mode": _mode_labels.get(mode, "lossless"),
        }


_SHARED_V3_COORDINATOR: V3RoundCoordinator | None = None


def v3_round_coordinator() -> V3RoundCoordinator:
    """Process-shared native C++ v0.7.0 ``V3RoundCoordinator``."""
    global _SHARED_V3_COORDINATOR
    if _SHARED_V3_COORDINATOR is None:
        _SHARED_V3_COORDINATOR = V3RoundCoordinator()
    return _SHARED_V3_COORDINATOR


# ---- the target commit at a device-chosen prefix -----------------------------


def _commit_kernel():
    """``gdn_capture``'s tape replay with the kept row count read on the device
    (``gdn_capture.make_tape_commit_kernel``: one source with the stock
    replay). The state starts from the verify's final state when every row is
    kept (no replay); otherwise ``keep`` rows replay from the verify's input
    state. It also copies the convolution tail of row ``keep - 1``, as the
    stock commit does. ``prove_commit`` holds it to the stock commit's bits on
    this GPU before a request takes the lane.
    """

    from . import gdn_capture as gc

    kernel = gc.make_tape_commit_kernel()
    if kernel is None:
        raise RuntimeError("the round commit needs the Metal GPU")
    return kernel


def commit_recurrent(capture: dict, last_state: mx.array, keep: mx.array) -> tuple[mx.array, mx.array]:
    """(convolution tail, recurrent state) after the first ``keep`` verified rows."""

    from . import gdn_capture as gc

    tape, conv, decay, old, history = (capture[k] for k in ("tape", "conv_out", "g", "state_in", "conv_states"))
    b, rows, width = conv.shape
    meta = capture["gdn_meta"]
    dk, dv, hk, hv, kdim = (gc._gdn_meta_int(meta, k)
                            for k in ("head_k_dim", "head_v_dim", "num_k_heads", "num_v_heads", "key_dim"))
    tg = 8 if dv % 8 == 0 else 4
    state, next_conv = _commit_kernel()(
        inputs=[tape, conv, decay, old, rows, keep, last_state, history],
        template=[("InT", conv.dtype), ("StT", old.dtype), ("Dk", dk), ("Dv", dv), ("Hk", hk), ("Hv", hv),
                  ("KeyDim", kdim), ("ConvDim", width), ("ConvKeep", history.shape[2]), ("B", b)],
        grid=(32, dv, b * hv), threadgroup=(32, tg, 1),
        output_shapes=[old.shape, (b, history.shape[2], width)],
        output_dtypes=[old.dtype, history.dtype],
    )
    return next_conv, state


_COMMIT_PROOF_ATTRIBUTE = "_mtplx_round_commit_proof"
_COMMIT_PROOF_BY_WIDTH_ATTRIBUTE = "_mtplx_round_commit_proof_by_width"
_PROOF_ATTEMPTS = 3


def prove_commit(rt: Any, *, width: int = WIDTH) -> str | None:
    """First use on this GPU: the round's commit gives the stock commit's bits
    (``gdn_capture.commit_captured_prefix``: the tape replay of ``keep`` rows
    from the verify's input state, and that row's convolution tail) at every
    kept count, 1 to ``width``, on a capture of the loaded model's own first
    recurrent layer. Every row kept compares the verify's final state with
    the stock replay of all of them. None when it holds, else why not.

    A completed verdict is kept for the process; a failure to run it (memory,
    say) is retried on later requests, and kept after ``_PROOF_ATTEMPTS``.
    """

    eff_width = max(2, int(width))
    if eff_width == WIDTH:
        record = getattr(rt, _COMMIT_PROOF_ATTRIBUTE, None)
        if isinstance(record, dict) and "verdict" in record:
            return record["verdict"]
        if not isinstance(record, dict):
            record = {"attempts": 0}
            object.__setattr__(rt, _COMMIT_PROOF_ATTRIBUTE, record)
    else:
        by_w = getattr(rt, _COMMIT_PROOF_BY_WIDTH_ATTRIBUTE, None)
        if not isinstance(by_w, dict):
            by_w = {}
            object.__setattr__(rt, _COMMIT_PROOF_BY_WIDTH_ATTRIBUTE, by_w)
        record = by_w.get(eff_width)
        if isinstance(record, dict) and "verdict" in record:
            return record["verdict"]
        if not isinstance(record, dict):
            record = {"attempts": 0}
            by_w[eff_width] = record
    try:
        verdict = _commit_differs(rt, width=eff_width)
    except Exception as exc:  # a proof that cannot run declines this request only
        record["attempts"] += 1
        why = f"commit proof did not run: {type(exc).__name__}: {exc}"
        if record["attempts"] >= _PROOF_ATTEMPTS:
            record["verdict"] = why
        return why
    record["verdict"] = verdict
    return verdict


def _commit_differs(rt: Any, *, width: int = WIDTH) -> str | None:
    from . import gdn_capture as gc
    from .kernels.launch_cuts import bits_equal

    text = getattr(rt.model, "language_model", rt.model)
    inner = text.model
    index = next((i for i, layer in enumerate(inner.layers) if getattr(layer, "is_linear", False)), None)
    if index is None:
        return "no recurrent layer to commit"
    layer = inner.layers[index]
    make_cache = getattr(text, "make_cache", None) or rt.model.make_cache
    cache = make_cache()[index]
    weight = layer.input_layernorm.weight
    eff_width = max(2, int(width))
    rows = [mx.random.normal((1, eff_width, int(weight.shape[-1])), key=mx.random.key(seed)).astype(weight.dtype)
            for seed in (2711, 2713)]
    capture = None
    for x in rows:
        # The first forward leaves a live state; the second is the verify whose
        # capture the commit keeps a prefix of.
        _out, capture = gc.gdn_forward_with_capture(layer.linear_attn, layer.input_layernorm(x), mask=None,
                                                    cache=cache, capture_backend="linear_gdn_from_conv_tape")
    if not isinstance(capture, dict) or "tape" not in capture:
        return "the stock capture made no tape"
    final = cache[1]
    mx.eval(final, *(value for value in capture.values() if isinstance(value, mx.array)))
    meta = capture.get("gdn_meta", capture.get("gdn"))
    for keep in range(1, eff_width + 1):
        conv, state = commit_recurrent(capture, final, mx.array(keep, dtype=mx.int32))
        stock_state = gc._linear_gated_delta_from_conv_tape_replay(
            capture["tape"], capture["conv_out"], capture["g"], capture["state_in"], meta, steps=keep)
        stock_conv = mx.contiguous(capture["conv_states"][:, keep - 1 - int(capture.get("capture_start", 0))])
        if stock_state is None:
            return "the stock tape replay is unavailable"
        if not bits_equal(conv, stock_conv):
            return f"convolution tail differs from the stock commit at {keep} kept rows"
        if not bits_equal(state, stock_state):
            return f"recurrent state differs from the stock commit at {keep} kept rows"
    return None


def _room(need: int) -> bool:
    """Law 5: a private copy for a first-use check only when the memory guard
    leaves room for it beside the request. A check is optional work, so it is
    held to the shed floor (as the draft step's checks are), not the abort
    floor a request's own growth may use; without room the MLX round serves
    and the check waits for a later call. A Mac the guard cannot read, or a
    guard the operator switched off, reports no shortfall, as for every
    request."""

    from .system_memory import admission_shortfall_bytes, read_system_memory

    return admission_shortfall_bytes(read_system_memory(), growth_bytes=int(need), floor="shed") == 0


def _reserve_draft_history(entry, live: int, *, dense: bool) -> bool:
    _, heads, current, width = entry.keys.shape
    if dense:
        # Replay keys include the bank size. Match the restored grant even
        # after an edit or ordinary cache growth across an attention boundary.
        capacity = 1024 if live <= 1024 else ((live + 2047) // 2048) * 2048
        if current == capacity:
            return True
    elif current < live:
        capacity = max(2 * current, live + 1024)
    else:
        return True
    dtype = entry.keys.dtype
    if dense and not _room(3 * capacity * heads * width * dtype.size):
        return False
    if capacity < current:
        entry.keys = mx.contiguous(entry.keys[:, :, :capacity, :])
        entry.values = mx.contiguous(entry.values[:, :, :capacity, :])
    else:
        zeros = mx.zeros((1, heads, capacity - current, width), dtype=dtype)
        entry.keys = mx.concatenate([entry.keys, zeros], axis=2)
        entry.values = mx.concatenate([entry.values, zeros], axis=2)
    mx.eval(entry.keys, entry.values)
    return True


def _windows(spec: list, paged: list[bool], *, first_leaf: int, width: int = WIDTH) -> list[tuple]:
    """The banks a round writes only its own rows of (``ReplaySite.begin``),
    as ``(input, axis, offset input, rows, output)``: the draft history's keys
    and values (inputs 2 and 3, outputs 5 and 6) from the history offset
    (input 4), the draft rows and the kept prefix's rows after the
    anchor's; each attention layer's verify keys and values from that layer's
    own offset leaf. A paged bank's rows run along its first two axes. The
    committed leaves are outputs from 7 on, in the leaves' order."""

    from .graphbank import VERIFY_SPEC_KIND_FULL_ATTN

    eff_width = max(2, int(width))
    found = [(2, 2, 4, eff_width, 5), (3, 2, 4, eff_width, 6)]
    layouts = iter(paged)
    position = 0
    for _idx, kind, n in spec:
        if kind == VERIFY_SPEC_KIND_FULL_ATTN:
            axis = (0, 1) if next(layouts) else 2
            if n == 3:
                for bank in (position, position + 1):
                    found.append((first_leaf + bank, axis, first_leaf + position + 2, eff_width, 7 + bank))
        position += int(n)
    return found


# ---- the draft history the projections write into ---------------------------


class _NoRead(Exception):
    """The bank's step returned no read of its logits for this sampled round."""


class _Projected:
    """A draft-history view for ``mtp_update_cache``: it keeps the projected
    key and value rows of the kept prefix (the authoritative rows) and hands
    the attention the bank under the live-row mask (whose result nothing
    reads)."""

    def __init__(self, keys, values, at, extent):
        self.keys, self.values = keys, values
        self.write_at = self.offset = at
        self.extent = extent
        self.appended_keys = self.appended_values = None

    def make_mask(self, n, **kwargs):
        return mx.arange(self.extent)[None, :] <= (self.write_at + mx.arange(n))[:, None]

    def update_and_fetch(self, keys, values):
        self.appended_keys, self.appended_values = keys, values
        return self.keys[..., : self.extent, :], self.values[..., : self.extent, :]


def _choose(options: list, which: mx.array):
    value = options[-1]
    for index in reversed(range(len(options) - 1)):
        value = mx.where(which == index, options[index], value)
    return value


# ---- a sampled round's verdict on the device, confirmed on the host ------------


@lru_cache(maxsize=None)
def _verdict_kernel(k: int, depth: int):
    """The sampled round's law in one lane: keep each draft with probability
    min(1, p/q), else draw the normalised residual; after all ``depth`` kept,
    draw the bonus row. Rows are nucleus-filtered in value-descending,
    id-ascending order and drawn in ascending token-id order, as the host's
    serial reader and its batch are. A prediction in float32: the host
    confirms every draw with its own float64 arithmetic (``confirm``)."""

    helpers = """
    struct Candidate { uint id; float value, mass; };
    inline void normalize(thread Candidate *row, float top_p) {
        for (uint i = 1; i < K; ++i) {
            Candidate c = row[i];
            uint j = i;
            while (j && (row[j-1].value < c.value ||
                   (row[j-1].value == c.value && row[j-1].id > c.id))) {
                row[j] = row[j-1];
                --j;
            }
            row[j] = c;
        }
        float prefix = 0, total = 0;
        for (uint j = 0; j < K; ++j) {
            const float mass = row[j].mass;
            if (prefix >= top_p) row[j].mass = 0;
            prefix += mass;
            total += row[j].mass;
        }
        for (uint j = 0; j < K; ++j) row[j].mass /= total;
    }
    inline void by_id(thread Candidate *row) {
        for (uint i = 1; i < K; ++i) {
            Candidate c = row[i];
            uint j = i;
            while (j && row[j-1].id > c.id) { row[j] = row[j-1]; --j; }
            row[j] = c;
        }
    }
    inline float probability(thread Candidate *row, uint id) {
        for (uint j = 0; j < K; ++j) if (row[j].id == id) return row[j].mass;
        return 0;
    }
    inline uint pick(thread Candidate *row, float u) {
        float total = 0;
        uint last = row[0].id;
        for (uint j = 0; j < K; ++j) total += row[j].mass;
        float prefix = 0;
        for (uint j = 0; j < K; ++j) {
            if (row[j].mass > 0) last = row[j].id;
            prefix += row[j].mass;
            if (u < prefix / total) return row[j].id;
        }
        return last;
    }
    """
    source = """
        Candidate p[K], q[K];
        for (uint i = 0; i <= D; ++i) {
            for (uint j = 0; j < K; ++j) {
                const uint at = i*K+j;
                p[j] = {uint(target_ids[at]), target_vals[at], target_probs[at]};
                if (i < D) q[j] = {uint(vocab[draft_local[at]]), draft_vals[at], draft_probs[at]};
            }
            normalize(p, nucleus[0]);
            by_id(p);
            if (i == D) {
                accepted[0] = D;
                next_id[0] = pick(p, uniforms[D]);
                break;
            }
            normalize(q, nucleus[0]);
            const uint token = proposals[i];
            const float qp = probability(q, token), pp = probability(p, token);
            const float alpha = qp > 0 ? min(1.0f, pp / qp) : float(pp > 0);
            if (uniforms[i] <= alpha) continue;
            float sum = 0;
            Candidate residual[K];
            for (uint j = 0; j < K; ++j) {
                residual[j] = p[j];
                residual[j].mass = max(0.0f, p[j].mass - probability(q, p[j].id));
                sum += residual[j].mass;
            }
            accepted[0] = i;
            next_id[0] = pick(sum > 0 ? residual : p, uniforms[i+1]);
            break;
        }
    """
    return mx.fast.metal_kernel(
        name="mtplx_round_sampled_verdict",
        header=f"constant uint K = {k}, D = {depth};\n" + helpers, source=source,
        input_names=["target_ids", "target_vals", "target_probs", "draft_local", "draft_vals", "draft_probs",
                     "vocab", "proposals", "uniforms", "nucleus"],
        output_names=["accepted", "next_id"])


def device_verdict(target: tuple, supports: list, plan: Any, proposals: mx.array, uniforms: mx.array):
    """(accepted, next token) of a sampled round, predicted on the device."""

    rows = [mx.stack([support[i] for support in supports]) for i in range(3)]
    outputs = _verdict_kernel(int(plan.top_k), len(supports))(
        inputs=[*target[:3], *rows, plan.ids_mx, proposals, uniforms, mx.array([float(plan.top_p)], mx.float32)],
        grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,), (1,)], output_dtypes=[mx.int32, mx.int32],
    )
    return tuple(a.reshape(()) for a in outputs)


def confirm(plan: Any, sampler: Any, read_plan: tuple, logits: mx.array, supports: list, target: tuple,
            drafts: list[int], accepted: int, anchor: int, uniforms) -> bool:
    """The stock sampled round's own host law on the device's reads and the
    round's float64 uniforms: True when every draw it makes is the device's.

    The draft picks are the serial reader's (``host_distribution``,
    ``host_pick``); the target rows are the verify step's own read
    (``batched_distributions_from_step_read``); the rest is ``host_round``.
    """

    import numpy as np

    from . import qwen4_draft_device_chain as chain
    from .fast_sampling import batched_distributions_from_step_read

    depth = len(drafts)
    qs = []
    for j in range(depth):
        q = chain.host_distribution(plan, *(np.asarray(a) for a in supports[j]))
        if q is None or chain.host_pick(q, float(uniforms[j])) != drafts[j]:
            return False
        qs.append(q)
    batch = batched_distributions_from_step_read(target, read_plan, logits, sampler, depth + 1)
    if batch is None:
        return False
    return host_round(batch, qs, drafts, uniforms) == (accepted, anchor)


def host_round(batch: Any, qs: list, drafts: list[int], uniforms) -> tuple[int, int]:
    """(accepted, next anchor) of the stock batched accept loop
    (``generate_mtpk``, its ``target_distribution_batch`` branch) on these
    distributions, with the round's uniforms in the order that loop draws
    them: after the ``depth`` draft draws, one a tested draft, then one for
    the residual or the bonus.

    The same doubles as the stock loop, not merely the same law: each test is
    ``min(1, p/q)`` on ``batch.probability`` and the draft's own probability
    (1 when q is 0 and p is not, 0 when both are), not on a renormalized copy
    of the row; a rejection draws ``residual_distribution`` of the row's
    distribution as ``sample_from_distribution`` would; the bonus draws from
    the row's own ids and probabilities, as ``batch.sample`` hands them to
    ``Generator.choice`` (``host_pick``).
    """

    from types import SimpleNamespace

    import numpy as np

    from . import qwen4_draft_device_chain as chain
    from .sampling import SparseDistribution, residual_distribution

    depth = len(drafts)
    for i in range(depth):
        token, draft_q = int(drafts[i]), qs[i]
        p = batch.probability(i, token)
        q = draft_q.probability(token) if isinstance(draft_q, SparseDistribution) else float(draft_q[token])
        accept = 1.0 if q <= 0 and p > 0 else (0.0 if q <= 0 else min(1.0, p / q))
        if float(uniforms[depth + i]) <= accept:
            continue
        residual = residual_distribution(batch.to_distribution(i), draft_q)
        if not isinstance(residual, SparseDistribution):
            # A dense residual, as ``sample_from_distribution`` draws one.
            dense = np.asarray(residual, dtype=np.float64)
            dense = dense / dense.sum()
            residual = SimpleNamespace(token_ids=np.arange(dense.shape[0]), probs=dense)
        return i, int(chain.host_pick(residual, float(uniforms[depth + i + 1])))
    keep = batch.probs[depth] > 0
    row = SimpleNamespace(token_ids=batch.token_ids[depth, keep], probs=batch.probs[depth, keep])
    return depth, int(chain.host_pick(row, float(uniforms[2 * depth])))


def uniforms_used(accepted: int, depth: int = DEPTH) -> int:
    """Draws a round takes from the generator: one a draft, one a tested
    draft, then the residual or the bonus."""

    d = max(1, int(depth))
    return d + accepted + 2 if accepted < d else 2 * d + 1


# ---- the site ------------------------------------------------------------------


def _output_name(index: int) -> str:
    names = ("drafts", "accepted", "next anchor", "next hidden", "next logits", "history keys", "history values")
    return names[index] if index < len(names) else f"output[{index}] (committed leaves, then a sampled round's reads)"


def _round_pins(rt: Any) -> list:
    """Pins for the round site, including unwrapped ``CoarseToFineDraftLMHead.full_head``."""
    from mlx.utils import tree_flatten

    from .draft_program import _pins
    from .mtp_patch import _text_model

    arrays = list(_pins(rt))
    if rt is None:
        return arrays
    seen = {id(array) for array in arrays}
    head = getattr(_text_model(rt.model), "_mtplx_draft_lm_head", None)
    project, _compact, _c2f = _unwrap_draft_projection(head)
    if project is not None and project is not head and hasattr(project, "parameters"):
        for _name, value in tree_flatten(project.parameters()):
            if hasattr(value, "nbytes") and id(value) not in seen:
                seen.add(id(value))
                arrays.append(value)
    return arrays


def round_site(rt: Any):
    """The runtime's round site (one per loaded model; its programs serve every request)."""

    import weakref

    from .engine import sites_qwen4
    from .engine.site import ReplaySite

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        ref = weakref.ref(rt)
        # Two recordings of a round can differ only by the copies MLX makes of
        # a bank a running command buffer still holds; this site settles such
        # a pair on the shorter (``site.copies_only``), with two bit checks.
        site = ReplaySite(ROUND_SITE, output_names=_output_name, settle_copies=True)
        site.pin_from(lambda: _round_pins(ref()))
        site.pin_before_each_recording(sites_qwen4.persistent_operands)
        object.__setattr__(rt, _SITE_ATTRIBUTE, site)
        sites_qwen4._SITES.add(site)
    return site


def _unwrap_draft_projection(head: Any) -> tuple[Any, bool, bool]:
    """Return ``(project_module, is_compact, is_coarse_to_fine)`` for a draft head."""
    if head is None:
        return None, False, False
    if callable(getattr(head, "expand_logits", None)) and hasattr(head, "head"):
        return head.head, True, False
    if hasattr(head, "full_head") and callable(getattr(head, "screen_and_evaluate", None)):
        # CoarseToFineDraftLMHead: unwrap exact full_head for recorded graph traces.
        return head.full_head, False, True
    return head, False, False


class RoundLane:
    """One request's whole-round programs (dynamic depth, greedy or sampled, text or image)."""

    def __init__(
        self,
        rt: Any,
        bank: Any,
        *,
        hidden_variant: str,
        draft_variant: str,
        order: str,
        plan: Any = None,
        sampler: Any = None,
        read_plan: tuple | None = None,
        depth: int = DEPTH,
        rope_delta: int | None = None,
        draft_rope_delta: int | None = None,
        omit_bonus: bool = False,
        lazy_bonus: bool = False,
        dense_loop: Any = None,
    ) -> None:
        from .kernels import draft_step
        from .kernels.expert_block import tables

        self.rt, self.bank = rt, bank
        self.text = getattr(rt.model, "language_model", rt.model)
        self.head = getattr(self.text, "_mtplx_draft_lm_head", None)
        self.project, self.compact, self.coarse_to_fine = _unwrap_draft_projection(self.head)
        self.attention = self.text.mtp.layers[0].self_attn
        self.geometry = draft_step._geometry(self.text)
        self.table = tables.gate(self.geometry[0], tables.EAGER)
        self.hidden_variant, self.draft_variant, self.order = hidden_variant, draft_variant, order
        self.depth = max(1, min(int(depth), MAX_ROUND_DEPTH))
        self.rope_delta = None if rope_delta is None else int(rope_delta)
        self.draft_rope_delta = None if draft_rope_delta is None else int(draft_rope_delta)
        self.omit_bonus = bool(omit_bonus)
        self.lazy_bonus = bool(lazy_bonus)
        self.dense_loop = dense_loop
        # A sampled request: the claimed draft chain's plan, the target's
        # sampler and the verify step's own read of its logits.
        self.plan, self.sampler, self.read_plan = plan, sampler, read_plan
        self.sampled = plan is not None
        self.site = round_site(rt)
        # This request's share of the site's counters and native timing.
        self._site_base = self.site.snapshot()
        self.programs: dict[tuple, Any] = {}
        self.classes: dict[tuple, Any] = {}
        self.stats: Counter = Counter()
        self.reasons: Counter = Counter()
        self.seconds = 0.0

    # -- request admission ---------------------------------------------------

    @classmethod
    def for_request(cls, rt: Any, bank: Any, *, why_not: dict, **settings) -> "RoundLane | None":
        def refuse(reason: str) -> None:
            why_not["round_program"] = reason
            return None

        from .engine import sites_qwen35
        from .kernels import draft_step, launch_cuts

        if bank is None:
            return refuse("no compiled verify bank")
        if getattr(bank, "capture_backend", None) != "linear_gdn_from_conv_tape":
            # The commit replays the conv tape (the serving default); another
            # capture layout keeps the stock commit.
            return refuse(f"capture backend {getattr(bank, 'capture_backend', None)}")
        dense_options = settings.pop("dense_options", None)
        if dense_options is None and not sites_qwen35.serves(rt):
            return refuse("the verify site does not serve this model")
        text = getattr(rt.model, "language_model", rt.model)
        geometry = draft_step._geometry(text)
        if geometry is None:
            return refuse("draft layer geometry")
        head = getattr(text, "_mtplx_draft_lm_head", None)
        project, _is_compact, _is_c2f = _unwrap_draft_projection(head)
        import mlx.nn as nn
        if dense_options is None and type(project) not in (nn.QuantizedLinear, nn.Linear):
            return refuse("draft projection uses a separate head implementation")
        if getattr(rt, "mtp_adapter_path", None) is not None:
            return refuse("a depth adapter needs its own draft forward")
        if dense_options is None and any(not launch_cuts.requested(name) for name in
               (draft_step.draft_input_norms.CUT, draft_step.attention_verify.CUT, draft_step.residual_norm.CUT, "expert_block")):
            return refuse("a draft component cut is switched off")
        plan, read_plan = settings.get("plan"), settings.get("read_plan")
        if plan is not None:
            if read_plan is None or not read_plan[2]:
                return refuse("the verify step makes no nucleus read of its own logits")
            if getattr(plan, "head", None) is None:
                # The program reads the head's compact row itself; a plan
                # without one reads the scattered logits.
                return refuse("the draft chain reads no compact row")
            if int(read_plan[0]) != int(plan.top_k):
                return refuse("draft and target candidate counts differ")
        req_depth = max(1, min(int(settings.get("depth", DEPTH)), MAX_ROUND_DEPTH))
        if dense_options is not None:
            from .engine.dense_decode import DenseDecode

            loop, why = DenseDecode.open(rt, text, plan, settings.get("sampler"), geometry, **dense_options)
            if why is not None:
                return refuse(why)
            settings["dense_loop"] = loop
        why = prove_commit(rt, width=req_depth + 1)
        if why is not None:
            return refuse(f"commit proof: {why}")
        return cls(rt, bank, **settings)

    # -- verify bank routing (including Law 1 rope_delta image requests) -----

    def _resolve_round_verify(self, cache: Any, eff_width: int, *, read_plan: tuple | None):
        """Route ``eff_width`` rows through ``self.bank``, supporting dynamic ``rope_delta``."""
        if getattr(self.bank, "_rope_delta", None) is None:
            return self.bank.round_verify(cache, eff_width, self.hidden_variant, read_plan=read_plan)
        # Dynamic rope_delta image request (Law 1): reuse the bank's own verify
        # step (which accepts rope_delta as a graph input) without falling back.
        if getattr(self.bank, "_fixed_m4_dispatch", None) is not None or self.bank.parity or self.bank.parity2:
            return "bank_mode"
        if getattr(self.bank, "_generic_read_plan", None) != read_plan:
            return "step_read"
        if getattr(self.bank, "_prepare_compiled_aux", None) is not None:
            return "auxiliary_inputs"
        probe = mx.zeros((1, int(eff_width)), dtype=mx.int32)
        reason = self.bank._fallback_reason(probe, cache, True, consume_post_restore=False)
        if reason is not None:
            return reason
        bucket = self.bank._resolve_bucket(cache, int(eff_width))
        if bucket is None:
            return "capacity_overflow"
        ineligible = self.bank._paged_ineligibility(cache, int(eff_width), bucket)
        if ineligible is not None:
            return ineligible
        self.bank._ensure_shadow(cache)
        self.bank._apply_bucket(cache, bucket)
        self.bank._clear_shadow_leaf_refs()
        self.bank._held_state_refs.clear()
        key = self.bank._verify_key(int(eff_width), self.hidden_variant, bucket, read_plan)
        fn = self.bank._verify_program(key, int(eff_width), self.hidden_variant)
        leaves = self.bank._read_state_leaves(cache)
        if leaves is None:
            return "empty_state_leaf"
        return key, fn, leaves, bucket

    # -- one round -----------------------------------------------------------

    def _extent(self, live: int, cap: int) -> int:
        from .graphbank import _dense_lane_rows

        bucket = 1024
        while bucket < live:
            bucket *= 2
        return min(cap, _dense_lane_rows(live, 1, bucket))

    def _class_proved(self, inputs: list, extent: int, step: int) -> str | None:
        """The exact draft step's padding proof for this extent's attention class."""

        from .graphbank import dense_attention_class

        category = dense_attention_class(extent)
        # The proof is of the loaded draft layer, so one per class serves every request.
        proved = getattr(self.rt, "_mtplx_round_classes", None)
        if proved is None:
            proved = {}
            object.__setattr__(self.rt, "_mtplx_round_classes", proved)
        self.classes = proved
        if category not in self.classes:
            step_owner = getattr(self.rt, "_mtplx_exact_draft", None)
            if step_owner is None:
                from .kernels import draft_step
                from .kernels.first_use import ProofCache

                step_owner = draft_step.Step(self.text, self.geometry, ProofCache(None, None))
            try:
                passed, why = step_owner._attention_class(inputs, step, extent)
            except Exception as exc:  # the class proof is a precondition, never fatal
                # A proof that could not run (no memory for its banks, say)
                # declines this round only; a later round tries again, and
                # after a few failures the class keeps the reason.
                failures = getattr(self.rt, "_mtplx_round_class_failures", None)
                if failures is None:
                    failures = Counter()
                    object.__setattr__(self.rt, "_mtplx_round_class_failures", failures)
                failures[category] += 1
                why = f"{type(exc).__name__}: {exc}"
                if failures[category] < _PROOF_ATTEMPTS:
                    return why
                why += f" ({failures[category]} attempts)"
                passed = None
            self.classes[category] = None if passed else (why or "padding proof failed")
        return self.classes[category]

    def _function(
        self,
        key: tuple,
        spec: list,
        fn: Any,
        extent: int,
        paged: list[bool],
        *,
        depth: int = DEPTH,
        has_rotary_input: bool = False,
        has_rope_delta: bool = False,
        is_lookup_copy: bool = False,
    ):
        from contextlib import nullcontext
        from .attention_context import attention_phase, compiled_dispatch, model_forward_kind
        from .prefill_rungs import draft_history_scope
        from .graphbank import VERIFY_SPEC_KIND_FULL_ATTN, VERIFY_SPEC_KIND_GDN
        from . import qwen4_draft_device_chain as chain
        from .kernels import draft_step, history_rows

        text, head, attention = self.text, self.head, self.attention
        bank = self.bank
        heads, width_dim = self.geometry[2], self.geometry[3]
        variant, order = self.draft_variant, self.order
        eff_depth = max(1, int(depth))
        eff_width = eff_depth + 1

        dense = getattr(self, "dense_loop", None) is not None
        sampled = self.sampled and not is_lookup_copy
        plan, read_plan = self.plan, self.read_plan

        def round_fn(h, anchor, k, v, offset, *rest):
            cursor = 0
            if has_rotary_input:
                rotary_base = rest[cursor]
                cursor += 1
            else:
                rotary_base = offset
            if has_rope_delta:
                rope_delta_arr = rest[cursor]
                cursor += 1
                rope_args = (rope_delta_arr,)
            else:
                rope_args = ()
            if is_lookup_copy:
                tentative = rest[cursor]
                cursor += 1
            else:
                tentative = None
            if sampled:
                uniforms = rest[cursor]
                cursor += 1
            else:
                uniforms = None
            leaves = rest[cursor:]

            drafts, supports = [], []
            if not is_lookup_copy:
                token = anchor
                cur_h = h
                with (attention_phase(None) if dense else nullcontext(),
                      model_forward_kind(None) if dense else nullcontext()):
                    for j in range(eff_depth):
                        raw, cur_h, k, v, post = draft_step.program(
                            text, cur_h, token, k, v, offset + j, rotary_base + j,
                            extent=extent, order=order, variant=variant,
                            table=self.table, project=self.project,
                        )
                        if sampled:
                            # The chain's reader on the head's compact row, and its
                            # float32 prediction of the host's pick with this uniform.
                            support = chain.row_support(plan, raw)
                            supports.append(support)
                            token = chain.device_predict(plan, *support, uniforms[j]).reshape(1, 1).astype(mx.int32)
                        else:
                            logits_d = head.expand_logits(raw, post, remember=False) if self.compact else raw
                            token = mx.argmax(logits_d[0, -1, :]).reshape(1, 1).astype(mx.int32)
                        drafts.append(token)
                tentative = mx.concatenate(drafts, axis=1)

            ids = mx.concatenate([anchor, tentative], axis=1)
            with compiled_dispatch((id(fn), tuple(ids.shape))) if dense else nullcontext():
                verify = fn(ids, *rope_args, *leaves)
            logits, hidden, captured, final = bank._unpack_outputs(verify, read_plan if sampled else None)
            captures = bank._rebuild_captures(captured)
            if sampled:
                target = tuple(verify[2 + len(captured) + len(final):])
                if len(target) != 4:
                    raise _NoRead(f"{len(target)} read arrays")
                accepted, next_token = device_verdict(target, supports, plan, tentative[0], uniforms[eff_depth:])
            else:
                read = mx.argmax(logits, axis=-1).astype(mx.int32)
                missed = mx.where(read[0, :eff_depth] != tentative[0], mx.arange(eff_depth, dtype=mx.int32), eff_depth)
                accepted = mx.min(missed)
                next_token = mx.take(read[0], accepted)
            keep = accepted + 1
            committed = []
            position = 0
            for idx, kind, n in spec:
                full = final[position:position + n]
                position += n
                if kind == VERIFY_SPEC_KIND_FULL_ATTN:
                    committed.extend([*full[:2], full[2] - (eff_width - keep)])
                    continue
                if kind != VERIFY_SPEC_KIND_GDN or n != 2:
                    raise ValueError(f"round program: unsupported state leaf kind {kind!r} x{n}")
                committed.extend(commit_recurrent(captures[idx], full[1], keep))

            if is_lookup_copy:
                # Lookup-copy skipped draft_step, so MTP history needs [anchor, tentative[:accepted]].
                begin = offset
                hist_pos = rotary_base if has_rotary_input else None
                blank = mx.zeros((1, heads, eff_width, width_dim), dtype=k.dtype)
                possible_k, possible_v = [], []
                for kept_total in range(1, eff_width + 1):
                    part = _Projected(k, v, begin, extent)
                    hist_h = h if kept_total == 1 else mx.concatenate([h, hidden[:, :kept_total - 1, :]], axis=1)
                    hist_t = anchor if kept_total == 1 else mx.concatenate([anchor, tentative[:, :kept_total - 1]], axis=1)
                    text.mtp_update_cache(hist_h, hist_t, mtp_cache=[part],
                                          concat_order=order, mtp_hidden_variant=variant,
                                          position_offset=hist_pos)
                    if kept_total < eff_width:
                        possible_k.append(mx.concatenate([part.appended_keys, blank[:, :, kept_total:]], axis=2))
                        possible_v.append(mx.concatenate([part.appended_values, blank[:, :, kept_total:]], axis=2))
                    else:
                        possible_k.append(part.appended_keys)
                        possible_v.append(part.appended_values)
                k_patch, v_patch = _choose(possible_k, accepted), _choose(possible_v, accepted)
                next_k = mx.slice_update(k, k_patch, begin.reshape(1), axes=(2,))
                next_v = mx.slice_update(v, v_patch, begin.reshape(1), axes=(2,))
            else:
                begin = offset + 1
                hist_pos = (rotary_base + 1) if has_rotary_input else None
                # Rows past the kept prefix lie past the next history offset, which
                # no read reaches before the next round's draft writes them, so
                # they are written as zeros: reading the bank's old rows here would
                # give it a second reader, and MLX would copy it instead of
                # writing it in place.
                blank = mx.zeros((1, heads, eff_depth, width_dim), dtype=k.dtype)
                possible_k, possible_v = [blank], [blank]
                for kept in range(1, eff_width):
                    part = _Projected(k, v, begin, extent)
                    with (attention_phase("ar_decode") if dense else nullcontext(),
                          draft_history_scope() if dense else nullcontext()):
                        text.mtp_update_cache(hidden[:, :kept, :], tentative[:, :kept], mtp_cache=[part],
                                              concat_order=order, mtp_hidden_variant=variant,
                                              position_offset=hist_pos)
                    possible_k.append(mx.concatenate([part.appended_keys, blank[:, :, kept:]], axis=2))
                    possible_v.append(mx.concatenate([part.appended_values, blank[:, :, kept:]], axis=2))
                k_patch, v_patch = _choose(possible_k, accepted), _choose(possible_v, accepted)
                write = history_rows.writer(attention, k, v, k_patch, v_patch, begin)
                if write is None:
                    next_k = mx.slice_update(k, k_patch, begin.reshape(1), axes=(2,))
                    next_v = mx.slice_update(v, v_patch, begin.reshape(1), axes=(2,))
                else:
                    next_k, next_v = write(k, k_patch, begin), write(v, v_patch, begin)
            at = accepted.reshape(1)
            # A sampled round hands the host the verify's logits (the step
            # read's geometry), the draft reads and the target read to confirm.
            row = logits if sampled else mx.take(logits, at, axis=1)
            extra = [*(a for support in supports for a in support), *target] if sampled else []
            return [tentative, accepted, next_token, mx.take(hidden, at, axis=1), row, next_k, next_v,
                    *committed, *extra]

        return round_fn

    def round(
        self,
        cache: Any,
        mtp_cache: Any,
        hidden: mx.array,
        primary: int,
        *,
        committed_count: int,
        stop: Any,
        exact: bool,
        rng: Any = None,
        depth: int | None = None,
        max_new_tokens_remaining: int | None = None,
        rope_delta: int | None = None,
        draft_rotary_offset: int | None = None,
        proposal_tokens: list[int] | None = None,
        burst_limit: int = 1,
    ) -> dict | None:
        """Serve this round, or return None with nothing changed (the stock round serves it)."""

        from mlx_lm.models.cache import KVCache

        from .attention_context import (
            attention_phase,
            exact_verify,
            model_forward_kind,
            row_stable_verify,
        )
        from .graphbank import VERIFY_SPEC_KIND_FULL_ATTN

        started = time.perf_counter()

        def decline(reason: str) -> None:
            self.reasons[reason] += 1
            return None

        is_lookup_copy = proposal_tokens is not None and len(proposal_tokens) > 0
        if is_lookup_copy and self.sampled:
            return decline("lookup_copy_sampled_delegated")
        eff_depth = (
            len(proposal_tokens)
            if is_lookup_copy
            else (self.depth if depth is None else max(1, int(depth)))
        )
        loop = self.dense_loop
        if loop is not None:
            from .fast_sampling import step_read_plan

            # A first-use check on another geometry can disable this read
            # during the request. Respect the same verdict on sealed replays.
            if step_read_plan(self.sampler) != self.read_plan:
                return decline("verify read disabled")
            if eff_depth != DEPTH or max_new_tokens_remaining is None or max_new_tokens_remaining < WIDTH:
                return decline("sampled_tail")
            eff_depth = loop.prepare()
        if eff_depth < 1 or eff_depth > MAX_ROUND_DEPTH:
            return decline(f"depth:{eff_depth}")
        eff_width = eff_depth + 1
        if max_new_tokens_remaining is not None and int(max_new_tokens_remaining) < 1:
            return decline("no_room_remaining")
        if eff_width != WIDTH or loop is not None:
            why_w = prove_commit(self.rt, width=eff_width)
            if why_w is not None:
                return decline(f"commit_proof_w{eff_width}:{why_w}")

        if not mtp_cache or len(mtp_cache) != 1 or type(mtp_cache[0]) is not KVCache:
            return decline("draft history container")
        entry = mtp_cache[0]
        if entry.keys is None or entry.values is None or not isinstance(entry.offset, int):
            return decline("draft history is empty")
        dtype, width_dim, heads, d = self.geometry
        if (hidden.shape != (1, 1, width_dim) or hidden.dtype != dtype or entry.keys.dtype != dtype
                or entry.keys.shape[:2] != (1, heads) or entry.keys.shape[3] != d):
            return decline("draft inputs")
        offset = int(entry.offset)
        live = offset + eff_width
        if loop is not None:
            from .graphbank import dense_attention_class

            if (entry.values.shape != entry.keys.shape or entry.values.dtype != dtype or offset < 0
                    or offset > entry.keys.shape[2] or self.head._prescatter_last is not None):
                return decline("draft history or pending read")
            if dense_attention_class(offset + 1) != dense_attention_class(live):
                return decline("draft attention boundary")

        eff_rope_delta = self.rope_delta if rope_delta is None else int(rope_delta)
        has_rope_delta = getattr(self.bank, "_rope_delta", None) is not None
        if has_rope_delta and eff_rope_delta is None:
            eff_rope_delta = int(getattr(self.bank, "_rope_delta_value", 0) or 0)

        if draft_rotary_offset is not None:
            eff_rotary = int(draft_rotary_offset) + (
                int(self.draft_rope_delta) if self.draft_rope_delta is not None else 0
            )
            has_rotary_input = True
        elif self.draft_rope_delta is not None:
            eff_rotary = offset + int(self.draft_rope_delta)
            has_rotary_input = True
        else:
            eff_rotary = offset
            has_rotary_input = False

        round_read_plan = None if is_lookup_copy else self.read_plan
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            row_stable_verify(exact),
            exact_verify(exact),
        ):
            routed = self._resolve_round_verify(cache, eff_width, read_plan=round_read_plan)
            if isinstance(routed, str):
                return decline(f"bank:{routed}")
            key, fn, leaves, bucket = routed
            del routed  # the leaves' only holders must be their cache entries and the inputs
            spec = list(self.bank._spec or [])
            n_leaves = sum(n for _i, _k, n in spec)
            paged = [hasattr(cache[idx], "num_blocks") for idx, kind, _n in spec if kind == VERIFY_SPEC_KIND_FULL_ATTN]
            # (The paged layout keys the program: its leaves have another shape.)
            banks: set[int] = set()
            position = 0
            for _idx, kind, n in spec:
                if kind == VERIFY_SPEC_KIND_FULL_ATTN:
                    banks.update((position, position + 1))
                position += n
            if loop is not None and (any(paged) or not self.bank._dense_view_rows):
                return decline("non-dense state layout")
            if not _reserve_draft_history(entry, live, dense=loop is not None):
                return decline("draft reserve memory")
            cap = int(entry.keys.shape[2])
            extent = self._extent(live, cap)
            offset_array = mx.array(offset, mx.int32)
            rotary_array = mx.array(eff_rotary, mx.int32)
            anchor = mx.array([[int(primary)]], mx.int32)
            binding = None
            if loop is not None:
                binding, why = loop.prove_draft(
                    self, entry, [hidden, anchor, entry.keys, entry.values, offset_array, rotary_array,
                                  mx.array([0.25] * eff_depth, mx.float32), self.plan.ids_mx], extent,
                )
                if why is not None:
                    return decline(f"draft qualification: {why}")
            elif not is_lookup_copy:
                why = self._class_proved([hidden, anchor, entry.keys, entry.values, offset_array, rotary_array], extent, 256)
                if why is not None:
                    return decline(f"draft attention class: {why}")
            eff_sampled = self.sampled and not is_lookup_copy
            identity = (
                self.bank._traced_graph_identity(key),
                cap,
                extent,
                tuple(paged),
                eff_sampled,
                (int(self.plan.top_k), float(self.plan.temperature), float(self.plan.top_p)) if eff_sampled else None,
                eff_depth,
                has_rotary_input,
                has_rope_delta,
                is_lookup_copy,
                binding,
            )
            family = ("round", self.hidden_variant, self.draft_variant, self.order, eff_sampled, eff_depth, is_lookup_copy)
            site = self.site
            quiet = site.quiet_start(int(committed_count), family)
            if not site.plan(identity, quiet=quiet, family=family):
                # No live program and not this geometry's turn to be recorded:
                # the stock round (with its own native verify) serves it.
                return decline(f"site:{site.last_decline}")
            program = self.programs.get(identity)
            if program is None:
                program = self.programs[identity] = self._function(
                    key,
                    spec,
                    fn,
                    extent,
                    paged,
                    depth=eff_depth,
                    has_rotary_input=has_rotary_input,
                    has_rope_delta=has_rope_delta,
                    is_lookup_copy=is_lookup_copy,
                )
            # What an undone round starts from again: every leaf the program
            # does not write in place (recurrent state, convolution tails and
            # offsets), held so none of them is written in place either.
            originals = {i: leaf for i, leaf in enumerate(leaves) if i not in banks}
            aux_inputs: list[Any] = []
            if has_rotary_input:
                aux_inputs.append(rotary_array)
            if has_rope_delta:
                aux_inputs.append(mx.array(int(eff_rope_delta or 0), dtype=mx.int32))
            if is_lookup_copy:
                aux_inputs.append(mx.array([[int(t) for t in proposal_tokens]], dtype=mx.int32))
            if eff_sampled:
                # The stock round's draws, taken now from the request's own
                # generator; it is set back to exactly the draws the round used.
                state = rng.bit_generator.state
                if loop is None:
                    drawn = rng.random(2 * eff_depth + 1)
                else:
                    # The stock sampled chain reserves all three proposals
                    # before its EV decision, even on a two-proposal round.
                    burst_limit = min(8, max(1, burst_limit))
                    draws = rng.random(7 * burst_limit).tolist()
                    drawn = draws[:eff_depth] + draws[DEPTH:DEPTH + eff_width]
                uniform_inputs = [mx.array(drawn, dtype=mx.float32)]
            else:
                state, drawn, uniform_inputs = None, None, []
            inputs = [hidden, anchor, entry.keys, entry.values, offset_array, *aux_inputs, *uniform_inputs, *leaves]
            del leaves
            # Law 5: the first-use check runs on the key and value banks in
            # place (the rows this round writes, as the verify site and the
            # draft step do), and any private copy it still needs is admitted
            # against the memory guard; without room the MLX round serves.
            windows = _windows(spec, paged, first_leaf=len(inputs) - n_leaves, width=eff_width)
            live_run = None
            if loop is not None:
                # A following round uses this program only within the same
                # attention class, physical grant and committed history.
                room = min(extent - offset, max_new_tokens_remaining,
                           *(cache[i].attention_rows - cache[i].size()
                             for i, kind, _ in spec if kind == VERIFY_SPEC_KIND_FULL_ATTN))
                if room < eff_width:
                    rng.bit_generator.state = state
                    return decline("dense replay boundary")
                live_run = loop.runner(draws, len(inputs) - n_leaves, has_rotary_input, room, burst_limit, windows)
            ticket = site.begin(identity, inputs, planned=True, extra_refs=1, quiet=quiet,
                                admit=_room, windows=windows, live_run=live_run)
            if ticket.native and loop is not None and not loop.records:
                # A rejected first replay may have moved K/V to new buffers.
                # Restore the original offsets and recurrent state without
                # undoing a bank count: no round was published.
                if ticket.outputs:
                    entry.keys, entry.values = ticket.outputs[5:7]
                    self._undo(cache, ticket.outputs[7:7 + n_leaves], originals, None)
                ticket.finish([])
                rng.bit_generator.state = state
                self.stats["undone"] += 1
                return decline("native decision rollback")
            try:
                outputs = ticket.outputs if ticket.native else program(*inputs)
            except _NoRead as exc:
                # Only a graph was built: nothing ran and nothing was rebound.
                ticket.abandon("no_step_read", str(exc))
                if state is not None:
                    rng.bit_generator.state = state
                return decline("the verify step made no read")
            except Exception as exc:
                if ticket.native:
                    raise
                # Building the MLX graph failed: nothing was evaluated and no
                # container was rebound (a check's replay wrote only rows past
                # the committed length, as an undone round leaves them), so
                # the stock round serves it.
                ticket.abandon(f"exception:{type(exc).__name__}", repr(exc)[:200])
                if state is not None:
                    rng.bit_generator.state = state
                return decline(f"build:{type(exc).__name__}")
            committed = outputs[7:7 + n_leaves]
            # Commit first: every container holds the round's outputs before
            # anything is evaluated, so the inputs' last holder is the graph
            # and MLX writes the banks in place.
            entry.keys, entry.values = outputs[5], outputs[6]
            self.bank.round_commit(cache, committed, bucket)
            del inputs
            mx.eval(outputs)
            ticket.finish(outputs)
        native = ticket.native
        if loop is not None and native:
            drafts, accepted, anchor_next = loop.records[-1][:3]
            rng.bit_generator.state = state
        else:
            drafts = [int(t) for t in outputs[0].reshape(-1).tolist()]
            accepted = int(outputs[1].item())
            anchor_next = int(outputs[2].item())
        if eff_sampled and not (loop is not None and native):
            rest = outputs[7 + n_leaves:]
            supports = [tuple(rest[3 * j:3 * j + 3]) for j in range(eff_depth)]
            target = tuple(rest[3 * eff_depth:])
            try:
                agreed = confirm(self.plan, self.sampler, self.read_plan, outputs[4], supports, target,
                                 drafts, accepted, anchor_next, drawn)
                if agreed and loop is not None:
                    why, record = loop.native.check(outputs, draws, eff_depth)
                    if why:
                        loop.exits[why] += 1
                        agreed = False
                    else:
                        loop.checks["confirmed_read"] = True
                        loop.records = [record]
            except (ValueError, ArithmeticError, IndexError) as exc:
                # The host law could not run on these reads (the stock round
                # will meet the same and answer the way it always has).
                self.reasons[f"confirm:{type(exc).__name__}"] += 1
                agreed = False
            rng.bit_generator.state = state
            if not agreed:
                # A draw the host's float64 arithmetic makes otherwise: the
                # stock round serves it from the same uniforms.
                self._undo(cache, committed, originals, bucket)
                self.stats["unconfirmed"] += 1
                self.seconds += time.perf_counter() - started
                return decline("host draw differs")
        if loop is None and self._must_undo(drafts, accepted, stop):
            # The stock round ends the answer at that token with its own
            # bookkeeping: put back what this round wrote and let it serve.
            self._undo(cache, committed, originals, bucket)
            self.stats["undone"] += 1
            self.seconds += time.perf_counter() - started
            return decline("accepted stop token")
        if max_new_tokens_remaining is not None and accepted > int(max_new_tokens_remaining):
            # Tail round accepted more drafts than remain before max_tokens: undo
            # cleanly so cache/committed_offset never overshoots max_tokens.
            self._undo(cache, committed, originals, bucket)
            self.stats["undone"] += 1
            self.seconds += time.perf_counter() - started
            return decline("max_tokens_tail_overshoot")
        rounds, consumed = 1, 1 + accepted
        if loop is not None:
            rounds = len(loop.records)
            consumed = sum(r[1] + 1 for r in loop.records)
            rng.random(sum(DEPTH + r[1] + 1 + (r[1] < eff_depth) for r in loop.records))
            if rounds > 1:
                self.bank.count_rounds(bucket, rounds - 1)
        elif eff_sampled:
            rng.random(uniforms_used(accepted, depth=eff_depth))
        # Handle max_tokens tail clamping & omit_bonus cleanly without overshooting:
        bonus_omitted = False
        if accepted == eff_depth and self.omit_bonus:
            anchor_next = None
            bonus_omitted = True
        elif max_new_tokens_remaining is not None and accepted >= int(max_new_tokens_remaining):
            # Accepted drafts filled the remaining max_tokens budget: do not emit bonus!
            anchor_next = None
            bonus_omitted = True
        entry.offset = offset + consumed
        self.stats["rounds"] += rounds
        self.stats["native" if native else "mlx"] += rounds
        if is_lookup_copy:
            self.stats["lookup_copy_rounds"] += 1
        if has_rope_delta:
            self.stats["rope_delta_rounds"] += rounds
        mlx_reason = None
        if not native:
            mlx_reason = str(ticket.reason or ticket.kind)
            self.reasons[f"mlx:{mlx_reason}"] += 1
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        row = outputs[4][:, accepted, :] if eff_sampled else outputs[4].reshape(1, -1)
        return dict(
            drafts=drafts,
            accepted=accepted,
            anchor=anchor_next,
            bonus_omitted=bonus_omitted,
            hidden=outputs[3],
            logits=row,
            native=native,
            mlx_reason=mlx_reason,
            seconds=elapsed,
            lookup_copy=is_lookup_copy,
            rope_delta=eff_rope_delta if has_rope_delta else None,
        )

    @staticmethod
    def _must_undo(drafts: list[int], accepted: int, stop: Any) -> bool:
        """A kept draft that ends the answer: the stock round has its own bookkeeping for it."""

        return any(stop(t) for t in drafts[:accepted])

    def _undo(self, cache, committed, originals, bucket) -> None:
        """Back to the state the round started from.

        Every row the round wrote into a key or value bank (the verify's rows
        at each attention layer's offset, the draft's at the history offset)
        lies at or past the committed length, which masks keep out of every
        read and the next write replaces; the banks stay as they are. The
        offsets, convolution tails and recurrent states were held, so none of
        them was written in place: they go back as they were. The draft
        history's offset is the host's and has not moved.
        """

        restored = [originals.get(i, leaf) for i, leaf in enumerate(committed)]
        self.bank.round_restore(cache, restored, bucket)

    def report(self) -> dict:
        try:
            native = self.site.report(since=self._site_base)
        except Exception as exc:  # a report never fails the request
            native = {"error": f"{type(exc).__name__}: {exc}"}
        rounds = int(self.stats["rounds"])
        native_count = int(self.stats["native"])
        return dict(
            rounds=rounds,
            native=native_count,
            mlx=int(self.stats["mlx"]),
            native_round_pct=round(100.0 * native_count / rounds, 2) if rounds else 0.0,
            top_decline_reason=(self.reasons.most_common(1)[0][0] if self.reasons else None),
            undone=int(self.stats["undone"]),
            unconfirmed=int(self.stats["unconfirmed"]),
            lookup_copy_rounds=int(self.stats["lookup_copy_rounds"]),
            rope_delta_rounds=int(self.stats["rope_delta_rounds"]),
            coarse_to_fine_unwrapped=bool(self.coarse_to_fine),
            sampled=self.sampled,
            seconds=round(self.seconds, 4),
            ms_per_round=round(1000.0 * self.seconds / rounds, 3) if rounds else None,
            declined=dict(self.reasons),
            programs=len(self.programs),
            classes={str(k): v for k, v in self.classes.items()},
            native_engine=native,
            **({"dense_loop": self.dense_loop.report()} if self.dense_loop is not None else {}),
        )
