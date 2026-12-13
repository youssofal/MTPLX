"""Target and speculative state share the conversation cache and live on the generation stream."""

from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
import json
import logging
from pathlib import Path
import re
import shlex
import sys

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, RotatingKVCache

from mtplx.engine import buffer_limits as _buffer_limits
from mtplx.engine import runtime as _engine_runtime
from mtplx.memory_plan import effective_attention_kv_copy_bytes_per_token
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime, _load_tokenizer_resilient

from . import expert_fusion
from .draft import Drafter
from .fast import engine_site
from .fast import prompt_flash
from .fast import prompt_route
from .fast import proofs
from .fast import round as fast_round
from .fast import round_program
from .fast import shared_round
from .fast import draft as fast_draft
from .fast.decoder import (DECLINED, DepthTableCheck, FastDecoder, FastPending, fast_enabled,
                           round_commit_enabled, round_costs, stage_spec)
from .fast.state import MAX_PANEL
from .fast.step import wide_rows_exact
from .cache import (
    _PROMPT_ROWS,
    rollback_batch_conv_tape,
    rollback_batch_kv_cache,
    settle_bank_steps,
    size_global_banks,
)
from .layout import cache_footprint
from .model import load_target, load_vision_weights
from .vision import VisionTower


_dflash2_prefill_observer: ContextVar = ContextVar(
    "inkling_dflash2_prefill_observer", default=None
)
_dflash2_prefill_total_tokens: ContextVar = ContextVar(
    "inkling_dflash2_prefill_total_tokens", default=None
)


@contextmanager
def observe_dflash2_prefill(ctx, total_tokens: int | None = None):
    """Stream chunked prefill target taps into a DFlash2 ``ContextKv`` in O(1) memory.

    When ``total_tokens`` (or ``ctx.prefill_target_len``, or the enclosing ``prompt_rows``
    context) is known, prefill chunks strictly preceding ``total_tokens - ctx.window`` are
    skipped with zero K/V projections because the rotating ring would overwrite them before
    decode starts.
    """
    tok_ctx = _dflash2_prefill_observer.set(ctx)
    tok_len = _dflash2_prefill_total_tokens.set(
        int(total_tokens) if total_tokens is not None else None
    )
    try:
        yield ctx
    finally:
        _dflash2_prefill_total_tokens.reset(tok_len)
        _dflash2_prefill_observer.reset(tok_ctx)


def _dflash2_keep_from(obs, total_tokens: int | None = None) -> int | None:
    """Earliest absolute token position that survives in ``obs`` at the end of prefill."""
    if obs is None:
        return None
    target_total = total_tokens
    if target_total is None:
        target_total = _dflash2_prefill_total_tokens.get()
    if target_total is None:
        target_total = getattr(obs, "prefill_target_len", None)
    if target_total is None:
        target_total = _PROMPT_ROWS.get()
    if target_total is None:
        return None
    total_int = int(target_total)
    if total_int <= 0:
        return None
    return max(0, total_int - int(obs.window))


def _advance_dflash2_skipped_chunk(obs, chunk_end: int) -> None:
    """Advance ``obs`` past a prefill chunk that lies completely before ``keep_from``."""
    end_pos = int(chunk_end)
    if obs.stored > 0:
        obs.reset()
    if end_pos > obs.logical_len:
        obs.advance_empty(end_pos)


def _feed_dflash2_observer(
    dflash2,
    obs,
    features,
    pre_offset: int,
    *,
    total_tokens: int | None = None,
) -> None:
    if obs is None or dflash2 is None or not features:
        return
    chunk_rows = int(features[0].shape[1])
    if chunk_rows <= 0:
        return
    pre = int(pre_offset)
    if pre == 0 and obs.logical_len:
        # A near restore may have lacked boundary logits. A cold retry owns no old rows.
        obs.reset()
    keep_from = _dflash2_keep_from(obs, total_tokens=total_tokens)
    if keep_from is not None:
        chunk_end = pre + chunk_rows
        if chunk_end <= keep_from:
            # Entire chunk will be overwritten in the rotating ring before decode starts.
            _advance_dflash2_skipped_chunk(obs, chunk_end)
            return
        if pre < keep_from < chunk_end:
            # Slice only the surviving tail [keep_from - pre :] and project zero dropped rows.
            drop = keep_from - pre
            sliced = [feat[:, drop:, :] for feat in features]
            if obs.stored > 0:
                obs.reset()
            if keep_from > obs.logical_len:
                obs.advance_empty(keep_from)
            if obs.logical_len == keep_from:
                dflash2.observe_committed(
                    sliced, obs, first_pos=keep_from, record_undo=False
                )
            return

    if obs.stored == 0 and pre > obs.logical_len:
        expected_start = keep_from if keep_from is not None else obs.logical_len
        if pre > expected_start:
            obs.missing_window_rows = int(getattr(obs, "missing_window_rows", 0)) + (
                pre - expected_start
            )
        obs.advance_empty(pre)
    if obs.logical_len == pre:
        dflash2.observe_committed(features, obs, first_pos=pre, record_undo=False)


def make_weights_resident(model, drafter):
    """Read the target's and the drafter's weights into memory now, at load.

    The loader maps the pack lazily, so without this the first forward after the server reports
    ready (its own warm-up request) read some 15 GB of weights, and the memory guard counted that
    load as the request's growth (``prefill_grew_past_price`` on every start). The vision tower
    stays lazy: a text-only session never reads it."""
    mx.eval(model.parameters(), drafter.parameters() if drafter is not None else {})


def wide_copy_widths(model):
    """Warmed 8-row-aligned wide copy verify widths for packs supporting wide panels."""
    if not wide_rows_exact(model, stage_spec()):
        return ()
    from mtplx import context_copy

    limit = min(MAX_PANEL, context_copy.context_copy_block_k() + 1)
    snapped = (limit // engine_site.MAX_WARM_WIDTH) * engine_site.MAX_WARM_WIDTH
    if snapped <= engine_site.MAX_WARM_WIDTH:
        return ()
    return tuple(range(engine_site.MAX_WARM_WIDTH * 2, snapped + 1, engine_site.MAX_WARM_WIDTH))


def widest_panel(model):
    """The widest verify panel the fast step will be asked for: aligned to warmed 8-row tiles where
    wide panels are exact on this pack; else warm-up's widest."""
    widths = wide_copy_widths(model)
    return widths[-1] if widths else engine_site.MAX_WARM_WIDTH


#: What a conversation past the first 4,096-row capacity step adds to the engine's pool beyond the
#: programs the load records (its warm-up state is inside the first step): through `mtplx serve` on Bare
#: Speed under a simulated 24 GB budget (21 November, `m1-new-a`), 322 MB at ready with the widest panel
#: recorded, 410 MB after the first 4K read, 413 MB after a 20K one.
POOL_PAST_FIRST_STEP_BYTES = 96 << 20


def engine_pool_price(measured, widest, *, widest_recorded=False):
    """The engine pool a request is priced at. One pool serves every program's temporaries and
    grows to the widest program served. When the load recorded the widest panel's program
    (``widest_recorded``), the pool it measured holds every width's temporaries inside the first
    capacity step: priced as measured plus what a longer conversation adds
    (``POOL_PAST_FIRST_STEP_BYTES``). Otherwise warm-up's widest is ``MAX_WARM_WIDTH`` rows and a
    copy round records up to ``widest`` later, so the pool is priced at the widest panel, scaled by
    rows from the measured one (on the native pack 81 MB after warm-up and 231 MB once a 25-row
    copy round recorded; on Bare Speed 248 and 403 MB, where the scaling priced 775)."""
    measured = int(measured or 0)
    if widest_recorded:
        return measured + POOL_PAST_FIRST_STEP_BYTES if measured else 0
    return measured * max(int(widest), engine_site.MAX_WARM_WIDTH) // engine_site.MAX_WARM_WIDTH


def _inkling_drafter_install_command(path: Path) -> str:
    target = str(path)
    try:
        from mtplx.hf_loader import read_source_marker

        marker = read_source_marker(path)
        repo_id = (marker or {}).get("repo_id")
        if isinstance(repo_id, str) and "/" in repo_id:
            target = repo_id.strip()
    except Exception:
        pass
    return f"mtplx models --install-drafter {shlex.quote(target)}"


def _maybe_attach_inkling_dflash2(
    path: Path,
    text_config: dict,
    *,
    target_unembed,
    compute_mode: str | None = None,
    speculation_mode: str | None = None,
    nax: bool = False,
    allow_hf_cache: bool = True,
    cache_roots=None,
    attach_fn=None,
) -> tuple[object | None, dict]:
    """Gate optional Inkling DFlash2 discovery on resolved mode and weight integrity.

    Default lossless launches stay on bundled DSpark without importing, allocating,
    or warming DFlash2. When explicitly requested (S-Mode, ``--speculation
    block-drafter``, or ``MTPLX_INKLING_DFLASH2=1``), verifies a non-zero
    ``.safetensors`` weight shard exists before constructing ``DFlash2Drafter``;
    any missing/config-only/invalid directory logs a loud structured warning with
    the exact delta install command and falls back cleanly to bundled DSpark.
    """
    from .dflash2.config import (
        dflash2_dir_has_weights,
        dflash2_load_requested,
        resolve_dflash2_dir,
    )

    requested, trigger = dflash2_load_requested(
        compute_mode=compute_mode,
        speculation_mode=speculation_mode,
    )
    if not requested:
        return None, {
            "enabled": False,
            "requested": False,
            "selected_drafter": "dspark",
            "reason": trigger,
            "install_command": None,
        }

    install_cmd = _inkling_drafter_install_command(path)
    try:
        sidecar_dir = resolve_dflash2_dir(
            path, allow_hf_cache=False, require_weights=True
        )
        from_hf_cache = False
        if sidecar_dir is None and allow_hf_cache:
            sidecar_dir = resolve_dflash2_dir(
                None,
                allow_hf_cache=True,
                cache_roots=cache_roots,
                require_weights=True,
            )
            from_hf_cache = sidecar_dir is not None
        if sidecar_dir is None:
            # No complete directory exists; probe without require_weights solely
            # so a config-only sidecar emits the specific drafter_missing_weights
            # diagnostic without ever shadowing a complete HF cache snapshot.
            incomplete_dir = resolve_dflash2_dir(
                path, allow_hf_cache=False, require_weights=False
            )
            if incomplete_dir is None and allow_hf_cache:
                incomplete_dir = resolve_dflash2_dir(
                    None,
                    allow_hf_cache=True,
                    cache_roots=cache_roots,
                    require_weights=False,
                )
                from_hf_cache = incomplete_dir is not None
            sidecar_dir = incomplete_dir
    except (FileNotFoundError, ValueError, OSError) as exc:
        warning = (
            f"[mtplx] WARNING: inkling: optional DFlash2 drafter requested ({trigger}) "
            f"but sidecar path is invalid ({exc}); falling back to bundled DSpark. "
            f"Install with: {install_cmd}"
        )
        print(warning, file=sys.stderr, flush=True)
        return None, {
            "enabled": False,
            "requested": True,
            "selected_drafter": "dspark",
            "reason": "drafter_invalid_path",
            "trigger": trigger,
            "detail": str(exc),
            "install_command": install_cmd,
        }

    lossless_auto = trigger == "lossless_default_dflash2"
    if sidecar_dir is None:
        if lossless_auto:
            logging.getLogger(__name__).info(
                "[mtplx] inkling: optional DFlash2 drafter not installed for %s; "
                "using bundled DSpark (install with: %s)",
                path,
                install_cmd,
            )
        else:
            warning = (
                f"[mtplx] WARNING: inkling: optional DFlash2 drafter requested ({trigger}) "
                f"but not installed for {path}; falling back to bundled DSpark. "
                f"Install with: {install_cmd}"
            )
            print(warning, file=sys.stderr, flush=True)
        return None, {
            "enabled": False,
            "requested": not lossless_auto,
            "selected_drafter": "dspark",
            "reason": "drafter_not_found",
            "trigger": trigger,
            "install_command": install_cmd,
        }

    if not dflash2_dir_has_weights(sidecar_dir):
        if lossless_auto:
            logging.getLogger(__name__).info(
                "[mtplx] inkling: DFlash2 directory %s is missing .safetensors weights; "
                "using bundled DSpark (install with: %s)",
                sidecar_dir,
                install_cmd,
            )
        else:
            warning = (
                f"[mtplx] WARNING: inkling: DFlash2 directory {sidecar_dir} is missing "
                f".safetensors weight files (config-only/incomplete); falling back to "
                f"bundled DSpark. Install with: {install_cmd}"
            )
            print(warning, file=sys.stderr, flush=True)
        return None, {
            "enabled": False,
            "requested": not lossless_auto,
            "selected_drafter": "dspark",
            "reason": "drafter_missing_weights",
            "trigger": trigger,
            "source_dir": str(sidecar_dir),
            "from_hf_cache": from_hf_cache,
            "install_command": install_cmd,
        }

    try:
        if attach_fn is not None:
            bridge = attach_fn(
                text_config,
                path,
                explicit_path=sidecar_dir,
                allow_hf_cache=False,
                target_unembed=target_unembed,
                nax=nax,
            )
        else:
            from .dflash2 import DFlash2Bridge

            bridge = DFlash2Bridge.attach_from_dir(
                text_config,
                path,
                explicit_path=sidecar_dir,
                allow_hf_cache=False,
                target_unembed=target_unembed,
                nax=nax,
            )
    except (FileNotFoundError, ValueError, KeyError, OSError, RuntimeError) as exc:
        warning = (
            f"[mtplx] WARNING: inkling: failed to load optional DFlash2 drafter from "
            f"{sidecar_dir} ({type(exc).__name__}: {exc}); falling back to bundled DSpark. "
            f"Install/repair with: {install_cmd}"
        )
        print(warning, file=sys.stderr, flush=True)
        try:
            from .attention import _note_route

            _note_route("dflash2.fallback.drafter_load_failed")
        except Exception:
            pass
        return None, {
            "enabled": False,
            "requested": True,
            "selected_drafter": "dspark",
            "reason": "drafter_load_failed",
            "trigger": trigger,
            "source_dir": str(sidecar_dir),
            "from_hf_cache": from_hf_cache,
            "detail": f"{type(exc).__name__}: {exc}",
            "install_command": install_cmd,
        }

    if bridge is None:
        try:
            from .attention import _note_route

            _note_route("dflash2.fallback.drafter_not_attached")
        except Exception:
            pass
        return None, {
            "enabled": False,
            "requested": True,
            "selected_drafter": "dspark",
            "reason": "drafter_not_attached",
            "trigger": trigger,
            "source_dir": str(sidecar_dir),
            "from_hf_cache": from_hf_cache,
            "install_command": install_cmd,
        }

    drafter_obj = getattr(bridge, "drafter", None)
    proj_bits = getattr(drafter_obj, "quant_bits", None)
    head_obj = getattr(drafter_obj, "draft_unembed", None) or target_unembed
    head_bits = getattr(head_obj, "bits", "fp16/bf16")
    print(
        f"[mtplx] inkling: DFlash2 drafter active ({trigger}, proj=Q{proj_bits or 'fp'}, "
        f"head={head_bits}b, source={sidecar_dir})",
        flush=True,
    )
    return bridge, {
        "enabled": True,
        "requested": True,
        "selected_drafter": "dflash2",
        "reason": trigger,
        "quant_bits": proj_bits,
        "head_bits": head_bits,
        "source_dir": str(sidecar_dir),
        "from_hf_cache": from_hf_cache,
        "install_command": None,
    }


def _calibrated_v2_layout(path: Path, config: dict) -> tuple[int, int] | None:
    """load_target already checked rotation, affine groups, expert modes and manifest agreement."""
    from .hadamard import KEY, V2_LAYOUTS

    fit = config.get("mtplx_inkling_calibration")
    if KEY not in config or not isinstance(fit, dict) or fit.get("version") != 1:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", str(fit.get("moments_sha256", ""))):
        return None
    # Earlier experimental fits can share the converter's moments and geometry.
    pack = json.loads((path / "mtplx-pack.json").read_text())
    if "calibrated_affine_sha256" in pack or "calibrated_experts_sha256" in pack or pack.get("precision_variant"):
        return None
    return V2_LAYOUTS.get(pack["recipe"])


class InklingRuntime(MTPLXRuntime):
    backend_id = "inkling2_loop"
    #: The one-copy conversation store banks this runtime's prompts and answers as leases on the
    #: live cache with a recurrent anchor (``mtplx.one_copy.one_copy_store``; ``WindowCache``).
    one_copy_store = True
    session_restore_uses_bank_boundary = True

    def __init__(
        self,
        path: Path,
        *,
        mtp: bool,
        contract=None,
        compute_mode: str | None = None,
        speculation_mode: str | None = None,
    ):
        model, vision, config = load_target(path)
        self.calibrated_v2_layout = _calibrated_v2_layout(path, config)
        prompt_flash.set_model_dtype(model.embed_tokens.weight.dtype)   # the type the width rule's proof checks
        # M1 to M4: the plain form's first-use proofs, here before ready; the width rule only reads their verdicts.
        self.prompt_flash_proof = prompt_flash.prove_at_load()
        # One proof cache for this pack: the vocabulary panel, the sorted expert read and
        # expert fusion all record through the cache the model's resolver owns.
        kernel_proofs = model.proof_pack(str(mx.default_device()))[0]
        expert_fusion.bind(model, kernel_proofs)
        tokenizer = _load_tokenizer_resilient(path, config)
        tokenizer.inkling_protocol = True
        super().__init__(model, tokenizer, path, mtp, contract or MTPContract(), kernel_proofs=kernel_proofs)
        self.vision_tower = VisionTower(config["vision_config"], vision)
        self.drafter = Drafter(path, config["mtp_config"], model) if mtp else None
        self.dflash2 = None
        self.dflash2_bytes = 0
        self.dflash2_verifier = None
        self.dflash2_status: dict = {
            "enabled": False,
            "requested": False,
            "selected_drafter": "dspark" if mtp else "none",
            "reason": "mtp_disabled" if not mtp else "lossless_default",
            "install_command": None,
        }
        if mtp:
            from .dflash2.config import dflash2_load_requested

            want_dflash2, _trigger = dflash2_load_requested(
                compute_mode=compute_mode,
                speculation_mode=speculation_mode,
            )
            nax = False
            if want_dflash2:
                from mtplx.nax_detect import nax_available

                nax = bool(
                    mx.default_device() == mx.gpu
                    and mx.metal.is_available()
                    and nax_available()
                )
            self.dflash2, self.dflash2_status = _maybe_attach_inkling_dflash2(
                path,
                config["text_config"],
                target_unembed=model.unembed,
                compute_mode=compute_mode,
                speculation_mode=speculation_mode,
                nax=nax,
            )
            if self.dflash2 is not None:
                from .dflash2 import FastTreeVerifier
                from .dflash2.history import producer_identity

                self.dflash2.history_identity = producer_identity(self)
                self.dflash2_bytes = int(self.dflash2.drafter.nbytes)
                self.dflash2_verifier = FastTreeVerifier(self)
        self.trunk_entries = len(model.visit_order) * 2
        self.target_footprint = cache_footprint(config["text_config"])
        self.draft_footprint = (
            cache_footprint(config["mtp_config"], draft=True) if mtp else None
        )
        make_weights_resident(model, self.drafter)
        if self.dflash2 is not None:
            mx.eval(self.dflash2.drafter.parameters())
        # Verify panels, commits and one-token forwards go through the fast step first.
        self.fast = FastDecoder(self)
        # Enable phase-scoped command-buffer size limit lifting for Inkling decode/verify/commit
        # while strictly keeping MLX's default limit during prefill (buffer_limits restores before
        # prefill chunk eval and does not lift on prefill exit).
        _buffer_limits.enable("inkling")
        # Before the server reports ready: build the round's kernels, then record and check
        # the step's program for widths 1 to 8 on a synthetic state (no request touched), so
        # the first request neither compiles nor records.
        self.engine_warm, self.engine_pool_bytes = {"skipped": "fast path off"}, 0
        self.round_warm = {"skipped": "fast path off"}
        self.dflash2_warm = {"skipped": "fast path off"}
        # The depth controller's round costs on this Mac and pack (None: RC6's table).
        self.round_cost_ms, self.round_cost_detail = None, "fast path off"
        if fast_enabled() and mx.default_device() == mx.gpu and mx.metal.is_available():
            # The round's kernels serve speculative rounds only: warm them where they run.
            if self.drafter is not None:
                fast_round.warm(wide=fast_round.wide_decision_enabled())
            self.engine_warm = engine_site.warm(self)
            # The copy lane's widest panel too, where wide panels are exact: its program holds the
            # pool's largest temporaries inside the first capacity step, so the pool read below is
            # priced as measured plus what a longer conversation adds (``engine_pool_price``), not
            # scaled from warm-up's widest.
            wide_widths = wide_copy_widths(model)
            widest = wide_widths[-1] if wide_widths else engine_site.MAX_WARM_WIDTH
            if wide_widths:
                wide = engine_site.warm(self, widths=wide_widths)
                self.engine_warm.setdefault("widths", {}).update(wide.get("widths") or {})
                self.engine_warm["widest_seconds"] = wide.get("seconds")
            # Warm every sampled DSpark depth for the cost table. With a block
            # drafter attached, only the endpoints of the two additional sampler
            # modes warm here. The pool is measured after all widest programs.
            self.round_warm = (round_program.warm(self, commit=round_commit_enabled())
                               if self.drafter is not None else {"skipped": "no drafter"})
            # Pre-warm DFlash2 native tree-verify replay buckets and self-calibrate AdaptiveTreeBudget
            # with real measured replay latencies before ready (never blocks model load on failure).
            if self.dflash2 is not None:
                try:
                    from .dflash2 import fast_verify

                    warm_widths = (4, 8, 12, 16) if self.dflash2.budget.nax else (4, 8)
                    self.dflash2_warm = fast_verify.warm(self, widths=warm_widths)
                    verify_ms = self.dflash2_warm.get("verify_ms") or {}
                    if verify_ms:
                        self.dflash2.budget.calibrate_from_buckets(verify_ms)
                except Exception as exc:  # noqa: BLE001 - a warm/calibration pass must not stop the load
                    self.dflash2_warm = {"error": f"{type(exc).__name__}: {exc}"}
                    print(f"[mtplx] inkling: dflash2 warm failed: {type(exc).__name__}: {exc}", flush=True)
            else:
                self.dflash2_warm = {"skipped": "no dflash2"}
            # The executor's pool after warm-up (one pool serves every width's temporaries).
            executor = engine_site.health().get("executor") or {}
            self.engine_pool_bytes = int(executor.get("pool_bytes") or 0)
            widest_live = bool(((self.engine_warm.get("widths") or {}).get(widest) or {}).get("live"))
            self.engine_pool_bound = engine_pool_price(self.engine_pool_bytes, widest,
                                                       widest_recorded=widest_live)
            # The shared round's passed first-use proofs from earlier launches with this identity (pack, Mac,
            # macOS build, this build, switches): read now, so the first round with company proves only what
            # no earlier launch did (``fast.proofs``; MTPLX_INKLING_PROOF_BOOK=0 keeps them in memory). With the
            # round off the load reads nothing; the book opens on first use if it is turned on.
            self.shared_proofs = proofs.open_for(self) if shared_round.enabled() else None
            if self.drafter is not None:
                try:
                    self.round_cost_ms, self.round_cost_detail = round_costs(self)
                except Exception as exc:  # noqa: BLE001 - a timing pass must not stop the load
                    # Said, not hidden: /health and every auto-depth request carry the reason,
                    # and the controller prices rounds with RC6's table meanwhile.
                    self.round_cost_ms = None
                    self.round_cost_detail = f"round cost timing failed: {type(exc).__name__}: {exc}"
                    print(f"[mtplx] inkling: {self.round_cost_detail}", flush=True)
                # Compile the extra sampling pipelines after calibration. They need no
                # model forward and do not participate in the native width measurements.
                from .fast import nucleus

                nucleus.warm(self.model.embed_tokens.weight.dtype)
            # Reclaim startup/calibration temporaries before ready so decode scratch does not
            # stay pinned ahead of the first prompt, and arm phase-based command-buffer limits.
            try:
                _engine_runtime.release_idle_temporaries()
            except Exception:
                pass
            try:
                mx.clear_cache()
            except Exception:
                pass
            try:
                _buffer_limits.enable("inkling")
            except Exception:
                pass
        # The table against the rounds it prices, whatever made it (DepthTableCheck).
        self.depth_table_check = DepthTableCheck(self.round_cost_ms or fast_draft.RC6_COST_MS_2K)
        # What the load leaves resident beside the weights and the engine's pool (the float32
        # router and controller copies, the kernels' tables), measured once everything is built,
        # and what the server's warm-up forwards add after it (WARMUP_ARRAYS_BYTES).
        self.load_extra_bytes = self.measure_load_extra_bytes() + self.WARMUP_ARRAYS_BYTES

    #: Arrays the server's own warm-up forwards build and keep beside the weights after the load measured
    #: its own: through `mtplx serve` on Bare Speed (21 November, `m1-new-a`), MLX active at ready with the
    #: bank empty was 148 MB above the resident weights, the pool and the load's 33 MB, and stayed there
    #: through requests from 4K to 20K. Priced with the load's arrays until the load builds them itself.
    WARMUP_ARRAYS_BYTES = 160 << 20

    def note_metal_memory_limit(self, limit):
        """The server's Metal memory limit, stamped after the load: the room line of the routes that weigh
        their extra memory (``head.room_line``), so a 24 to 36 GB Mac's reads use the limit the engine is held
        to rather than the GPU's recommended working set below it."""
        from .head import set_engine_limit

        set_engine_limit(limit)

    def idle_temporaries_bytes(self):
        """Bytes currently held in the native engine's idle temporary buffer pool."""
        return int(_engine_runtime.idle_temporaries_bytes())

    def release_idle_temporaries(self):
        """Release idle temporary scratch buffers held by the native engine back to MLX."""
        return int(_engine_runtime.release_idle_temporaries())

    def idle_vision_bytes(self):
        """What ``release_idle_vision`` would give back now: the tower's bytes once an image has run, else 0."""
        tower = self.vision_tower
        return int(tower.nbytes) if tower.resident else 0

    def release_idle_vision(self):
        """Give back the vision tower's memory: the memory guard's last step before refusing a request (the
        admission's, and the per-chunk check's before it stops a read). The request's own images are already
        encoded by then. A new tower mapped from the pack replaces this one whole, so an encode running beside
        it finishes on the tower it started with, and the next new image reads the same weights from the pack
        (0.59 GiB on Bare Speed). Returns the bytes let go, 0 when the tower held none. On a simulated 24 GB
        Mac with 4.5 GiB of other apps, a cold 24K text prompt after an image turn was refused 0.20 GiB short
        while the tower sat idle (`x1-fix-24gb-turns2`)."""
        held = self.idle_vision_bytes()
        if held <= 0:
            return 0
        tower = self.vision_tower
        self.vision_tower = VisionTower(tower.cfg, load_vision_weights(self.model_path))
        self.vision_tower_releases = int(getattr(self, "vision_tower_releases", 0)) + 1
        return held

    def measure_load_extra_bytes(self):
        """MLX's active memory now, less the target's and the drafter's weights and the engine's
        pool: the arrays the load built beside them. The memory plan prices them with the pool
        (``fast_fixed_bytes``); the admission does not, MLX's active memory already holds them."""
        import gc

        from mlx.utils import tree_flatten

        gc.collect()
        seen, weights = set(), 0
        dflash2 = getattr(self, "dflash2", None)
        modules = (
            self.model,
            self.drafter,
            dflash2.drafter if dflash2 is not None else None,
        )
        for module in modules:
            if module is None:
                continue
            for _name, value in tree_flatten(module.parameters()):
                if isinstance(value, mx.array) and id(value) not in seen:
                    seen.add(id(value))
                    weights += int(value.nbytes)
        return max(0, int(mx.get_active_memory()) - weights - int(self.engine_pool_bytes or 0))

    def resident_kv_bytes_per_token(self):
        return self.target_footprint.full_bytes_per_token

    def prefill_kv_bytes_per_token(self):
        return self.resident_kv_bytes_per_token()

    def attention_kv_copy_bytes_per_token(self, *, prompt_tokens=None):
        # Stock attention appends a sink slot by copying chronological K and V
        # (one global visit's two BF16 arrays grow with attended history).
        # When zero-copy prompt_flash AND fast decode attention ("bc") are both
        # active, neither prefill nor decode copies K/V — do not charge 4,096 B/tok.
        cfg = self.model.config
        if not self.target_footprint.full_bytes_per_token:
            return 0
        raw = 4 * cfg["num_key_value_heads"] * cfg["head_dim"]
        stages = {p.strip() for p in stage_spec().split(",") if p.strip()}
        zero_copy = bool(
            prompt_route.flash_attention_on(prompt_tokens)
            and fast_enabled()
            and "bc" in stages
        )
        return effective_attention_kv_copy_bytes_per_token(
            raw, zero_copy_attention=zero_copy
        )

    def prefill_cache_layout(self, context_tokens):
        # Global KV, local rings and convolution state stay on the same
        # cache across prefill and decode. Admission must use the owned windows.
        return "contiguous_dense_decode"

    def window_cache_bytes(self, width=None):
        """The fixed part of what decode keeps besides the weights and per-token KV: the sliding
        rings, the global banks' rounding to whole capacity steps, and what the load leaves
        resident beside the weights (the native engine's pool at its widest program, the arrays
        built at load). The memory plan prices all of it; a request adds only part of it to what
        MLX already holds (``admission_fixed_bytes``)."""
        return self.ring_bytes(width) + self.fast_fixed_bytes()

    def plan_fixed_bytes(self):
        """The fixed part the memory plan's window must hold beside the weights and the per-token KV:
        ``window_cache_bytes`` without the global banks' rounding. The plan's window is a whole number
        of bank steps (``memory_plan.CONTEXT_ALIGN_TOKENS`` rows, a multiple of ``BANK_STEP``) and an
        answer stops at the window (a round proposes at most what remains), so a request inside it never
        holds more bank rows than the window has tokens, and the per-token KV already pays for them. A
        request below the window rounds up inside it; the admission charges that per request
        (``admission_fixed_bytes``). The rounding cost every window one bank step: 134 MB, 3,276 tokens."""
        from mtplx.memory_plan import CONTEXT_ALIGN_TOKENS

        from .fast.state import BANK_STEP

        fixed = self.window_cache_bytes()
        if CONTEXT_ALIGN_TOKENS % BANK_STEP == 0:
            fixed -= self.bank_rounding_bytes()
        return fixed

    def ring_bytes(self, width=None):
        """The sliding rings and convolution tails at ``width`` rows a forward."""
        rows = max(1, width or 1)
        total = sum(
            part.bounded_bytes(part.window + rows - 1, rows)
            for part in (self.target_footprint, self.draft_footprint)
            if part is not None
        )
        dflash2 = getattr(self, "dflash2", None)
        if dflash2 is not None:
            cfg = dflash2.drafter.cfg
            dtype_size = int(dflash2.drafter.hidden_norm.dtype.size)
            window = int(cfg.sliding_window or 2048)
            total += (
                2
                * int(cfg.num_hidden_layers)
                * int(cfg.num_key_value_heads)
                * window
                * int(cfg.head_dim)
                * dtype_size
            )
        return total

    def bank_rounding_bytes(self):
        """The global banks' rounding up to a whole capacity step: one step a global visit."""
        from .fast.state import BANK_STEP

        cfg = self.model.config
        row = 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * self.model.embed_tokens.weight.dtype.size
        globals_ = sum(1 for i in self.model.visit_order if not self.model.layers[i].sliding)
        return globals_ * BANK_STEP * row

    def fast_fixed_bytes(self):
        pool = getattr(self, "engine_pool_bound", None) or getattr(self, "engine_pool_bytes", 0)
        return self.bank_rounding_bytes() + int(pool) + int(getattr(self, "load_extra_bytes", 0) or 0)

    def engine_pool_now(self):
        """Bytes the native engine's pool holds now (allocated through MLX: inside its active
        memory); 0 when the engine was never warmed or cannot say."""
        if not getattr(self, "engine_pool_bytes", 0):
            return 0
        try:
            # The process report reads the executor only where a site already made it.
            executor = engine_site.health().get("executor") or {}
            return int(executor.get("pool_bytes") or 0)
        except Exception:  # noqa: BLE001 - an engine that cannot answer leaves the full price
            return 0

    def admission_fixed_bytes(self, width=None):
        """What a request's fixed part adds to MLX's active memory, which already holds the weights,
        the load's arrays and the engine's pool as it is now: the rings at ``width`` rows, the
        banks' rounding, and what the pool can still grow by to its priced bound."""
        bound = getattr(self, "engine_pool_bound", None) or getattr(self, "engine_pool_bytes", 0)
        headroom = max(0, int(bound) - self.engine_pool_now())
        return self.ring_bytes(width) + self.bank_rounding_bytes() + headroom

    #: Rows a chunked prompt forward reads when nobody names a width.
    PROMPT_CHUNK_ROWS = 512

    def prompt_chunk_rows(self, prompt_tokens=None):
        """512 rows a prompt forward where the prompt read is chunked, unless a request
        carries its own width (a caller's chunk, ``--prefill-chunk-tokens``, the width the
        memory admission narrowed to) or the user set ``MTPLX_PREFILL_CHUNK_SIZE``
        themselves. A profile that forwards the prompt whole keeps the shared answer."""
        from mtplx.generation import (
            _prefill_chunk_env_is_pinned,
            _prefill_chunk_size,
            _sustained_prefill_enabled,
            current_prefill_chunk_override,
        )

        from .fast.prompt_route import wide_rows

        if (
            current_prefill_chunk_override() is not None
            or _prefill_chunk_env_is_pinned()
            or not _sustained_prefill_enabled()
        ):
            return _prefill_chunk_size(prompt_tokens)
        # The prompt read's fast route (off by default) reads 2,048 rows a chunk where the prompt and the Mac allow.
        return wide_rows(prompt_tokens) or self.PROMPT_CHUNK_ROWS

    #: One 512-row prompt forward's working memory beyond what decode keeps and the read's restore checkpoints,
    #: measured through `mtplx serve` on Bare Speed under a simulated 24 GB budget (21 November, `m1-new-a`, the
    #: one-copy store and banks allocated once per read): a cold read's peak less MLX active before it, less the
    #: state it holds at its end (global KV in whole 4,096-row banks, rings, the drafter's, tails), its two
    #: checkpoints, the attention copy and the pool's growth: the forward's temporaries 0.49 / 0.55 / 0.54 GB at
    #: 4K / 16K / 20K, flat with the context, plus the 511 extra rows every ring holds during a 512-row forward
    #: (88 MB) that the plan's rings at the full window leave out. Rounded up to 5/8 GiB. With the checkpoints
    #: the read keeps (``checkpoints_kept`` records of ``checkpoint_record_bytes``) it replaces the flat 3 GiB
    #: runtime reserve in this family's memory plan, and it is what the admission charges a forward. (The 7/8 GiB
    #: before it was measured while the decode start copied the global KV beside the bank's views and every chunk
    #: copied each global visit's history: `424f4a92`, `004bf6ae`.)
    FORWARD_WORKING_BYTES = 5 * 1024**3 // 8

    #: Restore checkpoints a read keeps where memory sets the context window (``keeps_few_checkpoints``). A
    #: checkpoint copies every window ring and every convolution tail of the target and the drafter, 180 MB on
    #: every pack where a recurrent family's is a few MB: 4,400 tokens of context each. The shared default of
    #: eight was 1.7 GB of a cold 4K read and 2.0 GB of a 16K one on Bare Speed (21 November, `mtplx serve`;
    #: with checkpoints off the reads grew 1.33 and 1.97 GB against 3.02 and 3.93). Two keep the prompt-end
    #: anchor, where an agent's next turn resumes (the template keeps every reasoning block, so the history
    #: before it does not change), and the point the read resumed from.
    FEW_CHECKPOINTS = 2
    #: Below this much engine budget above the weights a Mac keeps FEW_CHECKPOINTS: every 24, 32 and 36 GB Mac
    #: with any of the three packs, where the six others would cost about 26K tokens of a 16K to 230K window.
    #: From 48 GB the window passes 400K tokens, and the deeper coverage (an 8K grid, for clients that rewrite
    #: history mid-conversation) costs a few percent of it.
    FEW_CHECKPOINTS_BELOW_BYTES = 16 * 1024**3

    #: The most context the plan's tight rule grants this family (``memory_plan.plan_memory``), on a Mac that
    #: cannot keep the session bank's 1 GiB floor beside a usable window. The shared rule stops at one block
    #: plus the floor it waives (20,480 tokens at this family's 40,960 B a token) because an unmeasured pack's
    #: reserve is a guess; this family's is measured and every request is charged what it measured, so its
    #: window is what that reserve leaves, up to 32K tokens, the smallest window an agent session works in (a
    #: client's system prompt and tools are 10K to 15K of it). Only a 24 GB Mac with Bare Speed is that tight:
    #: from 32 GB the floor-funded window is past 100K tokens and the plan is unchanged. The next turn's bill
    #: (``turn_reserve_bytes``) stops it lower there: 28,672 tokens.
    TIGHT_WINDOW_TOKENS = 32_768

    def keeps_few_checkpoints(self, plan):
        """Whether reads under ``plan`` keep FEW_CHECKPOINTS: a tight Mac (the plan's tight rule), or less
        than FEW_CHECKPOINTS_BELOW_BYTES of engine budget above the weights. The plan's reserve, the session
        bank's budget and the admission all read this one rule."""
        if plan is None:
            return False
        if getattr(plan, "tight_machine", False):
            return True
        usable, weights = getattr(plan, "usable_bytes", 0), getattr(plan, "model_weights_bytes", 0)
        return bool(usable and weights and int(usable) - int(weights) < self.FEW_CHECKPOINTS_BELOW_BYTES)

    #: Restore checkpoints a read keeps where the plan's tight rule sets the window (a 24 GB Mac with Bare
    #: Speed): one, the prompt-end anchor an agent's next turn resumes from. The second (the point the read
    #: resumed from, or the last before an image) is 180 MB, 4,096 tokens of a 24 GB Mac's window: with it a
    #: 32,768-token read peaks 0.23 GB under the engine limit, inside the plan's 0.27 GB margin; without it,
    #: 0.41 GB under (simulated 24 GB, `mtplx serve`, 21 November). A prompt that changes before its anchor
    #: then resumes from the SSD tier or reads again from the start.
    TIGHT_CHECKPOINTS = 1

    def checkpoints_kept(self, few=False, tight=False):
        """Restore checkpoints a prompt read keeps: TIGHT_CHECKPOINTS under the tight rule, FEW_CHECKPOINTS
        where memory sets the window, else the shared default (eight)."""
        from mtplx.checkpoint_anchors import default_checkpoint_count

        if tight:
            return self.TIGHT_CHECKPOINTS
        return self.FEW_CHECKPOINTS if few else default_checkpoint_count()

    def prefill_working_bytes(self, rows=None, *, few=False, tight=False):
        """The working memory of one prompt forward of ``rows`` rows (default: the chunk width) with the
        restore checkpoints the read keeps (``few``: ``keeps_few_checkpoints``; ``tight``: the plan's tight
        rule). Only the 512-row forward is measured: a narrower one is charged the same, a wider one in
        proportion to its rows."""
        rows = self.PROMPT_CHUNK_ROWS if rows is None else max(1, int(rows))
        forward = self.FORWARD_WORKING_BYTES * max(rows, self.PROMPT_CHUNK_ROWS) // self.PROMPT_CHUNK_ROWS
        return forward + self.checkpoints_kept(few, tight) * self.checkpoint_record_bytes()

    def turn_reserve_bytes(self, *, few=False, tight=False):
        """What the admission bills the next turn of a conversation that fills the window, beyond the read's
        reserve (``prefill_working_bytes``) and the per-token price: state the conversation already holds,
        counted again. A warm in-place lease already holds its sliding rings and convolution tails (credited
        by ``prefill_window_bytes`` from ``leased_ring_bytes``), so ``ring_bytes()`` is not double-billed
        here; the reserve covers the global banks' rounding, the restore checkpoints the conversation kept
        beside the set the turn is billed for its own read, and the rows its last bank step already holds
        that the bill counts as new, up to one step less a row (a conversation just past a step that takes a
        tool result filling the window). The memory plan stops the window where that turn is still admitted
        (``memory_plan.plan_memory``)."""
        from .fast.state import BANK_STEP

        row = sum(
            part.full_bytes_per_token
            for part in (self.target_footprint, self.draft_footprint)
            if part is not None
        )
        return (
            self.bank_rounding_bytes()
            + self.checkpoints_kept(few, tight) * self.checkpoint_record_bytes()
            + (BANK_STEP - 1) * row
        )

    def checkpoint_record_bytes(self):
        """Bytes of one restore checkpoint: every window ring at its full window and every convolution tail,
        target and drafter. ``snapshot_untrimmable_cache`` copies exactly these; global KV is trimmed instead."""
        return sum(
            part.bounded_bytes(part.window)
            for part in (self.target_footprint, self.draft_footprint)
            if part is not None
        )

    def checkpoint_budget_bytes(self, plan=None):
        """The session bank's byte budget for one entry's checkpoints: the records the reads keep under
        ``plan`` (TIGHT_CHECKPOINTS under the tight rule, else FEW_CHECKPOINTS) and half of one, so one more
        never fits, where ``keeps_few_checkpoints``; else None, the shared default."""
        if not self.keeps_few_checkpoints(plan):
            return None
        record = self.checkpoint_record_bytes()
        tight = bool(getattr(plan, "tight_machine", False))
        return self.checkpoints_kept(few=True, tight=tight) * record + record // 2

    def leased_ring_bytes(self, cache):
        """Measured sliding-ring and convolution-tail bytes already allocated in a leased live ``cache``.

        Accepts ``entry.cache_ref`` (the combined target/drafter list). Each rotating window ring is
        capped at its ``max_size`` rows (``DecodeState.prepare`` holds ``window`` rows, never a wider
        prefill slab), global ``KVCache`` layers are excluded, and KV/tail totals are capped at
        ``ring_bytes()``'s respective components. Absent, empty, or unreadable caches earn ``0``.
        """
        if not isinstance(cache, (list, tuple)) or not cache:
            return 0
        parts = [
            part
            for part in (
                getattr(self, "target_footprint", None),
                getattr(self, "draft_footprint", None),
            )
            if part is not None
        ]
        if not parts:
            return 0
        kv_cap = sum(part.window * part.sliding_bytes_per_token for part in parts)
        tail_cap = sum(part.tail_bytes for part in parts)
        kv_bytes = 0
        tail_bytes = 0
        for layer in cache:
            if isinstance(layer, RotatingKVCache):
                try:
                    max_rows = int(getattr(layer, "max_size", 0) or 0)
                except (TypeError, ValueError):
                    continue
                if max_rows <= 0:
                    continue
                for arr in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                    if arr is None:
                        continue
                    try:
                        nbytes = int(getattr(arr, "nbytes", 0) or 0)
                        shape = getattr(arr, "shape", None)
                        if nbytes <= 0 or not isinstance(shape, tuple) or len(shape) < 3:
                            continue
                        rows = int(shape[2] or 0)
                    except (TypeError, ValueError):
                        continue
                    if rows <= 0:
                        continue
                    if rows > max_rows:
                        nbytes = nbytes * max_rows // rows
                    kv_bytes += nbytes
            elif isinstance(layer, ArraysCache):
                slots = getattr(layer, "cache", None)
                if isinstance(slots, (list, tuple)):
                    for arr in slots:
                        if arr is None:
                            continue
                        try:
                            nbytes = int(getattr(arr, "nbytes", 0) or 0)
                        except (TypeError, ValueError):
                            continue
                        if nbytes > 0:
                            tail_bytes += nbytes
        return min(kv_bytes, kv_cap) + min(tail_bytes, tail_cap)

    def prefill_window_bytes(
        self,
        prompt_tokens,
        new_tokens,
        width=None,
        *,
        leased=False,
        leased_ring_bytes=None,
    ):
        if not new_tokens:
            return 0
        chunk = min(new_tokens, width or self.prompt_chunk_rows(prompt_tokens))
        prefill = sum(
            part.bounded_bytes(prompt_tokens, chunk)
            for part in (self.target_footprint, self.draft_footprint)
            if part is not None
        )
        # From the first verify the fast path holds every ring at the full window and every
        # global bank in whole capacity steps, whatever the prompt's length (prepare), and the
        # engine's pool at what it grows to: a short prompt's request holds that, not its
        # prompt-sized windows. What the pool and the load already hold is in MLX's active
        # memory, which the admission measures: only the rest is new (admission_fixed_bytes).
        total = max(prefill, self.admission_fixed_bytes())
        if leased and leased_ring_bytes is not None:
            # Only measured in-place ring/tail capacity already resident in the leased cache
            # earns credit; absent or unknown capacity earns 0 so unexpanded short prompt
            # leases never under-bill full-window ring growth.
            credit = min(max(0, int(leased_ring_bytes)), self.ring_bytes())
            return max(0, total - credit)
        return total

    def embed_tokens(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def make_cache(self):
        target = self.model.make_cache()
        return target + (self.drafter.make_cache() if self.drafter else [])

    @staticmethod
    def note_session_restore_decline(reason):
        from .fast.routes import count

        count(f"restore.decline.{reason}")

    def session_snapshot_matches_prefix(self, snapshot, tokens):
        """A saved ring's absolute offset and every saved global KV must match the token key."""
        target = (
            (2 * i, self.model.layers[layer].sliding)
            for i, layer in enumerate(self.model.visit_order)
        )
        blocks = self.drafter.blocks if self.drafter else ()
        draft = ((self.trunk_entries + i, block.window) for i, block in enumerate(blocks))
        expected_offset = str(tokens)
        for slot, window in chain(target, draft):
            if slot >= len(snapshot.states) or slot >= len(snapshot.meta_states):
                self.note_session_restore_decline("snapshot_layout")
                return False
            state = snapshot.states[slot]
            if state is None:  # Interior checkpoints omit the trimmable KV.
                continue
            if window:
                meta = snapshot.meta_states[slot]
                aligned = isinstance(meta, (tuple, list)) and len(meta) == 4 and str(meta[2]) == expected_offset
            else:
                aligned = len(state) == 2 and all(
                    v is not None and v.ndim == 4 and v.shape[2] == tokens for v in state
                )
            if not aligned:
                self.note_session_restore_decline("snapshot_length")
                return False
        return True

    def can_restore_session_boundary(self, entry, snapshot):
        count = self.trunk_entries + (
            len(self.drafter.blocks) + 1 if self.drafter else 0
        )
        if (
            snapshot is None
            or len(snapshot.states) != count
            or len(snapshot.meta_states) != count
        ):
            return False
        if any(snapshot.states[i] is None for i in range(1, self.trunk_entries, 2)):
            return False
        if self.drafter and snapshot.states[-1] is None:
            return False
        # Older snapshots omitted local KV at boundaries taken before the window filled.
        # Trimming can recover those rows only while the stored conversation still has them.
        windows = [
            (2 * i, self.model.config["sliding_window_size"])
            for i, layer in enumerate(self.model.visit_order)
            if self.model.layers[layer].sliding
        ]
        if self.drafter:
            windows.extend(
                (self.trunk_entries + i, b.window)
                for i, b in enumerate(self.drafter.blocks)
                if b.window
            )
        for i, limit in windows:
            if snapshot.states[i] is None:
                live = entry.cache_ref
                if max(entry.prefix_len, live[i].offset if live else 0) > limit:
                    return False
            elif snapshot.meta_states[i] is None:
                return False
        return True

    def repage_target_prefill_cache(self, cache):
        return False

    def forward_ar(
        self,
        input_ids,
        cache=None,
        return_hidden=False,
        hidden_variant=None,
        emit_logits=True,
        logits_keep=None,
        input_embeddings=None,
    ):
        cache = self.make_cache() if cache is None else cache
        self._count(
            "forward_ar_hidden_calls" if return_hidden else "forward_ar_plain_calls"
        )
        dflash2_obs = _dflash2_prefill_observer.get()
        dflash2 = getattr(self, "dflash2", None)
        observe_dflash2 = dflash2_obs is not None and dflash2 is not None
        pre_offset = int(cache[0].offset) if (observe_dflash2 and cache) else 0
        chunk_rows = int(input_ids.shape[-1])
        keep_from = _dflash2_keep_from(dflash2_obs) if observe_dflash2 else None
        skip_dflash2_chunk = bool(
            observe_dflash2
            and keep_from is not None
            and (pre_offset + chunk_rows) <= keep_from
        )
        need_dflash2_taps = observe_dflash2 and not skip_dflash2_chunk
        served = self.fast.forward_one(
            input_ids, cache, return_hidden or need_dflash2_taps, emit_logits, input_embeddings
        )
        if served is not DECLINED:
            if skip_dflash2_chunk:
                _advance_dflash2_skipped_chunk(dflash2_obs, pre_offset + chunk_rows)
                return served
            if need_dflash2_taps:
                logits_s, hidden_cat = served
                n_taps = len(dflash2.capture_ids)
                h_dim = int(self.model.config["hidden_size"])
                if hidden_cat is not None and int(hidden_cat.shape[-1]) == n_taps * h_dim:
                    taps = [
                        hidden_cat[..., i * h_dim : (i + 1) * h_dim]
                        for i in range(n_taps)
                    ]
                    _feed_dflash2_observer(dflash2, dflash2_obs, taps, pre_offset)
                return (logits_s, hidden_cat) if return_hidden else logits_s
            return served
        captures = (
            self.model.capture_ids
            if return_hidden or self.drafter is not None or need_dflash2_taps
            else ()
        )
        # The global visits' banks at the rows the read reaches, allocated once (cache.prompt_rows).
        size_global_banks(cache, chunk_rows)
        h, features = self.model.forward(
            input_ids, cache[: self.trunk_entries], input_embeddings, captures
        )
        if skip_dflash2_chunk:
            _advance_dflash2_skipped_chunk(dflash2_obs, pre_offset + chunk_rows)
        elif need_dflash2_taps:
            _feed_dflash2_observer(dflash2, dflash2_obs, features, pre_offset)
        if self.drafter:
            self.drafter.observe(features, cache[self.trunk_entries :])
        settle_bank_steps(cache)
        logits = (
            self.model.head(h if logits_keep is None else h[:, -max(1, logits_keep) :])
            if emit_logits
            else None
        )
        if return_hidden:
            return logits, mx.concatenate(features, axis=-1)
        return logits

    def verify(self, block, cache):
        served = self.fast.verify(block, cache)
        if served is not None:
            return served
        tapes = [{} for _ in self.model.visit_order]
        ids = block if isinstance(block, mx.array) else mx.array(block)
        h, features = self.model.forward(
            ids[None],
            cache[: self.trunk_entries],
            capture_ids=self.model.capture_ids,
            tapes=tapes,
        )
        return self.model.head(h)[0], features, tapes

    def commit(self, cache, features, tapes, kept, total):
        if isinstance(tapes, FastPending):
            return self.fast.commit(cache, features, tapes, kept, total)
        if not 1 <= kept <= total:
            raise ValueError(
                "Inkling commits the anchor and a prefix of the verified block"
            )
        if kept < total:
            for visit, tape in enumerate(tapes):
                kv, conv = cache[2 * visit : 2 * visit + 2]
                if isinstance(kv, RotatingKVCache):
                    # Multi-row verify preserved the full pre-anchor window in chronological order.
                    # Physically discard the rejected tail before ring-buffer indexing resumes.
                    end = kv._idx - (total - kept)
                    start = max(0, end - kv.max_size)
                    kv.keys, kv.values = (
                        kv.keys[:, :, start:end, :],
                        kv.values[:, :, start:end, :],
                    )
                    kv.offset -= total - kept
                    kv._idx = end - start
                else:
                    kv.trim(total - kept)
                for slot, history in tape.items():
                    prefix = history.shape[1] - total
                    conv[slot] = history[:, kept : kept + prefix]
        self.drafter.observe(
            [h[:, :kept] for h in features], cache[self.trunk_entries :]
        )

    def verify_batch(self, blocks, cache):
        """Verify ``B`` concurrent token blocks ``[B, T]`` in one forward pass.

        Shares every layer's weight reads across all ``B`` active requests and
        records per-visit convolution histories for ragged per-row rollback.
        """
        tapes = [{} for _ in self.model.visit_order]
        ids = (
            blocks.astype(mx.int32)
            if isinstance(blocks, mx.array)
            else mx.array(blocks, dtype=mx.int32)
        )
        if ids.ndim != 2:
            raise ValueError(
                f"verify_batch expects [B, T] token blocks; got shape {tuple(ids.shape)}"
            )
        h, features = self.model.forward(
            ids,
            cache[: self.trunk_entries],
            capture_ids=self.model.capture_ids if self.drafter is not None or getattr(self, "dflash2", None) else (),
            tapes=tapes,
        )
        return self.model.head(h), features, tapes

    def commit_batch(self, cache, features, tapes, kept_by_row, total: int):
        """Commit ragged per-row verified prefixes across ``B`` concurrent slots.

        Each row ``b`` commits ``kept_by_row[b]`` tokens (anchor + accepted
        drafts, ``1 <= kept <= total``). Full-attention KV caches, sliding-window
        ring caches, per-visit short-convolution tails, and drafter caches all
        roll back independently per row.
        """
        total = int(total)
        kept = [int(k) for k in kept_by_row]
        if not kept or any(not 1 <= k <= total for k in kept):
            raise ValueError(
                "Inkling batched commit requires 1 <= kept <= total for every row"
            )
        for visit, tape in enumerate(tapes):
            kv, conv = cache[2 * visit : 2 * visit + 2]
            rollback_batch_kv_cache(kv, kept, total)
            if any(k < total for k in kept):
                rollback_batch_conv_tape(conv, tape, kept, total)
        if self.drafter is not None:
            self.drafter.observe_batch(
                features, cache[self.trunk_entries :], kept, total
            )
