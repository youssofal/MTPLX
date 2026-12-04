"""Construction-bound fixed-M4 capture surface for Qwen4 Flash-Next."""

from __future__ import annotations

import dataclasses
import os
from functools import partial
from types import MethodType
from typing import Any

import mlx.core as mx
import numpy as np

from .backends import qwen4_defaults as _q4d
from .models.qwen4_exp import (
    _ngram_rows_np,
    compiled_verify_ple_scope,
    verify_capture_scope,
)

_GDN_ROW_NAMES = ("qkv", "q", "k", "v", "a", "b")
_PLE_ROW_NAMES = ("ple_hidden", "ple_ids")


def is_qwen4_fixed_verify_config(config: dict[str, Any]) -> bool:
    """Whether a pack's config is one the fixed verify step serves.

    The step is generic in every size (its kernels prove themselves on the
    loaded weights, the engine checks each program bit for bit on first use),
    so the answer is the lane plan's: a hyper-connection trunk inside the
    step's shape limits (``mtplx.backends.fences.FIXED_VERIFY``), plus
    validated multi-PLE Qwen4 hybrids whose PLE layers sit on linear slots.
    """

    from .backends import fences

    if not isinstance(config, dict):
        return False
    plan = fences.plan(config)
    if plan is None:
        return False
    if plan.serves(fences.FIXED_VERIFY):
        return True
    geom = plan.geometry
    return (
        _q4d.is_qwen4_config(config)
        and bool(geom.recurrent_layers)
        and bool(geom.attention_layers)
        and geom.selected_rows is not None
        and geom.ngram is not None
        and len(geom.ngram.layers) > 1
        and all(idx in geom.recurrent_layers for idx in geom.ngram.layers)
        and geom.ngram.size == 3
        and geom.ngram.dim % (2 * geom.ngram.heads) == 0
    )


def qwen4_fixed_verify_enabled() -> bool:
    raw = os.environ.get("MTPLX_QWEN4_FIXED_M4_VERIFY", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _text_model(runtime: Any):
    return getattr(runtime.model, "language_model", runtime.model)


def _inner(runtime: Any):
    return _text_model(runtime).model


def _no_ngram_aux(self: Any, input_ids, cache) -> mx.array:
    """The step's auxiliary input for a model without n-gram rows.

    The step is called as ``(ids, auxiliary, ...state)`` whatever the model:
    with no n-gram layer nothing reads the auxiliary, and one evaluated
    scalar keeps the call's shape without a second form of the step.
    """

    del input_ids, cache
    aux = getattr(self, "_mtplx_no_ngram_aux", None)
    if aux is None:
        aux = mx.zeros((1,), dtype=mx.int32)
        mx.eval(aux)
        self._mtplx_no_ngram_aux = aux
    return aux


def _prepare_compiled_verify_aux(self: Any, input_ids, cache) -> mx.array | None:
    """Materialize the host-backed PLE embedding before graph dispatch (if present)."""

    inner = _inner(self)
    stage_idx = getattr(inner, "_ple_stage_idx", None)
    if stage_idx is None:
        return None
    layer_index = int(stage_idx)
    ple = inner.layers[layer_index].ple
    entry = cache[layer_index]
    previous = entry[ple.NGRAM_IDX]
    embedding = ple.ple_embedding._graph_path(
        input_ids,
        None,
        ple.NGRAM_IDX,
        prev=previous,
    )
    # The SSD sidecar returns a lazy dequantization graph whose inputs are
    # host-acquired row payloads.  It must cross the materialization boundary
    # before becoming an explicit input to mx.compile; otherwise MLX sees the
    # row graph's cache leaves as uncaptured inputs to the verifier graph.
    mx.eval(embedding)
    return embedding


class _FixedM4SidecarAux:
    """Construction-bound host row gather for the physical-M4 verifier."""

    __slots__ = (
        "_count_cache",
        "_gather",
        "_output_dim",
        "_prefetch",
        "_prompt_tail",
        "_rows",
    )

    def __init__(
        self, *, prompt_tail, rows, gather, output_dim, prefetch=None, count_cache=None
    ):
        self._prompt_tail = prompt_tail
        self._rows = rows
        self._gather = gather
        self._output_dim = output_dim
        self._prefetch = prefetch
        # MTPLX_QWEN4_EXPERT_COUNT only: the request's cache, whose capture
        # layer holds the previous round's expert ids (kernels/expert_count.py).
        self._count_cache = count_cache

    def prefetch(self, host_input_prefix, completion_tokens, committed_count) -> int:
        """Warm the sidecar's hot rows for the first tokens of the next window.

        A position's rows depend only on that token and the two before it, so
        the rows of a window PREFIX are the first rows of the whole window.
        The draft loop knows the prefix one token at a time while the GPU is
        still drafting; the gather in ``__call__`` then reads warm rows.
        """

        if self._prefetch is None or not host_input_prefix:
            return 0
        ids_np = np.asarray((tuple(host_input_prefix),), dtype=np.int64)
        previous = _fixed_m4_previous_tokens(
            self._prompt_tail,
            completion_tokens,
            committed_count,
        )
        prev_np = np.asarray((previous,), dtype=np.int64)
        rows, _new_history = self._rows(ids_np, prev_np)
        return int(self._prefetch(rows.reshape(-1)))

    def __call__(
        self,
        _input_ids,
        host_input_ids,
        completion_tokens,
        committed_count,
    ) -> mx.array:
        if self._count_cache is not None:
            from .kernels import expert_count

            expert_count.harvest_cache(self._count_cache)
        ids_np = np.asarray((host_input_ids,), dtype=np.int64)
        previous = _fixed_m4_previous_tokens(
            self._prompt_tail,
            completion_tokens,
            committed_count,
        )
        prev_np = np.asarray((previous,), dtype=np.int64)
        rows, _new_history = self._rows(ids_np, prev_np)
        # One embedding row per window token: four for a verify round, the
        # block's width for a copy window (graphbank's copy-window replay).
        return self._gather(rows.reshape(-1)).reshape(
            1, int(ids_np.shape[1]), self._output_dim
        )


def _fixed_m4_previous_tokens(
    prompt_tail: tuple[int, int], completion_tokens, committed_count: int
) -> tuple[int, int]:
    """Project the last two cache-owned tokens from the host token ledger."""

    if committed_count >= 2:
        return (
            int(completion_tokens[committed_count - 2]),
            int(completion_tokens[committed_count - 1]),
        )
    if committed_count == 1:
        return int(prompt_tail[1]), int(completion_tokens[0])
    return prompt_tail


def _build_fixed_m4_compiled_verify_aux(self: Any, cache, prompt_ids):
    """Validate and bind the sidecar gather once after prefill (any Qwen4 geometry)."""

    inner = _inner(self)
    stage_idx = getattr(inner, "_ple_stage_idx", None)
    if stage_idx is None:
        return None
    layer_index = int(stage_idx)
    ple = inner.layers[layer_index].ple
    embedding = ple.ple_embedding
    sidecar = embedding.ngram_embedding._sidecar
    entry = cache[layer_index]
    previous = entry[ple.NGRAM_IDX]
    ngram_size = int(embedding.ngram_size)
    context_len = int(embedding.context_len)
    heads_per_ngram = int(embedding.heads_per_ngram)
    ple_embed_dim = int(inner.args.ple_embed_dim)
    observed = (
        context_len,
        ngram_size,
        heads_per_ngram,
        tuple(previous.shape),
        previous.dtype,
        ple_embed_dim,
    )
    # The gathered rows enter the step at the table's own width (one row of
    # every hash head per token); the layer projects them to the trunk, so a
    # table narrower or wider than the trunk is served like Flash-Next's.
    consistent = (
        observed[0:2] == (2, 3)
        and observed[2] > 0
        and observed[3] == (1, 2)
        and observed[4] == mx.int64
        and observed[5] > 0
        and observed[5] % (observed[0] * observed[2]) == 0
    )
    if sidecar is None or not consistent:
        raise ValueError(
            f"qwen4 fixed-M4 sidecar auxiliary geometry mismatch: {observed}"
        )
    mult, sizes, offs = embedding._np_consts()
    const_shapes = tuple(tuple(value.shape) for value in (mult, sizes, offs))
    expected_tables = (ngram_size - 1) * heads_per_ngram
    if const_shapes != ((ngram_size,), (expected_tables,), (expected_tables,)):
        raise ValueError(
            f"qwen4 fixed-M4 sidecar auxiliary constants mismatch: {const_shapes}"
        )
    storage = _sidecar_storage_problem(sidecar)
    if storage:
        raise ValueError(f"qwen4 fixed-M4 sidecar auxiliary storage mismatch: {storage}")
    prompt_tail = tuple(
        [int(embedding.eos_id), int(embedding.eos_id)]
        + [int(token) for token in prompt_ids[-2:]]
    )[-2:]
    device_history = tuple(
        int(token)
        for token in np.asarray(previous, dtype=np.int64).reshape(-1)
    )
    if device_history != prompt_tail:
        raise ValueError(
            "qwen4 fixed-M4 prompt history does not match the prefetched cache"
        )
    fast_ple = os.environ.get("MTPLX_PLE_FAST_DECODE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if fast_ple:
        from .kernels import ple_fast_decode as _pfd

        rows = partial(
            _pfd.fast_ngram_rows_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=int(embedding.eos_id),
            ngram_size=int(embedding.ngram_size),
            heads_per_ngram=int(embedding.heads_per_ngram),
        )
        gather_fn = partial(_pfd.fast_sidecar_gather_rows, sidecar)
    else:
        rows = partial(
            _ngram_rows_np,
            mult=mult,
            sizes=sizes,
            offs=offs,
            eos=int(embedding.eos_id),
            ngram_size=int(embedding.ngram_size),
            heads_per_ngram=int(embedding.heads_per_ngram),
        )
        gather_fn = sidecar.gather_np
    from .kernels import expert_count

    return _FixedM4SidecarAux(
        prompt_tail=prompt_tail,
        rows=rows,
        gather=gather_fn,
        output_dim=int(inner.args.ple_embed_dim),
        prefetch=getattr(sidecar, "prefetch_rows_np", None),
        count_cache=cache if expert_count.enabled() else None,
    )


def _sidecar_storage_problem(sidecar: Any) -> str:
    """Why the staged gather does not serve a quantized n-gram sidecar; "" when it does.

    The gather is validated at one packing (``fences.STAGED_NGRAM_LAYOUT``,
    the one the forge writes), at whatever row width the table has: a row of
    ``d`` values at ``b`` bits in groups of ``g`` is ``d * b / 32`` words with
    ``d / g`` scales and as many biases (Flash-Next: 160 values, 20 words, 5
    and 5).  A raw table (0 bits), or a gather that is not a packed table at
    all (the suites bind their own), has no packing to agree with.
    """

    from .backends.fences import STAGED_NGRAM_LAYOUT

    bits = int(getattr(sidecar, "bits", 0) or 0)
    if bits <= 0:
        return ""
    group = int(sidecar.group_size)
    if (bits, group) != STAGED_NGRAM_LAYOUT:
        return f"{bits} bits in groups of {group}; the staged gather is validated at {STAGED_NGRAM_LAYOUT}"
    columns = {name: (int(sidecar._maps[name][0].shape[1]), sidecar._maps[name][1]) for name in sidecar._maps}
    if set(columns) != {"weight", "scales", "biases"}:
        return f"arrays {sorted(columns)}"
    (words, word_type), (scales, scale_type), (biases, bias_type) = (columns[name] for name in ("weight", "scales", "biases"))
    # The forge writes bfloat16 scales and biases; an FP16 sibling (forge_fp16) float16 ones. Either way the
    # gather dequantizes to that type, as the in-graph table of the same file does.
    if word_type != "U32" or scale_type != bias_type or scale_type not in ("BF16", "F16"):
        return f"stored as {word_type} words with {scale_type} scales and {bias_type} biases"
    if scales != biases or words * 32 != scales * group * bits:
        return f"{bits} bits in groups of {group}: {words} words, {scales} scales, {biases} biases a row"
    return ""


def _forward_ar_capture(
    self: Any,
    input_ids,
    *,
    cache=None,
    return_hidden: bool = True,
    hidden_variant: str | None = None,
    capture_backend: str | None = None,
    compiled_aux: mx.array | None = None,
):
    del hidden_variant, capture_backend
    text = _text_model(self)
    if cache is None:
        cache = text.make_cache()
    from .kernels import expert_count

    counting = expert_count.begin()  # None unless MTPLX_QWEN4_EXPERT_COUNT is set
    expert_ids = None
    try:
        with verify_capture_scope(), compiled_verify_ple_scope(compiled_aux):
            logits, hidden = text(
                input_ids,
                cache=cache,
                return_hidden=True,
            )
    finally:
        if counting is not None:
            expert_ids = expert_count.end(counting, len(text.model.layers))

    captures: dict[int, dict[str, mx.array]] = {}
    for index, layer in enumerate(text.model.layers):
        if not layer.is_linear:
            continue
        entry = cache[index]
        rows = getattr(entry, "_mtplx_verify_rows", None)
        if rows is None or len(rows) != len(_GDN_ROW_NAMES):
            raise RuntimeError(
                f"qwen4 fixed-M4 capture missing GDN rows at layer {index}"
            )
        layer_capture = dict(zip(_GDN_ROW_NAMES, rows))
        if getattr(layer, "ple", None) is not None:
            ple_rows = getattr(entry, "_mtplx_verify_ple", None)
            if ple_rows is None or len(ple_rows) != len(_PLE_ROW_NAMES):
                raise RuntimeError(
                    f"qwen4 fixed-M4 capture missing PLE rows at layer {index}"
                )
            layer_capture.update(zip(_PLE_ROW_NAMES, ple_rows))
        captures[index] = layer_capture
    if expert_ids is not None:
        # The measuring switch: the routing of every block rides out as one
        # more capture of the layer chosen at install; an eager forward's is
        # written here (a compiled step's is read by the host next round).
        from .compile_state import in_compiled_step_body

        captures[expert_count.capture_layer()][expert_count.CAPTURE_NAME] = expert_ids
        if not in_compiled_step_body():
            expert_count.harvest(expert_ids)
    if return_hidden:
        return logits, hidden, captures
    return logits, captures


def _commit_compiled_verify_captures(
    self: Any, cache, captures: dict[int, dict[str, mx.array]]
) -> None:
    """Install materialized capture leaves on the live family cache."""

    for index, layer in enumerate(_inner(self).layers):
        if not layer.is_linear:
            continue
        layer_capture = captures[index]
        cache[index]._mtplx_verify_rows = tuple(
            layer_capture[name] for name in _GDN_ROW_NAMES
        )
        if getattr(layer, "ple", None) is not None:
            cache[index]._mtplx_verify_ple = tuple(
                layer_capture[name] for name in _PLE_ROW_NAMES
            )


def install_qwen4_fixed_verify_route(runtime: Any) -> dict[str, Any]:
    """Validate the Qwen4 state topology once and bind direct fixed-M4 hooks."""

    inner = _inner(runtime)
    layers = tuple(inner.layers)
    linear = tuple(index for index, layer in enumerate(layers) if layer.is_linear)
    qsa = tuple(index for index, layer in enumerate(layers) if not layer.is_linear)
    ple = tuple(
        index for index, layer in enumerate(layers) if getattr(layer, "ple", None)
    )
    from .backends import fences
    from .backends.geometry import Geometry

    geom = Geometry.from_config(dataclasses.asdict(inner.args))
    outside = fences.FIXED_VERIFY.why_not(geom)
    if outside:
        multi_ple_ok = (
            len(ple) > 1
            and bool(linear)
            and bool(qsa)
            and geom.selected_rows is not None
            and all(layers[idx].is_linear for idx in ple)
            and geom.ngram is not None
            and geom.ngram.size == 3
            and geom.ngram.dim % (2 * geom.ngram.heads) == 0
        )
        if not multi_ple_ok:
            raise ValueError(f"qwen4 fixed-M4 verifier does not serve this model: {outside}")
    ple_set = set(ple)

    from .kernels import expert_count

    count_layer = None
    if expert_count.enabled():
        # MTPLX_QWEN4_EXPERT_COUNT: one more capture, on the first GDN layer
        # that carries no n-gram rows (its extra slot is otherwise unused).
        count_layer = next(index for index in linear if index not in ple_set)
        expert_count.set_capture_layer(count_layer)
        print(
            f"[mtplx] expert count on: each 4-row verify forward writes a line to {expert_count.path()}",
            flush=True,
        )
    extra = []
    for index in linear:
        names = _GDN_ROW_NAMES + (_PLE_ROW_NAMES if index in ple_set else ())
        if index == count_layer:
            names = names + (expert_count.CAPTURE_NAME,)
        extra.append((index, names))

    runtime.forward_ar_capture = MethodType(_forward_ar_capture, runtime)
    all_gpu_ple = bool(ple) and all(
        getattr(layers[idx].ple.ple_embedding, "_gpu_ple_table", None) is not None
        for idx in ple
    )
    if not ple or all_gpu_ple:
        runtime.prepare_compiled_verify_aux = MethodType(_no_ngram_aux, runtime)
    else:
        runtime.prepare_compiled_verify_aux = MethodType(
            _prepare_compiled_verify_aux, runtime
        )
        if len(ple) == 1:
            ple_embedding = layers[ple[0]].ple.ple_embedding
            if ple_embedding.ngram_embedding._sidecar is not None:
                runtime.build_fixed_m4_compiled_verify_aux = MethodType(
                    _build_fixed_m4_compiled_verify_aux, runtime
                )
    runtime.commit_compiled_verify_captures = MethodType(
        _commit_compiled_verify_captures, runtime
    )
    runtime._mtplx_capture_layout = ()
    runtime._mtplx_capture_extra_layout = tuple(extra)
    runtime.qwen4_fixed_m4_compiled_verify = True

    # W70 MTPLX_QWEN4_VERIFY_GLUE: contract-check and bit-exactness-probe the
    # armed glue items here -- model build, outside any mx.compile trace, the
    # same place every other fixed-M4 lane validates itself.  Contract misses
    # raise; exactness misses disable the item and log.  A no-op when the flag
    # is off (the import itself is cheap and has no MLX side effects).
    from mtplx.runtime_options import qwen4_verify_glue_enabled

    if qwen4_verify_glue_enabled():
        from mtplx import qwen4_verify_glue as _glue

        runtime._mtplx_qwen4_verify_glue = _glue.install(
            tuple((index, layers[index].self_attn) for index in qsa),
            rows=4,
        )

    # The hyper-connection read at the verify width: three kernels proved bit
    # for bit against the compiled stock chain on this GPU, here, before the
    # first verify trace. A failed probe leaves the stock chain serving.
    from mtplx.kernels import hc_verify_read

    runtime._mtplx_hc_verify_read = hc_verify_read.install(inner, rows=(4,))

    # Optional 8-bit packed multi-row HC verify read (Class C, cuts 81x HC
    # verify DRAM traffic in half while keeping BF16 weights untouched for
    # prefill). Pre-packs every eligible GatedResidual once at load time so
    # compiled and native replay graphs take static evaluated weight buffers.
    # Optional 4-bit packed multi-row HC verify read (opt-in via
    # MTPLX_QWEN4_HC_VERIFY_Q4=1; cuts 81x HC verify DRAM traffic 4x vs BF16,
    # 2x vs Q8, while keeping BF16 weights untouched for prefill).
    from mtplx.runtime_options import env_bool as _hc_q8_env_bool

    if _hc_q8_env_bool("MTPLX_QWEN4_HC_VERIFY_Q4", default=False):
        from mtplx.kernels.hc_verify_read_q4 import (
            hc_verify_q4_group_size,
            hc_verify_q4_supported,
            prepare_q4_verify_pack,
        )

        q4_gs = hc_verify_q4_group_size()
        q4_packed = 0
        q4_eval_arrays = []
        hc_modules = []
        for layer in layers:
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                mod = getattr(layer, attr, None)
                if mod is not None:
                    hc_modules.append(mod)
        final_mixer = getattr(inner, "hyper_connection_mixer", None)
        if final_mixer is not None:
            hc_modules.append(final_mixer)
        for mod in hc_modules:
            down = getattr(mod, "input_mix_weight_down", None)
            if down is None or hasattr(down, "scales"):
                continue
            lowrank = int(down.weight.shape[0])
            if not hc_verify_q4_supported(
                int(mod.hc_count), int(mod.hidden_size), lowrank, 4, down.weight.dtype, group_size=q4_gs
            ):
                continue
            pack = prepare_q4_verify_pack(mod, group_size=q4_gs)
            mod._q4_verify_pack = pack
            mod._q4_verify_group_size = q4_gs
            q4_eval_arrays.extend(pack)
            q4_packed += 1
        if q4_eval_arrays:
            mx.eval(*q4_eval_arrays)
        runtime._mtplx_hc_verify_read_q4 = {"installed": q4_packed > 0, "modules": q4_packed, "group_size": q4_gs}
        if q4_packed > 0:
            print(
                f"[mtplx] hyper-connection verify read Q4 (g={q4_gs}) enabled on {q4_packed} module(s) "
                "(MTPLX_QWEN4_HC_VERIFY_Q4=1)",
                flush=True,
            )

    if _hc_q8_env_bool("MTPLX_QWEN4_HC_VERIFY_Q8", default=False) and not _hc_q8_env_bool("MTPLX_QWEN4_HC_VERIFY_Q4", default=False):
        from mtplx.kernels.hc_verify_read_q8 import (
            hc_verify_q8_supported,
            prepare_q8_verify_pack,
        )

        q8_packed = 0
        q8_eval_arrays = []
        hc_modules = []
        for layer in layers:
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                mod = getattr(layer, attr, None)
                if mod is not None:
                    hc_modules.append(mod)
        final_mixer = getattr(inner, "hyper_connection_mixer", None)
        if final_mixer is not None:
            hc_modules.append(final_mixer)
        for mod in hc_modules:
            down = getattr(mod, "input_mix_weight_down", None)
            if down is None or hasattr(down, "scales"):
                continue
            lowrank = int(down.weight.shape[0])
            if not hc_verify_q8_supported(
                int(mod.hc_count), int(mod.hidden_size), lowrank, 4, down.weight.dtype
            ):
                continue
            existing = getattr(mod, "_v3_pack", None)
            pack = existing if existing is not None else prepare_q8_verify_pack(mod)
            mod._q8_verify_pack = pack
            q8_eval_arrays.extend(pack)
            q8_packed += 1
        if q8_eval_arrays:
            mx.eval(*q8_eval_arrays)
        runtime._mtplx_hc_verify_read_q8 = {"installed": q8_packed > 0, "modules": q8_packed}
        if q8_packed > 0:
            print(
                f"[mtplx] hyper-connection verify read Q8 enabled on {q8_packed} module(s) "
                "(MTPLX_QWEN4_HC_VERIFY_Q8=1)",
                flush=True,
            )

    # The fixed bank's QSA selection around the score GEMM and argpartition:
    # two kernels proved against the compiled stock selector the same way.
    from mtplx.kernels import qsa_verify_select

    runtime._mtplx_qsa_verify_select = qsa_verify_select.install(inner, rows=(4,))

    # Every other decode width (launch cut decode_widths, class A): plain
    # decode's one row and the 2 to 8 rows of the other draft depths run the
    # same two lanes.  Each width is proved like the four-row one and added
    # only if it passes; the read is also proved against the eager verify
    # forward and the eager one-row decode forward, which is what plain decode
    # runs.  A width that fails keeps the stock chain and is counted.
    from mtplx.kernels import launch_cuts as _widths

    if _widths.serves(_widths.WIDTHS_CUT):
        reports = {
            "hc_read": [
                hc_verify_read.extend(
                    inner,
                    (1,) if context == hc_verify_read.EAGER_PLAIN else _widths.DECODE_WIDTHS,
                    context,
                )
                for context in hc_verify_read.CONTEXTS
            ],
            "qsa_select": [qsa_verify_select.extend(inner, _widths.DECODE_WIDTHS)],
        }
        for lane, lane_reports in reports.items():
            for report in lane_reports:
                for width, why in report["declined"].items():
                    _widths.declined(_widths.WIDTHS_CUT, f"{lane} {report.get('context', 'compiled')} {width} rows: {why}")
        runtime._mtplx_decode_widths = reports

    # The copy lane's windows. Its compiled route (MTPLX_FIXED_M4_COPY_WINDOWS,
    # off in 2.12.3) replays the verify step at the lane's own widths, 9 to 25
    # rows; without these two lines every layer of such a window runs the
    # stock chains, because the two lanes above are proved at 4 rows only.
    # Each width is proved the same way and added only if it passes: the
    # hyper-connection read where the library's wide product is still its
    # parent (9 and 13 rows; 17 and 25 keep the stock chain), the selection at
    # every width. With the route off nothing is proved and nothing changes.
    # Each lane also needs its own name in MTPLX_QWEN4_LAUNCH_CUTS
    # (hc_read_widths, qsa_select_widths): new, so off until named.
    from .graphbank import fixed_m4_copy_windows_enabled

    if fixed_m4_copy_windows_enabled():
        from mtplx.kernels import launch_cuts as _launch_cuts

        from .context_copy import (
            context_copy_block_k,
            context_copy_probation_k,
            ladder_widths,
        )

        copy_rows = tuple(
            sorted(ladder_widths((context_copy_block_k(), context_copy_probation_k())))
        )
        if _launch_cuts.serves("hc_read_widths"):
            runtime._mtplx_hc_verify_read_copy_rows = hc_verify_read.extend(inner, copy_rows)
        if _launch_cuts.serves("qsa_select_widths"):
            runtime._mtplx_qsa_verify_select_copy_rows = qsa_verify_select.extend(inner, copy_rows)

    # The fixed bank's pooled-key row (mean, norm, rotation, select) in one
    # kernel before the stock bank write, proved against the compiled update.
    from mtplx.kernels import qsa_pooled_row

    runtime._mtplx_qsa_pooled_row = qsa_pooled_row.install(inner)

    # Standalone bit-exact MoE routing-tail fusion for non-stage-3 packs
    # (e.g. Bare-Speed Q4/g64 and Q2 on M1/M2; PR #660). ON by default, with
    # MTPLX_QWEN4_ROUTE_TAIL=0 / MTPLX_QWEN4_ROUTE_KERNEL_FP16=0 kill-switches.
    from mtplx.kernels import qwen4_m4_route
    from mtplx.runtime_options import env_bool

    route_tail_on = env_bool("MTPLX_QWEN4_ROUTE_TAIL", default=True) and env_bool(
        "MTPLX_QWEN4_ROUTE_KERNEL_FP16", default=True
    )
    if route_tail_on:
        runtime._mtplx_qwen4_route_tail = qwen4_m4_route.install_route_tail(inner)
    else:
        runtime._mtplx_qwen4_route_tail = {"installed": False, "reason": "disabled_by_env"}

    # Launch cuts (mtplx/kernels/launch_cuts.py): each requested cut proves
    # itself bit for bit against the path it replaces here, so no trace runs a
    # probe and the first round finds its kernels built.
    from mtplx.kernels import launch_cuts

    runtime._mtplx_launch_cuts = launch_cuts.prove_all()

    # Launch cut hc_mixer_row: the trunk's mixer and the draft head's at one
    # row, each bound only after its own weights give the stock chain's bits.
    head = getattr(_text_model(runtime), "mtp", None)
    runtime._mtplx_hc_mixer_row = hc_verify_read.install_mixers(
        {
            "trunk": getattr(inner, "hyper_connection_mixer", None),
            "draft head": getattr(head, "hyper_connection_mixer", None),
        }
    )

    # Launch cut gdn_rows: each GDN layer is bound only after its own weights
    # give the six-launch chain's bits through the one launch.
    from mtplx.kernels import gdn_rows_fused

    runtime._mtplx_gdn_rows = gdn_rows_fused.install(inner)

    # Launch cut gdn_commit: the same layers' commit after a round that keeps
    # some rows, bound per layer on its own gate parameters.
    from mtplx.kernels import gdn_commit

    runtime._mtplx_gdn_commit = gdn_commit.install(inner)

    return {"installed": True, "linear_layers": len(linear), "rows": 4}


__all__ = [
    "is_qwen4_fixed_verify_config",
    "install_qwen4_fixed_verify_route",
    "qwen4_fixed_verify_enabled",
]
