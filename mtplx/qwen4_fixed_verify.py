"""Construction-bound fixed-M4 capture surface for Qwen4 Flash-Next."""

from __future__ import annotations

import os
from functools import partial
from types import MethodType
from typing import Any

import mlx.core as mx
import numpy as np

from .models.qwen4_exp import (
    _ngram_rows_np,
    compiled_verify_ple_scope,
    verify_capture_scope,
)
from .qwen4_family import is_qwen4_family_config, is_qwen4_moe_config

_GDN_ROW_NAMES = ("qkv", "q", "k", "v", "a", "b")
_PLE_ROW_NAMES = ("ple_hidden", "ple_ids")
_VALID_SIDECAR_FLOAT_DTYPES = ("BF16", "F16", mx.bfloat16, mx.float16)


def _exact_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def is_qwen4_fixed_verify_config(config: dict[str, Any] | None) -> bool:
    """Identify supported Qwen4-family fixed-verify model geometries."""

    if not isinstance(config, dict) or not is_qwen4_family_config(config):
        return False
    text = config["text_config"] if isinstance(config.get("text_config"), dict) else config

    num_hidden_layers = _exact_int(text.get("num_hidden_layers"))
    hidden_size = _exact_int(text.get("hidden_size"))
    hc_count = _exact_int(text.get("hc_count"))
    hc_lowrank = _exact_int(text.get("hc_lowrank"))
    if (
        num_hidden_layers is None
        or num_hidden_layers <= 0
        or hidden_size is None
        or hidden_size <= 0
        or hidden_size % 64 != 0
        or hc_count != 4
        or hc_lowrank is None
        or hc_lowrank <= 0
        or hc_lowrank % 32 != 0
    ):
        return False

    raw_layer_types = text.get("layer_types")
    if raw_layer_types is not None:
        if (
            not isinstance(raw_layer_types, (list, tuple))
            or len(raw_layer_types) != num_hidden_layers
            or not all(isinstance(layer_type, str) for layer_type in raw_layer_types)
        ):
            return False
        layer_types = tuple(raw_layer_types)
    else:
        interval = _exact_int(text.get("full_attention_interval", 4))
        if interval is None or interval <= 0:
            return False
        layer_types = tuple(
            "linear_attention" if (i + 1) % interval else "full_attention"
            for i in range(num_hidden_layers)
        )
    if "linear_attention" not in layer_types or "full_attention" not in layer_types:
        return False
    # The production widths own one exact (layers, linear, qsa) split, which
    # the installer requires. Any other depth is simply not admitted.
    production_split = {2560: (48, 36, 12), 2048: (40, 30, 10)}.get(hidden_size)
    linear_count = layer_types.count("linear_attention")
    if production_split is not None and production_split != (
        num_hidden_layers,
        linear_count,
        num_hidden_layers - linear_count,
    ):
        return False

    ple_layer_ids = text.get("ple_layer_ids")
    if not isinstance(ple_layer_ids, (list, tuple)) or len(ple_layer_ids) != 1:
        return False
    ple_layer_id = _exact_int(ple_layer_ids[0])
    if (
        ple_layer_id is None
        or not (1 <= ple_layer_id <= num_hidden_layers)
        or layer_types[ple_layer_id - 1] != "linear_attention"
    ):
        return False

    # QSA contract
    ratio = _exact_int(text.get("indexer_compress_ratio"))
    budget = _exact_int(text.get("indexer_budget", 2048))
    head_dim = _exact_int(text.get("head_dim", 256))
    num_attention_heads = _exact_int(text.get("num_attention_heads", 24))
    num_key_value_heads = _exact_int(text.get("num_key_value_heads", 2))
    if (
        ratio != 4
        or budget is None
        or budget <= 0
        or budget % 4 != 0
        or not (1 <= budget // 4 <= 512)
        or head_dim != 256
        or num_attention_heads is None
        or num_attention_heads <= 0
        or num_key_value_heads is None
        or num_key_value_heads <= 0
        or num_attention_heads % num_key_value_heads != 0
    ):
        return False

    # GDN contract
    linear_key_head_dim = _exact_int(text.get("linear_key_head_dim"))
    linear_value_head_dim = _exact_int(text.get("linear_value_head_dim"))
    linear_num_key_heads = _exact_int(text.get("linear_num_key_heads"))
    linear_num_value_heads = _exact_int(text.get("linear_num_value_heads"))
    if (
        linear_key_head_dim != 128
        or linear_value_head_dim != 128
        or linear_num_key_heads is None
        or linear_num_key_heads <= 0
        or linear_num_value_heads is None
        or linear_num_value_heads <= 0
        or linear_num_value_heads % linear_num_key_heads != 0
    ):
        return False

    # PLE contract
    ngram_size = _exact_int(text.get("ngram_size"))
    heads_per_ngram = _exact_int(text.get("heads_per_ngram"))
    ple_embed_dim = _exact_int(text.get("ple_embed_dim"))
    if (
        ngram_size != 3
        or heads_per_ngram is None
        or heads_per_ngram <= 0
        or ple_embed_dim != hidden_size
        or ple_embed_dim % (2 * heads_per_ngram) != 0
        or (ple_embed_dim // (2 * heads_per_ngram)) % 32 != 0
    ):
        return False

    return True


def qwen4_fixed_verify_enabled() -> bool:
    raw = os.environ.get("MTPLX_QWEN4_FIXED_M4_VERIFY", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


FIXED_VERIFY_WIDTHS_ENV = "MTPLX_QWEN4_FIXED_VERIFY_WIDTHS"
_SUPPORTED_FIXED_VERIFY_WIDTHS = frozenset({3, 4})


def fixed_verify_widths_for_config(config: dict[str, Any] | None) -> tuple[int, ...]:
    """The compiled verify widths for a Qwen4-family config.

    Flash Next (qwen4_exp) keeps upstream's one width (4,). Qwen4-35B-A3B
    (qwen4_moe) compiles widths 3 and 4. MTPLX_QWEN4_FIXED_VERIFY_WIDTHS (a
    comma list of 3 and/or 4) overrides both.
    """

    raw = os.environ.get(FIXED_VERIFY_WIDTHS_ENV, "").strip()
    if raw:
        try:
            widths = tuple(sorted({int(part) for part in raw.split(",") if part.strip()}))
        except ValueError:
            widths = ()
        if not widths or not set(widths) <= _SUPPORTED_FIXED_VERIFY_WIDTHS:
            raise ValueError(
                f"{FIXED_VERIFY_WIDTHS_ENV} must list widths from {{3, 4}}; got {raw!r}"
            )
        return widths
    return (3, 4) if is_qwen4_moe_config(config) else (4,)


def _runtime_config(runtime: Any) -> dict[str, Any]:
    """The model_type pair of a built runtime, for fixed_verify_widths_for_config."""

    model = getattr(runtime, "model", None)
    text_model = getattr(model, "language_model", model)
    args = getattr(getattr(text_model, "model", None), "args", None)
    return {
        "model_type": getattr(model, "model_type", None),
        "text_config": {"model_type": getattr(args, "model_type", None)},
    }


def _text_model(runtime: Any):
    return getattr(runtime.model, "language_model", runtime.model)


def _inner(runtime: Any):
    return _text_model(runtime).model


def _prepare_compiled_verify_aux(self: Any, input_ids, cache) -> mx.array:
    """Materialize the one host-backed PLE embedding before graph dispatch."""

    inner = _inner(self)
    layer_index = int(inner._ple_stage_idx)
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

    __slots__ = ("_gather", "_output_dim", "_prefetch", "_prompt_tail", "_rows")

    def __init__(self, *, prompt_tail, rows, gather, output_dim, prefetch=None):
        self._prompt_tail = prompt_tail
        self._rows = rows
        self._gather = gather
        self._output_dim = output_dim
        self._prefetch = prefetch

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
    """Validate and bind the production sidecar gather once after prefill."""

    inner = _inner(self)
    layer_index = int(inner._ple_stage_idx)
    ple = inner.layers[layer_index].ple
    embedding = ple.ple_embedding
    sidecar = embedding.ngram_embedding._sidecar
    entry = cache[layer_index]
    previous = entry[ple.NGRAM_IDX]
    observed = (
        int(embedding.context_len),
        int(embedding.ngram_size),
        int(embedding.heads_per_ngram),
        tuple(previous.shape),
        previous.dtype,
        int(inner.args.ple_embed_dim),
    )
    hidden_size = int(inner.args.hidden_size)
    ple_embed_dim = int(inner.args.ple_embed_dim)
    heads_per_ngram = int(embedding.heads_per_ngram)
    production = hidden_size in (2048, 2560)
    internally_consistent = (
        observed[0:2] == (2, 3)
        and heads_per_ngram > 0
        and observed[3] == (1, 2)
        and observed[4] == mx.int64
        and ple_embed_dim == hidden_size
        and ple_embed_dim % (2 * heads_per_ngram) == 0
    )
    exact = (
        internally_consistent
        and heads_per_ngram == 8
        and (ple_embed_dim // (2 * heads_per_ngram)) % 32 == 0
        if production
        else internally_consistent
    )
    if sidecar is None or not exact:
        raise ValueError(
            f"qwen4 fixed-M4 sidecar auxiliary geometry mismatch: {observed}"
        )
    mult, sizes, offs = embedding._np_consts()
    const_shapes = tuple(tuple(value.shape) for value in (mult, sizes, offs))
    if const_shapes != ((3,), (2 * observed[2],), (2 * observed[2],)):
        raise ValueError(
            f"qwen4 fixed-M4 sidecar auxiliary constants mismatch: {const_shapes}"
        )
    maps = getattr(sidecar, "_maps", None)
    if production or isinstance(maps, dict):
        dim_per_head = ple_embed_dim // (2 * heads_per_ngram)
        if not isinstance(maps, dict) or any(
            name not in maps for name in ("weight", "scales", "biases")
        ):
            raise ValueError(
                "qwen4 fixed-M4 sidecar auxiliary storage mismatch: missing maps"
            )
        bits = int(sidecar.bits)
        group_size = int(sidecar.group_size)
        weight_shape = tuple(maps["weight"][0].shape[1:])
        weight_dtype = maps["weight"][1]
        scales_shape = tuple(maps["scales"][0].shape[1:])
        scales_dtype = maps["scales"][1]
        biases_shape = tuple(maps["biases"][0].shape[1:])
        biases_dtype = maps["biases"][1]
        valid_storage = (
            bits == 4
            and group_size == 32
            and weight_shape == (dim_per_head // 8,)
            and weight_dtype == "U32"
            and scales_shape == (dim_per_head // 32,)
            and biases_shape == (dim_per_head // 32,)
            and scales_dtype in _VALID_SIDECAR_FLOAT_DTYPES
            and biases_dtype in _VALID_SIDECAR_FLOAT_DTYPES
            and scales_dtype == biases_dtype
        )
        if not valid_storage:
            storage = (
                bits,
                group_size,
                (
                    ("weight", weight_shape, weight_dtype),
                    ("scales", scales_shape, scales_dtype),
                    ("biases", biases_shape, biases_dtype),
                ),
            )
            raise ValueError(
                f"qwen4 fixed-M4 sidecar auxiliary storage mismatch: {storage}"
            )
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
    rows = partial(
        _ngram_rows_np,
        mult=mult,
        sizes=sizes,
        offs=offs,
        eos=int(embedding.eos_id),
        ngram_size=int(embedding.ngram_size),
        heads_per_ngram=int(embedding.heads_per_ngram),
    )
    return _FixedM4SidecarAux(
        prompt_tail=prompt_tail,
        rows=rows,
        gather=sidecar.gather_np,
        output_dim=int(inner.args.ple_embed_dim),
        prefetch=getattr(sidecar, "prefetch_rows_np", None),
    )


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
    with verify_capture_scope(), compiled_verify_ple_scope(compiled_aux):
        logits, hidden = text(
            input_ids,
            cache=cache,
            return_hidden=True,
        )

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


def install_qwen4_fixed_verify_route(
    runtime: Any, *, verify_widths: tuple[int, ...] | None = None
) -> dict[str, Any]:
    """Validate the Qwen4 state topology once and bind direct fixed-verify hooks."""

    if verify_widths is None:
        # The family's widths: (4,) for Flash Next, (3, 4) for qwen4_moe, or
        # the MTPLX_QWEN4_FIXED_VERIFY_WIDTHS override.
        verify_widths = fixed_verify_widths_for_config(_runtime_config(runtime))
    if isinstance(verify_widths, int) and not isinstance(verify_widths, bool):
        widths = (int(verify_widths),)
    else:
        widths = tuple(sorted({int(w) for w in verify_widths}))
    if not widths or widths[0] < 1 or widths[-1] > 8:
        raise ValueError(
            f"qwen4 fixed-verify widths must be within 1..8; got {verify_widths!r}"
        )

    inner = _inner(runtime)
    layers = tuple(inner.layers)
    linear = tuple(index for index, layer in enumerate(layers) if layer.is_linear)
    qsa = tuple(index for index, layer in enumerate(layers) if not layer.is_linear)
    ple = tuple(
        index for index, layer in enumerate(layers) if getattr(layer, "ple", None)
    )
    if (
        len(layers) != len(linear) + len(qsa)
        or not linear
        or not qsa
        or len(ple) != 1
        or not layers[ple[0]].is_linear
    ):
        raise ValueError("qwen4 fixed-M4 verifier requires mixed QSA/GDN and one PLE")

    args = inner.args
    hidden_size = int(args.hidden_size)
    production = hidden_size in (2048, 2560)
    if production:
        observed = (
            len(layers),
            len(linear),
            len(qsa),
            int(args.hc_count),
            int(args.indexer_compress_ratio),
        )
        expected = (48, 36, 12, 4, 4) if hidden_size == 2560 else (40, 30, 10, 4, 4)
        if observed != expected:
            raise ValueError(f"qwen4 fixed-M4 production geometry mismatch: {observed}")
    kernel_widths = widths

    extra = []
    for index in linear:
        names = _GDN_ROW_NAMES + (_PLE_ROW_NAMES if index == ple[0] else ())
        extra.append((index, names))

    runtime.forward_ar_capture = MethodType(_forward_ar_capture, runtime)
    runtime.prepare_compiled_verify_aux = MethodType(
        _prepare_compiled_verify_aux, runtime
    )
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
    runtime.qwen4_fixed_verify_widths = widths

    # W70 MTPLX_QWEN4_VERIFY_GLUE: contract-check and bit-exactness-probe the
    # armed glue items here -- model build, outside any mx.compile trace, the
    # same place every other fixed-M4 lane validates itself.  Contract misses
    # raise; exactness misses disable the item and log.  A no-op when the flag
    # is off (the import itself is cheap and has no MLX side effects).
    from mtplx.runtime_options import qwen4_verify_glue_enabled

    if qwen4_verify_glue_enabled():
        from mtplx import qwen4_verify_glue as _glue

        qsa_pairs = tuple((index, layers[index].self_attn) for index in qsa)
        if kernel_widths != (4,) and qwen4_verify_glue_enabled("qsa_rope"):
            from mtplx.kernels import qwen4_m4_rope as _rope

            _rope.install(qsa_pairs, rows=kernel_widths)
        runtime._mtplx_qwen4_verify_glue = _glue.install(
            qsa_pairs,
            rows=max(kernel_widths),
        )

    # The hyper-connection read at the verify width: three kernels proved bit
    # for bit against the compiled stock chain on this GPU, here, before the
    # first verify trace. A failed probe leaves the stock chain serving.
    from mtplx.kernels import hc_verify_read

    runtime._mtplx_hc_verify_read = hc_verify_read.install(inner, rows=kernel_widths)

    # The fixed bank's QSA selection around the score GEMM and argpartition:
    # two kernels proved against the compiled stock selector the same way.
    from mtplx.kernels import qsa_verify_select

    runtime._mtplx_qsa_verify_select = qsa_verify_select.install(
        inner, rows=kernel_widths
    )

    # The fixed bank's pooled-key row (mean, norm, rotation, select) in one
    # kernel before the stock bank write, proved against the compiled update.
    from mtplx.kernels import qsa_pooled_row

    runtime._mtplx_qsa_pooled_row = qsa_pooled_row.install(inner)

    if widths != (4,):
        report: dict[str, Any] = {
            "installed": True,
            "linear_layers": len(linear),
            "qsa_layers": len(qsa),
            "rows": list(widths),
            "rows_max": max(widths),
        }
    else:
        report = {
            "installed": True,
            "linear_layers": len(linear),
            "rows": 4,
        }
    runtime.qwen4_fixed_verify_report = report
    return report


__all__ = [
    "fixed_verify_widths_for_config",
    "install_qwen4_fixed_verify_route",
    "is_qwen4_fixed_verify_config",
    "qwen4_fixed_verify_enabled",
]
