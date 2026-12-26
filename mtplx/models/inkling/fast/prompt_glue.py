"""The prompt read's glue between the expert blocks and attention, as our launches.

A prompt chunk's layer visit reads its input from the closed residual blocks twice (once with the
attention query, once with the MLP query) and norms what it reads, and the chunk ends with one more
read and the final norm. The prompt path writes each read as MLX operations: a stack of the blocks, a
cast, a norm of every block row, the scores of the query against them, a scale, a softmax, the mix,
and then the input norm and a cast: about twelve MLX launches a read. ``input_norm`` runs it as one
high-occupancy ``<= 256``-thread launch (``192`` threads on layer 0's read-free norm at ``D = 2304``,
``256`` threads with exact ``bn8`` order on depth-read norms): coalesced ``vec4``/``float4`` loads and
stores, single-pass register-resident sources, and 1-barrier RMS reductions, matching MLX's bits at
every chunk width (33 to 4,096 rows, zero to four closed blocks, BF16/FP16 streams, BF16/FP16/FP32
partials).

The visit's attention head preparation (``k_sconv``, ``v_sconv``, Q/Rel/K L2 clips, V gain-free RMS
norm, global ``tau`` position scaling, and 3-row float32 conv tail updates) runs as one single
launch ``conv_heads`` (for both static sliding and dynamic global layers), reading strided slices of
joined projections directly without hidden copy launches and keeping ``k_conv`` / ``v_conv`` purely in
registers. Static short convolutions with optional residual addition (slots 2 and 3: ``attn_sconv``
and ``mlp_sconv``) run as one vectorized ``vec4``/``float4`` sliding-window launch ``short_conv`` that
also emits the fresh 3-row float32 tail.

Rollback switches (all default ON when ``MTPLX_INKLING_PROMPT_KERNELS`` is not disabled):
* ``MTPLX_INKLING_PROMPT_CONV_HEADS=0`` falls back to separate ``Convolution.__call__`` + ``heads``.
* ``MTPLX_INKLING_PROMPT_SHORT_CONV=0`` falls back to ``short_conv.convolve``.
* ``MTPLX_INKLING_PROMPT_INPUT_NORM=0`` falls back to ``fast/read.py``'s ``read(..., mode=0)``.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import os
import struct
from threading import Lock

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

_METAL = metal_beside(__file__)

PROMPT_MIN_ROWS = 33
CONV_HEADS_ENV = "MTPLX_INKLING_PROMPT_CONV_HEADS"
SHORT_CONV_ENV = "MTPLX_INKLING_PROMPT_SHORT_CONV"
INPUT_NORM_ENV = "MTPLX_INKLING_PROMPT_INPUT_NORM"
FP16_ENV = "MTPLX_INKLING_PROMPT_GLUE_FP16"

_CONV_HEADS_RB = 8
_CONV_HEADS_NSG = 4
_SHORT_CONV_RB = 8
_SHORT_CONV_TX = 64
_SHORT_CONV_TY = 2

_lock = Lock()
_counts: Counter = Counter()


def counts():
    with _lock:
        return dict(_counts)


def _count(key):
    with _lock:
        _counts[key] += 1
    if ".mlx." in key:  # a decline: also in the request's attention receipt and /health
        from .. import attention

        attention._note_route("prompt_glue." + key)


def enabled():
    return os.environ.get("MTPLX_INKLING_PROMPT_KERNELS", "ours").strip().lower() not in ("mlx", "0", "off", "stock")


def conv_heads_enabled() -> bool:
    """Whether the fused single-launch ``k_sconv + v_sconv + heads`` kernel is enabled (default ON)."""
    return os.environ.get(CONV_HEADS_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def short_conv_enabled() -> bool:
    """Whether the vectorized ``vec4``/``float4`` static prompt ``short_conv`` kernel is enabled.
    Default OFF on M5 Max (measured +1.2..2.7 ms/chunk median vs existing ``short_conv.convolve``);
    set ``MTPLX_INKLING_PROMPT_SHORT_CONV=1`` to enable."""
    return os.environ.get(SHORT_CONV_ENV, "0").strip().lower() not in ("0", "off", "false", "no", "")


def input_norm_fast_enabled() -> bool:
    """Whether the dedicated ``<= 256``-thread coalesced ``input_norm`` kernel is enabled (default ON)."""
    return os.environ.get(INPUT_NORM_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def fp16_enabled() -> bool:
    """Whether FP16 streams (M1-M4 FP16 packs) are served by prompt_glue kernels (default ON).

    BF16 streams (e.g. M5 packs) are always served independently of this switch.
    ``MTPLX_INKLING_PROMPT_GLUE_FP16=0`` disables FP16 prompt_glue without affecting BF16.
    """
    return os.environ.get(FP16_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def _stream_dtype_ok(dtype) -> bool:
    """Return True when ``dtype`` is an admitted 16-bit prompt_glue stream dtype."""
    if dtype == mx.bfloat16:
        return True
    if dtype == mx.float16:
        return fp16_enabled()
    return False


def min_rows():
    """Rows a call needs before these launches serve it: every row count under the prompt read's width-independent
    part (each row's result is its own, whatever the rows around it), else prompt chunks of more than 32 rows."""
    from .prompt_route import invariant_sums

    return 1 if invariant_sums() else PROMPT_MIN_ROWS


_STREAM_TYPES = (mx.bfloat16, mx.float16)
_ALL_FLOAT_TYPES = (mx.bfloat16, mx.float16, mx.float32)


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _divisor_bits(size: int, dynamic: bool) -> int:
    """The float32 divisor matching ``model.Convolution.__call__``."""
    return _f32_bits(math.sqrt((2 * size + 1) if dynamic else (size + 1)))


def _noread_threads(width: int) -> int:
    """Threadgroup size for read-free single-row RMS norm: ``<= 256`` threads (``192`` at ``D = 2304``,
    6 simdgroups x 3 chunks) preserving MLX's exact 32-lane x 4-element simdgroup reduction order."""
    ng = max(1, (int(width) + 127) // 128)
    if ng <= 6:
        nsg = ng
    elif ng % 6 == 0:
        nsg = 6
    elif ng % 4 == 0:
        nsg = 8 if ng >= 16 else 4
    else:
        nsg = min(ng, 8)
    return nsg * 32


def _input_norm_threads(width: int, noread: bool) -> int:
    """``<= 256`` threads for ``input_norm``: ``192`` at ``D = 2304`` when read-free, ``256`` (8 simdgroups)
    when performing the 1-query ``bn8`` depth read so every simdgroup maps 1:1 to a ``bn8`` slice."""
    return _noread_threads(width) if noread else 256


# --- shared Metal 3.1 helpers (pure C++14 / MSL 3.1, zero -Wall -Werror warnings) --------------------

_COMMON_HEADER = _METAL["_COMMON_HEADER"]


# --- depth read + input RMS norm (192-thread noread & 256-thread coalesced bn8 read) -----------------

INPUT_NORM_NOREAD = _METAL["INPUT_NORM_NOREAD"]

INPUT_NORM = _METAL["INPUT_NORM"]


@lru_cache(maxsize=2)
def _input_norm_kernel(noread: bool):
    if noread:
        return launch_limits.kernel(
            name="mtplx_inkling_prompt_input_norm_noread",
            input_names=["partial", "gain"],
            output_names=["out"],
            header=_COMMON_HEADER,
            source=INPUT_NORM_NOREAD,
        )
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_input_norm",
        input_names=["c0", "c1", "c2", "c3", "partial", "queries", "gain"],
        output_names=["out"],
        header=_COMMON_HEADER,
        source=INPUT_NORM,
    )


def _unserved(partial, closed, gain, where):
    if partial.ndim != 3 or partial.shape[1] < min_rows():
        return "rows"
    if not enabled():
        return "disabled"
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return "cpu"
    if len(closed) > 4:
        return "closed_blocks"
    width = partial.shape[-1]
    if width % 128 or width > 4096:
        return "width"
    if not _stream_dtype_ok(gain.dtype) or partial.dtype not in (gain.dtype, mx.float32):
        return "stream_dtype"
    if any(c.dtype != gain.dtype for c in closed):
        return "stream_dtype"
    if not closed and partial.dtype == mx.float32 and not input_norm_fast_enabled():
        return "stream_dtype"
    return None


def input_norm(partial, closed, query, gain, eps, where, stand_in=None):
    """``norm(read_blocks(closed, partial, query, eps, True)[..., 0, :], gain, eps)`` in the stream's
    16-bit type as one launch, or None when this call is not served (counted under ``where``). ``query``
    None: no depth read (the first layer), the partial itself is normed; ``stand_in`` is then any float32
    array."""
    reason = _unserved(partial, closed, gain, where)
    if reason is None and query is None and stand_in is None:
        reason = "stand_in"
    if reason is not None:
        _count(f"{where}.mlx.{reason}")
        return None
    if input_norm_fast_enabled():
        width = partial.shape[-1]
        total_rows = partial.shape[0] * partial.shape[1]
        noread = query is None
        if gain.shape == (width,) and all(c.shape == partial.shape for c in closed) and (
            noread or query.size == width
        ):
            stream = gain.dtype
            tpg = _input_norm_threads(width, noread)
            if noread:
                (out,) = _input_norm_kernel(True)(
                    inputs=[partial.reshape(total_rows, width), gain],
                    template=[
                        ("T16", stream),
                        ("PT", partial.dtype),
                        ("D", width),
                        ("TPG", tpg),
                        ("EPS", _f32_bits(eps)),
                    ],
                    grid=(total_rows * tpg, 1, 1),
                    threadgroup=(tpg, 1, 1),
                    output_shapes=[(total_rows, width)],
                    output_dtypes=[stream],
                )
            else:
                sources = len(closed) + 1
                stand_block = closed[0].reshape(total_rows, width) if closed else gain
                pad = [c.reshape(total_rows, width) for c in closed] + [stand_block] * (4 - len(closed))
                (out,) = _input_norm_kernel(False)(
                    inputs=[*pad, partial.reshape(total_rows, width), query.reshape(width), gain],
                    template=[
                        ("T16", stream),
                        ("PT", partial.dtype),
                        ("D", width),
                        ("S", sources),
                        ("TPG", tpg),
                        ("EPS", _f32_bits(eps)),
                        ("SCALE", _f32_bits(width ** -0.5)),
                    ],
                    grid=(total_rows * tpg, 1, 1),
                    threadgroup=(tpg, 1, 1),
                    output_shapes=[(total_rows, width)],
                    output_dtypes=[stream],
                )
            _count(f"{where}.ours")
            return out.reshape(partial.shape)
    from ..launch_limits import GroupRefused
    from .read import read

    try:
        (out,) = read(partial, closed, query, eps, mode=0, gains=[gain], f32_stand_in=stand_in)
    except GroupRefused:  # issue #706: the read's thread group is above this GPU's limit for its pipeline
        _count(f"{where}.mlx.threadgroup")
        return None
    _count(f"{where}.ours")
    return out.reshape(partial.shape)


# --- fused single-launch k_sconv + v_sconv + heads (static sliding & dynamic global) -----------------

_CONV_HEADS_BODY = _METAL["_CONV_HEADS_BODY"]

_STATIC_CONV_ACC = """
            if (FORM == 0) {
                for (uint j = 0u; j < uint(SIZE); ++j) {
                    for (uint e = 0u; e < 4u; ++e) {
                        acc[e] += hist[j][e] * w[j][e];
                    }
                }
            } else {
                for (uint j = 0u; j < uint(SIZE); ++j) {
                    for (uint e = 0u; e < 4u; ++e) {
                        acc[e] = metal::fma(hist[j][e], w[j][e], acc[e]);
                    }
                }
            }
"""


def _dynamic_conv_acc(chg_name: str) -> str:
    return f"""
            // Newest tap first, each op in its own statement matching Convolution.__call__.
            for (uint lag = 0u; lag < uint(SIZE); ++lag) {{
                const float chg = static_cast<float>({chg_name}[(size_t(r) * uint(KH) + h) * uint(SIZE) + lag]);
                for (uint e = 0u; e < 4u; ++e) {{
                    const float coeff = w[lag][e] + chg;
                    const float prod = hist[keep - lag][e] * coeff;
                    acc[e] = acc[e] + prod;
                }}
            }}
"""


def conv_heads_source(dynamic: bool) -> str:
    """Metal kernel body for ``mtplx_inkling_prompt_conv_heads`` (static or dynamic)."""
    k_acc = _dynamic_conv_acc("kchg") if dynamic else _STATIC_CONV_ACC
    v_acc = _dynamic_conv_acc("vchg") if dynamic else _STATIC_CONV_ACC
    return _CONV_HEADS_BODY.replace("/*K_CONV_ACC*/", k_acc).replace("/*V_CONV_ACC*/", v_acc)


@lru_cache(maxsize=2)
def _conv_heads_kernel(dynamic: bool):
    inputs = ["qlin", "rlin", "klin", "vlin", "kprev", "vprev", "kw", "vw"]
    if dynamic:
        inputs += ["kchg", "vchg"]
    inputs += ["qscale", "rscale", "offset"]
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_conv_heads_dynamic" if dynamic else "mtplx_inkling_prompt_conv_heads_static",
        input_names=inputs,
        output_names=["q", "rel", "k", "v", "ktail", "vtail"],
        header=_COMMON_HEADER,
        source=conv_heads_source(dynamic),
        ensure_row_contiguous=False,
    )


def conv_heads(layer, q_lin, r_lin, k_lin, v_lin, k_input, v_input, conv, offset):
    """Fused single-launch ``k_sconv + v_sconv + heads`` for single-batch prompt chunks (both static
    sliding and dynamic global layers).

    Returns ``(q, rel, k, v, k_tail, v_tail)`` with ``q`` ``(1, W, QH, HD)``, ``rel`` ``(1, W, QH, RD)``,
    ``k``/``v`` ``(1, W, KH, HD)``, and fresh float32 conv tails ``(1, SIZE - 1, KH * HD)``; or ``None``
    when this call is not served (counted).
    """
    if not conv_heads_enabled() or not enabled():
        _count("conv_heads.mlx.disabled")
        return None
    if (
        q_lin.ndim != 3
        or r_lin.ndim != 3
        or k_lin.ndim != 3
        or v_lin.ndim != 3
        or q_lin.shape[0] != 1
    ):
        _count("conv_heads.mlx.shape")
        return None
    rows = q_lin.shape[1]
    if rows < min_rows():
        _count("conv_heads.mlx.rows")
        return None
    if r_lin.shape[:2] != (1, rows) or k_lin.shape[:2] != (1, rows) or v_lin.shape[:2] != (1, rows):
        _count("conv_heads.mlx.shape")
        return None
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        _count("conv_heads.mlx.cpu")
        return None
    if isinstance(offset, mx.array) and offset.ndim > 0:
        _count("conv_heads.mlx.offset")
        return None
    if (
        not _stream_dtype_ok(q_lin.dtype)
        or r_lin.dtype != q_lin.dtype
        or k_lin.dtype != q_lin.dtype
        or v_lin.dtype != q_lin.dtype
        or layer.q_scale.dtype != q_lin.dtype
        or layer.r_scale.dtype != q_lin.dtype
    ):
        _count("conv_heads.mlx.stream_dtype")
        return None

    cfg = layer.cfg
    q_heads, head_dim = layer.q_scale.shape
    rel_dim = layer.r_scale.shape[1]
    kv_heads = k_lin.shape[-1] // head_dim if head_dim else 0
    kv_width = kv_heads * head_dim
    if (
        head_dim != 128
        or kv_heads <= 0
        or not (0 < rel_dim <= 64)
        or q_lin.shape[-1] != q_heads * head_dim
        or r_lin.shape[-1] != q_heads * rel_dim
        or k_lin.shape[-1] != kv_width
        or v_lin.shape[-1] != kv_width
    ):
        _count("conv_heads.mlx.geometry")
        return None

    conv0, conv1 = layer.convs[0], layer.convs[1]
    size = conv0.size
    if (
        conv1.size != size
        or size < 2
        or (conv0.dynamic is None) != (conv1.dynamic is None)
        or conv0.weight.ndim != 2
        or conv1.weight.ndim != 2
        or conv0.weight.dtype != mx.float32
        or conv1.weight.dtype != mx.float32
        or conv0.weight.shape != (size, kv_width)
        or conv1.weight.shape != (size, kv_width)
    ):
        _count("conv_heads.mlx.conv_geometry")
        return None

    k_prev, v_prev = conv[0], conv[1]
    if k_prev is not None and (
        k_prev.ndim != 3 or k_prev.dtype != mx.float32 or k_prev.shape != (1, size - 1, kv_width)
    ):
        _count("conv_heads.mlx.tail")
        return None
    if v_prev is not None and (
        v_prev.ndim != 3 or v_prev.dtype != mx.float32 or v_prev.shape != (1, size - 1, kv_width)
    ):
        _count("conv_heads.mlx.tail")
        return None

    from .. import short_conv as sc

    if sc._route() != "candidate":
        _count("conv_heads.mlx.conv_route")
        return None

    dynamic = conv0.dynamic is not None
    if dynamic:
        if (
            k_input is None
            or v_input is None
            or k_input.ndim != 3
            or v_input.ndim != 3
            or k_input.shape[:2] != (1, rows)
            or v_input.shape[:2] != (1, rows)
        ):
            _count("conv_heads.mlx.drive")
            return None
        d0_rows = conv0.dynamic.codes.shape[0] if hasattr(conv0.dynamic, "codes") else conv0.dynamic.shape[0]
        d1_rows = conv1.dynamic.codes.shape[0] if hasattr(conv1.dynamic, "codes") else conv1.dynamic.shape[0]
        if d0_rows != kv_heads * size or d1_rows != kv_heads * size:
            _count("conv_heads.mlx.conv_dynamic")
            return None
        from ..model import linear as model_linear

        k_change = model_linear(k_input, conv0.dynamic)
        v_change = model_linear(v_input, conv1.dynamic)
        if (
            k_change.shape != (1, rows, kv_heads * size)
            or v_change.shape != (1, rows, kv_heads * size)
            or k_change.dtype != v_change.dtype
            or k_change.dtype not in _ALL_FLOAT_TYPES
        ):
            _count("conv_heads.mlx.conv_dynamic")
            return None
        form = 0
    else:
        form_name = sc._proven(q_lin.dtype, None, kv_width, 1, size)
        if form_name not in sc.FORMS:
            _count("conv_heads.mlx.unproven")
            return None
        form = sc.FORMS.index(form_name)
        k_change = v_change = None

    glob = not layer.sliding
    template = [
        ("T", q_lin.dtype),
        ("QH", q_heads),
        ("KH", kv_heads),
        ("HD", head_dim),
        ("RD", rel_dim),
        ("SIZE", size),
        ("RB", _CONV_HEADS_RB),
        ("NSG", _CONV_HEADS_NSG),
        ("GLOBAL", glob),
        ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
        ("HAS_KPREV", k_prev is not None),
        ("HAS_VPREV", v_prev is not None),
        ("FORM", form),
        ("DIVISOR", _divisor_bits(size, dynamic)),
        ("QK_LIMIT", _f32_bits(cfg["qk_l2_clip_threshold"])),
        ("REL_LIMIT", _f32_bits(cfg["rel_l2_clip_threshold"])),
        ("CLIP_EPS", _f32_bits(1e-6)),
        ("NORM_EPS", _f32_bits(layer.eps)),
        ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])),
        ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
    ]
    # Use zero-copy 2D [0] views so non-contiguous slices of joined projections never trigger MLX copies.
    inputs = [
        q_lin[0],
        r_lin[0],
        k_lin[0],
        v_lin[0],
        conv0.weight if k_prev is None else k_prev[0],
        conv1.weight if v_prev is None else v_prev[0],
        conv0.weight,
        conv1.weight,
    ]
    if dynamic:
        inputs += [k_change[0], v_change[0]]
    inputs += [layer.q_scale, layer.r_scale, mx.array([int(offset)], dtype=mx.int32)]

    slots = q_heads + 2 * kv_heads
    rows_per_tg = _CONV_HEADS_NSG * _CONV_HEADS_RB
    row_tgs = -(-rows // rows_per_tg)
    tpg = _CONV_HEADS_NSG * 32
    q, rel, k, v, ktail, vtail = _conv_heads_kernel(dynamic)(
        inputs=inputs,
        template=template,
        grid=(row_tgs * tpg, slots, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[
            (rows, q_heads, head_dim),
            (rows, q_heads, rel_dim),
            (rows, kv_heads, head_dim),
            (rows, kv_heads, head_dim),
            (size - 1, kv_width),
            (size - 1, kv_width),
        ],
        output_dtypes=[q_lin.dtype, q_lin.dtype, q_lin.dtype, q_lin.dtype, mx.float32, mx.float32],
    )
    _count("conv_heads.ours." + ("global" if glob else "window"))
    return (
        q.reshape(1, rows, q_heads, head_dim),
        rel.reshape(1, rows, q_heads, rel_dim),
        k.reshape(1, rows, kv_heads, head_dim),
        v.reshape(1, rows, kv_heads, head_dim),
        ktail.reshape(1, size - 1, kv_width),
        vtail.reshape(1, size - 1, kv_width),
    )


# --- vectorized static short_conv (+ optional residual) for prompt chunks (slots 2 & 3) --------------

_SHORT_CONV_BODY = _METAL["_SHORT_CONV_BODY"]

_SHORT_CONV_PLAIN_OUT = """
        for (uint e = 0u; e < 4u; ++e) {
            const float total = hist[keep][e] + acc[e];
            const float value = total / div;
            out_v[e] = static_cast<U>(static_cast<T>(value));
        }
"""

_SHORT_CONV_RESIDUAL_OUT = _METAL["_SHORT_CONV_RESIDUAL_OUT"]


def short_conv_source(residual: bool) -> str:
    """Metal kernel body for vectorized prompt static short convolution (+ optional residual)."""
    return _SHORT_CONV_BODY.replace(
        "/*SHORT_CONV_OUT*/", _SHORT_CONV_RESIDUAL_OUT if residual else _SHORT_CONV_PLAIN_OUT
    )


@lru_cache(maxsize=2)
def _short_conv_kernel(residual: bool):
    inputs = ["x", "prev", "weight"] + (["add"] if residual else [])
    return launch_limits.kernel(
        name="mtplx_inkling_prompt_short_conv_residual" if residual else "mtplx_inkling_prompt_short_conv",
        input_names=inputs,
        output_names=["out", "tail"],
        header=_COMMON_HEADER,
        source=short_conv_source(residual),
        ensure_row_contiguous=False,
    )


def short_conv(x, prev, weight, add=None, out_dtype=None):
    """Vectorized single-batch static prompt short convolution (+ optional residual step) and fresh
    float32 3-row tail in one launch, or ``None`` when not served (counted).

    Matches ``model.Convolution.__call__`` bit-for-bit on BF16 and FP16 streams.
    """
    if not short_conv_enabled() or not enabled():
        _count("short_conv.mlx.disabled")
        return None
    if x.ndim != 3 or x.shape[0] != 1:
        _count("short_conv.mlx.shape")
        return None
    rows, width = x.shape[1], x.shape[2]
    if rows < min_rows():
        _count("short_conv.mlx.rows")
        return None
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        _count("short_conv.mlx.cpu")
        return None
    if x.dtype not in _STREAM_TYPES:
        _count("short_conv.mlx.stream_dtype")
        return None
    if width <= 0 or width % 4 != 0:
        _count("short_conv.mlx.width")
        return None
    if weight.ndim != 2 or weight.dtype != mx.float32 or weight.shape[0] < 2 or weight.shape[1] != width:
        _count("short_conv.mlx.weight")
        return None
    size = weight.shape[0]
    if prev is not None and (
        prev.ndim != 3 or prev.dtype != mx.float32 or prev.shape != (1, size - 1, width)
    ):
        _count("short_conv.mlx.tail")
        return None
    residual = out_dtype is not None
    if residual:
        if out_dtype not in _ALL_FLOAT_TYPES:
            _count("short_conv.mlx.residual")
            return None
        if add is not None and (add.shape != x.shape or add.dtype not in _ALL_FLOAT_TYPES):
            _count("short_conv.mlx.residual")
            return None

    from .. import short_conv as sc

    if sc._route() != "candidate":
        _count("short_conv.mlx.conv_route")
        return None
    form_name = sc._proven(x.dtype, None, width, 1, size)
    if form_name not in sc.FORMS:
        _count("short_conv.mlx.unproven")
        return None
    form = sc.FORMS.index(form_name)

    target_dtype = out_dtype if residual else x.dtype
    template = [
        ("T", x.dtype),
        ("U", target_dtype),
        ("SIZE", size),
        ("RB", _SHORT_CONV_RB),
        ("HAS_PREV", prev is not None),
        ("FORM", form),
        ("DIVISOR", _divisor_bits(size, False)),
    ]
    inputs = [x[0], weight if prev is None else prev[0], weight]
    if residual:
        template.append(("HAS_ADD", add is not None))
        inputs.append(x[0] if add is None else add[0])

    w4 = width // 4
    col_tgs = -(-w4 // _SHORT_CONV_TX)
    row_tgs = -(-rows // (_SHORT_CONV_TY * _SHORT_CONV_RB))
    out, tail = _short_conv_kernel(residual)(
        inputs=inputs,
        template=template,
        grid=(col_tgs * _SHORT_CONV_TX, row_tgs * _SHORT_CONV_TY, 1),
        threadgroup=(_SHORT_CONV_TX, _SHORT_CONV_TY, 1),
        output_shapes=[(rows, width), (size - 1, width)],
        output_dtypes=[target_dtype, mx.float32],
    )
    _count("short_conv.ours.residual" if residual else "short_conv.ours")
    return out.reshape(1, rows, width), tail.reshape(1, size - 1, width)


# --- the visit's head step: query, relative and key clips, the value norm, the position scale ----------

HEADS = _METAL["HEADS"]


_heads_kernel_cache = {}


def _heads_kernel():
    kernel = _heads_kernel_cache.get("k")
    if kernel is None:
        kernel = launch_limits.kernel(
            name="mtplx_inkling_prompt_heads",
            input_names=["qlin", "rlin", "kc", "vc", "qscale", "rscale", "offset"],
            output_names=["q", "rel", "k", "v"],
            header=_COMMON_HEADER,
            source=HEADS,
            ensure_row_contiguous=False,
        )
        _heads_kernel_cache["k"] = kernel
    return kernel


def heads(layer, q_lin, r_lin, k_conv, v_conv, offset):
    """The visit's clips, value norm and position scale (``model.Layer.attention`` after its projections
    and convolutions) as one launch, or None when this call is not served (counted). Returns ``q``
    ``(1, W, QH, HD)``, ``rel`` ``(1, W, QH, RD)``, ``k`` and ``v`` ``(1, W, KH, HD)``."""
    cfg = layer.cfg
    rows = q_lin.shape[1]
    q_heads, head_dim = layer.q_scale.shape
    rel_dim = layer.r_scale.shape[1]
    kv_heads = k_conv.shape[-1] // head_dim
    reason = None
    if rows < min_rows():
        reason = "rows"
    elif not enabled():
        reason = "disabled"
    elif not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        reason = "cpu"
    elif (
        not _stream_dtype_ok(q_lin.dtype)
        or k_conv.dtype != q_lin.dtype
        or v_conv.dtype != q_lin.dtype
        or r_lin.dtype != q_lin.dtype
        or layer.q_scale.dtype != q_lin.dtype
        or layer.r_scale.dtype != q_lin.dtype
    ):
        reason = "stream_dtype"
    elif head_dim != 128 or q_lin.shape[-1] != q_heads * head_dim or r_lin.shape[-1] != q_heads * rel_dim:
        reason = "geometry"
    if reason is not None:
        _count(f"heads.mlx.{reason}")
        return None
    glob = not layer.sliding
    template = [
        ("T", q_lin.dtype), ("QH", q_heads), ("KH", kv_heads), ("HD", head_dim), ("RD", rel_dim),
        ("GLOBAL", glob), ("VNORM", bool(cfg["use_value_norm_no_gamma"])),
        ("QK_LIMIT", _f32_bits(cfg["qk_l2_clip_threshold"])), ("REL_LIMIT", _f32_bits(cfg["rel_l2_clip_threshold"])),
        ("CLIP_EPS", _f32_bits(1e-6)), ("NORM_EPS", _f32_bits(layer.eps)),
        ("LOG_FLOOR", _f32_bits(cfg["log_scaling_n_floor"])), ("LOG_ALPHA", _f32_bits(cfg["log_scaling_alpha"])),
    ]
    slots = q_heads + 2 * kv_heads
    per_group = 8
    groups = -(-rows * slots // per_group)
    q, rel, k, v = _heads_kernel()(
        inputs=[q_lin[0], r_lin[0], k_conv[0], v_conv[0],
                layer.q_scale, layer.r_scale, mx.array([int(offset)], dtype=mx.int32)],
        template=template,
        grid=(groups * per_group * 32, 1, 1),
        threadgroup=(per_group * 32, 1, 1),
        output_shapes=[(rows, q_heads, head_dim), (rows, q_heads, rel_dim), (rows, kv_heads, head_dim),
                       (rows, kv_heads, head_dim)],
        output_dtypes=[q_lin.dtype] * 4,
    )
    _count("heads.ours." + ("global" if glob else "window"))
    return (q.reshape(1, rows, q_heads, head_dim), rel.reshape(1, rows, q_heads, rel_dim),
            k.reshape(1, rows, kv_heads, head_dim), v.reshape(1, rows, kv_heads, head_dim))


# --- the output gate ---------------------------------------------------------------------------------

GATE = _METAL["GATE"]

_gate_kernel_cache = {}


def _gate_kernel():
    kernel = _gate_kernel_cache.get("k")
    if kernel is None:
        kernel = launch_limits.kernel(
            name="mtplx_inkling_prompt_output_gate",
            input_names=["h", "g"],
            output_names=["x"],
            source=GATE,
            ensure_row_contiguous=False,
        )
        _gate_kernel_cache["k"] = kernel
    return kernel


def output_gate(h, gate_lin):
    """``(h.transpose(0, 2, 1, 3).reshape(1, rows, -1).astype(float32) * sigmoid(gate_lin.astype(float32)))
    .astype(h.dtype)`` as one launch, ``h`` as attend returns it ``(1, QH, rows, HD)``; or None when this call is
    not served (counted)."""
    reason = None
    if h.ndim != 4 or gate_lin.ndim != 3 or h.shape[0] != 1 or gate_lin.shape[0] != 1:
        reason = "shape"
    elif h.shape[2] < min_rows():
        reason = "rows"
    elif not enabled():
        reason = "disabled"
    elif not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        reason = "cpu"
    elif not _stream_dtype_ok(h.dtype) or gate_lin.dtype != h.dtype:
        reason = "stream_dtype"
    elif gate_lin.shape[1] != h.shape[2] or gate_lin.shape[2] != h.shape[1] * h.shape[3]:
        reason = "geometry"
    if reason is not None:
        _count(f"gate.mlx.{reason}")
        return None
    _, heads_, rows, head_dim = h.shape
    total = rows * heads_ * head_dim
    (x,) = _gate_kernel()(
        inputs=[h, gate_lin],
        template=[("T", h.dtype), ("QH", heads_), ("HD", head_dim)],
        grid=(-(-total // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, heads_ * head_dim)],
        output_dtypes=[h.dtype],
    )
    _count("gate.ours")
    return x


# --- offline Metal 3.1 shader export for CPU-only verification ---------------------------------------


def all_metal_shaders() -> list[tuple[str, str]]:
    """Return standalone Metal 3.1 translation units for every custom kernel in this module.

    Used by offline ``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror`` compilation checks
    without executing any GPU workload.
    """
    preamble = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "using bfloat16_t = bfloat;\n"
        + _COMMON_HEADER
    )
    div_static = _divisor_bits(4, False)
    div_dyn = _divisor_bits(4, True)
    qk_lim = _f32_bits(22.627416997969522)
    rel_lim = _f32_bits(8.0)
    eps_bits = _f32_bits(1e-6)
    floor_bits = _f32_bits(8192.0)
    alpha_bits = _f32_bits(0.1)
    scale_2304 = _f32_bits(2304 ** -0.5)
    scale_128 = _f32_bits(128 ** -0.5)

    shaders: list[tuple[str, str]] = []

    # 1a. mtplx_inkling_prompt_input_norm_noread (192 threads at D=2304, BF16/FP16, PT=T16/float)
    shaders.append((
        "mtplx_inkling_prompt_input_norm_noread",
        preamble + f"""
template <typename T16, typename PT, int D, int TPG, uint EPS>
kernel void mtplx_inkling_prompt_input_norm_noread_impl(
    const device PT* partial [[buffer(0)]],
    const device T16* gain [[buffer(1)]],
    device T16* out [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{INPUT_NORM_NOREAD}
}}
template [[host_name("input_norm_noread_bf16_2304")]] kernel void
mtplx_inkling_prompt_input_norm_noread_impl<bfloat16_t, bfloat16_t, 2304, 192, {eps_bits}u>(
    const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, uint3, uint, uint);
template [[host_name("input_norm_noread_fp16_f32_2304")]] kernel void
mtplx_inkling_prompt_input_norm_noread_impl<half, float, 2304, 192, {eps_bits}u>(
    const device float*, const device half*, device half*, uint3, uint, uint);
""",
    ))

    # 1b. mtplx_inkling_prompt_input_norm (depth-read + norm, S=1/2/5, BF16/FP16, PT=T16/float)
    shaders.append((
        "mtplx_inkling_prompt_input_norm",
        preamble + f"""
template <typename T16, typename PT, int D, int S, int TPG, uint EPS, uint SCALE>
kernel void mtplx_inkling_prompt_input_norm_impl(
    const device T16* c0 [[buffer(0)]],
    const device T16* c1 [[buffer(1)]],
    const device T16* c2 [[buffer(2)]],
    const device T16* c3 [[buffer(3)]],
    const device PT* partial [[buffer(4)]],
    const device float* queries [[buffer(5)]],
    const device T16* gain [[buffer(6)]],
    device T16* out [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{INPUT_NORM}
}}
template [[host_name("input_norm_read_bf16_f32_s5_2304")]] kernel void
mtplx_inkling_prompt_input_norm_impl<bfloat16_t, float, 2304, 5, 256, {eps_bits}u, {scale_2304}u>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device float*, const device float*, const device bfloat16_t*, device bfloat16_t*, uint3, uint, uint);
template [[host_name("input_norm_read_fp16_s2_2304")]] kernel void
mtplx_inkling_prompt_input_norm_impl<half, half, 2304, 2, 256, {eps_bits}u, {scale_2304}u>(
    const device half*, const device half*, const device half*, const device half*,
    const device half*, const device float*, const device half*, device half*, uint3, uint, uint);
template [[host_name("input_norm_read_bf16_s1_128")]] kernel void
mtplx_inkling_prompt_input_norm_impl<bfloat16_t, bfloat16_t, 128, 1, 256, {eps_bits}u, {scale_128}u>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device float*, const device bfloat16_t*, device bfloat16_t*, uint3, uint, uint);
""",
    ))

    # 2a. mtplx_inkling_prompt_conv_heads_static (BF16/FP16, cold/warm, FORM=0/1, VNORM=true/false)
    shaders.append((
        "mtplx_inkling_prompt_conv_heads_static",
        preamble + f"""
template <typename T, int QH, int KH, int HD, int RD, int SIZE, int RB, int NSG,
          bool GLOBAL, bool VNORM, bool HAS_KPREV, bool HAS_VPREV, int FORM,
          uint DIVISOR, uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS,
          uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_prompt_conv_heads_static_impl(
    const device T* qlin [[buffer(0)]],
    const constant int* qlin_shape [[buffer(1)]],
    const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]],
    const constant int64_t* rlin_strides [[buffer(4)]],
    const device T* klin [[buffer(5)]],
    const constant int64_t* klin_strides [[buffer(6)]],
    const device T* vlin [[buffer(7)]],
    const constant int64_t* vlin_strides [[buffer(8)]],
    const device float* kprev [[buffer(9)]],
    const constant int64_t* kprev_strides [[buffer(10)]],
    const device float* vprev [[buffer(11)]],
    const constant int64_t* vprev_strides [[buffer(12)]],
    const device float* kw [[buffer(13)]],
    const constant int64_t* kw_strides [[buffer(14)]],
    const device float* vw [[buffer(15)]],
    const constant int64_t* vw_strides [[buffer(16)]],
    const device T* qscale [[buffer(17)]],
    const device T* rscale [[buffer(18)]],
    const device int* offset [[buffer(19)]],
    device T* q [[buffer(20)]],
    device T* rel [[buffer(21)]],
    device T* k [[buffer(22)]],
    device T* v [[buffer(23)]],
    device float* ktail [[buffer(24)]],
    device float* vtail [[buffer(25)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{conv_heads_source(False)}
}}
template [[host_name("conv_heads_static_bf16_cold")]] kernel void
mtplx_inkling_prompt_conv_heads_static_impl<bfloat16_t, 24, 8, 128, 16, 4, 8, 4, false, true, false, false, 0,
    {div_static}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device float*, device float*, uint3, uint, uint);
template [[host_name("conv_heads_static_fp16_warm_fma")]] kernel void
mtplx_inkling_prompt_conv_heads_static_impl<half, 24, 8, 128, 16, 4, 8, 4, false, false, true, true, 1,
    {div_static}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*, device half*,
    device float*, device float*, uint3, uint, uint);
""",
    ))

    # 2b. mtplx_inkling_prompt_conv_heads_dynamic (BF16/FP16, global=true, cold/warm)
    shaders.append((
        "mtplx_inkling_prompt_conv_heads_dynamic",
        preamble + f"""
template <typename T, typename CT, int QH, int KH, int HD, int RD, int SIZE, int RB, int NSG,
          bool GLOBAL, bool VNORM, bool HAS_KPREV, bool HAS_VPREV, int FORM,
          uint DIVISOR, uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS,
          uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_prompt_conv_heads_dynamic_impl(
    const device T* qlin [[buffer(0)]],
    const constant int* qlin_shape [[buffer(1)]],
    const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]],
    const constant int64_t* rlin_strides [[buffer(4)]],
    const device T* klin [[buffer(5)]],
    const constant int64_t* klin_strides [[buffer(6)]],
    const device T* vlin [[buffer(7)]],
    const constant int64_t* vlin_strides [[buffer(8)]],
    const device float* kprev [[buffer(9)]],
    const constant int64_t* kprev_strides [[buffer(10)]],
    const device float* vprev [[buffer(11)]],
    const constant int64_t* vprev_strides [[buffer(12)]],
    const device float* kw [[buffer(13)]],
    const constant int64_t* kw_strides [[buffer(14)]],
    const device float* vw [[buffer(15)]],
    const constant int64_t* vw_strides [[buffer(16)]],
    const device CT* kchg [[buffer(17)]],
    const device CT* vchg [[buffer(18)]],
    const device T* qscale [[buffer(19)]],
    const device T* rscale [[buffer(20)]],
    const device int* offset [[buffer(21)]],
    device T* q [[buffer(22)]],
    device T* rel [[buffer(23)]],
    device T* k [[buffer(24)]],
    device T* v [[buffer(25)]],
    device float* ktail [[buffer(26)]],
    device float* vtail [[buffer(27)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{conv_heads_source(True)}
}}
template [[host_name("conv_heads_dynamic_bf16_warm")]] kernel void
mtplx_inkling_prompt_conv_heads_dynamic_impl<bfloat16_t, bfloat16_t, 24, 8, 128, 16, 4, 8, 4, true, true, true, true, 0,
    {div_dyn}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    device float*, device float*, uint3, uint, uint);
template [[host_name("conv_heads_dynamic_fp16_cold")]] kernel void
mtplx_inkling_prompt_conv_heads_dynamic_impl<half, half, 24, 8, 128, 16, 4, 8, 4, true, true, false, false, 0,
    {div_dyn}u, {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device half*, const device half*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*, device half*,
    device float*, device float*, uint3, uint, uint);
""",
    ))

    # 3a. mtplx_inkling_prompt_short_conv (plain)
    shaders.append((
        "mtplx_inkling_prompt_short_conv",
        preamble + f"""
template <typename T, typename U, int SIZE, int RB, bool HAS_PREV, int FORM, uint DIVISOR>
kernel void mtplx_inkling_prompt_short_conv_impl(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]],
    const constant int64_t* weight_strides [[buffer(6)]],
    device U* out [[buffer(7)]],
    device float* tail [[buffer(8)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{short_conv_source(False)}
}}
template [[host_name("short_conv_bf16_cold")]] kernel void
mtplx_inkling_prompt_short_conv_impl<bfloat16_t, bfloat16_t, 4, 8, false, 0, {div_static}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device bfloat16_t*, device float*, uint3);
template [[host_name("short_conv_fp16_warm_fma")]] kernel void
mtplx_inkling_prompt_short_conv_impl<half, half, 4, 8, true, 1, {div_static}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device half*, device float*, uint3);
""",
    ))

    # 3b. mtplx_inkling_prompt_short_conv_residual (slots 2 & 3: boundary & non-boundary)
    shaders.append((
        "mtplx_inkling_prompt_short_conv_residual",
        preamble + f"""
template <typename T, typename A, typename U, int SIZE, int RB, bool HAS_PREV, int FORM,
          uint DIVISOR, bool HAS_ADD>
kernel void mtplx_inkling_prompt_short_conv_residual_impl(
    const device T* x [[buffer(0)]],
    const constant int* x_shape [[buffer(1)]],
    const constant int64_t* x_strides [[buffer(2)]],
    const device float* prev [[buffer(3)]],
    const constant int64_t* prev_strides [[buffer(4)]],
    const device float* weight [[buffer(5)]],
    const constant int64_t* weight_strides [[buffer(6)]],
    const device A* add [[buffer(7)]],
    const constant int64_t* add_strides [[buffer(8)]],
    device U* out [[buffer(9)]],
    device float* tail [[buffer(10)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{short_conv_source(True)}
}}
template [[host_name("short_conv_slot2_bf16_add")]] kernel void
mtplx_inkling_prompt_short_conv_residual_impl<bfloat16_t, bfloat16_t, float, 4, 8, true, 0, {div_static}u, true>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    device float*, device float*, uint3);
template [[host_name("short_conv_slot2_bf16_boundary")]] kernel void
mtplx_inkling_prompt_short_conv_residual_impl<bfloat16_t, bfloat16_t, float, 4, 8, false, 0, {div_static}u, false>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    device float*, device float*, uint3);
template [[host_name("short_conv_slot3_fp16_add")]] kernel void
mtplx_inkling_prompt_short_conv_residual_impl<half, float, half, 4, 8, true, 1, {div_static}u, true>(
    const device half*, const constant int*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    const device float*, const constant int64_t*,
    device half*, device float*, uint3);
""",
    ))

    # 4. mtplx_inkling_prompt_heads (updated strided vec4 fallback)
    shaders.append((
        "mtplx_inkling_prompt_heads",
        preamble + f"""
template <typename T, int QH, int KH, int HD, int RD, bool GLOBAL, bool VNORM,
          uint QK_LIMIT, uint REL_LIMIT, uint CLIP_EPS, uint NORM_EPS, uint LOG_FLOOR, uint LOG_ALPHA>
kernel void mtplx_inkling_prompt_heads_impl(
    const device T* qlin [[buffer(0)]],
    const constant int* qlin_shape [[buffer(1)]],
    const constant int64_t* qlin_strides [[buffer(2)]],
    const device T* rlin [[buffer(3)]],
    const constant int64_t* rlin_strides [[buffer(4)]],
    const device T* kc [[buffer(5)]],
    const constant int64_t* kc_strides [[buffer(6)]],
    const device T* vc [[buffer(7)]],
    const constant int64_t* vc_strides [[buffer(8)]],
    const device T* qscale [[buffer(9)]],
    const device T* rscale [[buffer(10)]],
    const device int* offset [[buffer(11)]],
    device T* q [[buffer(12)]],
    device T* rel [[buffer(13)]],
    device T* k [[buffer(14)]],
    device T* v [[buffer(15)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]])
{{
{HEADS}
}}
template [[host_name("heads_bf16_global")]] kernel void
mtplx_inkling_prompt_heads_impl<bfloat16_t, 24, 8, 128, 16, true, true,
    {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const device bfloat16_t*, const device int*,
    device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*,
    uint3, uint3, uint, uint);
template [[host_name("heads_fp16_window")]] kernel void
mtplx_inkling_prompt_heads_impl<half, 24, 8, 128, 16, false, false,
    {qk_lim}u, {rel_lim}u, {eps_bits}u, {eps_bits}u, {floor_bits}u, {alpha_bits}u>(
    const device half*, const constant int*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const constant int64_t*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*, device half*,
    uint3, uint3, uint, uint);
""",
    ))

    # 5. mtplx_inkling_prompt_output_gate
    shaders.append((
        "mtplx_inkling_prompt_output_gate",
        preamble + f"""
template <typename T, int QH, int HD>
kernel void mtplx_inkling_prompt_output_gate_impl(
    const device T* h [[buffer(0)]],
    const constant int64_t* h_strides [[buffer(1)]],
    const device T* g [[buffer(2)]],
    const constant int* g_shape [[buffer(3)]],
    const constant int64_t* g_strides [[buffer(4)]],
    device T* x [[buffer(5)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]])
{{
{GATE}
}}
template [[host_name("output_gate_bf16")]] kernel void
mtplx_inkling_prompt_output_gate_impl<bfloat16_t, 24, 128>(
    const device bfloat16_t*, const constant int64_t*,
    const device bfloat16_t*, const constant int*, const constant int64_t*,
    device bfloat16_t*, uint3);
template [[host_name("output_gate_fp16")]] kernel void
mtplx_inkling_prompt_output_gate_impl<half, 24, 128>(
    const device half*, const constant int64_t*,
    const device half*, const constant int*, const constant int64_t*,
    device half*, uint3);
""",
    ))

    return shaders
