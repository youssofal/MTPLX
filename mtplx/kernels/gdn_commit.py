"""A GDN layer's commit after a verify round, in one launch (launch cut ``gdn_commit``, class A).

A verify round that does not accept every draft commits the rows it keeps:
each pure-GDN layer goes back to its state from before the round and replays
the recurrence over the kept rows (``Qwen4ExpTextModel.commit_verified_window``).
The stock replay is six launches a layer, each waiting on the one before:
three copies (the kept slices of the captured key and value rows, the new
conv window), the beta sigmoid, the decay chain and the library's delta
recurrence, which also computes an output row nobody reads.  Flash-Next has
35 such layers, so three rounds of four pay about 210 launches between the
verify forward and the next one, on the host's clock: the next verify waits
for them.

This module replays a layer in one kernel, one threadgroup per value head:
the gates of the kept rows, the recurrence over them from the old state, and
the conv window that follows the last kept row.

EXACTNESS.  Every bit of the two states equals the stock replay's:

* the conv window is the last three rows of the old window followed by the
  kept input rows: values are moved, never computed;
* beta is read from the table of the standalone sigmoid at every 16-bit
  input, and the decay is evaluated with the library's own operators in the
  compiled chain's order: both are ``gdn_rows_fused``'s, proven there against
  the stock chain, the decay at all 65,536 inputs of every head of every
  layer it binds;
* the recurrence is the library kernel's statements with its lane layout (a
  lane owns four consecutive key columns, a simdgroup one state row), from
  the same captured rows the stock replay reads.  A state row after ``n``
  kept rows does not depend on anything a later row would add, and the
  output row the library also computes is not part of any state.

Nothing here is trusted from argument alone.  ``install`` compares the
kernel with the stock replay for every layer it binds, with the layer's own
gate parameters and element types, at 1, 2 and 3 kept rows (every commit of
the default four-row window).  A wider window can break after any number of
rows.  Those commits share one kernel that reads the number at run time, so a
break at a new place never builds a kernel while the user waits; it is
compared on random rows at ``ANY_KEEPS`` before it serves.  A layer or a
kernel that differs keeps the six launches and is counted.

Scope: batch 1, a float32 delta state, 1 to ``MAX_KEEP`` kept rows (the
four-row window of default decode and rounds of up to 128 copied rows).  Text and image turns commit the same layers.  The layer that carries the n-gram rows
keeps its own replay (a whole layer forward).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels import gdn_rows_fused as _rows
from mtplx.kernels import launch_cuts
from mtplx.kernels.first_use import remembered

CUT = "gdn_commit"

#: Kept rows the kernel replays: every window the product verifies (a round of copied words checks up to 128 rows).
MAX_KEEP = 128

_HV, _HK, _HD = _rows._HV, _rows._HK, _rows._HD
_C, _QK = _rows._C, _rows._QK
_ATTR = "_mtplx_gdn_commit"

_STATE: dict[str, Any] = {"installed": False, "layers": 0, "bound": 0, "reasons": {}}

_SOURCE = r"""
    constexpr int NSG = THREADS / 32;         // simdgroups in a threadgroup

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;   // one writer per q/k channel
    const size_t XS = (size_t)xnew_strides[0];         // elements between rows
    const size_t KS = (size_t)krow_strides[0];
    const size_t VS = (size_t)vrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];        // the flat states' steps: 1 for every
    const size_t DS = (size_t)dstate_strides[0];       // state a layer writes (see replay_step)

    threadgroup float decay[KEEP];
    threadgroup float beta[KEEP];

    // ---- the conv window after the kept rows: stream(t) is window row t
    //      for t < 3, else kept row t - 3 ----
    #define GDN_STREAM(t, g) ((t) < 3 ? state[(size_t)((t) * C + (g)) * SS] : xnew[(size_t)((t) - 3) * XS + (g)])
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[0 * C + g] = GDN_STREAM(KEEP + 0, g);
            state_out[1 * C + g] = GDN_STREAM(KEEP + 1, g);
            state_out[2 * C + g] = GDN_STREAM(KEEP + 2, g);
        }
    }
    #undef GDN_STREAM
    // the two gates of each kept row, one thread a row
    if (tid < (uint)KEEP) {
        const T a = arow[(size_t)tid * AS + hv];
        const T b = brow[(size_t)tid * BS + hv];
        decay[tid] = gdn_rows_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(b)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- delta recurrence over the kept rows: a simdgroup owns state rows
    //      sg, sg + NSG, ...; a lane owns four consecutive key columns ----
    float kr[KEEP][4];
    for (int t = 0; t < KEEP; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = (float)krow[(size_t)t * KS + hk * (uint)HD + 4u * lane + (uint)i];
        }
    }
    for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
        const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
        float st[4];
        const auto drow = dstate + srow * DS;          // this lane's four columns, DS apart
        for (int i = 0; i < 4; ++i) {
            st[i] = static_cast<float>(drow[(size_t)i * DS]);
        }
        for (int t = 0; t < KEEP; ++t) {
            const float g_t = decay[t];
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] * g_t;
                kv_mem += st[i] * kr[t][i];
            }
            kv_mem = simd_sum(kv_mem);

            const float delta = ((float)vrow[(size_t)t * VS + hv * (uint)HD + dv] - kv_mem) * beta[t];

            for (int i = 0; i < 4; ++i) {
                st[i] = st[i] + kr[t][i] * delta;
            }
        }
        for (int i = 0; i < 4; ++i) {
            dstate_out[srow + i] = static_cast<StT>(st[i]);
        }
    }
"""

# The same statements for any number of kept rows: the rows handed over are the kept ones, and a key is read where
# it is used instead of from an array whose size is part of the kernel.
_KEYS_AHEAD = """    float kr[KEEP][4];
    for (int t = 0; t < KEEP; ++t) {
        for (int i = 0; i < 4; ++i) {
            kr[t][i] = (float)krow[(size_t)t * KS + hk * (uint)HD + 4u * lane + (uint)i];
        }
    }
"""
_ANY_SOURCE = (
    "    const int KEEP = int(xnew_shape[0]);\n"
    + _SOURCE.replace(_KEYS_AHEAD, "    const device T* keys = krow + hk * (uint)HD + 4u * lane;\n")
    .replace("kr[t][i]", "(float)keys[(size_t)t * KS + (uint)i]")
    .replace("decay[KEEP];", f"decay[{MAX_KEEP}];").replace("beta[KEEP];", f"beta[{MAX_KEEP}];")
)


@lru_cache(maxsize=None)
def _kernel(threads: int, hv: int = _HV, hk: int = _HK, hd: int = _HD, any_count: bool = False):
    ops, why = _rows._library_ops()
    if ops is None:
        raise RuntimeError(why)
    hv_i, hk_i, hd_i, qk, _v_dim, c = _rows._dims(hv, hk, hd)
    hv_per_hk = hv_i // hk_i
    suffix = "" if (hv_i, hk_i, hd_i) == (_HV, _HK, _HD) else f"_hv{hv_i}_hk{hk_i}_hd{hd_i}"
    header = (
        ops
        + _rows._DECAY
        + f"constant constexpr int THREADS = {int(threads)};\n"
        + f"constant constexpr int C = {c};\n"
        + f"constant constexpr int QK = {qk};\n"
        + f"constant constexpr int HD = {hd_i};\n"
        + f"constant constexpr int HV_PER_HK = {hv_per_hk};\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_commit{'_any' if any_count else ''}_t{int(threads)}{suffix}",
        input_names=["xnew", "krow", "vrow", "arow", "brow", "state", "A_log", "dt_bias", "dstate", "beta_table"],
        output_names=["state_out", "dstate_out"],
        header=header,
        source=_ANY_SOURCE if any_count else _SOURCE,
        ensure_row_contiguous=False,
    )


def replay_step(
    qkv_rows: mx.array,
    k_rows: mx.array,
    v_rows: mx.array,
    a_rows: mx.array,
    b_rows: mx.array,
    conv_state: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    delta_state: mx.array,
    keep: int,
    *,
    threads: Optional[int] = None,
    any_count: Optional[bool] = None,
):
    """``(conv window [3, C], delta state [HV, HD, HD])`` after ``keep`` rows, one launch.

    ``qkv_rows [S, C]``, ``k_rows [S, QK]``, ``v_rows [S, HV*HD]``,
    ``a_rows`` and ``b_rows [S, HV]`` as a verify forward captured them (any
    row stride); ``conv_state [3, C]`` and ``delta_state [HV, HD, HD]``
    from before that forward.  Rows past ``keep`` are not read.
    """

    dtype = qkv_rows.dtype
    hv, hk, hd, qk, v_dim, c = _rows._infer_dims(qkv_rows, a_rows, int(delta_state.shape[-1]))
    if int(k_rows.shape[-1]) != qk or int(v_rows.shape[-1]) != v_dim or int(b_rows.shape[-1]) != hv:
        raise ValueError(
            f"inconsistent gdn_commit row widths: k={k_rows.shape}, v={v_rows.shape}, "
            f"a={a_rows.shape}, b={b_rows.shape}, expected qk={qk}, v_dim={v_dim}, hv={hv}"
        )
    keep_i = int(keep)
    if keep_i < 0:
        raise ValueError(f"keep must be >= 0, got {keep_i}")
    if keep_i == 0:
        return mx.contiguous(conv_state.reshape(3, c)), mx.contiguous(delta_state.reshape(hv, hd, hd))
    if threads is None:
        threads = _rows.serving_threads(qkv_rows.dtype)
    # The states as their flat reshape, read at the step MLX hands the kernel,
    # never through ``mx.contiguous`` (it copies a state whose recycled buffer
    # is 16 KB larger than the state, round to round differently: see
    # gdn_rows_fused.rows_step).
    if any_count is None:
        any_count = keep_i not in DEFAULT_KEEPS
    kept = slice(None, keep_i)
    return _kernel(int(threads), hv, hk, hd, any_count)(
        inputs=[
            qkv_rows[kept],
            k_rows[kept],
            v_rows[kept],
            a_rows[kept],
            b_rows[kept],
            conv_state.reshape(-1),
            A_log,
            dt_bias,
            delta_state.reshape(-1),
            _rows.beta_table(dtype),
        ],
        template=[("T", dtype), ("StT", delta_state.dtype), *([] if any_count else [("KEEP", keep_i)])],
        grid=(int(threads), 1, hv),
        threadgroup=(int(threads), 1, 1),
        output_shapes=[(3, c), (hv, hd, hd)],
        output_dtypes=[dtype, delta_state.dtype],
    )


def stock_replay(qkv, q, k, v, a, b, conv_pre, A_log, dt_bias, delta_pre, keep: int):
    """The stock replay's statements (``commit_verified_window``) on captured rows ``[1, S, ...]``."""

    from mlx_lm.models.gated_delta import gated_delta_update

    _, new_state = gated_delta_update(
        q[:, :keep], k[:, :keep], v[:, :keep], a[:, :keep], b[:, :keep],
        A_log, dt_bias, delta_pre, None, use_kernel=True,
    )
    conv_input = mx.concatenate([conv_pre, qkv[:, :keep]], axis=1)
    return mx.contiguous(conv_input[:, -3:, :]), new_state


# ---------------------------------------------------------------------------
# Proofs
# ---------------------------------------------------------------------------


def _captured_case(
    rows: int,
    dtype,
    seed: int,
    a_log_dtype,
    *,
    hv: int = _HV,
    hk: int = _HK,
    hd: int = _HD,
):
    """Captured rows of a verify forward as the layer keeps them, and the states from before it."""

    hv_i, hk_i, hd_i, _qk, v_dim, c = _rows._dims(hv, hk, hd)
    wide_cols = c + v_dim + 2 * hv_i
    keys = mx.random.split(mx.random.key(seed), 9)
    # qkv, a and b are column slices of the fused projection's rows.
    wide = (mx.random.normal((1, rows, wide_cols), key=keys[0]) * 1.7).astype(dtype)
    z_end = c + v_dim
    qkv = wide[:, :, :c]
    b = wide[:, :, z_end : z_end + hv_i]
    a = wide[:, :, z_end + hv_i :]
    q = (mx.random.normal((1, rows, hk_i, hd_i), key=keys[1]) * 0.1).astype(dtype)
    k = (mx.random.normal((1, rows, hk_i, hd_i), key=keys[2]) * 0.1).astype(dtype)
    v = mx.random.normal((1, rows, hv_i, hd_i), key=keys[3]).astype(dtype)
    conv_pre = mx.random.normal((1, 3, c), key=keys[4]).astype(dtype)
    delta_pre = mx.random.normal((1, hv_i, hd_i, hd_i), key=keys[5]) * 0.3
    A_log = mx.random.normal((hv_i,), key=keys[6]).astype(a_log_dtype)
    dt_bias = mx.random.normal((hv_i,), key=keys[7]).astype(dtype)
    mx.eval(wide, q, k, v, conv_pre, delta_pre, A_log, dt_bias)
    return qkv, q, k, v, a, b, conv_pre, delta_pre, A_log, dt_bias


def check_case(qkv, q, k, v, a, b, conv_pre, delta_pre, A_log, dt_bias, keep: int, *, threads=None) -> Optional[str]:
    """The one launch against the stock replay on these captured rows; None when every bit is equal."""

    rows = int(qkv.shape[1])
    hv, hk, hd, qk, v_dim, c = _rows._infer_dims(qkv.squeeze(0), a.squeeze(0), int(delta_pre.shape[-1]))
    want_conv, want_state = stock_replay(qkv, q, k, v, a, b, conv_pre, A_log, dt_bias, delta_pre, keep)
    got_conv, got_state = replay_step(
        qkv.squeeze(0), k.reshape(rows, qk), v.reshape(rows, v_dim), a.squeeze(0), b.squeeze(0),
        conv_pre, A_log, dt_bias, delta_pre, keep, threads=threads,
    )
    mx.eval(want_conv, want_state, got_conv, got_state)
    if not launch_cuts.bits_equal(want_conv.reshape(3, c), got_conv):
        return "the conv window differs from the stock replay"
    if not launch_cuts.bits_equal(want_state.reshape(hv, hd, hd), got_state):
        return "the delta state differs from the stock replay"
    return None


#: (element type, A_log type, kept rows[, hv, hk, hd]) -> "" when that kernel gave the stock replay's bits here, else why not.
_VERDICTS: dict[tuple, str] = {}

#: Kept rows of the default window (four rows): proven for every bound layer at install.
DEFAULT_KEEPS = (1, 2, 3)
#: Where the kernel for every other number of kept rows is compared with the stock replay.
ANY_KEEPS = (4, 23, 64, MAX_KEEP - 1)


def _keep_reason(
    dtype,
    a_log_dtype,
    keep: int,
    *,
    hv: int = _HV,
    hk: int = _HK,
    hd: int = _HD,
) -> Optional[str]:
    """Why ``keep`` kept rows are not served for these element types (checked once, on random rows), or None."""

    hv_i, hk_i, hd_i = int(hv), int(hk), int(hd)
    keeps = (int(keep),)
    if keep not in DEFAULT_KEEPS:
        keep, keeps = MAX_KEEP, ANY_KEEPS  # one kernel, one verdict
    key = (
        (str(dtype), str(a_log_dtype), int(keep))
        if (hv_i, hk_i, hd_i) == (_HV, _HK, _HD)
        else (str(dtype), str(a_log_dtype), int(keep), hv_i, hk_i, hd_i)
    )
    verdict = _VERDICTS.get(key)
    if verdict is None:
        try:
            case = _captured_case(
                max(keeps) + 1, dtype, 5300 + 7 * int(keep) + 131 * hv_i, a_log_dtype, hv=hv_i, hk=hk_i, hd=hd_i
            )
            why = next(filter(None, (check_case(*case, count) for count in keeps)), None)
        except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built or checked is not served
            why = f"probe raised {type(exc).__name__}: {exc}"
        verdict = _VERDICTS[key] = "" if why is None else str(why)
        if verdict:
            print(f"[mtplx] launch cut {CUT}: {' or '.join(map(str, keeps))} kept rows keep the six-launch commit: {verdict}", flush=True)
    return verdict or None


def _probe(dtype: Optional[mx.Dtype] = None) -> Optional[str]:
    """None when the kernel builds here and equals the stock replay bit for bit on a first case.

    The proof of what a model then serves is per layer and per count of kept
    rows: ``install`` runs every bound layer's own gate parameters through
    1 to 3 kept rows. The kernel for every other count is checked before its first use (``prove_any``).
    """

    from mtplx.kernels import gdn_conv_norm

    _ops, why = _rows._library_ops()
    if why is not None:
        return why
    probe_dtype = gdn_conv_norm.default_gdn_probe_dtype(dtype)
    if not _rows.serving_threads(probe_dtype):
        return "this GPU dispatches none of the kernel's threadgroup layouts"
    for hv, hk, hd in _rows._PROBE_GEOMETRIES:
        why = _keep_reason(probe_dtype, mx.float32, 2, hv=hv, hk=hk, hd=hd)
        if why is not None:
            return why
    return None


launch_cuts.register(
    CUT,
    "A",
    "a GDN layer's commit after a verify round in one launch (five fewer per GDN layer per committed round)",
    _probe,
)


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------


def _static_reason(module: Any) -> Optional[str]:
    """Why this layer's shapes or element types are not the kernel's, or None."""

    hv = int(module.num_v_heads)
    hk = int(module.num_k_heads)
    hd_v = int(module.head_v_dim)
    hd_k = int(module.head_k_dim)
    if hd_v != hd_k or not _rows.geometry_supported(hv, hk, hd_v):
        return (
            f"the layer's head geometry ({hv} x {hd_v} values on {hk} x {hd_k} keys) "
            "is not supported (requires head dim 128 and value heads a positive multiple of key heads)"
        )
    qk = hk * hd_k
    c = 2 * qk + hv * hd_v
    if int(module.conv_dim) != c or int(module.key_dim) != qk or int(module.conv_kernel_size) != 4:
        return f"the layer's conv geometry is not {c:,} channels ({qk:,} key width) with 4 taps"
    dtype = module.conv1d.weight.dtype
    if dtype not in _rows._SUPPORTED_DTYPES:
        return f"element type {dtype} is not served"
    if module.A_log.dtype not in (mx.float32, dtype) or module.dt_bias.dtype != dtype:
        return "the layer's gate parameters are not in the proven element types"
    if tuple(module.A_log.shape) != (hv,) or tuple(module.dt_bias.shape) != (hv,):
        return "the layer's gate parameters are not one per value head"
    return None


@remembered("gdn_commit_layer", lambda module, index: [index, bool(getattr(module, "_mtplx_gdn_rows", None))])
def _layer_case(module: Any, index: int) -> Optional[str]:
    """Why the layer's own gate parameters do not give the stock replay's bits, or None."""

    if not getattr(module, "_mtplx_gdn_rows", None):
        # A layer the rows cut bound has had this check already.
        why = _rows.decay_check(module.A_log, module.dt_bias)
        if why is not None:
            return why
    case = list(
        _captured_case(
            4, module.conv1d.weight.dtype, 9100 + 17 * index, module.A_log.dtype,
            hv=int(module.num_v_heads), hk=int(module.num_k_heads), hd=int(module.head_v_dim),
        )
    )
    case[8], case[9] = module.A_log, module.dt_bias
    for keep in DEFAULT_KEEPS:
        why = check_case(*case, keep)
        if why is not None:
            return f"{why} keeping {keep} of 4 rows"
    return None


def install(model: Any) -> dict:
    """Bind every GDN layer whose own gate parameters give the stock replay's bits.  Model build, no trace."""

    report: dict[str, Any] = {"installed": False, "layers": 0, "bound": 0, "reasons": {}}
    _STATE.update(report)
    modules = _rows._gdn_modules(model)
    for module in modules:
        setattr(module, _ATTR, None)
    if not launch_cuts.serves(CUT):
        return report
    reasons: dict[str, int] = {}
    bound = 0
    for index, module in enumerate(modules):
        why = _static_reason(module)
        if why is None:
            _rows.beta_table(module.conv1d.weight.dtype)
            try:
                why = _layer_case(module, index)
            except Exception as exc:  # noqa: BLE001 - a layer that cannot be proven keeps its replay
                why = f"probe raised {type(exc).__name__}: {exc}"
        if why is None:
            setattr(module, _ATTR, True)
            bound += 1
        else:
            reasons[why] = reasons.get(why, 0) + 1
    report.update(installed=bound > 0, layers=len(modules), bound=bound, reasons=reasons)
    _STATE.update(report)
    for why, count in reasons.items():
        launch_cuts.declined(CUT, f"install: {why}")
        print(f"[mtplx] launch cut {CUT}: {count} GDN layer(s) keep the six-launch commit: {why}", flush=True)
    if bound:
        print(f"[mtplx] launch cut {CUT}: {bound} of {len(modules)} GDN layers bound, 1 to {MAX_KEEP} kept rows", flush=True)
    return report


def prove_any(model: Any) -> bool:
    """Build and check the kernel that serves a break anywhere in a round of many rows, before a chat needs it."""

    bound = [m for m in _rows._gdn_modules(model) if getattr(m, _ATTR, None)]
    kinds = {(m.conv1d.weight.dtype, m.A_log.dtype, int(m.num_v_heads), int(m.num_k_heads), int(m.head_v_dim)) for m in bound}
    return bool(kinds) and all(_keep_reason(t, a, MAX_KEEP, hv=hv, hk=hk, hd=hd) is None for t, a, hv, hk, hd in kinds)


def replay(module: Any, qkv, k, v, a, b, conv_pre, delta_pre, keep: int):
    """``(conv window [B, 3, C], delta state [B, HV, HD, HD])`` after ``keep`` rows, or None when the stock replay must serve.

    Called by ``commit_verified_window`` for a layer ``install`` bound, with
    the rows its verify forward captured (``[1, S, ...]``) and the states from
    before that forward.  Lazy, like the replay it stands in for.
    """

    if not getattr(module, _ATTR, None):
        return None
    if not launch_cuts.serves(CUT):
        return None
    keep = int(keep)
    if keep < 1 or keep > MAX_KEEP:
        launch_cuts.declined(CUT, "more kept rows than the kernel replays")
        return None
    dtype = module.conv1d.weight.dtype
    hv = int(module.num_v_heads)
    hk = int(module.num_k_heads)
    hd = int(module.head_v_dim)
    qk = hk * hd
    v_dim = hv * hd
    c = 2 * qk + v_dim
    rows = int(qkv.shape[1])
    if int(qkv.shape[0]) != 1 or keep > rows:
        launch_cuts.declined(CUT, "not one sequence")
        return None
    if any(t.dtype != dtype for t in (qkv, k, v, a, b, conv_pre)):
        launch_cuts.declined(CUT, "rows in another element type")
        return None
    if delta_pre.dtype != mx.float32 or tuple(delta_pre.shape) != (1, hv, hd, hd):
        launch_cuts.declined(CUT, "the delta state is not one float32 state")
        return None
    if tuple(conv_pre.shape) != (1, 3, c) or int(qkv.shape[2]) != c:
        launch_cuts.declined(CUT, f"the conv window is not three rows of {c:,} channels")
        return None
    if int(k.size) != rows * qk or int(v.size) != rows * v_dim or tuple(a.shape) != (1, rows, hv) or tuple(b.shape) != (1, rows, hv):
        launch_cuts.declined(CUT, "captured rows of another shape")
        return None
    if keep not in DEFAULT_KEEPS and _keep_reason(dtype, module.A_log.dtype, keep, hv=hv, hk=hk, hd=hd) is not None:
        launch_cuts.declined(CUT, f"{keep} kept rows did not prove themselves")
        return None
    new_conv, new_state = replay_step(
        qkv.squeeze(0),
        k.reshape(rows, qk),
        v.reshape(rows, v_dim),
        a.squeeze(0),
        b.squeeze(0),
        conv_pre,
        module.A_log,
        module.dt_bias,
        delta_pre,
        keep,
    )
    launch_cuts.engaged(CUT)
    return new_conv.reshape(1, 3, c), new_state.reshape(1, hv, hd, hd)


def engagement() -> dict:
    return dict(_STATE)


def reset_for_tests() -> None:
    _STATE.update(installed=False, layers=0, bound=0, reasons={})
    _VERDICTS.clear()


__all__ = ["CUT", "MAX_KEEP", "check_case", "engagement", "install", "prove_any", "replay", "replay_step", "reset_for_tests", "stock_replay"]
