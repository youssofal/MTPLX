"""Where a prefill forward's time goes, module by module and kernel by kernel.

A diagnostic, off unless ``MTPLX_PREFILL_PROFILE`` names a folder.  Then the
first prefill-phase forward of at least 1,024 rows, and the first of 16 to
1,023 rows (the suffix every agent turn pays), each run once under an
instrumenting profiler, and the process measures the GPU's matrix rates once.
Every other forward, and every forward with the switch unset, is untouched:
the scope is a ``nullcontext``.

How it measures.  For the length of one forward the profiler wraps:

- ``__call__`` of every module class in the loaded model's tree, each instance
  labelled with its path (``language_model.model.layers.3.linear_attn``);
- the heavy MLX operations (quantized and plain products, attention,
  convolution, norms, rope, sorting, gathers, copies), as leaves;
- the plain Python functions of the kernel modules (``mtplx.kernels.*`` and
  the few others named below), so a custom Metal kernel launched from Python
  has a frame of its own.

Each wrapped call evaluates its array arguments on entry and its array
results on exit, so the GPU work in between belongs to that call alone; the
time between two such marks is charged to the innermost open frame.  A
frame's ``self_s`` is therefore the work it did that no wrapped child did
(elementwise operations, host work, unwrapped kernels), and its ``incl_s``
everything under it.  Products also carry their arithmetic, so the reader
gets an achieved rate per product beside the measured peaks.

What it changes: the profiled forward computes exactly what it would have
(the same operations on the same arrays; only the evaluation boundaries move),
so its outputs and the cache it writes are bit for bit the unprofiled ones.
Its wall time is longer by about one GPU round trip per mark; the file says
how many marks there were and what one costs (``sync_floor_s``), and the
unprofiled forwards around it give the true chunk time.

What it writes, one JSON file per profiled forward in the folder,
``forward-<class>-<rows>rows-<pid>.json``: rows, context before the forward,
wall time, sync floor and marks, peak memory before and after, and
``frames``: one entry per frame key with calls, self and inclusive seconds,
arithmetic (floating-point operations, for products) and bytes moved.  And
``peaks-<pid>.json`` once: achieved TFLOP/s of large bf16 and fp16 products,
of a 4-bit product at the chunk's shape, and of the first expert block at the
chunk's own routing in isolation.  ``outputs/.../agents/prefill/bin/chunk_table.py``
ranks them.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx

ENV = "MTPLX_PREFILL_PROFILE"

#: A forward this wide or wider is a "wide" chunk; narrower ones (down to
#: ``MIN_ROWS``) are the suffix class.  One of each is profiled per process.
WIDE_ROWS = 1024
MIN_ROWS = 16

#: Modules whose plain functions get frames of their own (custom kernels are
#: launched from these), plus private functions named one by one.
_FUNCTION_MODULE_PREFIXES = (
    "mtplx.kernels.",
    "mtplx.moe_sorted_gather",
    "mtplx.native_mlp",
    "mtplx.a3b_whole_moe",
    "mtplx.qwen_row_owned_router",
    "mlx_lm.models.gated_delta",
)
_PRIVATE_FUNCTIONS = {
    ("mlx_lm.models.switch_layers", "_gather_sort"),
    ("mlx_lm.models.switch_layers", "_scatter_unsort"),
    ("mtplx.kernels.gdn_recurrence_wide", "_launch"),
}
#: Modules searched for bindings of a wrapped function (``from x import f``).
_BINDING_PREFIXES = ("mtplx", "mlx_lm")

#: ``MTPLX_PREFILL_PROFILE_ROWS=lo-hi`` profiles instead the first prefill
#: forward of lo to hi rows (inclusive) whose history is at least
#: ``MTPLX_PREFILL_PROFILE_MIN_CONTEXT`` tokens (the agent-turn suffix at long
#: history, e.g. a tool result's 64 to 128 rows after 32K tokens).
ROWS_ENV = "MTPLX_PREFILL_PROFILE_ROWS"
MIN_CONTEXT_ENV = "MTPLX_PREFILL_PROFILE_MIN_CONTEXT"
#: ``MTPLX_PREFILL_PROFILE_DETAIL=coarse`` times only the blocks of a layer
#: (``_COARSE_PARTS``) and no ops or functions: a few marks a layer, so a
#: forward of a hundred rows is not drowned by the profiler's own syncs.
DETAIL_ENV = "MTPLX_PREFILL_PROFILE_DETAIL"
_COARSE_PARTS = frozenset(
    {
        "linear_attn",
        "self_attn",
        "mlp",
        "switch_mlp",
        "shared_expert",
        "shared_expert_gate",
        "gate",
        "input_layernorm",
        "post_attention_layernorm",
        "embed_tokens",
        "norm",
        "lm_head",
    }
)

_DONE: set[str] = set()
_LOCK = threading.Lock()
_PEAKS_DONE = False
_ACTIVE: "_Profiler | None" = None
_OWNER: int | None = None


def folder() -> Path | None:
    raw = (os.environ.get(ENV) or "").strip()
    return Path(raw).expanduser() if raw else None


def _size_class(rows: int) -> str | None:
    if rows >= WIDE_ROWS:
        return "wide"
    if rows >= MIN_ROWS:
        return "narrow"
    return None


def _row_window() -> tuple[int, int] | None:
    raw = (os.environ.get(ROWS_ENV) or "").strip()
    if not raw:
        return None
    try:
        low, high = (int(part) for part in raw.split("-", 1))
    except ValueError:
        return None
    return (low, high) if 0 < low <= high else None


def _min_context() -> int:
    try:
        return max(0, int(os.environ.get(MIN_CONTEXT_ENV) or 0))
    except ValueError:
        return 0


def _coarse() -> bool:
    return (os.environ.get(DETAIL_ENV) or "").strip().lower() == "coarse"


def forward_scope(rt: Any, rows: int, cache: Any = None) -> Any:
    """The scope a prefill forward runs in: a ``nullcontext`` unless the
    switch is set, this is a prefill-phase forward, and its size class has not
    been profiled yet in this process."""

    if not (os.environ.get(ENV) or "").strip():
        return contextlib.nullcontext()
    window = _row_window()
    if window is not None:
        low, high = window
        if not low <= int(rows) <= high or "window" in _DONE:
            return contextlib.nullcontext()
        context = _context_before(cache)
        if context is None or context < _min_context():
            return contextlib.nullcontext()
        size_class = "window"
    else:
        size_class = _size_class(int(rows))
    if size_class is None or size_class in _DONE:
        return contextlib.nullcontext()
    try:
        from mtplx.attention_context import current_attention_phase

        if current_attention_phase() != "prefill":
            return contextlib.nullcontext()
    except Exception:  # noqa: BLE001 - a diagnostic never fails a forward
        return contextlib.nullcontext()
    with _LOCK:
        if size_class in _DONE or _ACTIVE is not None:
            return contextlib.nullcontext()
        _DONE.add(size_class)
    return _profiled_forward(rt, int(rows), size_class, cache)


# ------------------------------------------------------------------ the clock


def _arrays(values: Any) -> list:
    found: list = []
    for value in values:
        if isinstance(value, mx.array):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            found.extend(item for item in value if isinstance(item, mx.array))
    return found


def _nbytes(arrays: list) -> int:
    total = 0
    for array in arrays:
        try:
            total += int(array.nbytes)
        except Exception:  # noqa: BLE001
            pass
    return total


class _Frame:
    __slots__ = ("key", "start", "instance")

    def __init__(self, key: str, start: float, instance: Any = None) -> None:
        self.key = key
        self.start = start
        self.instance = instance


class _Profiler:
    def __init__(self) -> None:
        self.stack: list[_Frame] = []
        self.rows: dict[str, list] = {}
        self.order: list[str] = []
        self.mark = time.perf_counter()
        self.marks = 0
        self.untimed = 0
        self.broken: str | None = None

    def _row(self, key: str) -> list:
        row = self.rows.get(key)
        if row is None:
            # calls, self seconds, inclusive seconds, flops, bytes, estimated flops
            row = self.rows[key] = [0, 0.0, 0.0, 0, 0, 0]
            self.order.append(key)
        return row

    def top_key(self) -> str:
        return self.stack[-1].key if self.stack else "forward"

    def top_instance(self) -> Any:
        return self.stack[-1].instance if self.stack else None

    def _settle(self, arrays: list) -> None:
        if arrays:
            mx.eval(arrays)
            self.marks += 1

    def _charge(self, now: float) -> None:
        self._row(self.top_key())[1] += now - self.mark
        self.mark = now

    def enter(self, key: str, arrays: list, instance: Any = None) -> None:
        self._settle(arrays)
        now = time.perf_counter()
        self._charge(now)
        self.stack.append(_Frame(key, now, instance))

    def leave(self, arrays: list, flops: int = 0, nbytes: int = 0, flops_est: int = 0) -> None:
        self._settle(arrays)
        now = time.perf_counter()
        self._charge(now)
        frame = self.stack.pop()
        row = self._row(frame.key)
        row[0] += 1
        row[2] += now - frame.start
        row[3] += int(flops)
        row[4] += int(nbytes)
        row[5] += int(flops_est)

    def abandon(self) -> None:
        """A wrapped call raised: drop its frame without evaluating anything."""

        now = time.perf_counter()
        if self.stack:
            self._charge(now)
            self.stack.pop()

    def finish(self) -> None:
        now = time.perf_counter()
        while self.stack:
            self._charge(now)
            self.stack.pop()
        self._charge(now)


def _current() -> "_Profiler | None":
    profiler = _ACTIVE
    if profiler is None or profiler.broken is not None:
        return None
    if threading.get_ident() != _OWNER:
        return None
    try:
        from mtplx.compile_state import in_compiled_step_body

        if in_compiled_step_body():
            return None
    except Exception:  # noqa: BLE001
        pass
    return profiler


def _timed(key: str, call: Callable[[], Any], inputs: list, *, instance: Any = None,
           flops: Callable[[Any], int] | None = None,
           flops_est: Callable[[Any], int] | None = None) -> Any:
    profiler = _current()
    if profiler is None:
        return call()
    try:
        profiler.enter(key, inputs, instance)
    except Exception:  # noqa: BLE001 - an array being traced by mx.compile
        # A compiled function traced for the first time inside the forward
        # hands its body tracers, which cannot be evaluated: that call runs
        # untimed (its time lands in the frame around it), and is counted.
        profiler.untimed += 1
        return call()
    try:
        out = call()
    except BaseException:
        profiler.abandon()
        raise
    outputs = _arrays(out if isinstance(out, (list, tuple)) else (out,))
    try:
        profiler.leave(
            outputs,
            flops=flops(out) if flops is not None else 0,
            nbytes=_nbytes(inputs) + _nbytes(outputs),
            flops_est=flops_est(out) if flops_est is not None else 0,
        )
    except Exception:  # noqa: BLE001
        profiler.untimed += 1
        if profiler.stack:
            profiler.stack.pop()
    return out


# ------------------------------------------------------------- arithmetic


def _out_rows_k(out: Any, x: Any) -> int:
    """2 * output elements * contraction length, for products whose output's
    last axis is the product's width."""

    try:
        return 2 * int(out.size) * int(x.shape[-1])
    except Exception:  # noqa: BLE001
        return 0


def _sdpa_flops(args: tuple, kwargs: dict, out: Any) -> int:
    try:
        q, k, v = args[0], args[1], args[2]
        batch, heads, rows, dim = (int(x) for x in q.shape)
        keys = int(k.shape[-2])
        value_dim = int(v.shape[-1])
        mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
        if isinstance(mask, str) and mask == "causal" and keys >= rows:
            pairs = rows * (keys - rows) + rows * (rows + 1) // 2
        else:
            pairs = rows * keys
        return 2 * batch * heads * pairs * (dim + value_dim)
    except Exception:  # noqa: BLE001
        return 0


def _conv_flops(args: tuple, out: Any) -> int:
    try:
        weight = args[1]
        per_output = 1
        for dim in weight.shape[1:]:
            per_output *= int(dim)
        return 2 * int(out.size) * per_output
    except Exception:  # noqa: BLE001
        return 0


def _op_flops(name: str, args: tuple, kwargs: dict, out: Any) -> int:
    if name in ("quantized_matmul", "gather_qmm", "matmul", "gather_mm"):
        x = args[0] if args else kwargs.get("x", kwargs.get("a"))
        return _out_rows_k(out, x)
    if name == "addmm":
        a = args[1] if len(args) > 1 else kwargs.get("a")
        return _out_rows_k(out, a)
    if name in ("conv1d", "conv_general"):
        return _conv_flops(args, out)
    if name == "scaled_dot_product_attention":
        return _sdpa_flops(args, kwargs, out)
    return 0


#: Leaves: name -> namespace ("core" or "fast").
_OPS = {
    "quantized_matmul": "core",
    "gather_qmm": "core",
    "matmul": "core",
    "addmm": "core",
    "gather_mm": "core",
    "conv1d": "core",
    "conv_general": "core",
    "argsort": "core",
    "argpartition": "core",
    "sort": "core",
    "topk": "core",
    "take_along_axis": "core",
    "put_along_axis": "core",
    "take": "core",
    "softmax": "core",
    "concatenate": "core",
    "contiguous": "core",
    "rms_norm": "fast",
    "layer_norm": "fast",
    "rope": "fast",
    "scaled_dot_product_attention": "fast",
}


def _wrap_op(name: str, fn: Callable) -> Callable:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        profiler = _current()
        if profiler is None:
            return fn(*args, **kwargs)
        return _timed(
            f"{profiler.top_key()}:{name}",
            lambda: fn(*args, **kwargs),
            _arrays(args) + _arrays(kwargs.values()),
            flops=lambda out: _op_flops(name, args, kwargs, out),
        )

    wrapped.__name__ = getattr(fn, "__name__", name)
    wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
    return wrapped


def _linear_dims(linear: Any) -> tuple[int, int] | None:
    """(input, output) dims of a plain, quantized or expert linear."""

    weight = getattr(linear, "weight", None)
    if weight is None or not hasattr(weight, "shape"):
        return None
    out_dim = int(weight.shape[-2])
    in_dim = int(weight.shape[-1])
    bits = getattr(linear, "bits", None)
    if bits:
        in_dim = in_dim * 32 // int(bits)
    return in_dim, out_dim


def _experts_flops(module: Any) -> Callable[[tuple], int] | None:
    """Arithmetic of an expert block from its routed rows, when the module is
    one (gate, up and down projections over a stack of experts)."""

    parts = [getattr(module, name, None) for name in ("gate_proj", "up_proj", "down_proj")]
    if any(part is None for part in parts):
        return None
    weights = [getattr(part, "weight", None) for part in parts]
    if any(weight is None or getattr(weight, "ndim", 0) != 3 for weight in weights):
        return None
    dims = [_linear_dims(part) for part in parts]
    if any(dim is None for dim in dims):
        return None
    per_row = sum(in_dim * out_dim for in_dim, out_dim in dims)  # type: ignore[misc]

    def flops(args: tuple) -> int:
        indices = args[1] if len(args) > 1 else None
        try:
            return 2 * int(indices.size) * per_row
        except Exception:  # noqa: BLE001
            return 0

    return flops


def _recurrence_flops(args: tuple) -> int:
    """Seven operations per state element per row: decay, two products of
    the state with the key, one with the query (two each), as the kernels do."""

    try:
        q, v = args[0], args[2]
        batch, rows = int(q.shape[0]), int(q.shape[1])
        key_dim = int(q.shape[-1])
        value_heads, value_dim = int(v.shape[-2]), int(v.shape[-1])
        return 7 * batch * rows * value_heads * value_dim * key_dim
    except Exception:  # noqa: BLE001
        return 0


# -------------------------------------------------------------- the patches


_MISSING = object()


class _Patches:
    def __init__(self) -> None:
        self.undo: list[Callable[[], None]] = []
        self.counts = {"classes": 0, "ops": 0, "functions": 0, "bindings": 0}
        self.experts_inputs: list = []

    def restore(self) -> None:
        while self.undo:
            undo = self.undo.pop()
            try:
                undo()
            except Exception:  # noqa: BLE001 - restore everything we can
                pass


def _patch_ops(patches: _Patches) -> None:
    for name, space in _OPS.items():
        namespace = mx if space == "core" else mx.fast
        original = getattr(namespace, name, None)
        if original is None:
            continue
        try:
            setattr(namespace, name, _wrap_op(name, original))
        except Exception:  # noqa: BLE001
            continue
        patches.counts["ops"] += 1
        patches.undo.append(lambda ns=namespace, n=name, o=original: setattr(ns, n, o))


def _patch_classes(patches: _Patches, model: Any) -> None:
    labels: dict[int, str] = {}
    classes: list[type] = []
    try:
        named = model.named_modules()
    except Exception:  # noqa: BLE001
        named = []
    coarse = _coarse()
    for path, module in named:
        if coarse and (path or "").rsplit(".", 1)[-1] not in _COARSE_PARTS:
            continue
        labels[id(module)] = path or type(module).__name__
        cls = type(module)
        # Only classes whose instances are callable (``getattr(cls,
        # "__call__")`` alone would find the metaclass's constructor).
        defines_call = any("__call__" in vars(base) for base in cls.__mro__ if base is not object)
        if cls not in classes and defines_call:
            classes.append(cls)
    experts_by_id: dict[int, Callable[[tuple], int]] = {}
    for _path, module in named:
        estimate = _experts_flops(module)
        if estimate is not None:
            experts_by_id[id(module)] = estimate
    stash = patches.experts_inputs

    for cls in classes:
        original_attr = cls.__dict__.get("__call__", _MISSING)
        resolved = cls.__call__

        def wrapped(self: Any, *args: Any, __resolved: Callable = resolved, **kwargs: Any) -> Any:
            profiler = _current()
            label = labels.get(id(self))
            if profiler is None or label is None or profiler.top_instance() is self:
                return __resolved(self, *args, **kwargs)
            estimate = experts_by_id.get(id(self))
            if estimate is not None and not stash and len(args) > 1:
                stash.append((self, args[0].shape, args[0].dtype, args[1]))
            return _timed(
                label,
                lambda: __resolved(self, *args, **kwargs),
                _arrays(args) + _arrays(kwargs.values()),
                instance=self,
                flops_est=(lambda out, e=estimate: e(args)) if estimate is not None else None,
            )

        try:
            cls.__call__ = wrapped  # type: ignore[method-assign]
        except Exception:  # noqa: BLE001 - an extension type
            continue
        patches.counts["classes"] += 1

        def undo(c: type = cls, attr: Any = original_attr) -> None:
            if attr is _MISSING:
                if "__call__" in c.__dict__:
                    delattr(c, "__call__")
            else:
                c.__call__ = attr  # type: ignore[method-assign]

        patches.undo.append(undo)


def _patch_functions(patches: _Patches) -> None:
    targets: dict[int, tuple[Callable, str]] = {}
    modules = [(name, module) for name, module in list(sys.modules.items()) if module is not None]
    for name, module in modules:
        wanted = any(name.startswith(prefix) or name == prefix.rstrip(".") for prefix in _FUNCTION_MODULE_PREFIXES)
        try:
            namespace = vars(module)
        except TypeError:
            continue
        for attr, value in list(namespace.items()):
            if not isinstance(value, types.FunctionType) or getattr(value, "__module__", None) != name:
                continue
            private = attr.startswith("_")
            if wanted and not private:
                targets[id(value)] = (value, f"{name.rsplit('.', 1)[-1]}.{attr}")
            elif (name, attr) in _PRIVATE_FUNCTIONS:
                targets[id(value)] = (value, f"{name.rsplit('.', 1)[-1]}.{attr}")
    wrappers: dict[int, Callable] = {}

    def wrapper_for(fn: Callable, label: str) -> Callable:
        estimate = _recurrence_flops if ("gated_delta" in label or "recurrence" in label or label.endswith("_launch")) else None

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            profiler = _current()
            if profiler is None:
                return fn(*args, **kwargs)
            return _timed(
                f"{profiler.top_key()}:{label}",
                lambda: fn(*args, **kwargs),
                _arrays(args) + _arrays(kwargs.values()),
                flops_est=(lambda out: estimate(args)) if estimate is not None else None,
            )

        wrapped.__name__ = fn.__name__
        wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
        return wrapped

    for key, (fn, label) in targets.items():
        wrappers[key] = wrapper_for(fn, label)
    patches.counts["functions"] = len(wrappers)
    for name, module in modules:
        if not name.startswith(_BINDING_PREFIXES):
            continue
        try:
            namespace = vars(module)
        except TypeError:
            continue
        for attr, value in list(namespace.items()):
            wrapper = wrappers.get(id(value))
            if wrapper is None or targets[id(value)][0] is not value:
                continue
            namespace[attr] = wrapper
            patches.counts["bindings"] += 1

            def undo(ns: dict = namespace, a: str = attr, original: Any = value, w: Any = wrapper) -> None:
                if ns.get(a) is w:
                    ns[a] = original

            patches.undo.append(undo)


# ----------------------------------------------------------- the forward


def _sync_floor() -> float:
    """What one evaluation mark costs when it has a little work: the median
    of 32 one-element evaluations."""

    x = mx.zeros((1,), dtype=mx.float32)
    mx.eval(x)
    times = []
    for _ in range(32):
        y = x + 1.0
        started = time.perf_counter()
        mx.eval(y)
        times.append(time.perf_counter() - started)
        x = y
    times.sort()
    return times[len(times) // 2]


def _memory() -> dict:
    report = {}
    for name in ("get_active_memory", "get_peak_memory", "get_cache_memory"):
        fn = getattr(mx, name, None) or getattr(getattr(mx, "metal", None), name, None)
        if fn is not None:
            try:
                report[name.removeprefix("get_")] = int(fn())
            except Exception:  # noqa: BLE001
                pass
    return report


def _context_before(cache: Any) -> int | None:
    best = None
    try:
        for entry in cache or ():
            offset = getattr(entry, "offset", None)
            if isinstance(offset, int):
                best = offset if best is None else max(best, offset)
    except Exception:  # noqa: BLE001
        return None
    return best


def _model_of(rt: Any) -> Any:
    return getattr(rt, "model", rt)


@contextlib.contextmanager
def _profiled_forward(rt: Any, rows: int, size_class: str, cache: Any) -> Iterator[None]:
    global _ACTIVE, _OWNER
    out_dir = folder()
    patches = _Patches()
    profiler = _Profiler()
    floor = 0.0
    memory_before = {}
    context = _context_before(cache)
    started = time.perf_counter()
    try:
        mx.synchronize()
        floor = _sync_floor()
        memory_before = _memory()
        if not _coarse():
            _patch_ops(patches)
        _patch_classes(patches, _model_of(rt))
        if not _coarse():
            _patch_functions(patches)
        _OWNER = threading.get_ident()
        profiler.mark = started = time.perf_counter()
        _ACTIVE = profiler
    except Exception as exc:  # noqa: BLE001 - never fail the forward
        profiler.broken = f"setup: {type(exc).__name__}: {exc}"
    failed: str | None = None
    try:
        yield
    except BaseException as exc:
        failed = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _ACTIVE = None
        _OWNER = None
        if profiler.broken is None:
            try:
                profiler.finish()
            except Exception:  # noqa: BLE001
                pass
        wall = time.perf_counter() - started
        patches.restore()
        report = {
            "rows": rows,
            "size_class": size_class,
            "detail": "coarse" if _coarse() else "full",
            "context_before": context,
            "wall_s": wall,
            "sync_floor_s": floor,
            "marks": profiler.marks,
            "untimed_calls": profiler.untimed,
            "broken": profiler.broken,
            "failed": failed,
            "patched": patches.counts,
            "memory_before": memory_before,
            "memory_after": _memory(),
            "mlx": getattr(mx, "__version__", "?"),
            "pid": os.getpid(),
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frames": [
                {
                    "key": key,
                    "calls": row[0],
                    "self_s": row[1],
                    "incl_s": row[2],
                    "flops": row[3],
                    "bytes": row[4],
                    "flops_est": row[5],
                }
                for key in profiler.order
                for row in (profiler.rows[key],)
            ],
        }
        _write(out_dir, f"forward-{size_class}-{rows}rows-{os.getpid()}.json", report)
        if failed is None and not _coarse() and size_class != "window":
            _measure_peaks_once(rt, out_dir, patches.experts_inputs)


def _write(out_dir: Path | None, name: str, report: dict) -> None:
    if out_dir is None:
        return
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_text(json.dumps(report, indent=1, default=str))
        print(f"[prefill-profile] wrote {out_dir / name}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[prefill-profile] could not write {name}: {exc!r}", file=sys.stderr, flush=True)


# ------------------------------------------------------------- the peaks


def _best_seconds(fn: Callable[[], Any], reps: int = 5) -> float:
    mx.eval(fn())
    best = float("inf")
    for _ in range(reps):
        mx.synchronize()
        started = time.perf_counter()
        mx.eval(fn())
        best = min(best, time.perf_counter() - started)
    return best


def _rate(flops: float, seconds: float) -> dict:
    return {"s": seconds, "tflops": flops / seconds / 1e12 if seconds > 0 else None}


def _largest_quantized_linear(model: Any) -> tuple[str, Any] | None:
    best = None
    try:
        named = model.named_modules()
    except Exception:  # noqa: BLE001
        return None
    for path, module in named:
        weight = getattr(module, "weight", None)
        if getattr(module, "bits", None) is None or getattr(weight, "ndim", 0) != 2:
            continue
        if ".mtp" in path or "vision" in path or "lm_head" in path or "embed" in path:
            continue
        dims = _linear_dims(module)
        if dims is None:
            continue
        if best is None or dims[1] > best[2][1]:
            best = (path, module, dims)
    return None if best is None else (best[0], best[1])


def _measure_peaks_once(rt: Any, out_dir: Path | None, experts_inputs: list) -> None:
    global _PEAKS_DONE
    with _LOCK:
        if _PEAKS_DONE:
            return
        _PEAKS_DONE = True
    report: dict = {"pid": os.getpid(), "mlx": getattr(mx, "__version__", "?")}
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        report["device"] = {k: v for k, v in dict(info).items() if isinstance(v, (int, float, str))}
    except Exception:  # noqa: BLE001
        pass
    try:
        for dtype_name, dtype in (("bfloat16", mx.bfloat16), ("float16", mx.float16)):
            for m, k, n in ((4096, 4096, 4096), (2048, 2048, 8192)):
                a = (mx.random.normal((m, k)) * 0.02).astype(dtype)
                b = (mx.random.normal((k, n)) * 0.02).astype(dtype)
                mx.eval(a, b)
                report[f"matmul_{dtype_name}_{m}x{k}x{n}"] = _rate(2.0 * m * k * n, _best_seconds(lambda: a @ b))
                del a, b
        # A 4-bit product at the chunk's shape, weights made here (the
        # model's own group size where it can be read).
        found = _largest_quantized_linear(_model_of(rt))
        group, bits = 64, 4
        if found is not None:
            group = int(getattr(found[1], "group_size", 64) or 64)
            bits = int(getattr(found[1], "bits", 4) or 4)
        for rows in (2048, 117):
            k, n = 2048, 8192
            w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
            wq, scales, biases = mx.quantize(w, group_size=group, bits=bits)
            x = (mx.random.normal((rows, k)) * 0.02).astype(mx.bfloat16)
            mx.eval(wq, scales, biases, x)
            report[f"quantized_matmul_{bits}bit_g{group}_{rows}x{k}x{n}"] = _rate(
                2.0 * rows * k * n,
                _best_seconds(lambda: mx.quantized_matmul(x, wq, scales, biases, transpose=True, group_size=group, bits=bits)),
            )
            del w, wq, scales, biases, x
        if found is not None:
            path, module = found
            in_dim, out_dim = _linear_dims(module) or (0, 0)
            x = (mx.random.normal((2048, in_dim)) * 0.02).astype(mx.bfloat16)
            mx.eval(x)
            report["model_linear_2048_rows"] = {
                "path": path,
                "in": in_dim,
                "out": out_dim,
                **_rate(2.0 * 2048 * in_dim * out_dim, _best_seconds(lambda: module(x))),
            }
            del x
        if experts_inputs:
            module, shape, dtype, indices = experts_inputs[0]
            estimate = _experts_flops(module)
            x = (mx.random.normal(tuple(shape)) * 0.02).astype(dtype)
            mx.eval(x, indices)
            seconds = _best_seconds(lambda: module(x, indices))
            report["experts_block_isolated"] = {
                "shape": list(shape),
                "routed_rows": int(indices.size),
                **_rate(float(estimate((x, indices)) if estimate else 0), seconds),
            }
            del x
    except Exception as exc:  # noqa: BLE001 - a diagnostic never fails a request
        report["error"] = f"{type(exc).__name__}: {exc}"
    _write(out_dir, f"peaks-{os.getpid()}.json", report)


__all__ = ["ENV", "MIN_ROWS", "WIDE_ROWS", "folder", "forward_scope"]
