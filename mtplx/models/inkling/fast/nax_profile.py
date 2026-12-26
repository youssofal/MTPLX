"""The relative-position profile of a visit, ``rel @ rel_basis``, as our launch (lane F1).

RC6 multiplies each visit's relative queries ``rel`` ``(1, W, 24, 16)`` bf16 by the layer's basis
``(16, 1024)`` with one library product on the matrix units: 48 launches a one-token step, each a
single remainder step of the library's tile loop (K = 16, padded to its 32), accumulated in float32
and stored as bf16. This launch issues the same two matrix-unit multiplies per 16 rows and 32
columns (the installed MLX's own fragment layout and multiply-accumulate, ``steel/gemm/nax.h``,
read from the installed package when the launch is built, ``library_gemm.library``), with the same
zero padding and the same float32-to-bf16 store, so its outputs carry the library's bits; one
simdgroup per (16-row block, 32-column tile).

Class A, decided per shape on this Mac on the first call against the library product, bit for bit;
a float16 stream (the FP16 siblings), another K or a shape that differs keeps the library's launch,
counted ``fallback.nax_profile.<why>``. A GPU without matrix units (Apple GPU generation below 17:
M1 to M4) keeps it too, before anything is built (``fallback.nax_profile.no_matrix_units``): the
library's product there is its simdgroup-matrix form, which this launch does not reproduce.
``MTPLX_INKLING_NAX_PROFILE=0`` turns it off.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx
from mtplx.metal_files import metal_beside
from .. import launch_limits

from .library_gemm import gpu_generation
from .routes import count

_METAL = metal_beside(__file__)

#: (rows, K, columns, basis dtype) -> True when the launch gives the library's bits on this Mac.
_VERDICT: dict = {}
SIMDGROUPS = 8

_SOURCE = _METAL["_SOURCE"]


def enabled():
    return os.environ.get("MTPLX_INKLING_NAX_PROFILE", "1").strip().lower() not in ("0", "off", "false", "no")


@lru_cache(maxsize=1)
def _library():
    # The installed MLX's matrix-unit fragment and multiply (steel/gemm/nax.h, with the tile loop
    # that includes it): library_gemm's reader, shared with the exact read.
    from .library_gemm import library

    return library("matrix_units")


@lru_cache(maxsize=1)
def _kernel():
    text, _why = _library()
    return launch_limits.kernel(name="mtplx_inkling_nax_profile", input_names=["rel", "basis"],
                                output_names=["out"], source=_SOURCE,
                                header=text + "\nusing namespace mlx::steel;\n")


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        mx.array_equal(mx.contiguous(a).view(mx.uint16), mx.contiguous(b).view(mx.uint16)).item())


def _launch(rel, basis):
    k, n = basis.shape
    rows = rel.size // k
    items = -(-rows // 16) * (n // 32)
    return _kernel()(
        inputs=[rel, basis],
        template=[("M", rows), ("K", k), ("N", n), ("NSG", SIMDGROUPS)],
        grid=(-(-items // SIMDGROUPS) * SIMDGROUPS * 32, 1, 1),
        threadgroup=(SIMDGROUPS * 32, 1, 1),
        output_shapes=[(*rel.shape[:-1], n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def profile(rel, basis, stock):
    """``rel @ basis.astype(rel.dtype)`` (bf16) in our launch where proven, else ``stock()``."""
    if not enabled():
        return stock()
    why = None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        why = "device"
    elif rel.dtype != mx.bfloat16 or basis.dtype not in (mx.bfloat16, mx.float32):
        why = "dtype"
    elif basis.ndim != 2 or rel.shape[-1] != basis.shape[0] or basis.shape[0] > 32 or basis.shape[1] % 32:
        why = "shape"
    elif gpu_generation() < 17:
        why = "no_matrix_units"
    elif _library()[0] is None:
        why = "library_text"
    if why is not None:
        count(f"fallback.nax_profile.{why}")
        return stock()
    key = (rel.size // basis.shape[0], basis.shape[0], basis.shape[1], str(basis.dtype))
    verdict = _VERDICT.get(key)
    if verdict is None:
        try:
            got, want = _launch(rel, basis), stock()
            mx.eval(got, want)
            verdict = _same(got, want)
        except (RuntimeError, ValueError):
            verdict = False
        _VERDICT[key] = verdict
        from .attn_input import count_route

        count_route(("proved:" if verdict else "refused:") + "nax_profile_" + "_".join(map(str, key)))
    if not verdict:
        count("fallback.nax_profile.differs")
        return stock()
    return _launch(rel, basis)


__all__ = ["enabled", "profile"]
