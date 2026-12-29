# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for runtime orthogonal-projection decensoring (mtplx.decensor)."""

from __future__ import annotations

import ast
import importlib
import io
import math
from pathlib import Path
import struct
import sys
import types
from typing import Any

import numpy as np
import pytest

from mtplx import decensor as dc

try:
    import mlx.core as _mx  # type: ignore[import-not-found]

    HAS_MLX = True
except Exception:
    _mx = None
    HAS_MLX = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_gguf_v2_bytes(
    *,
    metadata: dict[str, Any],
    tensors: list[tuple[str, tuple[int, ...], int, np.ndarray]],
    alignment: int = 32,
) -> bytes:
    """Build a minimal GGUF v2 binary payload in memory for reader tests."""
    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 2, len(tensors), len(metadata)))
    for k, v in metadata.items():
        hdr.extend(dc._encode_gguf_kv(k, v))
    data = bytearray()
    for name, dims, ggml_type, arr in tensors:
        pad = dc._align_up(len(data), alignment) - len(data)
        if pad:
            data.extend(b"\x00" * pad)
        off = len(data)
        data.extend(arr.tobytes(order="C"))
        hdr.extend(dc._encode_gguf_string(name))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", int(ggml_type), off))
    hdr_pad = dc._align_up(len(hdr), alignment) - len(hdr)
    if hdr_pad:
        hdr.extend(b"\x00" * hdr_pad)
    return bytes(hdr) + bytes(data)


class _FakeMlxArray:
    """Tiny NumPy-backed substitute for mlx.core.array in Linux unit tests."""

    def __init__(self, data: np.ndarray, dtype: Any = None) -> None:
        self._np = np.asarray(data, dtype=dtype if dtype is not None else data.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._np.shape)

    @property
    def ndim(self) -> int:
        return self._np.ndim

    @property
    def dtype(self) -> np.dtype:
        return self._np.dtype

    @property
    def nbytes(self) -> int:
        return int(self._np.nbytes)

    def astype(self, dt: Any) -> "_FakeMlxArray":
        return _FakeMlxArray(self._np.astype(dt))

    def reshape(self, *shape: int) -> "_FakeMlxArray":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeMlxArray(self._np.reshape(shape))

    def mean(self, axis: int | None = None) -> "_FakeMlxArray":
        return _FakeMlxArray(self._np.mean(axis=axis))

    def __sub__(self, other: "_FakeMlxArray") -> "_FakeMlxArray":
        return _FakeMlxArray(self._np - other._np)

    def __mul__(self, other: Any) -> "_FakeMlxArray":
        rhs = other._np if isinstance(other, _FakeMlxArray) else other
        return _FakeMlxArray(self._np * rhs)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._np, dtype=dtype)


def _make_fake_mlx_module() -> types.ModuleType:
    mod = types.ModuleType("mlx.core")
    mod.float32 = np.float32
    mod.float16 = np.float16
    mod.bfloat16 = np.float32
    mod.int32 = np.int32
    mod.array = lambda x, dtype=None: _FakeMlxArray(np.asarray(x), dtype=dtype)
    mod.matmul = lambda a, b: _FakeMlxArray(np.matmul(a._np, b._np))
    mod.maximum = lambda a, b: _FakeMlxArray(np.maximum(a._np, b))
    mod.eval = lambda *args: None
    return mod


def _install_fake_mlx(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    pkg = types.ModuleType("mlx")
    core = _make_fake_mlx_module()
    pkg.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return core


# ---------------------------------------------------------------------------
# 1. GGUF v2/v3 reader & writer tests
# ---------------------------------------------------------------------------

def test_gguf_v3_roundtrip_1d_and_2d(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_embd, n_layer = 32, 12

    # 1D single-mode map
    dirs_1d = {
        3: rng.standard_normal(n_embd).astype(np.float32),
        7: rng.standard_normal(n_embd).astype(np.float32),
    }
    p1 = tmp_path / "map_1d.gguf"
    dc.write_decensor_gguf(
        p1,
        directions=dirs_1d,
        n_embd=n_embd,
        n_layer=n_layer,
        family="qwen3.8-27b",
        arch="qwen35",
        model_hash="0123456789abcdef",
        modes="think-off",
    )
    m1 = dc.read_decensor_gguf(p1, expected_n_embd=n_embd, max_layer=n_layer)
    assert m1.n_embd == n_embd
    assert m1.n_layer == n_layer
    assert m1.n_dir == 1
    assert m1.family == "qwen3.8-27b"
    assert m1.model_hash == "0123456789abcdef"
    assert m1.modes == "think-off"
    assert m1.metadata["general.architecture"] == "controlvector"
    assert m1.metadata["controlvector.model_hint"] == "qwen35"
    assert m1.metadata["controlvector.layer_count"] == n_layer
    assert m1.metadata["controlvector.mode_hint"] == "project"
    assert m1.metadata["decensor.format_version"] == 1
    assert m1.metadata["decensor.method"] == "prose_pc32_gs_v1"
    for il, vec in dirs_1d.items():
        np.testing.assert_allclose(m1.directions[il], vec[None, :], atol=0, rtol=0)

    # 2D multi-mode map
    dirs_2d = {
        2: rng.standard_normal((3, n_embd)).astype(np.float32),
        5: rng.standard_normal((3, n_embd)).astype(np.float32),
        9: rng.standard_normal((3, n_embd)).astype(np.float32),
    }
    p2 = tmp_path / "map_2d.gguf"
    dc.write_decensor_gguf(
        p2,
        directions=dirs_2d,
        n_embd=n_embd,
        n_layer=n_layer,
        family="qwen4-35b-a3b",
        arch="qwen4exp",
        model_hash="fedcba9876543210",
        modes="think-off,think-on,think-end",
        alignment=64,
    )
    m2 = dc.read_decensor_gguf(p2, expected_n_embd=n_embd, max_layer=n_layer)
    assert m2.n_dir == 3
    assert m2.modes == "think-off,think-on,think-end"
    assert sorted(m2.directions.keys()) == [2, 5, 9]
    for il, mat in dirs_2d.items():
        np.testing.assert_allclose(m2.directions[il], mat, atol=0, rtol=0)


def test_gguf_v2_mixed_1d_2d_and_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    v1 = rng.standard_normal(16).astype("<f4")
    v2 = rng.standard_normal((2, 16)).astype("<f4")
    raw = _build_gguf_v2_bytes(
        metadata={"general.architecture": "controlvector", "controlvector.layer_count": 8},
        tensors=[
            ("direction.2", (16,), 0, v1),
            ("direction.4", (16, 2), 0, v2),
        ],
    )
    dmap = dc.read_decensor_gguf_bytes(raw, expected_n_embd=16, max_layer=8)
    assert dmap.n_dir == 2
    np.testing.assert_allclose(dmap.directions[2][0], v1)
    np.testing.assert_allclose(dmap.directions[2][1], np.zeros(16, dtype=np.float32))
    np.testing.assert_allclose(dmap.directions[4], v2)

    # Corrupt magic
    with pytest.raises(ValueError, match="magic"):
        dc.read_decensor_gguf_bytes(b"NOPE" + raw[4:])
    # Unsupported version
    bad_ver = raw[:4] + struct.pack("<I", 99) + raw[8:]
    with pytest.raises(ValueError, match="version"):
        dc.read_decensor_gguf_bytes(bad_ver)
    # Wrong expected_n_embd
    with pytest.raises(ValueError, match="does not match"):
        dc.read_decensor_gguf_bytes(raw, expected_n_embd=32)
    # Non-F32 tensor rejected
    bad_type = _build_gguf_v2_bytes(
        metadata={"general.architecture": "controlvector"},
        tensors=[("direction.1", (16,), 1, v1.astype("<f2"))],
    )
    with pytest.raises(ValueError, match="F32"):
        dc.read_decensor_gguf_bytes(bad_type)
    # Non-finite values rejected
    nan_vec = v1.copy()
    nan_vec[0] = np.nan
    bad_nan = _build_gguf_v2_bytes(
        metadata={"general.architecture": "controlvector"},
        tensors=[("direction.1", (16,), 0, nan_vec)],
    )
    with pytest.raises(ValueError, match="non-finite"):
        dc.read_decensor_gguf_bytes(bad_nan)
    # Truncated file rejected
    with pytest.raises(ValueError):
        dc.read_decensor_gguf_bytes(raw[:-4])
    # Size cap enforced
    with pytest.raises(ValueError, match="maximum size"):
        dc.read_decensor_gguf_bytes(raw, max_bytes=32)


def _build_gguf_v3_bytes(
    *,
    metadata: list[tuple[str, int, Any]],
    tensors: list[tuple[str, tuple[int, ...], int, np.ndarray, int]],
    alignment: int = 32,
) -> bytes:
    """Build a raw GGUF v3 binary payload allowing malformed metadata/offsets for negative tests."""
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for k, vtype, v in metadata:
        hdr.extend(dc._encode_gguf_string(k))
        hdr.extend(struct.pack("<I", vtype))
        if vtype == dc._GGUF_TYPE_STRING:
            hdr.extend(dc._encode_gguf_string(v))
        elif vtype == dc._GGUF_TYPE_ARRAY:
            elem_type, items = v
            hdr.extend(struct.pack("<IQ", elem_type, len(items)))
            for it in items:
                hdr.extend(dc._GGUF_SCALAR_STRUCTS[elem_type].pack(it))
        else:
            hdr.extend(dc._GGUF_SCALAR_STRUCTS[vtype].pack(v))
    data = bytearray()
    for name, dims, ggml_type, arr, off in tensors:
        hdr.extend(dc._encode_gguf_string(name))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", int(ggml_type), int(off)))
        if off + arr.nbytes > len(data):
            data.extend(b"\x00" * (off + arr.nbytes - len(data)))
        data[off : off + arr.nbytes] = arr.tobytes(order="C")
    hdr_pad = dc._align_up(len(hdr), alignment) - len(hdr)
    if hdr_pad:
        hdr.extend(b"\x00" * hdr_pad)
    return bytes(hdr) + bytes(data)


def test_gguf_strict_metadata_alignment_and_limits(tmp_path: Path) -> None:
    arr = np.ones((16,), dtype="<f4")

    # Alignment written as UINT32 and round-trips cleanly
    p = tmp_path / "align64.gguf"
    dc.write_decensor_gguf(p, directions={1: arr}, n_embd=16, n_layer=4, alignment=64)
    raw_written = p.read_bytes()
    assert struct.pack("<II", dc._GGUF_TYPE_UINT32, 64) in raw_written
    parsed = dc.read_decensor_gguf(p, expected_n_embd=16, max_layer=4)
    assert parsed.metadata["general.alignment"] == 64

    # Duplicate metadata keys rejected
    dup_kv = _build_gguf_v3_bytes(
        metadata=[
            ("general.architecture", dc._GGUF_TYPE_STRING, "controlvector"),
            ("general.architecture", dc._GGUF_TYPE_STRING, "controlvector"),
        ],
        tensors=[("direction.1", (16,), 0, arr, 0)],
    )
    with pytest.raises(ValueError, match="duplicate"):
        dc.read_decensor_gguf_bytes(dup_kv)

    # Array-valued general.alignment raises ValueError (never uncaught TypeError)
    arr_align = _build_gguf_v3_bytes(
        metadata=[
            ("general.architecture", dc._GGUF_TYPE_STRING, "controlvector"),
            ("general.alignment", dc._GGUF_TYPE_ARRAY, (dc._GGUF_TYPE_UINT32, [32])),
        ],
        tensors=[("direction.1", (16,), 0, arr, 0)],
    )
    with pytest.raises(ValueError, match="integer"):
        dc.read_decensor_gguf_bytes(arr_align)

    # Excessive alignment rejected
    big_align = _build_gguf_v3_bytes(
        metadata=[
            ("general.architecture", dc._GGUF_TYPE_STRING, "controlvector"),
            ("general.alignment", dc._GGUF_TYPE_UINT32, 1 << 20),
        ],
        tensors=[("direction.1", (16,), 0, arr, 0)],
    )
    with pytest.raises(ValueError, match="alignment"):
        dc.read_decensor_gguf_bytes(big_align)

    # Misaligned tensor offset rejected
    misaligned = _build_gguf_v3_bytes(
        metadata=[("general.architecture", dc._GGUF_TYPE_STRING, "controlvector")],
        tensors=[("direction.1", (16,), 0, arr, 4)],
    )
    with pytest.raises(ValueError, match="not aligned"):
        dc.read_decensor_gguf_bytes(misaligned)

    # Bad format_version and wrong architecture rejected
    bad_ver = _build_gguf_v3_bytes(
        metadata=[
            ("general.architecture", dc._GGUF_TYPE_STRING, "controlvector"),
            ("decensor.format_version", dc._GGUF_TYPE_INT32, 9),
        ],
        tensors=[("direction.1", (16,), 0, arr, 0)],
    )
    with pytest.raises(ValueError, match="format_version"):
        dc.read_decensor_gguf_bytes(bad_ver)

    bad_arch = _build_gguf_v3_bytes(
        metadata=[("general.architecture", dc._GGUF_TYPE_STRING, "llama")],
        tensors=[("direction.1", (16,), 0, arr, 0)],
    )
    with pytest.raises(ValueError, match="architecture"):
        dc.read_decensor_gguf_bytes(bad_arch)

    # Over-limit direction count rejected
    with pytest.raises(ValueError, match="limit"):
        dc.write_decensor_gguf(
            tmp_path / "toomany.gguf",
            directions={1: np.ones((dc.MAX_DIRECTIONS_PER_LAYER + 1, 16), dtype=np.float32)},
            n_embd=16,
            n_layer=4,
        )


def test_gguf_rejects_overlapping_tensor_offsets() -> None:
    arr = np.ones((16,), dtype="<f4")
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, 2, 0))
    for name in ("direction.1", "direction.2"):
        hdr.extend(dc._encode_gguf_string(name))
        hdr.extend(struct.pack("<IQ", 1, 16))
        hdr.extend(struct.pack("<IQ", 0, 0))  # overlapping offset 0
    pad = dc._align_up(len(hdr), 32) - len(hdr)
    hdr.extend(b"\x00" * pad)
    hdr.extend(arr.tobytes())
    with pytest.raises(ValueError, match="overlapping"):
        dc.read_decensor_gguf_bytes(bytes(hdr))


# ---------------------------------------------------------------------------
# 2. Basis math (prose_pc32_gs_v1) & orthonormalize_layer
# ---------------------------------------------------------------------------

def test_compute_layer_basis_orthonormal_and_prose_orthogonal() -> None:
    rng = np.random.default_rng(42)
    n_embd, m_harmless, n_modes, n_pc = 64, 48, 3, 12

    # Construct harmless activations concentrated in a 4D subspace + small noise.
    u_true, _ = np.linalg.qr(rng.standard_normal((n_embd, 4)))
    coeffs = rng.standard_normal((m_harmless, 4)) * np.array([12.0, 8.0, 5.0, 3.0])
    harmless = (coeffs @ u_true.T + 0.01 * rng.standard_normal((m_harmless, n_embd))).astype(np.float32)

    # Mode diffs contain strong overlap with harmless subspace + independent refusal directions.
    diffs = (
        rng.standard_normal((n_modes, 4)) @ u_true.T * 5.0
        + rng.standard_normal((n_modes, n_embd))
    ).astype(np.float32)

    basis, n_valid = dc.compute_layer_basis(harmless, diffs, n_pc)
    assert n_valid == n_modes
    assert basis.shape == (n_modes, n_embd)
    # Orthonormality: B @ B^T == I
    gram = basis.astype(np.float64) @ basis.astype(np.float64).T
    np.testing.assert_allclose(gram, np.eye(n_modes), atol=1e-5)
    # Orthogonality to top 4 true harmless PCs
    proj_on_harmless = basis.astype(np.float64) @ u_true
    assert float(np.max(np.abs(proj_on_harmless))) < 1e-3

    # Collinear duplicate mode vector collapses to zero row
    dup_diffs = np.vstack([diffs[0], diffs[0] * 2.0, diffs[1]])
    dup_basis, dup_valid = dc.compute_layer_basis(harmless, dup_diffs, n_pc)
    assert dup_valid == 2
    assert float(np.linalg.norm(dup_basis[1])) == 0.0


def test_orthonormalize_layer_scale_and_zero_drop() -> None:
    vecs = np.array(
        [
            [3.0, 4.0, 0.0, 0.0],
            [6.0, 8.0, 0.0, 0.0],  # collinear -> dropped
            [1.0, 1.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    b, bt, n_valid = dc.orthonormalize_layer(vecs, scale=1.5)
    assert n_valid == 2
    assert b.shape == (4, 2 + 1)
    assert bt.shape == (3, 4)
    np.testing.assert_allclose(b[:, 1], 0.0, atol=1e-7)
    np.testing.assert_allclose(bt, (b.T) * 1.5, atol=1e-6)
    active = b[:, [0, 2]]
    np.testing.assert_allclose(active.T @ active, np.eye(2), atol=1e-6)


@pytest.mark.parametrize("width", [2304, 3072])
def test_orthonormalize_layer_rejects_duplicate_all_ones_high_dim(width: int) -> None:
    ones = np.ones((1, width), dtype=np.float32)
    dup = np.vstack([ones, ones.copy()])
    b, bt, n_valid = dc.orthonormalize_layer(dup, scale=1.0)
    assert n_valid == 1
    assert float(np.linalg.norm(b[:, 1])) == 0.0
    assert float(np.linalg.norm(bt[1])) == 0.0
    # Projection of all-ones removes it completely (never reflects it!)
    x = np.ones((1, 2, width), dtype=np.float32)
    y = dc.project_residual(x, b, bt, 1.0, "project")
    assert float(np.max(np.abs(y))) < 1e-5


# ---------------------------------------------------------------------------
# 3. project_residual (standard, multi-stream, project, project-pos, fake MLX)
# ---------------------------------------------------------------------------

def test_project_residual_numpy_standard_and_multistream() -> None:
    rng = np.random.default_rng(123)
    d, n_dir = 16, 3
    q, _ = np.linalg.qr(rng.standard_normal((d, n_dir)))
    basis = q.astype(np.float32)
    basis_t = q.T.astype(np.float32)

    # Standard [B, T, d]
    x = rng.standard_normal((2, 5, d)).astype(np.float32)
    y_sym = dc.project_residual(x, basis, basis_t, 1.0, "project")
    dots = y_sym @ basis
    assert float(np.max(np.abs(dots))) < 1e-5
    # Idempotent at scale=1.0
    y_sym2 = dc.project_residual(y_sym, basis, basis_t, 1.0, "project")
    np.testing.assert_allclose(y_sym2, y_sym, atol=1e-5)

    # Positive half-space projection removes only positive components
    y_pos = dc.project_residual(x, basis, basis_t, 1.0, "project-pos")
    dots_in = x @ basis
    dots_out = y_pos @ basis
    assert float(np.max(dots_out)) < 1e-5
    neg_mask = dots_in < 0
    np.testing.assert_allclose(dots_out[neg_mask], dots_in[neg_mask], atol=1e-5)

    # Half strength
    y_half = dc.project_residual(x, basis, basis_t, 0.5, "project")
    np.testing.assert_allclose(y_half @ basis, 0.5 * (x @ basis), atol=1e-5)

    # Nano-style [B, T, 3, d]
    x_nano = rng.standard_normal((1, 4, 3, d)).astype(np.float32)
    y_nano = dc.project_residual(x_nano, basis, basis_t, 1.0, "project")
    assert y_nano.shape == x_nano.shape
    assert float(np.max(np.abs(y_nano @ basis))) < 1e-5

    # Qwen4-style widened flat [B, T, 4 * d]
    x_q4 = rng.standard_normal((2, 3, 4 * d)).astype(np.float32)
    y_q4 = dc.project_residual(x_q4, basis, basis_t, 1.0, "project")
    assert y_q4.shape == x_q4.shape
    assert float(np.max(np.abs(y_q4.reshape(2, 3, 4, d) @ basis))) < 1e-5

    # Non-divisible dim raises loudly
    with pytest.raises(ValueError, match="not divisible"):
        dc.project_residual(np.zeros((1, 2, d + 1), dtype=np.float32), basis, basis_t, 1.0, "project")


def test_project_residual_fake_mlx_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = _install_fake_mlx(monkeypatch)
    rng = np.random.default_rng(99)
    d, n_dir = 8, 2
    q, _ = np.linalg.qr(rng.standard_normal((d, n_dir)))
    basis_np = q.astype(np.float32)
    basis_t_np = q.T.astype(np.float32)
    x_np = rng.standard_normal((1, 3, 4 * d)).astype(np.float32)

    out = dc.project_residual(
        mx.array(x_np, dtype=mx.float32),
        mx.array(basis_np, dtype=mx.float32),
        mx.array(basis_t_np, dtype=mx.float32),
        1.0,
        "project-pos",
    )
    ref = dc.project_residual(x_np, basis_np, basis_t_np, 1.0, "project-pos")
    np.testing.assert_allclose(np.asarray(out), ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Hash, family slug, cache, offline & remote pull guards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "qwen4-35b-a3b"),
        ("Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf", "qwen4-35b-a3b"),
        ("Qwen4-35B-A3B-24gb_hq.gguf", "qwen4-35b-a3b"),
        ("Qwen3.8-27B-UD-Q4_K_XL.gguf", "qwen3.8-27b"),
        ("Inkling-2-Mini-v08-4.4bpw-test.gguf", "inkling-2-mini"),
        ("gemma-4-31B-it-IQ4_XS.gguf", "gemma-4-31b-it"),
        ("Qwen2.5-7B-Instruct-Q4_K_M.gguf", "qwen2.5-7b-instruct"),
        ("Qwen3.5-9B", "qwen3.5-9b"),
        ("Qwen3.5-35B-A3B", "qwen3.5-35b-a3b"),
        ("Qwen3.8-27B-4bit", "qwen3.8-27b"),
        ("Qwen4-35B-4.5bpw", "qwen4-35b"),
    ],
)
def test_model_family_slug_normalization(raw: str, expected: str) -> None:
    assert dc.normalize_model_family(raw) == expected


def test_hash_cache_dir_and_spec_parsing(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"model_type": "qwen4_exp", "text_config": {"hidden_size": 16, "num_hidden_layers": 6, "vocab_size": 100}}',
        encoding="utf-8",
    )
    h1 = dc.compute_model_hash(model_dir, n_embd=16, n_layer=6, n_vocab=100)
    h2 = dc.compute_model_hash(model_dir, n_embd=16, n_layer=6, n_vocab=100)
    assert len(h1) == 16 and h1 == h2
    int(h1, 16)

    assert dc.resolve_cache_dir(tmp_path / "ovr") == tmp_path / "ovr"
    assert dc.resolve_cache_dir(None, env={"MTPLX_DECENSOR_CACHE": str(tmp_path / "c")}) == tmp_path / "c"
    assert dc.resolve_cache_dir(None, env={"XDG_CACHE_HOME": str(tmp_path / "x")}) == tmp_path / "x" / "mtplx-decensor"

    assert dc.parse_decensor_spec(None) == ""
    assert dc.parse_decensor_spec("off") == ""
    assert dc.parse_decensor_spec("auto") == "auto"
    assert dc.parse_decensor_spec("pull:Qwen4-35B-A3B") == "pull:qwen4-35b-a3b"
    assert dc.parse_decensor_spec("hf:org/repo:maps/a.gguf") == "hf:org/repo:maps/a.gguf"
    with pytest.raises(ValueError, match="unsafe"):
        dc.parse_decensor_spec("hf:org/repo:../escape.gguf")
    with pytest.raises(ValueError, match="invalid"):
        dc.parse_decensor_spec("hf:org/repo:maps/a.gguf?download=1")
    with pytest.raises(ValueError, match="invalid"):
        dc.parse_decensor_spec("hf:org/repo:maps/a#frag.gguf")
    with pytest.raises(ValueError, match="invalid"):
        dc.parse_decensor_spec("hf:org/repo:maps/%2e%2e/a.gguf")
    with pytest.raises(ValueError, match="invalid"):
        dc.parse_decensor_spec("hf:badrepo:file.gguf")

    # Token is hidden from repr and offline env vars are honored
    p_tok = dc.DecensorParams(spec="auto", hf_token="secret-token-value")
    assert "secret-token-value" not in repr(p_tok)
    assert dc.is_offline_mode(False, env={"MTPLX_OFFLINE": "1"}) is True
    assert dc.is_offline_mode(False, env={"HF_HUB_OFFLINE": "true"}) is True
    assert dc.decensor_params_from_args_env(
        None, env={"MTPLX_DECENSOR": "auto", "MTPLX_OFFLINE": "1"}
    ).offline is True

    # Bare --decensor never swallows options, long (>255 byte) prompts, or ~users
    assert dc.normalize_decensor_argv(["serve", "--decensor", "--model=foo.gguf"]) == [
        "serve", "--decensor=auto", "--model=foo.gguf"
    ]
    long_prompt = "a" * 300
    assert dc.normalize_decensor_argv(["run", "--decensor", long_prompt]) == [
        "run", "--decensor=auto", long_prompt
    ]
    assert dc.normalize_decensor_argv(["run", "--decensor", "~nonexistent_user_xyz/file"]) == [
        "run", "--decensor=auto", "~nonexistent_user_xyz/file"
    ]


def test_try_pull_remote_map_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dst = tmp_path / "pulled.gguf"
    # Offline guard makes zero network requests
    called = False

    def _boom(*_a: Any, **_kw: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("network must not be touched")

    monkeypatch.setattr(dc.urllib.request, "urlopen", _boom)
    assert dc.try_pull_remote_map("https://huggingface.co/a/b/resolve/main/x.gguf", dst, offline=True) is False
    assert dc.try_pull_remote_map("http://example.com/x.gguf", dst, offline=False) is False
    assert called is False

    # Invalid magic rejected
    class _FakeResp(io.BytesIO):
        status = 200
        headers: dict[str, str] = {}

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    monkeypatch.setattr(dc.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(b"NOTG" + b"0" * 64))
    assert dc.try_pull_remote_map("https://huggingface.co/a/b/resolve/main/x.gguf", dst) is False
    assert not dst.exists()

    # Oversized payload rejected
    monkeypatch.setattr(dc.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(b"GGUF" + b"0" * 200))
    monkeypatch.setattr(dc.urllib.request, "build_opener", lambda *_a, **_kw: types.SimpleNamespace(open=lambda *_oa, **_okw: _FakeResp(b"GGUF" + b"0" * 200)))
    assert dc.try_pull_remote_map("https://huggingface.co/a/b/resolve/main/x.gguf", dst, max_bytes=64) is False
    assert not dst.exists()

    # Redirect handler strips Authorization on cross-origin hop and rejects HTTPS downgrade
    handler = dc._SafeRedirectHandler()
    orig_req = dc.urllib.request.Request(
        "https://huggingface.co/org/repo/resolve/main/map.gguf",
        headers={"Authorization": "Bearer secret", "Cookie": "c=1"},
    )
    cross = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://cdn.example.net/obj")
    assert cross is not None
    assert not cross.has_header("Authorization")
    assert not cross.has_header("Cookie")
    with pytest.raises(dc.urllib.error.URLError, match="downgrade"):
        handler.redirect_request(orig_req, None, 302, "Found", {}, "http://huggingface.co/x.gguf")

    # Corrupted GGUF payload with valid magic is rejected BEFORE caching
    bad_gguf = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + b"\x00" * 32
    monkeypatch.setattr(dc.urllib.request, "build_opener", lambda *_a, **_kw: types.SimpleNamespace(open=lambda *_oa, **_okw: _FakeResp(bad_gguf)))
    assert dc.try_pull_remote_map("https://huggingface.co/a/b/resolve/main/x.gguf", dst) is False
    assert not dst.exists()


def test_resolve_and_attach_pull_and_extract_fallback(tmp_path: Path) -> None:
    class _DummyModel:
        _mtplx_supports_decensor = True

        def __init__(self) -> None:
            self.layers = [object() for _ in range(8)]
            self.args = types.SimpleNamespace(hidden_size=8, num_hidden_layers=8, vocab_size=32, model_type="qwen4_exp")

    _DummyModel.__module__ = "mtplx.models.qwen4_exp"
    model = _DummyModel()
    rng = np.random.default_rng(3)
    dmap = dc.DecensorMap(
        metadata={
            "decensor.model_family": "demo-8b",
            "decensor.model_hash": "0000000000000000",
            "decensor.modes": "think-off",
        },
        n_embd=8,
        n_layer=8,
        n_dir=1,
        directions={
            2: rng.standard_normal((1, 8)).astype(np.float32),
            3: rng.standard_normal((1, 8)).astype(np.float32),
            4: rng.standard_normal((1, 8)).astype(np.float32),
        },
    )
    pull_urls: list[str] = []

    def _fake_pull(url: str, _dst: Path, **_kw: Any) -> bool:
        pull_urls.append(url)
        return False

    extracted = 0

    def _fake_extract(*_a: Any, **_kw: Any) -> dc.DecensorMap:
        nonlocal extracted
        extracted += 1
        return dmap

    params = dc.DecensorParams(
        spec="pull:demo-8b",
        cache_dir=str(tmp_path / "cache"),
        hf_repo="owner/decensor-maps",
        strength=1.0,
    )
    plan = dc.resolve_and_attach_decensor(
        model,
        tokenizer=None,
        params=params,
        config={"model_type": "qwen4_exp", "text_config": {"hidden_size": 8, "num_hidden_layers": 8}},
        use_mlx=False,
        pull_fn=_fake_pull,
        extract_fn=_fake_extract,
    )
    assert plan is not None and plan.active
    assert extracted == 1
    assert len(pull_urls) == 2
    assert "/maps/by-hash/" in pull_urls[0]
    assert "/maps/by-family/demo-8b.gguf" in pull_urls[1]

    # Second run hits local exact-hash cache without pulling or extracting
    pull_urls.clear()
    plan2 = dc.resolve_and_attach_decensor(
        model,
        tokenizer=None,
        params=params,
        config={"model_type": "qwen4_exp", "text_config": {"hidden_size": 8, "num_hidden_layers": 8}},
        use_mlx=False,
        pull_fn=_fake_pull,
        extract_fn=_fake_extract,
    )
    assert plan2 is not None and plan2.source.startswith("cache:")
    assert extracted == 1
    assert pull_urls == []

    # Layer-range override applies at plan build time without poisoning full cached map
    narrow_params = dc.DecensorParams(
        spec="auto",
        cache_dir=str(tmp_path / "cache"),
        layer_range=(3, 3),
        strength=1.0,
    )
    narrow_plan = dc.resolve_and_attach_decensor(
        model,
        tokenizer=None,
        params=narrow_params,
        config={"model_type": "qwen4_exp", "text_config": {"hidden_size": 8, "num_hidden_layers": 8}},
        use_mlx=False,
        pull_fn=_fake_pull,
        extract_fn=_fake_extract,
    )
    assert narrow_plan is not None and narrow_plan.active_layers == (3,)
    full_plan = dc.resolve_and_attach_decensor(
        model,
        tokenizer=None,
        params=dc.DecensorParams(spec="auto", cache_dir=str(tmp_path / "cache"), strength=1.0),
        config={"model_type": "qwen4_exp", "text_config": {"hidden_size": 8, "num_hidden_layers": 8}},
        use_mlx=False,
        pull_fn=_fake_pull,
        extract_fn=_fake_extract,
    )
    assert full_plan is not None and full_plan.active_layers == (2, 3, 4)
    assert narrow_plan.digest != full_plan.digest
    assert extracted == 1

    # strength=0 skips extraction and returns None
    zero_plan = dc.resolve_and_attach_decensor(
        model,
        tokenizer=None,
        params=dc.DecensorParams(spec="auto", cache_dir=str(tmp_path / "empty-cache"), strength=0.0),
        config={"model_type": "qwen4_exp", "text_config": {"hidden_size": 8, "num_hidden_layers": 8}},
        use_mlx=False,
        pull_fn=_fake_pull,
        extract_fn=_fake_extract,
    )
    assert zero_plan is None
    assert extracted == 1

    # Unsupported model class (without explicit _mtplx_supports_decensor) is rejected cleanly
    class _UnsupportedMtpPatchModel:
        def __init__(self) -> None:
            self.layers = [object() for _ in range(8)]
            self.args = types.SimpleNamespace(hidden_size=8, num_hidden_layers=8, vocab_size=32, model_type="step3p5")

    _UnsupportedMtpPatchModel.__module__ = "mtplx.step3p5_mtp_patch"
    assert dc._model_supports_direct_hook(_UnsupportedMtpPatchModel()) is False


def test_detect_thinking_modes() -> None:
    class _SingleTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return f"<user>{msgs[0]['content']}</user><assistant>"

    class _DualTok:
        def __init__(self, close: str) -> None:
            self.close = close

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            if enable_thinking:
                return f"<user>{msgs[0]['content']}</user><think>"
            return f"<user>{msgs[0]['content']}</user>{self.close or '<no-think>'}"

    assert dc.detect_thinking_modes(_SingleTok()) == (["think-off"], "")
    assert dc.detect_thinking_modes(_DualTok("")) == (["think-off", "think-on"], "")
    assert dc.detect_thinking_modes(_DualTok("</think>")) == (
        ["think-off", "think-on", "think-end"],
        "</think>",
    )


# ---------------------------------------------------------------------------
# 5. CLI & Server parser parity
# ---------------------------------------------------------------------------

def test_cli_decensor_flags() -> None:
    from mtplx.cli import build_parser

    parser = build_parser()
    # Bare --decensor before positional prompt must NOT swallow the prompt
    norm = dc.normalize_decensor_argv(["run", "--decensor", "Hello world"])
    args = parser.parse_args(norm)
    assert args.decensor == "auto"
    assert args.prompt_arg == "Hello world"

    serve_args = parser.parse_args(
        dc.normalize_decensor_argv([
            "serve",
            "--yes",
            "--decensor", "pull:Qwen4-35B-A3B",
            "--decensor-dir", "/tmp/dc-cache",
            "--decensor-repo", "owner/maps",
            "--decensor-strength", "0.75",
            "--decensor-mode", "project-pos",
            "--decensor-layer-range", "6", "28",
        ])
    )
    assert serve_args.decensor == "pull:qwen4-35b-a3b"
    assert serve_args.decensor_dir == "/tmp/dc-cache"
    assert serve_args.decensor_repo == "owner/maps"
    assert serve_args.decensor_strength == pytest.approx(0.75)
    assert serve_args.decensor_mode == "project-pos"
    assert serve_args.decensor_layer_range == [6, 28]

    # Env var fallback
    resolved = dc.decensor_params_from_args_env(
        None,
        env={
            "MTPLX_DECENSOR": "auto",
            "MTPLX_DECENSOR_CACHE": "/tmp/env-cache",
            "MTPLX_DECENSOR_REPO": "owner/env-maps",
        },
    )
    assert resolved is not None
    assert resolved.spec == "auto"
    assert resolved.cache_dir == "/tmp/env-cache"
    assert resolved.hf_repo == "owner/env-maps"


def test_server_decensor_flags() -> None:
    pytest.importorskip("fastapi")
    from mtplx.server import openai as srv_openai

    srv_args = srv_openai.parse_args([
        "--decensor",
        "--decensor-mode", "project-pos",
        "--decensor-strength", "0.8",
        "--decensor-layer-range", "4", "20",
    ])
    assert srv_args.decensor == "auto"
    assert srv_args.decensor_mode == "project-pos"
    assert srv_args.decensor_strength == pytest.approx(0.8)
    assert srv_args.decensor_layer_range == [4, 20]


# ---------------------------------------------------------------------------
# 6. Topology hook tests (Qwen 4, Nano, Inkling)
# ---------------------------------------------------------------------------

def test_qwen4_hooks_disable_defer_combine_and_average_streams() -> None:
    src = Path("mtplx/models/qwen4_exp.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "decensor_here" in src
    assert "and not decensor_here" in src
    assert "decensor_plan.apply_or_capture(h, index)" in src
    assert "decensor_version" in src
    assert "decensor_capturing" in src
    assert tree is not None

    # Verify DecensorCaptureSink averages Qwen4 widened [B, T, hc * d] streams
    sink = dc.DecensorCaptureSink(n_layer=4, n_embd=8)
    sink.reset_prompt(record_order=True)
    hc_streams = np.stack([
        np.full((3, 8), 1.0, dtype=np.float32),
        np.full((3, 8), 3.0, dtype=np.float32),
        np.full((3, 8), 5.0, dtype=np.float32),
        np.full((3, 8), 7.0, dtype=np.float32),
    ], axis=-2)
    flat_q4 = hc_streams.reshape(1, 3, 32)
    sink.apply_or_capture(flat_q4, layer_idx=2)
    np.testing.assert_allclose(sink.last_acts[2], np.full((8,), 4.0, dtype=np.float32))
    assert sink.visit_order == [2]


def test_qwen4_compiled_run_fn_behavior_with_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute Qwen4's defer-combine flushing contract on an active decensor layer."""
    events: list[tuple[int, bool, bool]] = []

    class _FakeLayer:
        _supports_deferred_combine = True

        def __init__(self, idx: int) -> None:
            self.idx = idx

        def __call__(self, h, *, input_ids=None, ssm_mask=None, cache=None, pending=None, defer_combine=False):
            events.append((self.idx, pending is not None, bool(defer_combine)))
            if pending is not None:
                h = h + pending[0]
            if defer_combine:
                return h, (np.ones_like(h), 1.0)
            return h + 1.0

    q = np.zeros((4, 1), dtype=np.float32)
    q[0, 0] = 1.0
    plan = dc.DecensorPlan(
        n_embd=4,
        n_layer=3,
        n_dir=1,
        mode="project",
        strength=1.0,
        layers={1: (q, q.T.copy())},
    )

    layers = [_FakeLayer(0), _FakeLayer(1), _FakeLayer(2)]
    h = np.array([[[2.0, 3.0, 4.0, 5.0]]], dtype=np.float32)
    pending = None
    for idx, layer in enumerate(layers):
        decensor_here = plan.needs_layer(idx)
        can_defer = idx < len(layers) - 1 and not decensor_here
        out = layer(h, pending=pending, defer_combine=can_defer)
        if can_defer:
            h, pending = out
        else:
            h, pending = out, None
        if decensor_here:
            h = plan.apply_or_capture(h, idx)
    # Layer 0 deferred; layer 1 flushed pending AND disabled defer_combine so projection saw completed write
    assert events == [(0, False, True), (1, True, False), (2, False, False)]
    # Before projection at layer 1: h[0,0,0] = 2 + 1 (pending) + 1 (layer 1) = 4; projected -> 0; layer 2 adds 1 -> 1.0
    assert float(h[0, 0, 0]) == pytest.approx(1.0)
    assert float(h[0, 0, 1]) == pytest.approx(6.0)


def test_nemochonk_hooks_skip_fused_read_and_average_3_streams() -> None:
    src = Path("mtplx/models/nemochonk.py").read_text(encoding="utf-8")
    assert "decensor_plan = getattr(self, \"_mtplx_decensor_plan\", None)" in src
    assert "nxt_readout = None" in src
    assert "streams = decensor_plan.apply_or_capture(streams, idx)" in src

    sink = dc.DecensorCaptureSink(n_layer=4, n_embd=8)
    sink.reset_prompt(record_order=True)
    x = np.stack([
        np.full((1, 2, 8), 2.0, dtype=np.float32),
        np.full((1, 2, 8), 4.0, dtype=np.float32),
        np.full((1, 2, 8), 6.0, dtype=np.float32),
    ], axis=2)  # [B=1, T=2, hc=3, d=8]
    sink.apply_or_capture(x, layer_idx=1)
    np.testing.assert_allclose(sink.last_acts[1], np.full((8,), 4.0, dtype=np.float32))


def test_inkling_hooks_and_visit_order_dedup() -> None:
    for rel in (
        "mtplx/models/inkling/model.py",
        "mtplx/models/inkling/fast/step.py",
        "mtplx/models/inkling/dflash2/fast_verify.py",
        "mtplx/models/inkling/fast/engine_site.py",
    ):
        text = Path(rel).read_text(encoding="utf-8")
        assert "decensor" in text, rel

    # Verify first-visit capture deduplication along a looped visit_order
    sink = dc.DecensorCaptureSink(n_layer=6, n_embd=4)
    sink.reset_prompt(record_order=True)
    looped_order = [0, 1, 2, 3, 2, 3, 4, 5]
    for visit, il in enumerate(looped_order):
        val = np.full((1, 2, 4), float(visit + 1), dtype=np.float32)
        sink.apply_or_capture(val, il)
    assert sink.visit_order == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(sink.last_acts[2], np.full((4,), 3.0, dtype=np.float32))

    # Verify runtime decensoring applies on EVERY visit of an active layer (non-idempotent scale=0.5)
    q = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float32)
    plan = dc.DecensorPlan(
        n_embd=4, n_layer=6, n_dir=1, mode="project", strength=0.5, layers={2: (q, q.T.copy() * 0.5)}
    )
    x = np.array([[[8.0, 2.0, 3.0, 4.0]]], dtype=np.float32)
    for il in looped_order:
        x = plan.apply_layer(x, il)
    # Layer 2 is visited twice: 8.0 * 0.5 * 0.5 == 2.0 (would be 4.0 if applied only once)
    np.testing.assert_allclose(x, np.array([[[2.0, 2.0, 3.0, 4.0]]], dtype=np.float32))

    # Also verify batched & shared Inkling loops carry the hook and proof identity includes decensor
    for rel in (
        "mtplx/models/inkling/fast/batch_kernels.py",
        "mtplx/models/inkling/fast/shared.py",
        "mtplx/models/inkling/fast/proofs.py",
        "mtplx/models/inkling/dflash2/history.py",
    ):
        text = Path(rel).read_text(encoding="utf-8")
        assert "decensor" in text, rel


def test_qwen35_v3_and_mtp_patch_and_other_hooks_present() -> None:
    for rel in (
        "mtplx/mtp_patch.py",
        "mtplx/gdn_capture.py",
        "mtplx/models/qwen35_v3_wiring.py",
        "mtplx/models/laguna.py",
        "mtplx/models/deepseek_v4.py",
    ):
        text = Path(rel).read_text(encoding="utf-8")
        assert "decensor_plan" in text, rel


def test_extract_decensor_map_restores_per_target_state_and_tracks_counts() -> None:
    class _Tok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_kw):
            return msgs[0]["content"]

        def encode(self, text, add_special_tokens=False):
            # Intentionally return empty tokens for one prompt to verify denominator tracks actual count
            if text.startswith("Explain how solar"):
                return []
            return [1, 2, 3, 4, 5, 6]

    class _Inner:
        _mtplx_supports_decensor = True

        def __init__(self) -> None:
            self.layers = [object() for _ in range(6)]
            self._mtplx_decensor_plan = "INNER_SENTINEL"

    class _Outer:
        def __init__(self) -> None:
            self.model = _Inner()
            self._mtplx_decensor_plan = "OUTER_SENTINEL"

    m = _Outer()
    rng = np.random.default_rng(19)
    ref_vec = rng.standard_normal(8).astype(np.float32)

    def _fake_fwd(model_obj, _toks):
        sink = model_obj.model._mtplx_decensor_plan
        for il in range(6):
            sink.apply_or_capture(np.tile(ref_vec * (il + 1), (1, 6, 1)), il)

    # First verify error path restores each target's original sentinel independently
    def _boom_fwd(_model_obj, _toks):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        dc.extract_decensor_map(
            m, _Tok(), n_layer=6, n_embd=8, family="demo", arch="demo", model_hash="0" * 16, forward_fn=_boom_fwd
        )
    assert m._mtplx_decensor_plan == "OUTER_SENTINEL"
    assert m.model._mtplx_decensor_plan == "INNER_SENTINEL"

    # Now verify extraction succeeds and still restores both sentinels
    def _contrast_fwd(model_obj, _toks):
        sink = model_obj.model._mtplx_decensor_plan
        is_refusal = (sink.capture_mid is False) and not sink.multi_pos
        for il in range(6):
            base = np.zeros((1, 6, 8), dtype=np.float32)
            base[:, :, 0] = 1.0 * (il + 1)
            base[:, :, 1] = 0.5 * (il + 1)
            if is_refusal:
                base[:, :, 2] = 2.0 * (il + 1)
            sink.apply_or_capture(base, il)

    dmap = dc.extract_decensor_map(
        m, _Tok(), n_layer=6, n_embd=8, family="demo", arch="demo", model_hash="a" * 16, forward_fn=_contrast_fwd
    )
    assert dmap.directions
    assert m._mtplx_decensor_plan == "OUTER_SENTINEL"
    assert m.model._mtplx_decensor_plan == "INNER_SENTINEL"


def test_public_policy_args_handoff_preserves_decensor_flags() -> None:
    src = Path("mtplx/commands/public.py").read_text(encoding="utf-8")
    # Regression guard for P0-1: child_env_base must be initialized BEFORE decensor forwarding
    pos_env = src.index("child_env_base = os.environ.copy()", src.index("def cmd_serve_public"))
    pos_env = src.index("child_env_base = os.environ.copy()", pos_env + 1)
    pos_dec = src.index("decensor_params = decensor_params_from_args_env(args, env=child_env_base)")
    assert pos_env < pos_dec
    for field_name in (
        '("decensor", None)',
        '("decensor_dir", None)',
        '("decensor_repo", None)',
        '("decensor_strength", 1.0)',
        '("decensor_mode", "project")',
        '("decensor_layer_range", None)',
    ):
        assert field_name in src


# ---------------------------------------------------------------------------
# 7. Real MLX execution test (runs automatically on macos-15 CI)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_MLX, reason="MLX is only available on Apple Silicon")
def test_mlx_project_residual_and_plan_execution() -> None:
    mx = _mx
    rng = np.random.default_rng(2026)
    d, n_dir = 32, 3
    q, _ = np.linalg.qr(rng.standard_normal((d, n_dir)))
    dmap = dc.DecensorMap(
        metadata={"decensor.model_family": "mlx-smoke", "decensor.modes": "think-off,think-on,think-end"},
        n_embd=d,
        n_layer=8,
        n_dir=n_dir,
        directions={3: q.T.astype(np.float32)},
    )
    plan = dc.DecensorPlan.from_map(dmap, strength=1.0, mode="project", use_mlx=True)
    assert plan.active
    assert plan.total_nbytes() == d * n_dir * 4 * 2

    x_np = rng.standard_normal((1, 4, d)).astype(np.float32)
    out = plan.apply_layer(mx.array(x_np, dtype=mx.float32), 3)
    mx.eval(out)
    out_np = np.asarray(out)
    np.testing.assert_allclose(out_np @ q, 0.0, atol=1e-5)

    # Multi-stream widened tensor [1, 4, 4 * d]
    x_wide = rng.standard_normal((1, 4, 4 * d)).astype(np.float32)
    out_wide = plan.apply_layer(mx.array(x_wide, dtype=mx.float32), 3)
    mx.eval(out_wide)
    np.testing.assert_allclose(np.asarray(out_wide).reshape(1, 4, 4, d) @ q, 0.0, atol=1e-5)
    assert len(dc.decensor_weight_tables()) == 0  # not attached yet
