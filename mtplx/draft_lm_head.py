"""Draft-only LM-head helpers for MTPLX speculative proposals."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import sys
import time
from typing import Any


def normalize_draft_lm_head_spec(
    value: Any,
    *,
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return a validated draft LM-head spec from profile/contract metadata."""
    if value is None:
        return fallback
    if not isinstance(value, dict):
        raise ValueError("draft LM-head spec must be an object")
    if "bits" not in value:
        raise ValueError("draft LM-head spec missing bits")
    bits = int(value["bits"])
    group_size = int(value.get("group_size", 64))
    mode = str(value.get("mode", "affine"))
    if bits <= 0:
        raise ValueError("draft LM-head bits must be positive")
    if group_size <= 0:
        raise ValueError("draft LM-head group_size must be positive")
    if mode not in {"affine", "symmetric"}:
        raise ValueError("draft LM-head mode must be 'affine' or 'symmetric'")
    return {"bits": bits, "group_size": group_size, "mode": mode}


def draft_lm_head_spec_from_runtime_contract(
    contract_data: Any,
    *,
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve a model-specific draft-head recommendation from contract data."""
    if not isinstance(contract_data, dict):
        return fallback
    return normalize_draft_lm_head_spec(
        contract_data.get("recommended_draft_lm_head"),
        fallback=fallback,
    )


def _text_model(model: Any) -> Any:
    return getattr(model, "language_model", model)


def _draft_dtype(source):
    import mlx.core as mx

    return mx.float16 if source.dtype == mx.float16 else mx.bfloat16


def _make_requantized_head(
    module: Any, *, bits: int, group_size: int, mode: str, dtype: Any = None,
) -> tuple[Any, dict[str, Any]]:
    started = time.perf_counter()
    if (
        int(module.bits) == int(bits)
        and int(module.group_size) == int(group_size)
        and str(module.mode) == str(mode)
    ):
        report = {
            "original": {
                "bits": int(module.bits),
                "group_size": int(module.group_size),
                "mode": str(module.mode),
                "weight_shape": list(module.weight.shape),
                "scales_shape": list(module.scales.shape),
            },
            "draft_only": {
                "bits": int(module.bits),
                "group_size": int(module.group_size),
                "mode": str(module.mode),
                "weight_shape": list(module.weight.shape),
                "scales_shape": list(module.scales.shape),
            },
            "reused_existing_quantization": True,
            "elapsed_s": time.perf_counter() - started,
        }
        return module, report
    quantized = _requantize_in_row_chunks(
        module,
        bits=bits,
        group_size=group_size,
        mode=mode,
        dtype=dtype,
    )
    report = {
        "original": {
            "bits": int(module.bits),
            "group_size": int(module.group_size),
            "mode": str(module.mode),
            "weight_shape": list(module.weight.shape),
            "scales_shape": list(module.scales.shape),
        },
        "draft_only": {
            "bits": int(quantized.bits),
            "group_size": int(quantized.group_size),
            "mode": str(quantized.mode),
            "weight_shape": list(quantized.weight.shape),
            "scales_shape": list(quantized.scales.shape),
        },
        "elapsed_s": time.perf_counter() - started,
    }
    return quantized, report


#: Rows per requantization chunk. Affine/symmetric quantization groups run
#: along the input axis, so every output row quantizes independently and a
#: row-chunked pass is bit-identical to the whole-tensor pass; it just never
#: holds the dense bf16 head in memory (2.4 GiB for a 248k x 5120 head).
_REQUANTIZE_ROWS_PER_CHUNK = 8192


class ZeroedDraftHeadError(RuntimeError):
    """The requantized draft head read back as all zeros (a silent Metal OOM)."""


def _quantized_linear_from_parts(
    *,
    weight: Any,
    scales: Any,
    biases: Any | None,
    bias: Any | None,
    input_dims: int,
    output_dims: int,
    group_size: int,
    bits: int,
    mode: str,
) -> Any:
    """Build an ``nn.QuantizedLinear`` around already-quantized parts.

    ``nn.QuantizedLinear(...)`` allocates and quantizes a random dense weight
    of the full size before anything can be assigned, which is exactly the
    allocation this module must avoid on tight machines; ``from_linear``
    needs the dense tensor. So the module is assembled directly.
    """

    import mlx.nn as nn

    module = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(module)
    module.group_size = int(group_size)
    module.bits = int(bits)
    module.mode = str(mode)
    module.weight = weight
    module.scales = scales
    if biases is not None:
        module.biases = biases
    if bias is not None:
        module.bias = bias
    module.freeze()
    return module


def _requantize_in_row_chunks(
    module: Any,
    *,
    bits: int,
    group_size: int,
    mode: str,
    rows_per_chunk: int = _REQUANTIZE_ROWS_PER_CHUNK,
    dtype: Any = None,
) -> Any:
    """Requantize a ``QuantizedLinear`` head to ``bits``/``group_size`` in row chunks.

    Issue #483 (M1 Pro, 32 GB): the whole-tensor path dequantized the 8-bit
    head to a 2.4 GiB dense bf16 intermediate on top of the resident model,
    the 4-bit quantize of that intermediate hit a Metal OOM that surfaced
    only in the command-buffer callback, and the helper returned a head
    whose weight, scales and biases all read back as zero. Draft acceptance
    fell to under 1% and MTP ran at 4-6 tok/s while the target was healthy.
    Each chunk here dequantizes and requantizes ``rows_per_chunk`` output
    rows (about 80 MB of bf16 at the 27B head shape), the parts are
    concatenated, and the result is bit-identical to the whole-tensor pass.
    A head that still reads back as zero raises :class:`ZeroedDraftHeadError`
    so the caller can fall back instead of serving a dead drafter.
    """

    import mlx.core as mx

    dtype = dtype or _draft_dtype(module.scales)
    total_rows = int(module.weight.shape[0])
    weights: list[Any] = []
    scales: list[Any] = []
    biases: list[Any] = []
    has_biases = "biases" in module and module.biases is not None
    for start in range(0, total_rows, int(rows_per_chunk)):
        stop = min(total_rows, start + int(rows_per_chunk))
        dense_chunk = mx.dequantize(
            module.weight[start:stop],
            module.scales[start:stop],
            module.biases[start:stop] if has_biases else None,
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        ).astype(dtype)
        parts = mx.quantize(dense_chunk, group_size=group_size, bits=bits, mode=mode)
        weights.append(parts[0])
        scales.append(parts[1])
        if len(parts) > 2 and parts[2] is not None:
            biases.append(parts[2])
        mx.eval(*parts)
        del dense_chunk
    weight = mx.concatenate(weights, axis=0) if len(weights) > 1 else weights[0]
    scale = mx.concatenate(scales, axis=0) if len(scales) > 1 else scales[0]
    bias_parts = (
        (mx.concatenate(biases, axis=0) if len(biases) > 1 else biases[0])
        if biases
        else None
    )
    mx.eval(weight, scale, *( [bias_parts] if bias_parts is not None else [] ))
    # A silent Metal OOM leaves every part zeroed; a real head never has
    # all-zero scales. Check the scales (small) rather than the weight.
    if not bool(mx.any(scale != 0).item()):
        raise ZeroedDraftHeadError(
            "requantized draft LM head read back as all zeros "
            f"({total_rows} rows, {bits}-bit/g{group_size}); the device ran out "
            "of memory while building it"
        )
    input_dims = int(module.scales.shape[1]) * int(module.group_size)
    return _quantized_linear_from_parts(
        weight=weight,
        scales=scale,
        biases=bias_parts,
        bias=module.bias if "bias" in module else None,
        input_dims=input_dims,
        output_dims=total_rows,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )


def _quantize_linear_like_head(
    module: Any,
    *,
    bits: int,
    group_size: int,
    mode: str,
) -> tuple[Any, dict[str, Any]]:
    import mlx.nn as nn

    try:
        from .mtp_adapters import LoRALinear
    except Exception:  # pragma: no cover - defensive for minimal import contexts
        LoRALinear = None  # type: ignore[assignment]

    if LoRALinear is not None and isinstance(module, LoRALinear):
        draft_base, report = _quantize_linear_like_head(
            module.base,
            bits=bits,
            group_size=group_size,
            mode=mode,
        )
        module.base = draft_base
        report = {
            "wrapper": "LoRALinear",
            "base": report,
            "draft_only": report["draft_only"],
        }
        return module, report
    if isinstance(module, nn.QuantizedLinear):
        return _make_requantized_head(
            module,
            bits=bits,
            group_size=group_size,
            mode=mode,
        )
    if isinstance(module, nn.Linear):
        return _make_quantized_dense_head(
            module,
            bits=bits,
            group_size=group_size,
            mode=mode,
        )
    raise TypeError(f"head is not Linear/QuantizedLinear: {type(module)!r}")


def _make_quantized_dense_head(module: Any, *, bits: int, group_size: int, mode: str, dtype=None) -> tuple[Any, dict[str, Any]]:
    import mlx.core as mx
    import mlx.nn as nn

    started = time.perf_counter()
    dtype = dtype or _draft_dtype(module.weight)
    dense = module.weight.astype(dtype)
    mx.eval(dense)
    linear = nn.Linear(int(dense.shape[1]), int(dense.shape[0]), bias=("bias" in module))
    linear.weight = dense
    if "bias" in module:
        linear.bias = module.bias.astype(dtype)
    quantized = nn.QuantizedLinear.from_linear(
        linear,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    mx.eval(quantized.weight, quantized.scales, quantized.biases)
    report = {
        "source": "dense_lm_head",
        "original": {
            "bits": "dense",
            "dtype": str(module.weight.dtype),
            "weight_shape": list(module.weight.shape),
            "scales_shape": None,
        },
        "draft_only": {
            "bits": int(quantized.bits),
            "group_size": int(quantized.group_size),
            "mode": str(quantized.mode),
            "weight_shape": list(quantized.weight.shape),
            "scales_shape": list(quantized.scales.shape),
        },
        "reused_existing_quantization": False,
        "elapsed_s": time.perf_counter() - started,
    }
    return quantized, report


def _embedding_report(module: Any) -> dict[str, Any]:
    return {
        "bits": int(getattr(module, "bits")),
        "group_size": int(getattr(module, "group_size")),
        "mode": str(getattr(module, "mode")),
        "weight_shape": list(module.weight.shape),
        "scales_shape": list(module.scales.shape),
    }


def _make_embedding_as_linear_head(
    module: Any,
    *,
    bits: int,
    group_size: int,
    mode: str,
    dtype=None,
) -> tuple[Any, dict[str, Any]]:
    import mlx.core as mx
    import mlx.nn as nn

    class _EmbeddingAsLinear(nn.Module):
        def __init__(self, embedding: Any):
            super().__init__()
            self.embedding = embedding

        def __call__(self, x):
            return self.embedding.as_linear(x)

        def _mtplx_proposal_rows(self):
            # A transformed embedding may override as_linear. Only the
            # ordinary affine table has the same row layout as a linear head.
            return self.embedding if type(self.embedding) is nn.QuantizedEmbedding else None

    started = time.perf_counter()
    if isinstance(module, nn.QuantizedEmbedding):
        original = _embedding_report(module)
        if (
            int(module.bits) == int(bits)
            and int(module.group_size) == int(group_size)
            and str(module.mode) == str(mode)
        ):
            return _EmbeddingAsLinear(module), {
                "source": "tied_embedding",
                "original": original,
                "draft_only": original,
                "reused_existing_quantization": True,
                "elapsed_s": time.perf_counter() - started,
            }
        # Bound the workspace when the tied table needs another affine packing.
        linear, report = _make_requantized_head(module, bits=bits, group_size=group_size, mode=mode, dtype=dtype)
        return linear, {**report, "source": "tied_embedding", "reused_existing_quantization": False}
    elif isinstance(module, nn.Embedding):
        dense = module.weight.astype(dtype or _draft_dtype(module.weight))
        original = {
            "bits": "bf16",
            "group_size": None,
            "mode": "none",
            "weight_shape": list(module.weight.shape),
            "scales_shape": None,
        }
    else:
        raise TypeError(f"embed_tokens is not Embedding/QuantizedEmbedding: {type(module)!r}")

    embedding = nn.Embedding(int(dense.shape[0]), int(dense.shape[1]))
    embedding.weight = dense
    quantized = nn.QuantizedEmbedding.from_embedding(
        embedding,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    mx.eval(quantized.weight, quantized.scales, quantized.biases)
    return _EmbeddingAsLinear(quantized), {
        "source": "tied_embedding",
        "original": original,
        "draft_only": _embedding_report(quantized),
        "reused_existing_quantization": False,
        "elapsed_s": time.perf_counter() - started,
    }


def _is_rotated_packed_head(module: Any) -> bool:
    try:
        from .models.prism_hadamard_qwen35 import HadamardQuantizedLinear
    except Exception:  # pragma: no cover - the model module needs mlx-lm
        return False
    return isinstance(module, HadamardQuantizedLinear)


def _install_draft_lm_head(rt: Any, *, bits: int, group_size: int, mode: str) -> dict[str, Any]:
    import mlx.nn as nn

    text = _text_model(rt.model)
    mtp_layers = getattr(getattr(text, "mtp", None), "layers", None)
    step_shared_heads = [
        (idx, layer, getattr(layer, "shared_head_head", None))
        for idx, layer in enumerate(mtp_layers or [])
        if getattr(layer, "shared_head_head", None) is not None
    ]
    if step_shared_heads:
        started = time.perf_counter()
        reports: list[dict[str, Any]] = []
        for idx, layer, head in step_shared_heads:
            draft_head, report = _quantize_linear_like_head(
                head,
                bits=bits,
                group_size=group_size,
                mode=mode,
            )
            layer.shared_head_head = draft_head
            reports.append({"layer": idx, **report})
        text._mtplx_step_mtp_draft_shared_heads = {
            "bits": int(bits),
            "group_size": int(group_size),
            "mode": str(mode),
            "layers": len(reports),
        }
        return {
            "source": "step_mtp_shared_head",
            "layers": reports,
            "elapsed_s": time.perf_counter() - started,
        }

    from .frspec_draft import frspec_enabled, install_frspec_draft_head

    explicit = frspec_enabled()
    vocabulary = getattr(rt, "draft_vocabulary", None)
    automatic = vocabulary is not None and "MTPLX_FRSPEC_DRAFT" not in os.environ
    if getattr(rt, "routed_moe_lane", False):
        from .kernels import launch_cuts
        if launch_cuts.ENV in os.environ and not launch_cuts.requested("compact_draft_vocabulary"):
            explicit = automatic = False
    module = getattr(text, "lm_head", None)
    if automatic and getattr(rt, "dense_verify_default", False) and "MTPLX_FRSPEC_LEGACY" not in os.environ:
        # Make only the configured vocabulary's rows on small-memory Macs.
        # A custom projection or an explicitly selected full head takes its
        # normal constructor below.
        tied = module is None and bool(getattr(getattr(text, "args", None), "tie_word_embeddings", False))
        target = getattr(getattr(text, "model", None), "embed_tokens", None) if tied else module
        if type(target) in (nn.QuantizedLinear, nn.QuantizedEmbedding) and (
            target.bits, target.group_size, target.mode
        ) != (bits, group_size, mode):
            source = target
            if tied:
                source, _ = _make_embedding_as_linear_head(
                    target, bits=target.bits, group_size=target.group_size, mode=target.mode
                )
            compact = install_frspec_draft_head(
                text, default_vocab=vocabulary, source_head=source, packing=(bits, group_size, mode)
            )
            if compact["installed"]:
                report = {
                    "source": "tied_embedding" if tied else "lm_head",
                    "original": _embedding_report(target),
                    "draft_only": _embedding_report(text._mtplx_frspec_draft_head.head),
                    "reused_existing_quantization": False,
                    "frspec": compact,
                }
                from .kernels import draft_step as _draft_step

                _draft_step.bind_after_head_install(rt)
                return report
            from .backends import fences

            fences.count_decline(fences.DRAFT_VOCABULARY.name, str(compact["reason"]))
            print(f"[frspec] ranked construction declined: {compact}", file=sys.stderr, flush=True)
    if module is not None:
        if _is_rotated_packed_head(module):
            # Prism ML's rotated ternary head (Bonsai) is already 2.25 bits
            # per weight: a 4-bit draft copy would read twice the bytes per
            # draft position, and a copy built from the raw packed rows
            # without the activation transform would draft from garbage. The
            # drafter shares the target head, which is exact (same law,
            # verified by the target) and is the smallest head available.
            draft_head = module
            packed = {
                "bits": int(module.bits),
                "group_size": int(module.group_size),
                "mode": str(module.mode),
                "weight_shape": list(module.weight.shape),
                "scales_shape": list(module.scales.shape),
            }
            report = {
                "source": "rotated_packed_lm_head",
                "original": dict(packed),
                "draft_only": dict(packed),
                "reused_existing_quantization": True,
                "requested": {"bits": int(bits), "group_size": int(group_size), "mode": str(mode)},
            }
        elif isinstance(module, nn.QuantizedLinear):
            try:
                draft_head, report = _make_requantized_head(
                    module,
                    bits=bits,
                    group_size=group_size,
                    mode=mode,
                )
            except (ZeroedDraftHeadError, RuntimeError) as exc:
                # Fail closed to the head that is already resident: a
                # drafter that shares the target's quantized head is exact
                # (same law, verified by the target) and merely reads more
                # bytes per draft position. Never serve a zeroed head
                # (issue #483: 0.4% acceptance, 4 tok/s on a 32 GB M1 Pro).
                print(
                    "[draft-lm-head] requantization failed "
                    f"({type(exc).__name__}: {exc}); reusing the target "
                    f"{int(module.bits)}-bit/g{int(module.group_size)} head as "
                    "the draft head",
                    file=sys.stderr,
                    flush=True,
                )
                draft_head = module
                report = {
                    "original": {
                        "bits": int(module.bits),
                        "group_size": int(module.group_size),
                        "mode": str(module.mode),
                        "weight_shape": list(module.weight.shape),
                        "scales_shape": list(module.scales.shape),
                    },
                    "draft_only": {
                        "bits": int(module.bits),
                        "group_size": int(module.group_size),
                        "mode": str(module.mode),
                        "weight_shape": list(module.weight.shape),
                        "scales_shape": list(module.scales.shape),
                    },
                    "reused_existing_quantization": True,
                    "requantization_failed": f"{type(exc).__name__}: {exc}",
                }
        elif isinstance(module, nn.Linear):
            draft_head, report = _make_quantized_dense_head(
                module,
                bits=bits,
                group_size=group_size,
                mode=mode,
            )
        else:
            raise TypeError(f"lm_head is not Linear/QuantizedLinear: {type(module)!r}")
    elif bool(getattr(getattr(text, "args", None), "tie_word_embeddings", False)):
        embed_tokens = getattr(getattr(text, "model", None), "embed_tokens", None)
        draft_head, report = _make_embedding_as_linear_head(
            embed_tokens,
            bits=bits,
            group_size=group_size,
            mode=mode,
        )
    else:
        raise AttributeError("model has no lm_head and does not tie output projection to embeddings")
    text._mtplx_draft_lm_head = draft_head
    if automatic or explicit:
        report = dict(report)
        proofs = getattr(rt, "kernel_proofs", None) if getattr(rt, "routed_moe_lane", False) else None
        frspec_packing: tuple[int, int, str] | None = None
        raw_pack_bits = os.environ.get("MTPLX_FRSPEC_PACK_BITS", "").strip()
        raw_requant = os.environ.get("MTPLX_FRSPEC_REQUANT", "").strip().lower()
        if raw_pack_bits in ("3", "4"):
            frspec_packing = (int(raw_pack_bits), int(group_size), str(mode))
        elif raw_requant in ("1", "true", "yes", "on") and int(bits) < 8:
            frspec_packing = (int(bits), int(group_size), str(mode))
        try:
            report["frspec"] = install_frspec_draft_head(
                text, default_vocab=vocabulary, proofs=proofs,
                packing=frspec_packing,
                indexed=bool(
                    frspec_packing is None
                    and getattr(rt, "dense_verify_default", False)
                    and report.get("reused_existing_quantization")
                ),
            )
        except (MemoryError, RuntimeError, TypeError, ValueError, OSError) as exc:
            if not automatic or proofs is None:
                raise
            report["frspec"] = {"installed": False, "reason": f"ranked head setup raised {type(exc).__name__}: {exc}"}
        if proofs is not None:
            from .kernels import launch_cuts
            result = report["frspec"]
            launch_cuts.model_verdict("compact_draft_vocabulary", result.get("reason"))
        if explicit and not report["frspec"].get("installed"):
            raise RuntimeError(
                "FR-Spec draft head installation failed: "
                f"{report['frspec'].get('reason', 'unknown reason')}"
            )
        print(f"[frspec] install report: {report['frspec']}", file=sys.stderr, flush=True)
    else:
        print(
            "[frspec] disabled (MTPLX_FRSPEC_DRAFT="
            f"{os.environ.get('MTPLX_FRSPEC_DRAFT')!r})",
            file=sys.stderr,
            flush=True,
        )
    from .kernels import draft_step as _draft_step

    _draft_step.bind_after_head_install(rt)
    return report


# ===========================================================================
# Coarse-to-Fine Exact Draft Vocabulary Readout (Class A Exact)
# ===========================================================================


def coarse_vocab_bytes(
    vocab_size: int,
    hidden_size: int,
    *,
    bits: int = 3,
    group_size: int = 64,
    meta_dtype_bytes: int = 2,
) -> int:
    """Exact byte footprint of a 2-bit / 3-bit affine coarse screening table.

    Matches ``mtplx.memory_plan.coarse_draft_vocab_bytes_from_config`` so the
    memory planner prices the shared screening table accurately:
    - 248,320 x 2,048 @ 2-bit / g128: ~143.0 MB (136.4 MiB)
    - 248,320 x 2,048 @ 2-bit / g64:  ~158.9 MB (151.6 MiB)
    - 248,320 x 2,048 @ 3-bit / g64:  ~222.5 MB (212.2 MiB)
    """
    v = int(vocab_size)
    h = int(hidden_size)
    if v <= 0 or h <= 0:
        return 0
    b = max(1, int(bits))
    gs = max(1, int(group_size))
    packed_row = (h * b + 7) // 8
    meta_row = ((h + gs - 1) // gs) * (2 * int(meta_dtype_bytes))
    return v * (packed_row + meta_row)


_FINE_INDEXED_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline uint32_t _mtplx_unpack_affine(const device uint32_t* w_row, uint32_t k, uint32_t bits) {
  if (bits == 4u) {
    return (w_row[k >> 3] >> ((k & 7u) << 2)) & 0xFu;
  }
  if (bits == 8u) {
    return (w_row[k >> 2] >> ((k & 3u) << 3)) & 0xFFu;
  }
  if (bits == 2u) {
    return (w_row[k >> 4] >> ((k & 15u) << 1)) & 0x3u;
  }
  const uint32_t mask = (1u << bits) - 1u;
  const uint32_t bit_pos = k * bits;
  const uint32_t word_idx = bit_pos >> 5;
  const uint32_t bit_off = bit_pos & 31u;
  uint32_t q = (w_row[word_idx] >> bit_off) & mask;
  if (bit_off + bits > 32u) {
    const uint32_t lo_bits = 32u - bit_off;
    q |= (w_row[word_idx + 1u] << lo_bits) & mask;
  }
  return q;
}
"""

_FINE_INDEXED_SOURCE = """
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t m = threadgroup_position_in_grid.y;
  const uint32_t cand_col = threadgroup_position_in_grid.x * 4u + sg;

  const uint32_t K_cands = meta[0];
  const uint32_t H = meta[1];
  const uint32_t num_groups = H / uint32_t(GS);
  const uint32_t packed_k = (H * uint32_t(BITS)) >> 5;

  if (cand_col >= K_cands) {
    return;
  }

  const uint32_t row_id = uint32_t(cand_ids[uint64_t(m) * uint64_t(K_cands) + uint64_t(cand_col)]);
  const device T* x_row = x + uint64_t(m) * uint64_t(H);
  const device uint32_t* w_row = w_packed + uint64_t(row_id) * uint64_t(packed_k);
  const device T* s_row = scales + uint64_t(row_id) * uint64_t(num_groups);
  const device T* b_row = biases + uint64_t(row_id) * uint64_t(num_groups);

  float acc = 0.0f;

  if (BITS == 4) {
    // 1 uint32_t = 8 4-bit weights; 32 lanes read 256 contiguous weights per step.
    for (uint32_t w_base = 0u; w_base < packed_k; w_base += 32u) {
      const uint32_t wi = w_base + lane;
      if (wi < packed_k) {
        const uint32_t k0 = wi << 3;
        const uint32_t g = k0 / uint32_t(GS);
        const uint32_t word = w_row[wi];
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        float qx = 0.0f;
        float xs = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          const float xv = float(x_row[k0 + j]);
          const float qv = float((word >> (j << 2)) & 0xFu);
          qx = fma(xv, qv, qx);
          xs += xv;
        }
        acc = fma(s, qx, fma(b, xs, acc));
      }
    }
  } else if (BITS == 8) {
    // 1 uint32_t = 4 8-bit weights; 32 lanes read 128 contiguous weights per step.
    for (uint32_t w_base = 0u; w_base < packed_k; w_base += 32u) {
      const uint32_t wi = w_base + lane;
      if (wi < packed_k) {
        const uint32_t k0 = wi << 2;
        const uint32_t g = k0 / uint32_t(GS);
        const uint32_t word = w_row[wi];
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        float qx = 0.0f;
        float xs = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          const float xv = float(x_row[k0 + j]);
          const float qv = float((word >> (j << 3)) & 0xFFu);
          qx = fma(xv, qv, qx);
          xs += xv;
        }
        acc = fma(s, qx, fma(b, xs, acc));
      }
    }
  } else {
    for (uint32_t k = lane; k < H; k += 32u) {
      const uint32_t g = k / uint32_t(GS);
      const float xv = float(x_row[k]);
      const float qv = float(_mtplx_unpack_affine(w_row, k, uint32_t(BITS)));
      const float s = float(s_row[g]);
      const float b = float(b_row[g]);
      acc = fma(xv, fma(s, qv, b), acc);
    }
  }

  acc = simd_sum(acc);
  if (lane == 0u) {
    out[uint64_t(m) * uint64_t(K_cands) + uint64_t(cand_col)] = T(acc);
  }
"""


@lru_cache(maxsize=32)
def _fine_indexed_affine_kernel(bits: int, group_size: int):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name=f"mtplx_draft_fine_indexed_b{int(bits)}_g{int(group_size)}",
        input_names=["x", "w_packed", "scales", "biases", "cand_ids", "meta"],
        output_names=["out"],
        header=_FINE_INDEXED_HEADER,
        source=_FINE_INDEXED_SOURCE,
    )


def _extract_linear_head_parts(head: Any) -> tuple[str, Any]:
    """Identify underlying full head module ('quantized_affine', 'dense', or 'callable')."""
    import mlx.nn as nn

    tied_rows = getattr(head, "_mtplx_proposal_rows", None)
    inner = tied_rows() if callable(tied_rows) else head
    if inner is None:
        inner = head
    if isinstance(inner, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        if getattr(inner, "mode", "affine") == "affine" and getattr(inner, "biases", None) is not None:
            return "quantized_affine", inner
    if isinstance(inner, (nn.Linear, nn.Embedding)):
        return "dense", inner
    return "callable", head


def _fine_evaluate_rows(head: Any, x_2d: Any, cand_ids: Any) -> Any:
    """Evaluate ONLY the shortlisted candidate rows ``cand_ids`` [M, K] against ``head``."""
    import mlx.core as mx

    kind, target = _extract_linear_head_parts(head)
    rows = int(x_2d.shape[0])
    hidden = int(x_2d.shape[1])
    k_cands = int(cand_ids.shape[1])

    if kind == "quantized_affine":
        bits = int(target.bits)
        gs = int(target.group_size)
        if bits in (2, 3, 4, 5, 6, 8) and gs in (32, 64, 128) and x_2d.dtype == target.scales.dtype:
            kernel = _fine_indexed_affine_kernel(bits, gs)
            meta = mx.array([k_cands, hidden], dtype=mx.uint32)
            tgs_x = (k_cands + 3) // 4
            out = kernel(
                inputs=[
                    mx.contiguous(x_2d),
                    target.weight,
                    target.scales,
                    target.biases,
                    mx.contiguous(cand_ids.astype(mx.int32)),
                    meta,
                ],
                template=[("T", x_2d.dtype), ("BITS", bits), ("GS", gs)],
                grid=(tgs_x * 128, rows, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(rows, k_cands)],
                output_dtypes=[x_2d.dtype],
            )[0]
            linear_bias = target.get("bias") if hasattr(target, "get") else getattr(target, "bias", None)
            if linear_bias is not None:
                out = out + mx.take(linear_bias, cand_ids, axis=0)
            return out
        # Fallback for non-standard quantized packing / dtype mismatch: gather just K rows.
        out_rows = []
        for m in range(rows):
            ids_m = cand_ids[m]
            w_m = mx.take(target.weight, ids_m, axis=0)
            s_m = mx.take(target.scales, ids_m, axis=0)
            b_m = mx.take(target.biases, ids_m, axis=0)
            y_m = mx.quantized_matmul(
                x_2d[m : m + 1],
                w_m,
                scales=s_m,
                biases=b_m,
                transpose=True,
                group_size=gs,
                bits=bits,
            )
            out_rows.append(y_m)
        out = mx.concatenate(out_rows, axis=0)
        linear_bias = target.get("bias") if hasattr(target, "get") else getattr(target, "bias", None)
        if linear_bias is not None:
            out = out + mx.take(linear_bias, cand_ids, axis=0)
        return out

    if kind == "dense":
        out_rows = []
        for m in range(rows):
            w_m = mx.take(target.weight, cand_ids[m], axis=0)
            y_m = x_2d[m : m + 1] @ w_m.T
            out_rows.append(y_m)
        out = mx.concatenate(out_rows, axis=0)
        linear_bias = target.get("bias") if hasattr(target, "get") else getattr(target, "bias", None)
        if linear_bias is not None:
            out = out + mx.take(linear_bias, cand_ids, axis=0)
        return out

    # Generic fallback: evaluate full head and gather candidate columns.
    full = head(x_2d)
    return mx.take_along_axis(full, cand_ids, axis=-1)


@dataclass
class CoarseToFineResult:
    """Result of one coarse-to-fine exact draft vocabulary readout."""

    top1_ids: Any  # mx.array [...,] int32 exact argmax tokens
    cand_ids: Any | None  # mx.array [M, K] int32 on fast path, None on full fallback
    cand_logits: Any | None  # mx.array [M, K] exact fine logits on fast path
    shortlist_mass: float
    used_fallback: bool
    fallback_reason: str | None
    vocab_size: int
    lead_shape: tuple[int, ...]
    _full_logits: Any | None = None

    def full_logits(self) -> Any:
        """Return dense ``[..., vocab_size]`` logits (materialized lazily on fast path)."""
        if self._full_logits is not None:
            return self._full_logits
        import mlx.core as mx

        assert self.cand_ids is not None and self.cand_logits is not None
        rows = int(self.cand_logits.shape[0])
        base = mx.full((rows, self.vocab_size), -1.0e30, dtype=self.cand_logits.dtype)
        dense = mx.put_along_axis(base, self.cand_ids, self.cand_logits, axis=-1)
        return dense.reshape(*self.lead_shape, self.vocab_size)


def _build_coarse_table_and_error_bounds(
    full_head: Any,
    *,
    coarse_bits: int,
    coarse_group_size: int,
    rows_per_chunk: int = _REQUANTIZE_ROWS_PER_CHUNK,
    dtype: Any = None,
) -> tuple[Any, Any, int, int]:
    """Chunk-build 2-bit/3-bit coarse affine screening table + per-row L2 residual norms."""
    import mlx.core as mx
    import mlx.nn as nn

    if int(coarse_bits) not in (2, 3):
        raise ValueError(f"coarse_bits must be 2 or 3, got {coarse_bits}")

    kind, target = _extract_linear_head_parts(full_head)
    if kind == "quantized_affine":
        total_rows = int(target.weight.shape[0])
        hidden_dims = int(target.scales.shape[1]) * int(target.group_size)
        out_dtype = dtype or _draft_dtype(target.scales)
        has_biases = getattr(target, "biases", None) is not None
    elif kind == "dense":
        total_rows = int(target.weight.shape[0])
        hidden_dims = int(target.weight.shape[1])
        out_dtype = dtype or _draft_dtype(target.weight)
        has_biases = False
    else:
        raise TypeError(
            f"CoarseToFineDraftLMHead requires Linear/QuantizedLinear/QuantizedEmbedding, got {type(full_head)!r}"
        )

    weights: list[Any] = []
    scales: list[Any] = []
    biases: list[Any] = []
    row_err_l2: list[Any] = []

    for start in range(0, total_rows, int(rows_per_chunk)):
        stop = min(total_rows, start + int(rows_per_chunk))
        if kind == "quantized_affine":
            dense_chunk = mx.dequantize(
                target.weight[start:stop],
                target.scales[start:stop],
                target.biases[start:stop] if has_biases else None,
                group_size=int(target.group_size),
                bits=int(target.bits),
                mode=str(target.mode),
            ).astype(out_dtype)
        else:
            dense_chunk = target.weight[start:stop].astype(out_dtype)

        parts = mx.quantize(
            dense_chunk,
            group_size=int(coarse_group_size),
            bits=int(coarse_bits),
            mode="affine",
        )
        c_w, c_s, c_b = parts[0], parts[1], parts[2]
        recon = mx.dequantize(
            c_w,
            c_s,
            c_b,
            group_size=int(coarse_group_size),
            bits=int(coarse_bits),
            mode="affine",
        )
        diff = dense_chunk.astype(mx.float32) - recon.astype(mx.float32)
        err_norm = mx.sqrt(mx.sum(diff * diff, axis=-1)).astype(mx.float16)

        weights.append(c_w)
        scales.append(c_s)
        biases.append(c_b)
        row_err_l2.append(err_norm)
        mx.eval(c_w, c_s, c_b, err_norm)
        del dense_chunk, recon, diff

    weight = mx.concatenate(weights, axis=0) if len(weights) > 1 else weights[0]
    scale = mx.concatenate(scales, axis=0) if len(scales) > 1 else scales[0]
    bias_q = mx.concatenate(biases, axis=0) if len(biases) > 1 else biases[0]
    err_l2 = mx.concatenate(row_err_l2, axis=0) if len(row_err_l2) > 1 else row_err_l2[0]
    mx.eval(weight, scale, bias_q, err_l2)

    if not bool(mx.any(scale != 0).item()):
        raise ZeroedDraftHeadError(
            f"coarse draft screening head read back as all zeros ({total_rows} rows, "
            f"{coarse_bits}-bit/g{coarse_group_size})"
        )

    linear_bias = target.get("bias") if hasattr(target, "get") else getattr(target, "bias", None)
    coarse_module = _quantized_linear_from_parts(
        weight=weight,
        scales=scale,
        biases=bias_q,
        bias=linear_bias,
        input_dims=hidden_dims,
        output_dims=total_rows,
        group_size=int(coarse_group_size),
        bits=int(coarse_bits),
        mode="affine",
    )
    return coarse_module, err_l2, total_rows, hidden_dims


class CoarseToFineDraftLMHead:
    """Two-stage Class-A exact draft vocabulary readout.

    Stage 1 screens the full vocabulary using a compact 2-bit / 3-bit affine
    coarse table (~143–222 MB at 248K x 2048).
    Stage 2 evaluates ONLY the top-K shortlisted rows against the full draft
    ``lm_head`` via a direct indexed Metal kernel (no weight copy).

    Supports:
    - Greedy exact argmax + optional strict Cauchy-Schwarz certificate
    - Sampled top-k / top-p / temperature with shortlist probability-mass gate
    - Clean integration with ``compact_vocab_guard``
    - Counted automatic fallback to exact full readout whenever shortlist mass
      falls below ``mass_threshold``, margin check fails, or guard requests full.
    """

    def __init__(
        self,
        *,
        full_head: Any,
        coarse_head: Any,
        row_err_l2: Any,
        vocab_size: int,
        hidden_size: int,
        coarse_bits: int,
        coarse_group_size: int,
        shortlist_k: int = 512,
        mass_threshold: float = 0.995,
        temperature: float = 1.0,
        top_k: int = 20,
        top_p: float = 0.95,
        certify_exact: bool = False,
        compact_guard_forces_full: bool = True,
    ) -> None:
        self.full_head = full_head
        self.coarse_head = coarse_head
        self.row_err_l2 = row_err_l2
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.coarse_bits = int(coarse_bits)
        self.coarse_group_size = int(coarse_group_size)
        self.shortlist_k = max(1, min(int(shortlist_k), self.vocab_size - 1))
        self.mass_threshold = float(mass_threshold)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.certify_exact = bool(certify_exact)
        self.compact_guard_forces_full = bool(compact_guard_forces_full)
        self._stats: dict[str, Any] = {
            "calls": 0,
            "fast_path_hits": 0,
            "full_fallbacks": 0,
            "full_fallbacks_mass": 0,
            "full_fallbacks_margin": 0,
            "full_fallbacks_guard": 0,
            "full_fallbacks_forced": 0,
            "mass_sum": 0.0,
            "mass_samples": 0,
        }

    @classmethod
    def from_head(
        cls,
        full_head: Any,
        *,
        coarse_bits: int = 3,
        coarse_group_size: int = 64,
        shortlist_k: int = 512,
        mass_threshold: float = 0.995,
        temperature: float = 1.0,
        top_k: int = 20,
        top_p: float = 0.95,
        certify_exact: bool = False,
        compact_guard_forces_full: bool = True,
        rows_per_chunk: int = _REQUANTIZE_ROWS_PER_CHUNK,
    ) -> "CoarseToFineDraftLMHead":
        coarse_head, row_err_l2, vocab_size, hidden_size = _build_coarse_table_and_error_bounds(
            full_head,
            coarse_bits=coarse_bits,
            coarse_group_size=coarse_group_size,
            rows_per_chunk=rows_per_chunk,
        )
        return cls(
            full_head=full_head,
            coarse_head=coarse_head,
            row_err_l2=row_err_l2,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            coarse_bits=coarse_bits,
            coarse_group_size=coarse_group_size,
            shortlist_k=shortlist_k,
            mass_threshold=mass_threshold,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            certify_exact=certify_exact,
            compact_guard_forces_full=compact_guard_forces_full,
        )

    def coarse_vocab_bytes(self) -> int:
        """Exact resident byte size of the 2-bit / 3-bit coarse screening table."""
        total = int(self.coarse_head.weight.nbytes) + int(self.coarse_head.scales.nbytes)
        if getattr(self.coarse_head, "biases", None) is not None:
            total += int(self.coarse_head.biases.nbytes)
        return total

    def coarse_vocab_bytes_breakdown(self) -> dict[str, int]:
        w_bytes = int(self.coarse_head.weight.nbytes)
        s_bytes = int(self.coarse_head.scales.nbytes)
        b_bytes = int(self.coarse_head.biases.nbytes) if getattr(self.coarse_head, "biases", None) is not None else 0
        err_bytes = int(self.row_err_l2.nbytes) if self.row_err_l2 is not None else 0
        return {
            "weight_bytes": w_bytes,
            "scales_bytes": s_bytes,
            "biases_bytes": b_bytes,
            "coarse_table_bytes": w_bytes + s_bytes + b_bytes,
            "error_bound_bytes": err_bytes,
            "formula_bytes": coarse_vocab_bytes(
                self.vocab_size,
                self.hidden_size,
                bits=self.coarse_bits,
                group_size=self.coarse_group_size,
            ),
        }

    def _run_full_fallback(
        self,
        x_2d: Any,
        lead_shape: tuple[int, ...],
        *,
        reason: str,
        shortlist_mass: float,
    ) -> CoarseToFineResult:
        import mlx.core as mx

        self._stats["full_fallbacks"] += 1
        key = f"full_fallbacks_{reason}"
        if key in self._stats:
            self._stats[key] += 1
        full_2d = self.full_head(x_2d)
        top1 = mx.argmax(full_2d, axis=-1).astype(mx.int32).reshape(lead_shape)
        full_out = full_2d.reshape(*lead_shape, self.vocab_size)
        return CoarseToFineResult(
            top1_ids=top1,
            cand_ids=None,
            cand_logits=None,
            shortlist_mass=float(shortlist_mass),
            used_fallback=True,
            fallback_reason=reason,
            vocab_size=self.vocab_size,
            lead_shape=lead_shape,
            _full_logits=full_out,
        )

    def screen_and_evaluate(
        self,
        x: Any,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        shortlist_k: int | None = None,
        mass_threshold: float | None = None,
        certify_exact: bool | None = None,
        force_full: bool = False,
        respect_compact_guard: bool = True,
    ) -> CoarseToFineResult:
        """Screen top-K rows on the coarse table and evaluate exact fine logits."""
        import mlx.core as mx

        self._stats["calls"] += 1
        lead_shape = tuple(int(d) for d in x.shape[:-1])
        x_2d = x.reshape(-1, self.hidden_size)
        rows = int(x_2d.shape[0])

        if force_full:
            return self._run_full_fallback(x_2d, lead_shape, reason="forced", shortlist_mass=1.0)

        if respect_compact_guard and self.compact_guard_forces_full:
            from . import compact_vocab_guard

            if compact_vocab_guard.full_head():
                return self._run_full_fallback(x_2d, lead_shape, reason="guard", shortlist_mass=1.0)

        k_req = self.shortlist_k if shortlist_k is None else int(shortlist_k)
        k_eff = max(1, min(k_req, self.vocab_size - 1))
        if top_k is not None and int(top_k) > 0:
            k_eff = min(self.vocab_size - 1, max(k_eff, int(top_k)))
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_temp_pos = max(eff_temp, 1e-4) if eff_temp > 0.0 else 1.0
        eff_threshold = self.mass_threshold if mass_threshold is None else float(mass_threshold)
        eff_certify = self.certify_exact if certify_exact is None else bool(certify_exact)

        # Stage 1: Coarse full-vocabulary screening (reads only 2-bit / 3-bit table).
        coarse_2d = self.coarse_head(x_2d)
        coarse_f32 = coarse_2d.astype(mx.float32)

        # Partition at kth=k_eff so [:, :k_eff] are the exact top-K candidates and
        # [:, k_eff] is the exact maximum excluded coarse logit.
        part_idx = mx.argpartition(-coarse_f32, kth=k_eff, axis=-1)
        cand_ids = part_idx[:, :k_eff].astype(mx.int32)
        cand_coarse_f32 = mx.take_along_axis(coarse_f32, cand_ids, axis=-1)
        outside_max_coarse = mx.take_along_axis(coarse_f32, part_idx[:, k_eff : k_eff + 1], axis=-1)

        # Stage 2: Exact fine evaluation on ONLY the K shortlisted rows.
        fine_cand = _fine_evaluate_rows(self.full_head, x_2d, cand_ids)
        fine_f32 = fine_cand.astype(mx.float32)

        # Stage 3: Shortlist probability-mass & optional Cauchy-Schwarz exactness gate.
        row_max = mx.maximum(mx.max(coarse_f32, axis=-1, keepdims=True), mx.max(fine_f32, axis=-1, keepdims=True))
        inv_t = 1.0 / eff_temp_pos
        z_coarse_all = mx.sum(mx.exp((coarse_f32 - row_max) * inv_t), axis=-1)
        z_coarse_in = mx.sum(mx.exp((cand_coarse_f32 - row_max) * inv_t), axis=-1)
        z_coarse_out = mx.maximum(z_coarse_all - z_coarse_in, mx.array(0.0, dtype=mx.float32))
        z_fine_in = mx.sum(mx.exp((fine_f32 - row_max) * inv_t), axis=-1)
        mass_vec = z_fine_in / mx.maximum(z_fine_in + z_coarse_out, mx.array(1e-30, dtype=mx.float32))
        min_mass_arr = mx.min(mass_vec)

        cert_ok_arr = mx.array(True)
        if eff_certify and self.row_err_l2 is not None:
            x_f32 = x_2d.astype(mx.float32)
            x_norm = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
            outside_ids = part_idx[:, k_eff:]
            outside_coarse = mx.take_along_axis(coarse_f32, outside_ids, axis=-1)
            outside_err = mx.take(self.row_err_l2.astype(mx.float32), outside_ids, axis=0)
            outside_ub = mx.max(outside_coarse + x_norm * outside_err, axis=-1, keepdims=True)
            best_fine = mx.max(fine_f32, axis=-1, keepdims=True)
            cert_ok_arr = mx.all(best_fine >= outside_ub)
        else:
            # Verify the fine top-1 stays strictly above the maximum excluded coarse score.
            best_fine = mx.max(fine_f32, axis=-1, keepdims=True)
            cert_ok_arr = mx.all(best_fine > outside_max_coarse)

        local_top1 = mx.argmax(fine_f32, axis=-1, keepdims=True).astype(mx.int32)
        top1_ids = mx.take_along_axis(cand_ids, local_top1, axis=-1).reshape(lead_shape)
        mx.eval(min_mass_arr, cert_ok_arr, top1_ids, fine_cand, cand_ids)

        min_mass = float(min_mass_arr.item())
        self._stats["mass_sum"] += min_mass
        self._stats["mass_samples"] += 1

        if min_mass < eff_threshold:
            return self._run_full_fallback(x_2d, lead_shape, reason="mass", shortlist_mass=min_mass)
        if not bool(cert_ok_arr.item()):
            return self._run_full_fallback(x_2d, lead_shape, reason="margin", shortlist_mass=min_mass)

        self._stats["fast_path_hits"] += 1
        return CoarseToFineResult(
            top1_ids=top1_ids,
            cand_ids=cand_ids,
            cand_logits=fine_cand,
            shortlist_mass=min_mass,
            used_fallback=False,
            fallback_reason=None,
            vocab_size=self.vocab_size,
            lead_shape=lead_shape,
        )

    def __call__(self, x: Any, **kwargs: Any) -> Any:
        return self.screen_and_evaluate(x, **kwargs).full_logits()

    def stats(self) -> dict[str, Any]:
        samples = self._stats["mass_samples"]
        calls = self._stats["calls"]
        return {
            "calls": calls,
            "fast_path_hits": self._stats["fast_path_hits"],
            "fast_path_rate": round(self._stats["fast_path_hits"] / calls, 6) if calls else 0.0,
            "full_fallbacks": self._stats["full_fallbacks"],
            "full_fallbacks_mass": self._stats["full_fallbacks_mass"],
            "full_fallbacks_margin": self._stats["full_fallbacks_margin"],
            "full_fallbacks_guard": self._stats["full_fallbacks_guard"],
            "full_fallbacks_forced": self._stats["full_fallbacks_forced"],
            "avg_shortlist_mass": round(self._stats["mass_sum"] / samples, 6) if samples else 0.0,
            "coarse_bits": self.coarse_bits,
            "coarse_group_size": self.coarse_group_size,
            "shortlist_k": self.shortlist_k,
            "mass_threshold": self.mass_threshold,
            "coarse_vocab_bytes": self.coarse_vocab_bytes(),
        }

    def reset_stats(self) -> None:
        for k in list(self._stats.keys()):
            self._stats[k] = 0.0 if k == "mass_sum" else 0


def install_coarse_to_fine_draft_head(
    text_or_rt: Any,
    *,
    coarse_bits: int = 3,
    coarse_group_size: int = 64,
    shortlist_k: int = 512,
    mass_threshold: float = 0.995,
    temperature: float = 1.0,
    top_k: int = 20,
    top_p: float = 0.95,
) -> dict[str, Any]:
    """Build and attach a :class:`CoarseToFineDraftLMHead` onto a loaded model."""
    started = time.perf_counter()
    model = getattr(text_or_rt, "model", text_or_rt)
    text = _text_model(model)
    source_head = (
        getattr(text, "_mtplx_frspec_saved_head", None)
        or getattr(text, "_mtplx_draft_lm_head", None)
        or getattr(text, "lm_head", None)
    )
    if source_head is None:
        return {"installed": False, "reason": "no_draft_lm_head"}
    c2f = CoarseToFineDraftLMHead.from_head(
        source_head,
        coarse_bits=coarse_bits,
        coarse_group_size=coarse_group_size,
        shortlist_k=shortlist_k,
        mass_threshold=mass_threshold,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    text._mtplx_coarse_to_fine_draft_head = c2f
    text._mtplx_draft_lm_head = c2f
    return {
        "installed": True,
        "coarse_bits": int(coarse_bits),
        "coarse_group_size": int(coarse_group_size),
        "shortlist_k": int(shortlist_k),
        "mass_threshold": float(mass_threshold),
        "vocab_size": c2f.vocab_size,
        "hidden_size": c2f.hidden_size,
        "coarse_vocab_bytes": c2f.coarse_vocab_bytes(),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
