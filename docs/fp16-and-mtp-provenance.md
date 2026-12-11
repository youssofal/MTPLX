# FP16 Siblings and MTP INT8/g64 Sidecar Provenance

This document records the conversion provenance of the quantized Multi-Token Prediction (MTP) draft-head sidecars shipped for the Qwen 3.8 27B packs (specifically `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16`) and documents MTPLX's runtime activation dtype and vision-tower behavior on M1 and M2 Macs.

---

## 1. Provenance for `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16`

In MTPLX 2.9.0 (2026-08-20), the six Qwen 3.8 27B packs received an atomic three-file update (`mtp.safetensors`, `config.json`, `mtplx_runtime.json`) replacing the unquantized 849 MB MTP sidecar with a prequantized MLX affine sidecar (`INT4/g64` on 4-bit trunks, `INT8/g64` on 8-bit trunks). Trunk weight shards and the earlier `MTPLX_FP16_CONVERSION_MANIFEST.json` were not rewritten during that commit, which is why the earlier FP16 conversion manifest still lists the original unquantized F16 `mtp.safetensors` blob.

### Immutable Revisions and Digests

| Field | Value |
|---|---|
| Hugging Face repository | `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16` |
| Source sidecar revision (parent) | `c75d21e8eeb1eb4b1e1d7b35ab08939218ce6865` |
| Source `mtp.safetensors` SHA-256 | `6ee6f23703190a9468baab968205b4256cee628cfcf32cd79e8592524a8fdbc7` (849,400,388 bytes, 15 `F16` tensors) |
| Replacement commit (INT8/g64) | `4b3533770e01217f9b523f337b4597fd4ca50eea` (2026-08-20) |
| Later candidate revision (same sidecar blob) | `9b53320d1e15d40add84584ccf6c5134ef1d332b` (sampler metadata restamp only; `mtp.safetensors` unchanged) |
| Resulting `mtp.safetensors` SHA-256 | `70770d89b61c9e82a58092187d80abcd9f6f6d5e71ec3fddccf1ca9855f6190b` (451,270,880 bytes, 31 tensors, metadata `{"format": "mlx"}`) |
| Shipped `config.json` SHA-256 (at `4b353377`) | `5ce2b0f2e49e48f4e45209f1b5e85347aed7d33b6224887b2f50a88cfc873f38` (4,929 bytes) |
| Shipped `mtplx_runtime.json` SHA-256 (at `4b353377`) | `d42648dab6585e75f45fffc23f7518c75b951b9222a53556553fe2cf8f58d0f5` (6,476 bytes) |
| Verification artifact fingerprint | `sha256:ff1082fa404d8a02077c776f377d4ac9e4d151f0caf427a8baeda4b63905c05f` |

### Converter Provenance and Exact Quantization Settings

- **Verification, stamping, and atomic upload tooling (public `youssofal/MTPLX`)**:
  - `scripts/restamp_head_quant_packs.py` and `scripts/upload_head_quant_packs.py` at commit `5525662be4f06b1954715eaeb0f97eeeb1e96c14` (released in `v2.9.0`, commit `e5379aa227898d4a252e50d1306412162116de67`).
- **Sidecar quantization helper**:
  - `mtplx_runtime.json` names `scripts/build_qwen38_q4head_sidecar.py`, a single-purpose script from the internal experiments repository that was not committed to public `youssofal/MTPLX`.
  - The transform is pure deterministic structural quantization using MLX with **no calibration dataset and no training**:
    - Function: `mlx.core.quantize(value, group_size=64, bits=8)` (MLX default `mode="affine"`).
    - Policy: `policy="all"`, `prequantized=True` (`bits=8`, `group_size=64`, `mode="affine"`).
    - Input dtype preserved for scales, biases, and norms: every input tensor in `c75d21e8eeb1eb4b1e1d7b35ab08939218ce6865` is `F16`, so quantized `scales` and `biases` are emitted in `F16` and every non-linear norm tensor is kept verbatim in `F16`. Zero `BF16` tensors exist in `mtp.safetensors`.
    - Serialization: `mlx.core.save_safetensors(path, out, metadata={"format": "mlx"})`.

### Tensor-by-Tensor Inventory (`mtp.safetensors`, 31 Tensors)

**8 quantized projection matrices (24 tensors: `U32` packed weight + `F16` scales + `F16` biases):**

| Module | Source shape (`F16`) | Packed `.weight` (`U32`) | `.scales` and `.biases` (`F16`) |
|---|---|---|---|
| `mtp.fc` | `[5120, 10240]` | `[5120, 2560]` | `[5120, 160]` |
| `mtp.layers.0.self_attn.q_proj` | `[12288, 5120]` | `[12288, 1280]` | `[12288, 80]` |
| `mtp.layers.0.self_attn.k_proj` | `[1024, 5120]` | `[1024, 1280]` | `[1024, 80]` |
| `mtp.layers.0.self_attn.v_proj` | `[1024, 5120]` | `[1024, 1280]` | `[1024, 80]` |
| `mtp.layers.0.self_attn.o_proj` | `[5120, 6144]` | `[5120, 1536]` | `[5120, 96]` |
| `mtp.layers.0.mlp.gate_proj` | `[17408, 5120]` | `[17408, 1280]` | `[17408, 80]` |
| `mtp.layers.0.mlp.up_proj` | `[17408, 5120]` | `[17408, 1280]` | `[17408, 80]` |
| `mtp.layers.0.mlp.down_proj` | `[5120, 17408]` | `[5120, 4352]` | `[5120, 272]` |

**7 preserved RMSNorm tensors (verbatim `F16`, unquantized):**

- `mtp.pre_fc_norm_embedding.weight` (`F16`, `[5120]`)
- `mtp.pre_fc_norm_hidden.weight` (`F16`, `[5120]`)
- `mtp.layers.0.input_layernorm.weight` (`F16`, `[5120]`)
- `mtp.layers.0.post_attention_layernorm.weight` (`F16`, `[5120]`)
- `mtp.layers.0.self_attn.q_norm.weight` (`F16`, `[256]`)
- `mtp.layers.0.self_attn.k_norm.weight` (`F16`, `[256]`)
- `mtp.norm.weight` (`F16`, `[5120]`)

### Offline Reproducibility Verification

Given `mtp.safetensors` from revision `c75d21e8eeb1eb4b1e1d7b35ab08939218ce6865` (verified against SHA-256 `6ee6f23703190a9468baab968205b4256cee628cfcf32cd79e8592524a8fdbc7`) and the target sidecar from `4b3533770e01217f9b523f337b4597fd4ca50eea` or `9b53320d1e15d40add84584ccf6c5134ef1d332b`, every tensor can be reproduced and checked bit-for-bit offline:

```python
import mlx.core as mx

QUANT_KEYS = {
    "mtp.fc.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
}

src = mx.load("source_c75d21e8_mtp.safetensors")
rebuilt = {}
for key, value in src.items():
    if key in QUANT_KEYS:
        w, s, b = mx.quantize(value, group_size=64, bits=8)
        prefix = key.removesuffix(".weight")
        rebuilt[key] = w
        rebuilt[f"{prefix}.scales"] = s
        rebuilt[f"{prefix}.biases"] = b
    else:
        rebuilt[key] = value
mx.eval(list(rebuilt.values()))

published = mx.load("published_mtp.safetensors")
assert set(rebuilt) == set(published)
for key in sorted(rebuilt):
    assert rebuilt[key].dtype == published[key].dtype, key
    assert rebuilt[key].shape == published[key].shape, key
    assert bool(mx.array_equal(rebuilt[key], published[key]).item()), f"mismatch: {key}"
print("PASS: all 31 tensors match bit-for-bit")
```

Note: tensor-level equality (`mx.array_equal` across all 31 keys) is the canonical reproducibility check across MLX versions; exact file-level SHA-256 also depends on safetensors header serialization order matching `mx.save_safetensors(..., metadata={"format": "mlx"})`.

### Recorded Acceptance-Test Results for This Sidecar

Two verification gates ran on the exact `4b353377` sidecar (`70770d89...`) prior to publishing:

1. **Paired multi-seed sweep gate** (2 cases: `short_code_2k` and `agent_17k`, 3 seeds `[17, 18, 19]`, depth 3, max 400 tokens, comparing base F16 sidecar vs INT8/g64 RC):
   - Pooled acceptance by depth: `[0.9354, 0.7681, 0.6978]` (base F16) vs `[0.9354, 0.7681, 0.6978]` (INT8/g64 RC).
   - Deltas by depth: `[0.0, 0.0, 0.0]`.
   - Token-identical trajectories: **6 of 6 paired runs** (`verdict: "PASS"`).
2. **`mtplx forge verify --max` receipt** (stamped into `mtplx_runtime.json`, `verdict: "mtp_depth_wins"`, `quality_passed: true` on all 4 rows, `hit_token_budget: false`):
   - Depth 0 (AR baseline): `17.32 tok/s` (`1.00x`)
   - Depth 1: `27.38 tok/s` (`1.58x`), acceptance `[0.9745]`
   - Depth 2: `40.08 tok/s` (`2.31x`), acceptance `[0.9586, 0.8910]`
   - Depth 3: `48.71 tok/s` (`2.81x`), acceptance `[0.9839, 0.9462, 0.8871]`

---

## 2. M1/M2 Activation Dtype When `text_config.dtype` Declares `bfloat16`

### Why `text_config.dtype` Still Reads `bfloat16` on Earlier FP16 Siblings

The earlier FP16 sibling converter (`scripts/make_fp16_precision_sibling.py`) only rewrote top-level `config["torch_dtype"]` and `config["dtype"]`, leaving nested `config["text_config"]["dtype"]` at its upstream `"bfloat16"` string. The current converter (`mtplx/commands/forge_fp16.py`, `_patch_config`) rewrites `"bfloat16"` to `"float16"` across top-level `config`, `text_config`, `vision_config`, `mtp_config`, and `block_drafting`.

### Actual Runtime Activation Dtype

- **Text model forward pass (`float16`)**: At forward time, neither the Qwen 3.5 / 3.8 `mlx_lm` text loader (`mtplx/mtp_patch.py`) nor the Qwen 4 loader (`mtplx/models/qwen4_exp.py`) casts activations to `text_config.dtype`. Activation dtype is determined by the loaded embedding and weight tensors:
  - `embed_tokens(inputs)` outputs `float16` because the FP16 sibling's embedding weights and quantization scales are stored as `F16` (`QuantizedEmbedding` returns the dtype of `.scales`).
  - All subsequent `QuantizedLinear`, `RMSNorm`, attention projections, and `lm_head` layers preserve `float16` activations throughout the forward pass (while linear-attention / SSM recurrent state maintains explicit `float32` accumulation as configured by `mamba_ssm_dtype: "float32"`).
  - Where MTPLX infers activation dtype ahead of execution (for example `_resolve_qwen4_activation_dtype` in `mtplx/runtime.py`), it inspects the loaded norm weights (`input_layernorm.weight.dtype`, `post_attention_layernorm.weight.dtype`, `norm.weight.dtype`) first and only falls back to `text_config.dtype` if no weight tensor can be inspected.
  - `mtplx/precision.py` implements the lossless/lossy precision dial (`history_bits` for KV cache storage and `operand_bits` for wide matrix operands). Its lossless default (`Precision(16, 16)`) runs in the pack's own 16-bit floating dtype (`float16` on FP16 packs, `bfloat16` on BF16 packs).
- **MTP draft head forward pass (`float16`)**: `mtplx/mtp_patch.py` loads `mtp.safetensors` verbatim without casting to `text_config.dtype`. Because the incoming trunk hidden states and token embeddings are `float16`, all 8 quantized matrices have `F16` scales and biases, and all 7 preserved norms are `F16`, the entire MTP draft head runs natively in `float16` on M1/M2.
- **Static capability planner caveat**: Config-only kernel planners (`mtplx/backends/geometry.py:_float_type` and `mtplx/backends/fences.py:_config_float_type`) read `text_config.dtype` without loading weights. On M1/M2 (`supports_bfloat=False`), a stale `text_config.dtype: "bfloat16"` causes V3 custom paged-attention and dense-MLP capability checks in `mtplx/backends/fences.py` to decline with `bfloat16_requires_apple9_use_fp16_sibling` and fall back to the stock MLX `float16` path (still executing natively in `float16`, never emulating `bfloat16`). Setting `text_config.dtype` to `"float16"` (as `mtplx/commands/forge_fp16.py` now does on fresh siblings) aligns the static planner with the on-disk `F16` tensors.

---

## 3. Restored BF16 Vision Tower (`model-vision.safetensors`) on FP16 Packs

The BF16 vision tower on `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16` (and the other two Qwen 3.8 27B FP16 siblings) was **not** intentionally excluded from FP16 conversion as a permanent design choice:

1. **How it happened**: Commit `c75d21e8eeb1eb4b1e1d7b35ab08939218ce6865` restored the upstream multimodal `model-vision.safetensors` shard that an earlier `mlx_lm.convert` run had dropped. That repair predated automatic FP16 vision casting in Forge (`_cast_vision_tower_fp16_if_present` in `mtplx/commands/forge.py` and full-pack vision casting in `mtplx/commands/forge_fp16.py`), so the grafted vision tensors remained `BF16`.
2. **Current contract and debt tracking**: Every newly built FP16 sibling in `mtplx/commands/forge.py` and `mtplx/commands/forge_fp16.py` casts all `vision_tower.*` / `model.visual.*` tensors from `BF16` to `F16` (failing closed on any FP16 overflow). The official catalog preflight (`scripts/audit_official_catalog_preflight.py`, `KNOWN_LIVE_HF_VISION_DEBT`) explicitly records the three already-published Qwen 3.8 27B FP16 Hugging Face repos under `bf16_vision_tower_on_fp16_pack` pending an `F16` cast and re-upload.
3. **Runtime behavior until re-upload**:
   - Text-only requests do not load or execute `model-vision.safetensors`.
   - On image requests, `mtplx/vision/qwen3_vl_tower.py` casts `pixel_values` to `patch_embed.proj.weight.dtype` (`bfloat16` on the uncast shard, executed through MLX), and `mtplx/vision/splice.py:_splice_rows_into_embedded` explicitly casts the resulting vision feature rows to `embedded.dtype` (`float16`) before splicing them into the text model's input embeddings.
