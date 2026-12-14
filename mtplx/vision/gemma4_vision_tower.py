"""Clean-room Gemma 4 vision tower and aspect-ratio image preprocessor.

Implements the multimodal vision encoder and projector matching the Gemma 4
checkpoint weight schema (``vision_tower.*`` + ``embed_vision.*``) for
standalone and assistant-pair (``mtplx_pair.json -> target/``) model packs:

- Aspect-ratio-preserving image preprocessing bounded by
  ``vision_soft_tokens_per_image`` (reading ``processor_config.json``'s
  ``image_processor`` block with ``preprocessor_config.json`` fallback).
- Factorized 2D patch embedder (``input_proj`` + ``position_embedding_table``).
- Bidirectional vision transformer stack with 2D rotary embeddings, Q/K RMS
  normalization, parameter-free V normalization, GeGLU feed-forward blocks,
  and optional clippable linear bounds.
- Spatial average pooling, optional feature standardization (``std_bias`` /
  ``std_scale``), and parameter-free normalized linear projection into the
  language model's hidden dimension.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from mtplx.vision.processing import decode_image

GEMMA4_DEFAULT_BOI_TOKEN_ID = 255999
GEMMA4_DEFAULT_IMAGE_TOKEN_ID = 258880
GEMMA4_DEFAULT_EOI_TOKEN_ID = 258882
GEMMA4_DEFAULT_VIDEO_TOKEN_ID = 258884
GEMMA4_DEFAULT_SOFT_TOKENS = 280

_GEMMA4_VISION_PREFIXES = ("vision_tower.", "model.vision_tower.")
_GEMMA4_EMBED_PREFIXES = ("embed_vision.", "model.embed_vision.")


def resolve_gemma4_model_dir(path: str | Path) -> Path:
    """Resolve an assistant-pair root (``mtplx_pair.json``) to its ``target/`` dir."""
    root = Path(path)
    if (root / "config.json").is_file():
        return root
    pair_meta_path = root / "mtplx_pair.json"
    if not pair_meta_path.is_file():
        return root
    try:
        pair_meta = json.loads(pair_meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return root
    if not isinstance(pair_meta, dict):
        return root
    layout = pair_meta.get("layout")
    target_rel = layout.get("target") if isinstance(layout, dict) else None
    if isinstance(target_rel, str) and target_rel.strip():
        candidate = (root / target_rel).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            return root
        if (candidate / "config.json").is_file():
            return candidate
    return root


def load_gemma4_image_processor_config(model_dir: str | Path) -> dict[str, Any]:
    """Read Gemma 4 image-processor settings from ``processor_config.json`` or fallback."""
    resolved = resolve_gemma4_model_dir(model_dir)
    proc_path = resolved / "processor_config.json"
    if proc_path.is_file():
        try:
            payload = json.loads(proc_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict):
            nested = payload.get("image_processor")
            if isinstance(nested, dict):
                return dict(nested)
            return dict(payload)
    pre_path = resolved / "preprocessor_config.json"
    if pre_path.is_file():
        try:
            payload = json.loads(pre_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict):
            return dict(payload)
    return {}


@dataclass(frozen=True)
class Gemma4VisionConfig:
    """Resolved geometry for the Gemma 4 vision encoder and multimodal projector."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 72
    patch_size: int = 16
    pooling_kernel_size: int = 3
    position_embedding_size: int = 10240
    standardize: bool = True
    use_clipped_linears: bool = False
    rope_theta: float = 100.0
    rms_norm_eps: float = 1e-6
    hidden_activation: str = "gelu_pytorch_tanh"
    text_hidden_size: int = 5376
    vision_soft_tokens_per_image: int = GEMMA4_DEFAULT_SOFT_TOKENS
    boi_token_id: int = GEMMA4_DEFAULT_BOI_TOKEN_ID
    eoi_token_id: int = GEMMA4_DEFAULT_EOI_TOKEN_ID
    image_token_id: int = GEMMA4_DEFAULT_IMAGE_TOKEN_ID
    video_token_id: int = GEMMA4_DEFAULT_VIDEO_TOKEN_ID

    @classmethod
    def from_model_config(cls, config: Mapping[str, Any]) -> "Gemma4VisionConfig":
        vcfg = config.get("vision_config")
        if not isinstance(vcfg, Mapping):
            raise ValueError("Gemma 4 config is missing vision_config")
        tcfg = config.get("text_config")
        text_hidden = (
            int(tcfg.get("hidden_size", 5376))
            if isinstance(tcfg, Mapping)
            else int(config.get("hidden_size", 5376))
        )
        num_heads = int(vcfg.get("num_attention_heads", 16))
        num_kv_heads = int(vcfg.get("num_key_value_heads", num_heads))
        head_dim = int(vcfg.get("head_dim", int(vcfg.get("hidden_size", 1152)) // max(1, num_heads)))
        rope_params = vcfg.get("rope_parameters")
        rope_theta = vcfg.get("rope_theta")
        if rope_theta is None and isinstance(rope_params, Mapping):
            rope_theta = rope_params.get("rope_theta", 100.0)
        return cls(
            hidden_size=int(vcfg.get("hidden_size", 1152)),
            intermediate_size=int(vcfg.get("intermediate_size", 4304)),
            num_hidden_layers=int(vcfg.get("num_hidden_layers", 27)),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            patch_size=int(vcfg.get("patch_size", 16)),
            pooling_kernel_size=int(vcfg.get("pooling_kernel_size", 3)),
            position_embedding_size=int(vcfg.get("position_embedding_size", 10240)),
            standardize=bool(vcfg.get("standardize", True)),
            use_clipped_linears=bool(vcfg.get("use_clipped_linears", False)),
            rope_theta=float(100.0 if rope_theta is None else rope_theta),
            rms_norm_eps=float(vcfg.get("rms_norm_eps", 1e-6)),
            hidden_activation=str(vcfg.get("hidden_activation", "gelu_pytorch_tanh")),
            text_hidden_size=text_hidden,
            vision_soft_tokens_per_image=int(
                config.get(
                    "vision_soft_tokens_per_image",
                    vcfg.get(
                        "default_output_length",
                        vcfg.get("vision_soft_tokens_per_image", GEMMA4_DEFAULT_SOFT_TOKENS),
                    ),
                )
            ),
            boi_token_id=int(config.get("boi_token_id", GEMMA4_DEFAULT_BOI_TOKEN_ID)),
            eoi_token_id=int(config.get("eoi_token_id", GEMMA4_DEFAULT_EOI_TOKEN_ID)),
            image_token_id=int(config.get("image_token_id", GEMMA4_DEFAULT_IMAGE_TOKEN_ID)),
            video_token_id=int(config.get("video_token_id", GEMMA4_DEFAULT_VIDEO_TOKEN_ID)),
        )


def compute_gemma4_image_grid(
    height: int,
    width: int,
    *,
    patch_size: int = 16,
    pooling_kernel_size: int = 3,
    max_soft_tokens: int = GEMMA4_DEFAULT_SOFT_TOKENS,
) -> tuple[int, int, int, int]:
    """Compute aspect-ratio-preserving ``(target_h, target_w, grid_h, grid_w)``.

    Both ``target_h`` and ``target_w`` are positive multiples of
    ``patch_size * pooling_kernel_size``, and the pooled soft-token count
    ``(grid_h // pooling_kernel_size) * (grid_w // pooling_kernel_size)`` never
    exceeds ``max_soft_tokens``.
    """
    h = max(1, int(height))
    w = max(1, int(width))
    ps = max(1, int(patch_size))
    pool = max(1, int(pooling_kernel_size))
    max_tokens = max(1, int(max_soft_tokens))
    side_unit = ps * pool

    # Scale (h, w) to fit the max_tokens * (patch_size * pooling_kernel_size)^2 pixel
    # budget and floor each axis to whole pooled soft-token cells so square and
    # aspect-preserving images keep their true aspect ratio (e.g. 16x16=256).
    scale = math.sqrt(float(max_tokens * side_unit * side_unit) / float(h * w))
    out_h = int(math.floor((scale * h) / float(side_unit)))
    out_w = int(math.floor((scale * w) / float(side_unit)))

    if out_h == 0 and out_w == 0:
        out_h = 1
        out_w = 1
    elif out_h == 0:
        out_h = 1
        out_w = max(1, min(int(math.floor(float(w) / float(h))), max_tokens))
    elif out_w == 0:
        out_w = 1
        out_h = max(1, min(int(math.floor(float(h) / float(w))), max_tokens))

    # Guard against floating-point edge cases pushing product over budget.
    while out_h * out_w > max_tokens:
        if out_h >= out_w and out_h > 1:
            out_h -= 1
        elif out_w > 1:
            out_w -= 1
        else:
            break

    grid_h = out_h * pool
    grid_w = out_w * pool
    target_h = grid_h * ps
    target_w = grid_w * ps
    return target_h, target_w, grid_h, grid_w


def preprocess_gemma4_image(
    image: Image.Image | bytes,
    processor_config: Mapping[str, Any] | None = None,
    *,
    vision_config: Gemma4VisionConfig | None = None,
) -> tuple[mx.array, mx.array, tuple[int, int, int], int]:
    """Preprocess one image into Gemma 4 patch vectors and 2D coordinates.

    Returns ``(patches, patch_positions, grid_thw, soft_token_count)`` where:
    - ``patches`` has shape ``[1, grid_h * grid_w, 3 * patch_size * patch_size]``
    - ``patch_positions`` has shape ``[1, grid_h * grid_w, 2]`` with ``(x, y)`` coords
    - ``grid_thw`` is ``(1, grid_h, grid_w)``
    - ``soft_token_count`` is ``(grid_h // pool) * (grid_w // pool)``
    """
    pil_image = decode_image(image) if isinstance(image, (bytes, bytearray)) else image
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    cfg = dict(processor_config or {})
    ps = int(cfg.get("patch_size", vision_config.patch_size if vision_config else 16))
    pool = int(
        cfg.get(
            "pooling_kernel_size",
            vision_config.pooling_kernel_size if vision_config else 3,
        )
    )
    max_soft_tokens = int(
        cfg.get(
            "max_soft_tokens",
            cfg.get(
                "vision_soft_tokens_per_image",
                vision_config.vision_soft_tokens_per_image
                if vision_config
                else GEMMA4_DEFAULT_SOFT_TOKENS,
            ),
        )
    )
    do_resize = bool(cfg.get("do_resize", True))
    raw_resample = cfg.get("resample", Image.BICUBIC)
    resample = Image.Resampling(int(raw_resample)) if isinstance(raw_resample, int) else raw_resample
    do_rescale = bool(cfg.get("do_rescale", True))
    rescale_factor = float(cfg.get("rescale_factor", 1.0 / 255.0))
    do_normalize = bool(cfg.get("do_normalize", False))
    image_mean = cfg.get("image_mean", (0.0, 0.0, 0.0))
    image_std = cfg.get("image_std", (1.0, 1.0, 1.0))

    width, height = pil_image.size
    side_unit = max(1, ps) * max(1, pool)
    if not do_resize and height >= side_unit and width >= side_unit and height % side_unit == 0 and width % side_unit == 0:
        target_h, target_w = height, width
        grid_h, grid_w = height // ps, width // ps
    else:
        target_h, target_w, grid_h, grid_w = compute_gemma4_image_grid(
            height,
            width,
            patch_size=ps,
            pooling_kernel_size=pool,
            max_soft_tokens=max_soft_tokens,
        )
        if (target_w, target_h) != (width, height):
            pil_image = pil_image.resize((target_w, target_h), resample=resample)

    arr = np.asarray(pil_image, dtype=np.float32)  # [H, W, 3]
    if do_rescale:
        arr = arr * rescale_factor
    if do_normalize:
        mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - mean) / std

    # Reshape into row-major patches: [grid_h, ps, grid_w, ps, 3] -> [grid_h * grid_w, ps * ps * 3]
    patches = arr.reshape(grid_h, ps, grid_w, ps, 3).transpose(0, 2, 1, 3, 4)
    patches = patches.reshape(1, grid_h * grid_w, ps * ps * 3)

    xs, ys = np.meshgrid(
        np.arange(grid_w, dtype=np.int32),
        np.arange(grid_h, dtype=np.int32),
        indexing="xy",
    )
    positions = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1)[None, :, :]
    soft_tokens = (grid_h // pool) * (grid_w // pool)
    return (
        mx.array(patches, dtype=mx.float32),
        mx.array(positions, dtype=mx.int32),
        (1, grid_h, grid_w),
        int(soft_tokens),
    )


def _rms_norm_no_scale(x: mx.array, eps: float = 1e-6) -> mx.array:
    x_f32 = x.astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + float(eps))
    return (x_f32 * inv_rms).astype(x.dtype)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_2d_vision_rope(
    q: mx.array,
    k: mx.array,
    positions: mx.array,
    *,
    rope_theta: float = 100.0,
) -> tuple[mx.array, mx.array]:
    """Apply factorized 2D rotary embeddings along patch ``(x, y)`` axes.

    ``q`` and ``k`` have shape ``[B, num_heads, N, head_dim]``;
    ``positions`` has shape ``[B, N, 2]``.
    """
    head_dim = int(q.shape[-1])
    if head_dim % 4 != 0:
        raise ValueError(f"Gemma 4 2D RoPE requires head_dim divisible by 4, got {head_dim}")
    axis_dim = head_dim // 2
    half_axis = axis_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (mx.arange(0, axis_dim, 2, dtype=mx.float32) / float(axis_dim))
    )  # [half_axis]

    pos_x = positions[..., 0].astype(mx.float32)  # [B, N]
    pos_y = positions[..., 1].astype(mx.float32)  # [B, N]
    angles_x = pos_x[..., None] * inv_freq[None, None, :]  # [B, N, half_axis]
    angles_y = pos_y[..., None] * inv_freq[None, None, :]

    cos_x = mx.concatenate([mx.cos(angles_x), mx.cos(angles_x)], axis=-1)[:, None, :, :]
    sin_x = mx.concatenate([mx.sin(angles_x), mx.sin(angles_x)], axis=-1)[:, None, :, :]
    cos_y = mx.concatenate([mx.cos(angles_y), mx.cos(angles_y)], axis=-1)[:, None, :, :]
    sin_y = mx.concatenate([mx.sin(angles_y), mx.sin(angles_y)], axis=-1)[:, None, :, :]

    def _rot(tensor: mx.array) -> mx.array:
        t_f32 = tensor.astype(mx.float32)
        tx = t_f32[..., :axis_dim]
        ty = t_f32[..., axis_dim:]
        rx = tx * cos_x + _rotate_half(tx) * sin_x
        ry = ty * cos_y + _rotate_half(ty) * sin_y
        return mx.concatenate([rx, ry], axis=-1).astype(tensor.dtype)

    return _rot(q), _rot(k)


class Gemma4ClippableLinear(nn.Module):
    """Linear projection with optional input/output clip bounds matching checkpoint keys."""

    def __init__(self, in_dims: int, out_dims: int, *, use_clipped_linears: bool = False):
        super().__init__()
        self.use_clipped_linears = bool(use_clipped_linears)
        self.linear = nn.Linear(in_dims, out_dims, bias=False)
        if self.use_clipped_linears:
            self.input_min = mx.array(-float("inf"), dtype=mx.float32)
            self.input_max = mx.array(float("inf"), dtype=mx.float32)
            self.output_min = mx.array(-float("inf"), dtype=mx.float32)
            self.output_max = mx.array(float("inf"), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_clipped_linears:
            x = mx.clip(x, self.input_min.astype(x.dtype), self.input_max.astype(x.dtype))
        y = self.linear(x)
        if self.use_clipped_linears:
            y = mx.clip(y, self.output_min.astype(y.dtype), self.output_max.astype(y.dtype))
        return y


class Gemma4VisionPatchEmbedder(nn.Module):
    """Linear patch projection plus 2D factorized coordinate lookup table."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.patch_dim = 3 * config.patch_size * config.patch_size
        self.position_embedding_size = config.position_embedding_size
        self.input_proj = nn.Linear(self.patch_dim, config.hidden_size, bias=False)
        self.position_embedding_table = mx.zeros(
            (2, config.position_embedding_size, config.hidden_size),
            dtype=mx.bfloat16,
        )

    def __call__(self, patches: mx.array, positions: mx.array) -> mx.array:
        target_dtype = self.input_proj.weight.dtype
        centered = (2.0 * (patches.astype(mx.float32) - 0.5)).astype(target_dtype)
        hidden = self.input_proj(centered)
        max_idx = self.position_embedding_size - 1
        x_idx = mx.clip(positions[..., 0], 0, max_idx)
        y_idx = mx.clip(positions[..., 1], 0, max_idx)
        pos_x = self.position_embedding_table[0][x_idx]
        pos_y = self.position_embedding_table[1][y_idx]
        return hidden + (pos_x + pos_y).astype(hidden.dtype)


class Gemma4VisionAttention(nn.Module):
    """Bidirectional multi-head self-attention with 2D RoPE and Q/K/V RMS norms."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.rms_norm_eps = config.rms_norm_eps

        self.q_proj = Gemma4ClippableLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.k_proj = Gemma4ClippableLinear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.v_proj = Gemma4ClippableLinear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.o_proj = Gemma4ClippableLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, positions: mx.array) -> mx.array:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = _rms_norm_no_scale(v, eps=self.rms_norm_eps).transpose(0, 2, 1, 3)

        q, k = apply_2d_vision_rope(q, k, positions, rope_theta=self.rope_theta)
        # Q and K are unit-RMS normalized; Gemma 4 vision attention uses scale=1.0.
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Gemma4VisionMLP(nn.Module):
    """GeGLU feed-forward block matching Gemma 4 vision encoder keys."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.gate_proj = Gemma4ClippableLinear(
            config.hidden_size,
            config.intermediate_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.up_proj = Gemma4ClippableLinear(
            config.hidden_size,
            config.intermediate_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.down_proj = Gemma4ClippableLinear(
            config.intermediate_size,
            config.hidden_size,
            use_clipped_linears=config.use_clipped_linears,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class Gemma4VisionEncoderLayer(nn.Module):
    """One Gemma 4 vision transformer block with pre/post attention and FFN norms."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Gemma4VisionAttention(config)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Gemma4VisionMLP(config)
        self.post_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, positions: mx.array) -> mx.array:
        attn_out = self.self_attn(self.input_layernorm(x), positions)
        x = x + self.post_attention_layernorm(attn_out)
        mlp_out = self.mlp(self.pre_feedforward_layernorm(x))
        return x + self.post_feedforward_layernorm(mlp_out)


class Gemma4VisionEncoder(nn.Module):
    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.layers = [Gemma4VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)]

    def __call__(self, x: mx.array, positions: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x, positions)
        return x


class Gemma4VisionBackbone(nn.Module):
    """Core ``vision_tower`` module (patch embedder, encoder, pooling, standardization)."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.config = config
        self.patch_embedder = Gemma4VisionPatchEmbedder(config)
        self.encoder = Gemma4VisionEncoder(config)
        if config.standardize:
            self.std_bias = mx.zeros((config.hidden_size,), dtype=mx.bfloat16)
            self.std_scale = mx.ones((config.hidden_size,), dtype=mx.bfloat16)

    def _pool_spatial(self, hidden: mx.array, grid_h: int, grid_w: int) -> mx.array:
        pool = self.config.pooling_kernel_size
        batch, _, dim = hidden.shape
        if grid_h % pool != 0 or grid_w % pool != 0:
            raise ValueError(
                f"patch grid ({grid_h}, {grid_w}) is not divisible by pooling_kernel_size={pool}"
            )
        out_h = grid_h // pool
        out_w = grid_w // pool
        pooled = hidden.reshape(batch, out_h, pool, out_w, pool, dim)
        pooled = mx.mean(pooled.astype(mx.float32), axis=(2, 4))
        # Keep float32 through sqrt(dim) scaling and standardization: std_bias spans
        # tens of thousands (exceeding fp16 range and causing bf16 cancellation if cast early).
        pooled = pooled * math.sqrt(float(dim))
        return pooled.reshape(batch, out_h * out_w, dim)

    def __call__(
        self,
        patches: mx.array,
        positions: mx.array,
        *,
        grid_h: int,
        grid_w: int,
    ) -> mx.array:
        hidden = self.patch_embedder(patches, positions)
        hidden = self.encoder(hidden, positions)
        pooled = self._pool_spatial(hidden, grid_h=grid_h, grid_w=grid_w)
        if self.config.standardize:
            pooled = (
                pooled - self.std_bias.astype(mx.float32)
            ) * self.std_scale.astype(mx.float32)
        return pooled.astype(hidden.dtype)


class Gemma4MultimodalEmbedder(nn.Module):
    """Projects pooled vision features into the language model's hidden space."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.rms_norm_eps = config.rms_norm_eps
        self.embedding_projection = nn.Linear(
            config.hidden_size,
            config.text_hidden_size,
            bias=False,
        )

    def __call__(self, vision_features: mx.array) -> mx.array:
        normed = _rms_norm_no_scale(vision_features, eps=self.rms_norm_eps)
        return self.embedding_projection(normed.astype(self.embedding_projection.weight.dtype))


def _load_weight_map(model_dir: Path) -> dict[str, str] | None:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        wmap = payload.get("weight_map") if isinstance(payload, dict) else None
        if isinstance(wmap, dict):
            return {str(k): str(v) for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    if single.is_file():
        try:
            with single.open("rb") as fh:
                hdr_len = int.from_bytes(fh.read(8), "little")
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if isinstance(hdr, dict):
            return {
                str(k): "model.safetensors"
                for k in hdr
                if k != "__metadata__"
            }
    return None


def resolve_gemma4_vision_prefixes(
    weight_map: Mapping[str, str],
) -> tuple[str, str] | None:
    """Return ``(vision_prefix, embed_prefix)`` when both Gemma 4 vision groups exist."""
    v_prefix = next(
        (p for p in _GEMMA4_VISION_PREFIXES if any(str(k).startswith(p) for k in weight_map)),
        None,
    )
    e_prefix = next(
        (p for p in _GEMMA4_EMBED_PREFIXES if any(str(k).startswith(p) for k in weight_map)),
        None,
    )
    if v_prefix is None or e_prefix is None:
        return None
    return v_prefix, e_prefix


class Gemma4VisionTower(nn.Module):
    """End-to-end Gemma 4 vision tower + multimodal projector."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.config = config
        self.vision_tower = Gemma4VisionBackbone(config)
        self.embed_vision = Gemma4MultimodalEmbedder(config)

    def __call__(
        self,
        patches: mx.array,
        positions: mx.array,
        *,
        grid_h: int,
        grid_w: int,
    ) -> mx.array:
        features = self.vision_tower(patches, positions, grid_h=grid_h, grid_w=grid_w)
        projected = self.embed_vision(features)
        return projected.reshape(-1, self.config.text_hidden_size)

    def encode_image(
        self,
        image: Image.Image | bytes,
        processor_config: Mapping[str, Any] | None = None,
    ) -> tuple[mx.array, int, tuple[int, int, int]]:
        """Encode one image into ``(rows [soft_tokens, text_hidden], soft_tokens, grid_thw)``."""
        patches, positions, grid_thw, soft_tokens = preprocess_gemma4_image(
            image,
            processor_config,
            vision_config=self.config,
        )
        rows = self(patches, positions, grid_h=grid_thw[1], grid_w=grid_thw[2])
        return rows, int(soft_tokens), grid_thw

    @classmethod
    def sanitize_weights(
        cls,
        raw_weights: Mapping[str, mx.array],
        *,
        use_clipped_linears: bool,
    ) -> list[tuple[str, mx.array]]:
        """Normalize checkpoint keys to ``vision_tower.*`` and ``embed_vision.*``."""
        cleaned: list[tuple[str, mx.array]] = []
        for raw_key, tensor in raw_weights.items():
            key = str(raw_key)
            if key.startswith("model.vision_tower."):
                key = "vision_tower." + key[len("model.vision_tower.") :]
            elif key.startswith("model.embed_vision."):
                key = "embed_vision." + key[len("model.embed_vision.") :]
            if not (key.startswith("vision_tower.") or key.startswith("embed_vision.")):
                continue
            if "rotary_emb" in key:
                continue
            if not use_clipped_linears and key.endswith(
                (".input_min", ".input_max", ".output_min", ".output_max")
            ):
                continue
            cleaned.append((key, tensor))
        return cleaned

    @classmethod
    def from_model_dir(cls, path: str | Path) -> "Gemma4VisionTower":
        model_dir = resolve_gemma4_model_dir(path)
        config_path = model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Gemma 4 config.json not found under {model_dir}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        vision_cfg = Gemma4VisionConfig.from_model_config(config)

        weight_map = _load_weight_map(model_dir)
        if weight_map is None:
            raise FileNotFoundError(f"Gemma 4 safetensors index not found under {model_dir}")
        prefixes = resolve_gemma4_vision_prefixes(weight_map)
        if prefixes is None:
            raise ValueError(
                f"Gemma 4 checkpoint {model_dir} is missing vision_tower / embed_vision weights"
            )
        v_prefix, e_prefix = prefixes

        shards_to_keys: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(v_prefix) or key.startswith(e_prefix):
                shards_to_keys.setdefault(shard, []).append(key)

        loaded: dict[str, mx.array] = {}
        for shard_name, keys in shards_to_keys.items():
            shard_path = model_dir / shard_name
            shard_tensors = mx.load(str(shard_path))
            for key in keys:
                if key in shard_tensors:
                    loaded[key] = shard_tensors[key]

        tower = cls(vision_cfg)
        pairs = cls.sanitize_weights(
            loaded,
            use_clipped_linears=vision_cfg.use_clipped_linears,
        )
        tower.load_weights(pairs, strict=True)
        mx.eval(tower.parameters())
        return tower


__all__ = [
    "GEMMA4_DEFAULT_BOI_TOKEN_ID",
    "GEMMA4_DEFAULT_EOI_TOKEN_ID",
    "GEMMA4_DEFAULT_IMAGE_TOKEN_ID",
    "GEMMA4_DEFAULT_SOFT_TOKENS",
    "GEMMA4_DEFAULT_VIDEO_TOKEN_ID",
    "Gemma4ClippableLinear",
    "Gemma4MultimodalEmbedder",
    "Gemma4VisionAttention",
    "Gemma4VisionBackbone",
    "Gemma4VisionConfig",
    "Gemma4VisionEncoder",
    "Gemma4VisionEncoderLayer",
    "Gemma4VisionMLP",
    "Gemma4VisionPatchEmbedder",
    "Gemma4VisionTower",
    "apply_2d_vision_rope",
    "compute_gemma4_image_grid",
    "load_gemma4_image_processor_config",
    "preprocess_gemma4_image",
    "resolve_gemma4_model_dir",
    "resolve_gemma4_vision_prefixes",
]
