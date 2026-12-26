"""Clean-room Pixtral 30-layer Vision Tower for Mistral 5 Nano (NemoChonk).

Implements the full 276-tensor multimodal vision pipeline (Law 1 parity):
- Non-overlapping 14x14 patch convolution (PyTorch OIHW weight layout) + ``ln_pre`` RMSNorm.
- 30-layer bidirectional ViT with 2D interleaved rotary embeddings (even frequency
  indices for height, odd frequency indices for width) and SwiGLU feed-forward blocks.
- Explicit per-block evaluation and intermediate release so high-resolution
  1540x1540 images (12,100 patches) never accumulate lazy graphs or spike RAM.
- Pre-projector RMSNorm -> channel-major 2x2 spatial patch merger -> GELU-tanh
  multimodal language adapter into the text trunk hidden dimension.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageOps

from mtplx.vision.processing import decode_image

PIXTRAL_DEFAULT_IMAGE_TOKEN_ID = 10
PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID = 12
PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID = 13

# Standard CLIP/Pixtral RGB channel statistics.
PIXTRAL_IMAGE_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_IMAGE_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024

_PIXTRAL_REQUIRED_SINGLETONS: tuple[str, ...] = (
    "vision_encoder.patch_conv.weight",
    "vision_encoder.ln_pre.weight",
    "pre_mm_projector_norm.weight",
    "patch_merger.merging_layer.weight",
    "vision_language_adapter.w_in.weight",
    "vision_language_adapter.w_out.weight",
)


@dataclass(frozen=True)
class PixtralVisionConfig:
    """Resolved geometry for the Pixtral vision encoder and multimodal adapter."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 14
    spatial_merge_size: int = 2
    image_size: int = 1540
    max_image_size: int = 1540
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    text_hidden_size: int = 3072
    mm_projector_id: str = "patch_merge"
    add_pre_mm_projector_layer_norm: bool = True
    adapter_bias: bool = False
    projector_gelu_tanh_approximate: bool = True
    image_token_id: int = PIXTRAL_DEFAULT_IMAGE_TOKEN_ID
    image_break_token_id: int = PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID
    image_end_token_id: int = PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} not divisible by "
                f"num_attention_heads={self.num_attention_heads}"
            )
        return self.hidden_size // self.num_attention_heads

    def expected_tensor_count(self) -> int:
        """Exact tensor count for strict Law 1 completeness verification (276 for 30L Nano)."""
        count = 2  # patch_conv.weight, ln_pre.weight
        count += self.num_hidden_layers * 9  # 4 attn + 2 norms + 3 ffn per ViT block
        if self.add_pre_mm_projector_layer_norm:
            count += 1
        if self.mm_projector_id == "patch_merge" and self.spatial_merge_size > 1:
            count += 1
        count += 4 if self.adapter_bias else 2  # w_in, w_out (+ optional biases)
        return count

    @classmethod
    def from_model_config(cls, config: Mapping[str, Any]) -> "PixtralVisionConfig":
        """Build config from either Mistral ``params.json`` or MTPLX/HF ``config.json``."""
        raw = dict(config or {})
        vis = raw.get("vision_encoder") or raw.get("vision_config")
        if not isinstance(vis, Mapping):
            raise ValueError("Model config has neither vision_encoder nor vision_config")
        text = raw.get("text_config") if isinstance(raw.get("text_config"), Mapping) else raw
        text_hidden = int(text.get("hidden_size", text.get("dim", 3072)))
        rms_eps = float(text.get("rms_norm_eps", text.get("norm_eps", 1e-5)))
        return cls(
            hidden_size=int(vis.get("hidden_size", 2048)),
            intermediate_size=int(vis.get("intermediate_size", 6144)),
            num_hidden_layers=int(vis.get("num_hidden_layers", 30)),
            num_attention_heads=int(vis.get("num_attention_heads", 16)),
            num_channels=int(vis.get("num_channels", 3)),
            patch_size=int(vis.get("patch_size", 14)),
            spatial_merge_size=int(vis.get("spatial_merge_size", 2)),
            image_size=int(vis.get("image_size", 1540)),
            max_image_size=int(vis.get("max_image_size", vis.get("image_size", 1540))),
            rope_theta=float(vis.get("rope_theta", 10000.0)),
            rms_norm_eps=float(vis.get("rms_norm_eps", rms_eps)),
            text_hidden_size=text_hidden,
            mm_projector_id=str(vis.get("mm_projector_id", "patch_merge")),
            add_pre_mm_projector_layer_norm=bool(
                vis.get("add_pre_mm_projector_layer_norm", True)
            ),
            adapter_bias=bool(vis.get("adapter_bias", False)),
            projector_gelu_tanh_approximate=bool(
                vis.get("projector_gelu_tanh_approximate", True)
            ),
            image_token_id=int(
                vis.get("image_token_id", raw.get("image_token_id", PIXTRAL_DEFAULT_IMAGE_TOKEN_ID))
            ),
            image_break_token_id=int(
                vis.get("image_break_token_id", PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID)
            ),
            image_end_token_id=int(
                vis.get("image_end_token_id", PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID)
            ),
        )


def _safetensors_header_keys(path: Path) -> Optional[list[str]]:
    try:
        with path.open("rb") as fh:
            prefix = fh.read(8)
            if len(prefix) < 8:
                return None
            length = int.from_bytes(prefix, "little")
            if length <= 0 or length > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            header = json.loads(fh.read(length).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(header, dict):
        return None
    return [str(k) for k in header if k != "__metadata__"]


def load_pixtral_weight_map(path: str | Path) -> Optional[dict[str, str]]:
    """Read weight map from consolidated/model safetensors index or shard headers."""
    model_dir = Path(path)
    for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        idx_path = model_dir / idx_name
        if idx_path.is_file():
            try:
                payload = json.loads(idx_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeDecodeError):
                return None
            wmap = payload.get("weight_map") if isinstance(payload, dict) else None
            if isinstance(wmap, dict):
                return {str(k): str(v) for k, v in wmap.items()}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        return None
    weight_map: dict[str, str] = {}
    for shard in shards:
        keys = _safetensors_header_keys(shard)
        if keys is None:
            return None
        for key in keys:
            weight_map[key] = shard.name
    return weight_map or None


def normalize_pixtral_weight_key(raw_key: str) -> Optional[str]:
    """Normalize official consolidated or HF-style Pixtral keys to canonical names."""
    key = str(raw_key)
    if ".image_tokens_fake_quantizer" in key:
        return None
    if key.startswith("mm_embeddings."):
        key = key[len("mm_embeddings.") :]
    if key.startswith("model.vision_tower."):
        key = "vision_encoder." + key[len("model.vision_tower.") :]
    elif key.startswith("vision_tower."):
        key = "vision_encoder." + key[len("vision_tower.") :]
    elif key.startswith("model.multi_modal_projector."):
        key = "vision_language_adapter." + key[len("model.multi_modal_projector.") :]
    elif key.startswith("multi_modal_projector."):
        key = "vision_language_adapter." + key[len("multi_modal_projector.") :]
    elif key.startswith("vision_language_projection.0."):
        key = "vision_language_adapter.w_in." + key[len("vision_language_projection.0.") :]
    elif key.startswith("vision_language_projection.2."):
        key = "vision_language_adapter.w_out." + key[len("vision_language_projection.2.") :]

    if not key.startswith(
        (
            "vision_encoder.",
            "pre_mm_projector_norm.",
            "patch_merger.",
            "vision_language_adapter.",
        )
    ):
        return None

    # Normalize HF attention/MLP naming aliases when loading converted packs.
    replacements = (
        (".attention.q_proj.", ".attention.wq."),
        (".attention.k_proj.", ".attention.wk."),
        (".attention.v_proj.", ".attention.wv."),
        (".attention.o_proj.", ".attention.wo."),
        (".feed_forward.gate_proj.", ".feed_forward.w1."),
        (".feed_forward.down_proj.", ".feed_forward.w2."),
        (".feed_forward.up_proj.", ".feed_forward.w3."),
        (".linear_1.", ".w_in."),
        (".linear_2.", ".w_out."),
    )
    for src, dst in replacements:
        if src in key:
            key = key.replace(src, dst)
    return key


def resolve_pixtral_vision_keys(weight_map: Mapping[str, str]) -> dict[str, str]:
    """Return ``{raw_key: shard_name}`` for all Pixtral vision tensors in ``weight_map``."""
    found: dict[str, str] = {}
    for raw_key, shard in weight_map.items():
        if normalize_pixtral_weight_key(raw_key) is not None:
            found[str(raw_key)] = str(shard)
    return found


def has_pixtral_vision_weights(weight_map: Mapping[str, str]) -> bool:
    """Return True when ``weight_map`` carries the Pixtral vision encoder tensors."""
    canonical = {
        norm
        for k in weight_map
        if (norm := normalize_pixtral_weight_key(k)) is not None
    }
    return "vision_encoder.patch_conv.weight" in canonical and (
        "vision_language_adapter.w_in.weight" in canonical
    )


# ---------------------------------------------------------------------------
# 2D Interleaved Vision RoPE and Image Preprocessing
# ---------------------------------------------------------------------------


def compute_pixtral_2d_rope_cos_sin(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """Precompute Pixtral 2D rotary ``(cos, sin)`` of shape ``[grid_h * grid_w, head_dim // 2]``.

    Even frequency slots encode patch row coordinates; odd frequency slots encode
    patch column coordinates, concatenated as ``[h_freqs, w_freqs]``.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"Pixtral 2D RoPE requires head_dim % 4 == 0, got {head_dim}")
    freqs = 1.0 / (
        float(theta) ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim))
    )
    rows = mx.arange(grid_h, dtype=mx.float32)
    cols = mx.arange(grid_w, dtype=mx.float32)
    freqs_h = rows[:, None] * freqs[0::2][None, :]  # [H, D/4]
    freqs_w = cols[:, None] * freqs[1::2][None, :]  # [W, D/4]
    h_grid = mx.broadcast_to(freqs_h[:, None, :], (grid_h, grid_w, head_dim // 4))
    w_grid = mx.broadcast_to(freqs_w[None, :, :], (grid_h, grid_w, head_dim // 4))
    angles = mx.concatenate([h_grid, w_grid], axis=-1).reshape(grid_h * grid_w, head_dim // 2)
    return mx.cos(angles), mx.sin(angles)


def apply_pixtral_2d_rope(
    x: mx.array, cos: mx.array, sin: mx.array
) -> mx.array:
    """Apply interleaved complex 2D RoPE to ``x`` of shape ``[1, N, H, D]``."""
    orig_dtype = x.dtype
    B, N, H, D = x.shape
    pairs = x.astype(mx.float32).reshape(B, N, H, D // 2, 2)
    re = pairs[..., 0]
    im = pairs[..., 1]
    c = cos.reshape(1, N, 1, D // 2)
    s = sin.reshape(1, N, 1, D // 2)
    out = mx.stack([re * c - im * s, re * s + im * c], axis=-1).reshape(B, N, H, D)
    return out.astype(orig_dtype)


def compute_pixtral_image_grid(
    height: int,
    width: int,
    config: PixtralVisionConfig,
) -> tuple[int, int, int, int]:
    """Compute resized ``(new_h, new_w, grid_h, grid_w)`` snapped to merged patch multiples."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions {height}x{width}")
    max_side = max(int(config.max_image_size), int(config.patch_size * config.spatial_merge_size))
    step = int(config.patch_size) * max(1, int(config.spatial_merge_size))

    scale = min(1.0, max_side / float(max(height, width)))
    scaled_h = max(step, int(round(height * scale)))
    scaled_w = max(step, int(round(width * scale)))

    # Snap to nearest valid multiple of (patch_size * spatial_merge_size) within max_side.
    max_mult = max(1, max_side // step)
    mh = min(max_mult, max(1, int(math.ceil(scaled_h / step))))
    mw = min(max_mult, max(1, int(math.ceil(scaled_w / step))))
    new_h = mh * step
    new_w = mw * step
    return new_h, new_w, new_h // int(config.patch_size), new_w // int(config.patch_size)


def pixtral_image_placeholder_tokens(
    grid_h: int,
    grid_w: int,
    config: PixtralVisionConfig,
) -> list[int]:
    """Return ``[IMG] * ncols + [IMG_BREAK]`` per merged row ending with ``[IMG_END]``."""
    m = max(1, int(config.spatial_merge_size))
    if grid_h % m != 0 or grid_w % m != 0:
        raise ValueError(
            f"Patch grid {grid_h}x{grid_w} is not divisible by spatial_merge_size={m}"
        )
    nrows = grid_h // m
    ncols = grid_w // m
    tokens: list[int] = []
    for row in range(nrows):
        tokens.extend([int(config.image_token_id)] * ncols)
        tokens.append(
            int(config.image_end_token_id)
            if row == nrows - 1
            else int(config.image_break_token_id)
        )
    return tokens


def _convert_pixtral_to_rgb(image: Image.Image) -> Image.Image:
    """Composite transparent images onto white before RGB conversion (Mistral parity)."""
    if image.mode == "RGB":
        return image
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if has_alpha:
        rgba = image.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")
    return image.convert("RGB")


def preprocess_pixtral_image(
    image: Image.Image | bytes | str | Path | np.ndarray,
    config: PixtralVisionConfig,
) -> tuple[mx.array, tuple[int, int], list[int]]:
    """Preprocess an image into CHW float32 tensor, ``(grid_h, grid_w)``, and placeholder tokens.

    Matches Mistral's Pixtral preprocessor: transparent images are alpha-composited
    onto white ``(255, 255, 255)`` before RGB conversion, and resizing uses area
    resampling (``PIL.Image.Resampling.BOX``).
    """
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3 and arr.shape[0] == config.num_channels:
            # Already CHW
            h, w = int(arr.shape[1]), int(arr.shape[2])
            grid_h = h // int(config.patch_size)
            grid_w = w // int(config.patch_size)
            chw = mx.array(arr.astype(np.float32))
            return chw, (grid_h, grid_w), pixtral_image_placeholder_tokens(grid_h, grid_w, config)
        pil_img = _convert_pixtral_to_rgb(Image.fromarray(arr.astype(np.uint8)))
    elif isinstance(image, Image.Image):
        pil_img = _convert_pixtral_to_rgb(image)
    elif isinstance(image, bytes):
        pil_img = _convert_pixtral_to_rgb(decode_image(image, preserve_alpha=True))
    elif isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            pil_img = _convert_pixtral_to_rgb(ImageOps.exif_transpose(opened))
    else:
        raise TypeError(f"Unsupported image type: {type(image).__name__}")

    orig_w, orig_h = pil_img.size
    new_h, new_w, grid_h, grid_w = compute_pixtral_image_grid(orig_h, orig_w, config)
    if (orig_w, orig_h) != (new_w, new_h):
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BOX)
    pixels = np.asarray(pil_img, dtype=np.float32) / 255.0  # [H, W, 3]
    mean = np.array(PIXTRAL_IMAGE_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(PIXTRAL_IMAGE_STD, dtype=np.float32).reshape(1, 1, 3)
    normed = ((pixels - mean) / std).transpose(2, 0, 1)  # [3, H, W]
    tokens = pixtral_image_placeholder_tokens(grid_h, grid_w, config)
    return mx.array(normed, dtype=mx.float32), (grid_h, grid_w), tokens


# ---------------------------------------------------------------------------
# Pixtral Vision Modules (Exact 276-Tensor Layout)
# ---------------------------------------------------------------------------


class PixtralAttention(nn.Module):
    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        dim = config.hidden_size
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        B, N, _ = x.shape
        q = self.wq(x).reshape(B, N, self.num_heads, self.head_dim)
        k = self.wk(x).reshape(B, N, self.num_heads, self.head_dim)
        v = self.wv(x).reshape(B, N, self.num_heads, self.head_dim)
        q = apply_pixtral_2d_rope(q, cos, sin)
        k = apply_pixtral_2d_rope(k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
            scale=self.scale,
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, N, self.num_heads * self.head_dim)
        return self.wo(out)


class PixtralFeedForward(nn.Module):
    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class PixtralTransformerBlock(nn.Module):
    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = PixtralAttention(config)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = PixtralFeedForward(config)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        h = x + self.attention(self.attention_norm(x), cos, sin)
        return h + self.feed_forward(self.ffn_norm(h))


class PixtralTransformer(nn.Module):
    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.layers = [
            PixtralTransformerBlock(config) for _ in range(config.num_hidden_layers)
        ]

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        *,
        release_per_block: bool = True,
    ) -> mx.array:
        for block in self.layers:
            x = block(x, cos, sin)
            if release_per_block:
                # Release intermediate activations after each ViT block to prevent RAM spikes.
                mx.eval(x)
        return x


class PixtralPatchConv(nn.Module):
    """Stores PyTorch OIHW ``[D, C, P, P]`` weight directly for zero-conversion loading."""

    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels
        self.hidden_size = config.hidden_size
        self.weight = mx.zeros(
            (config.hidden_size, config.num_channels, config.patch_size, config.patch_size),
            dtype=mx.bfloat16,
        )

    def __call__(self, image_chw: mx.array) -> tuple[mx.array, int, int]:
        """Extract non-overlapping patches from CHW ``[C, H, W]`` -> ``([1, N, D], grid_h, grid_w)``."""
        C, H, W = image_chw.shape
        P = self.patch_size
        if C != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {C}")
        if H % P != 0 or W % P != 0:
            raise ValueError(f"Image {H}x{W} is not divisible by patch_size={P}")
        gh, gw = H // P, W // P
        # Match PyTorch Conv2d(stride=P) layout: per patch flatten [C, P, P].
        patches = (
            image_chw.reshape(C, gh, P, gw, P)
            .transpose(1, 3, 0, 2, 4)
            .reshape(gh * gw, C * P * P)
        )
        w_flat = self.weight.reshape(self.hidden_size, C * P * P)
        # The last layer's sums reach 131,000 and FP16 ends at 65,504: an FP16 pack's tower adds in 32 bits.
        sums = mx.float32 if w_flat.dtype == mx.float16 else w_flat.dtype
        proj = patches.astype(sums) @ w_flat.T
        return proj[None, :, :], gh, gw


class PixtralVisionEncoder(nn.Module):
    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.config = config
        self.patch_conv = PixtralPatchConv(config)
        self.ln_pre = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.transformer = PixtralTransformer(config)

    def __call__(
        self,
        image_chw: mx.array,
        *,
        release_per_block: bool = True,
    ) -> tuple[mx.array, int, int]:
        x, gh, gw = self.patch_conv(image_chw)
        x = self.ln_pre(x)
        cos, sin = compute_pixtral_2d_rope_cos_sin(
            gh, gw, self.config.head_dim, self.config.rope_theta
        )
        if release_per_block:
            mx.eval(x, cos, sin)
        out = self.transformer(x, cos, sin, release_per_block=release_per_block)
        return out[0], gh, gw


class PixtralPatchMerger(nn.Module):
    """Channel-major spatial patch merger matching PyTorch ``F.unfold`` order."""

    def __init__(self, hidden_size: int, spatial_merge_size: int):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.merging_layer = nn.Linear(
            self.hidden_size * (self.spatial_merge_size ** 2),
            self.hidden_size,
            bias=False,
        )

    def __call__(self, x: mx.array, grid_h: int, grid_w: int) -> mx.array:
        m = self.spatial_merge_size
        if grid_h % m != 0 or grid_w % m != 0:
            raise ValueError(
                f"Patch grid {grid_h}x{grid_w} is not divisible by spatial_merge_size={m}"
            )
        D = int(x.shape[-1])
        # Channel-major unfold order: [gh//m, gw//m, D, m, m] -> [(gh//m)*(gw//m), D*m*m].
        merged = (
            x.reshape(grid_h // m, m, grid_w // m, m, D)
            .transpose(0, 2, 4, 1, 3)
            .reshape((grid_h // m) * (grid_w // m), D * m * m)
        )
        return self.merging_layer(merged)


class PixtralVisionLanguageAdapter(nn.Module):
    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.use_gelu_tanh = bool(config.projector_gelu_tanh_approximate)
        self.w_in = nn.Linear(
            config.hidden_size, config.text_hidden_size, bias=config.adapter_bias
        )
        self.w_out = nn.Linear(
            config.text_hidden_size, config.text_hidden_size, bias=config.adapter_bias
        )

    def __call__(self, x: mx.array) -> mx.array:
        h = self.w_in(x)
        h = nn.gelu_approx(h) if self.use_gelu_tanh else nn.gelu(h)
        return self.w_out(h)


class PixtralVisionTower(nn.Module):
    """Complete 276-tensor 30L Pixtral vision tower + spatial merger + adapter."""

    def __init__(self, config: PixtralVisionConfig):
        super().__init__()
        self.config = config
        self.vision_encoder = PixtralVisionEncoder(config)
        self.pre_mm_projector_norm: Optional[nn.RMSNorm] = (
            nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.add_pre_mm_projector_layer_norm
            else None
        )
        self.patch_merger: Optional[PixtralPatchMerger] = (
            PixtralPatchMerger(config.hidden_size, config.spatial_merge_size)
            if (config.mm_projector_id == "patch_merge" and config.spatial_merge_size > 1)
            else None
        )
        self.vision_language_adapter = PixtralVisionLanguageAdapter(config)

    def encode_chw(
        self,
        image_chw: mx.array,
        *,
        release_per_block: bool = True,
    ) -> tuple[mx.array, tuple[int, int]]:
        """Encode one preprocessed CHW image tensor -> ``(embeds [M, text_dim], (gh, gw))``."""
        features, gh, gw = self.vision_encoder(
            image_chw, release_per_block=release_per_block
        )
        if self.pre_mm_projector_norm is not None:
            features = self.pre_mm_projector_norm(features)
        if self.patch_merger is not None:
            features = self.patch_merger(features, gh, gw)
        adapter = self.vision_language_adapter
        embeds = adapter(features).astype(adapter.w_out.weight.dtype)
        if release_per_block:
            mx.eval(embeds)
        return embeds, (gh, gw)

    def __call__(
        self,
        images: mx.array | Sequence[mx.array],
        *,
        release_per_block: bool = True,
    ) -> mx.array:
        """Encode one CHW tensor or a list of CHW images into concatenated embeddings."""
        if isinstance(images, mx.array):
            if images.ndim == 3:
                embeds, _ = self.encode_chw(images, release_per_block=release_per_block)
                return embeds
            if images.ndim == 4:
                parts = [
                    self.encode_chw(images[i], release_per_block=release_per_block)[0]
                    for i in range(int(images.shape[0]))
                ]
                return mx.concatenate(parts, axis=0)
            raise ValueError(f"Expected 3D or 4D image tensor, got shape {images.shape}")
        parts = [
            self.encode_chw(img, release_per_block=release_per_block)[0]
            for img in images
        ]
        if not parts:
            return mx.zeros((0, self.config.text_hidden_size), dtype=mx.bfloat16)
        return mx.concatenate(parts, axis=0)

    def encode_image(
        self,
        image: Image.Image | bytes | str | np.ndarray,
        *,
        release_per_block: bool = True,
    ) -> tuple[mx.array, list[int], tuple[int, int]]:
        """Preprocess and encode one image -> ``(embeds [M, D], placeholder_tokens, (gh, gw))``."""
        chw, grid_hw, tokens = preprocess_pixtral_image(image, self.config)
        embeds, _ = self.encode_chw(chw, release_per_block=release_per_block)
        return embeds, tokens, grid_hw

    @classmethod
    def sanitize_weights(
        cls,
        raw_weights: Mapping[str, mx.array],
    ) -> list[tuple[str, mx.array]]:
        """Filter and normalize Pixtral vision weights."""
        cleaned: list[tuple[str, mx.array]] = []
        for raw_key, tensor in raw_weights.items():
            norm = normalize_pixtral_weight_key(raw_key)
            if norm is not None:
                cleaned.append((norm, tensor))
        return cleaned

    @classmethod
    def from_model_dir(cls, path: str | Path) -> "PixtralVisionTower":
        """Load the Pixtral vision tower from a Mistral 5 / NemoChonk checkpoint dir."""
        model_dir = Path(path)
        config_dict: Optional[dict[str, Any]] = None
        for cfg_name in ("config.json", "params.json"):
            cfg_path = model_dir / cfg_name
            if cfg_path.is_file():
                config_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(config_dict, dict) and (
                    "vision_encoder" in config_dict or "vision_config" in config_dict
                ):
                    break
        if config_dict is None:
            raise FileNotFoundError(
                f"No config.json or params.json with vision config under {model_dir}"
            )
        vision_cfg = PixtralVisionConfig.from_model_config(config_dict)
        weight_map = load_pixtral_weight_map(model_dir)
        if weight_map is None:
            raise FileNotFoundError(f"No readable safetensors index or shards under {model_dir}")

        vision_key_shards = resolve_pixtral_vision_keys(weight_map)
        expected = vision_cfg.expected_tensor_count()
        if len(vision_key_shards) != expected:
            raise ValueError(
                f"Pixtral vision tensor count mismatch in {model_dir}: "
                f"found {len(vision_key_shards)}, expected {expected} (Law 1 fail-closed)"
            )

        shards_to_keys: dict[str, list[str]] = {}
        for key, shard in vision_key_shards.items():
            shards_to_keys.setdefault(shard, []).append(key)

        loaded: dict[str, mx.array] = {}
        for shard_name, keys in sorted(shards_to_keys.items()):
            shard_tensors = mx.load(str(model_dir / shard_name))
            for key in keys:
                if key in shard_tensors:
                    loaded[key] = shard_tensors[key]
            # Release non-vision tensors from this shard immediately.
            del shard_tensors

        tower = cls(vision_cfg)
        pairs = cls.sanitize_weights(loaded)
        del loaded
        tower.load_weights(pairs, strict=True)
        mx.eval(tower.parameters())
        return tower


__all__ = [
    "PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID",
    "PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID",
    "PIXTRAL_DEFAULT_IMAGE_TOKEN_ID",
    "PIXTRAL_IMAGE_MEAN",
    "PIXTRAL_IMAGE_STD",
    "PixtralAttention",
    "PixtralFeedForward",
    "PixtralPatchConv",
    "PixtralPatchMerger",
    "PixtralTransformer",
    "PixtralTransformerBlock",
    "PixtralVisionConfig",
    "PixtralVisionEncoder",
    "PixtralVisionLanguageAdapter",
    "PixtralVisionTower",
    "apply_pixtral_2d_rope",
    "compute_pixtral_2d_rope_cos_sin",
    "compute_pixtral_image_grid",
    "has_pixtral_vision_weights",
    "load_pixtral_weight_map",
    "normalize_pixtral_weight_key",
    "pixtral_image_placeholder_tokens",
    "preprocess_pixtral_image",
    "resolve_pixtral_vision_keys",
]
