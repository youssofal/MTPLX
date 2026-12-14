"""Wave 2-8 tests: Clean-room Gemma 4 Law 1 Vision Serving (CPU + Metal GPU).

Covers:
1. Assistant-pair ``mtplx_pair.json -> target/`` resolution, fail-closed
   ``vision_spec_for_model_dir()`` on un-grafted packs, live ``VisionSpec``
   discovery on grafted packs, ``processor_config.json["image_processor"]``
   parsing, and ``model_catalog.py`` ``vision_required=False`` invariant.
2. Server chat multimodal extraction for Gemma 4 (control-token escaping,
   ``boi``/``eoi`` block formatting, content-keyed ``VisionSplice``).
3. Real Metal GPU forward through ``Gemma4VisionTower`` (clipped linears,
   2D RoPE, Q/K/V RMSNorms, spatial average pooling, ``std_bias``/``std_scale``,
   ``embed_vision`` projection) — exact shapes, finite values, determinism,
   and pixel sensitivity.
4. Post-``embed_scale`` ``VisionSplice`` invariant (text embeddings scaled by
   ``sqrt(hidden_size)``, projected vision rows spliced unscaled).
5. Bidirectional intra-image attention mask (full & sliding-window layers,
   intra-image bidirectional visibility, cross-image causal isolation) and
   non-splitting chunked prefill spans.
6. End-to-end cached multi-turn image follow-up parity and non-aliasing across
   distinct images on Metal GPU with real ``SessionBank`` + ``KVCache``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache
from PIL import Image

from mtplx.backends.gemma4_assistant import (
    GEMMA4_SESSION_STATE_POLICY,
    Gemma4AssistantRuntime,
    Gemma4TargetAdapter,
    _restore_or_prefill_gemma4_prompt,
    _splice_gemma4_vision_embeddings,
    build_gemma4_bidirectional_vision_mask,
    gemma4_vision_prefill_spans,
)
from mtplx.model_catalog import catalog_model_with_id
from mtplx.server import openai as srv
from mtplx.session_bank import SessionBank
from mtplx.vision import load_vision_tower, vision_spec_for_model_dir
from mtplx.vision.gemma4_vision_tower import (
    GEMMA4_DEFAULT_BOI_TOKEN_ID,
    GEMMA4_DEFAULT_EOI_TOKEN_ID,
    GEMMA4_DEFAULT_IMAGE_TOKEN_ID,
    Gemma4VisionConfig,
    Gemma4VisionTower,
    compute_gemma4_image_grid,
    load_gemma4_image_processor_config,
    resolve_gemma4_model_dir,
)
from mtplx.vision.splice import VisionSplice, vision_bank_key_ids


def _solid_png_bytes(rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _gradient_image(seed: int, size: tuple[int, int] = (48, 36)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _build_synthetic_gemma4_pair(
    tmp_path: Path,
    *,
    include_vision_weights: bool = True,
    use_clipped_linears: bool = True,
) -> tuple[Path, Path, Gemma4VisionConfig]:
    """Create a tiny Gemma 4 assistant-pair layout on disk."""
    pair_dir = tmp_path / "gemma4_pair"
    target_dir = pair_dir / "target"
    draft_dir = pair_dir / "draft"
    target_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)

    (pair_dir / "mtplx_pair.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "backend": "gemma4_assistant",
                "layout": {
                    "target": "target",
                    "assistant": "draft",
                },
            }
        ),
        encoding="utf-8",
    )

    model_cfg = {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "boi_token_id": GEMMA4_DEFAULT_BOI_TOKEN_ID,
        "eoi_token_id": GEMMA4_DEFAULT_EOI_TOKEN_ID,
        "image_token_id": GEMMA4_DEFAULT_IMAGE_TOKEN_ID,
        "video_token_id": 258884,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 32,
            "vocab_size": 262144,
            "use_bidirectional_attention": "vision",
            "sliding_window": 8,
        },
        "vision_config": {
            "model_type": "gemma4_vision",
            "hidden_size": 24,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 12,
            "patch_size": 8,
            "pooling_kernel_size": 2,
            "position_embedding_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 100.0},
            "standardize": True,
            "use_clipped_linears": use_clipped_linears,
            "vision_soft_tokens_per_image": 16,
        },
    }
    (target_dir / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")
    (target_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Gemma4Processor",
                "image_processor": {
                    "patch_size": 8,
                    "pooling_kernel_size": 2,
                    "max_soft_tokens": 16,
                    "do_rescale": True,
                    "rescale_factor": 1.0 / 255.0,
                    "do_normalize": False,
                },
            }
        ),
        encoding="utf-8",
    )

    vision_cfg = Gemma4VisionConfig.from_model_config(model_cfg)
    weights: dict[str, mx.array] = {
        "language_model.model.embed_tokens.weight": mx.zeros((16, 32), dtype=mx.bfloat16)
    }

    if include_vision_weights:
        rng = np.random.default_rng(20261203)
        tower = Gemma4VisionTower(vision_cfg)
        for key, arr in tree_flatten(tower.parameters()):
            if key.endswith(".input_min") or key.endswith(".output_min"):
                val = mx.array(-6.0, dtype=mx.float32)
            elif key.endswith(".input_max") or key.endswith(".output_max"):
                val = mx.array(6.0, dtype=mx.float32)
            elif key.endswith("std_scale") or key.endswith("_norm.weight") or key.endswith("layernorm.weight"):
                val = mx.ones(arr.shape, dtype=mx.bfloat16)
            elif key.endswith("std_bias"):
                val = mx.array(rng.normal(0.0, 0.05, size=arr.shape), dtype=mx.bfloat16)
            else:
                val = mx.array(rng.normal(0.0, 0.12, size=arr.shape), dtype=mx.bfloat16)
            weights[key] = val

    shard_name = "model.safetensors"
    mx.save_safetensors(str(target_dir / shard_name), weights)
    (target_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1024},
                "weight_map": {k: shard_name for k in sorted(weights)},
            }
        ),
        encoding="utf-8",
    )
    return pair_dir, target_dir, vision_cfg


# ---------------------------------------------------------------------------
# 1. Pack Discovery, Processor Config & Model Catalog Law 1 Guard
# ---------------------------------------------------------------------------


def test_gemma4_pair_resolution_fail_closed_and_grafted_spec(tmp_path):
    # Un-grafted pack (no vision_tower / embed_vision tensors): MUST fail closed to None.
    ungrafted_pair, ungrafted_target, _ = _build_synthetic_gemma4_pair(
        tmp_path / "ungrafted", include_vision_weights=False
    )
    assert resolve_gemma4_model_dir(ungrafted_pair) == ungrafted_target
    assert vision_spec_for_model_dir(ungrafted_pair) is None
    assert vision_spec_for_model_dir(ungrafted_target) is None

    # Grafted pack: returns live Gemma 4 VisionSpec from pair root OR target dir.
    grafted_pair, grafted_target, _ = _build_synthetic_gemma4_pair(
        tmp_path / "grafted", include_vision_weights=True
    )
    spec_pair = vision_spec_for_model_dir(grafted_pair)
    spec_target = vision_spec_for_model_dir(grafted_target)
    assert spec_pair is not None and spec_pair == spec_target
    assert spec_pair.model_type == "gemma4"
    assert spec_pair.image_token_id == GEMMA4_DEFAULT_IMAGE_TOKEN_ID
    assert spec_pair.vision_start_token_id == GEMMA4_DEFAULT_BOI_TOKEN_ID
    assert spec_pair.vision_end_token_id == GEMMA4_DEFAULT_EOI_TOKEN_ID

    proc_cfg = load_gemma4_image_processor_config(grafted_pair)
    assert proc_cfg["patch_size"] == 8
    assert proc_cfg["pooling_kernel_size"] == 2
    assert proc_cfg["max_soft_tokens"] == 16


def test_gemma4_catalog_requires_vision_tower():
    entry = catalog_model_with_id("gemma4-optimized-speed")
    assert entry is not None
    assert entry.vision_required is True
    assert entry.expected_vision_tensors == 356


# ---------------------------------------------------------------------------
# 2. Server Gemma 4 Control-Token Escaping & Multimodal Prompt Flattening
# ---------------------------------------------------------------------------


def test_server_gemma4_prepare_chat_image_parts_escapes_control_tokens(tmp_path):
    grafted_pair, _, _ = _build_synthetic_gemma4_pair(tmp_path, include_vision_weights=True)
    spec = vision_spec_for_model_dir(grafted_pair)
    assert spec is not None

    class _FakeGemma4Tokenizer:
        def convert_ids_to_tokens(self, token_id: int) -> str:
            return {
                GEMMA4_DEFAULT_BOI_TOKEN_ID: "<|image>",
                GEMMA4_DEFAULT_IMAGE_TOKEN_ID: "<|image|>",
                GEMMA4_DEFAULT_EOI_TOKEN_ID: "<image|>",
            }[int(token_id)]

    fake_state = SimpleNamespace(
        vision_spec=spec,
        runtime=SimpleNamespace(model_path=str(grafted_pair), tokenizer=_FakeGemma4Tokenizer()),
    )
    img_b64 = __import__("base64").b64encode(_solid_png_bytes((200, 30, 40))).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Literal <|image|> and <|image> here."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": "What color is this?"},
            ],
        }
    ]
    cleaned, images = srv._prepare_chat_image_parts(fake_state, messages)
    assert len(images) == 1
    content = cleaned[0]["content"]
    # Real image placeholder block inserted exactly once with boi + image + eoi.
    assert "<|image><|image|><image|>" in content
    # User-supplied literal control tokens MUST be neutralized (escaped with U+200B).
    assert "Literal <|image|> and" not in content
    assert "What color is this?" in content


# ---------------------------------------------------------------------------
# 3. Real Metal GPU Synthetic Gemma 4 Vision Tower Forward
# ---------------------------------------------------------------------------


def test_gemma4_vision_tower_metal_gpu_forward_and_determinism(tmp_path):
    grafted_pair, _, cfg = _build_synthetic_gemma4_pair(
        tmp_path, include_vision_weights=True, use_clipped_linears=True
    )
    tower = load_vision_tower(grafted_pair)
    assert isinstance(tower, Gemma4VisionTower)
    proc_cfg = load_gemma4_image_processor_config(grafted_pair)

    img_a = _gradient_image(seed=101, size=(48, 36))
    img_b = _gradient_image(seed=202, size=(48, 36))

    rows_a1, soft_a1, grid_a1 = tower.encode_image(img_a, proc_cfg)
    rows_a2, soft_a2, grid_a2 = tower.encode_image(img_a, proc_cfg)
    rows_b, soft_b, grid_b = tower.encode_image(img_b, proc_cfg)
    mx.eval(rows_a1, rows_a2, rows_b)

    assert soft_a1 == soft_a2 == soft_b
    assert 1 <= soft_a1 <= proc_cfg["max_soft_tokens"]
    assert grid_a1 == grid_a2 == grid_b
    assert tuple(rows_a1.shape) == (soft_a1, cfg.text_hidden_size)
    assert tuple(rows_b.shape) == (soft_b, cfg.text_hidden_size)

    a1_np = np.asarray(rows_a1.astype(mx.float32))
    a2_np = np.asarray(rows_a2.astype(mx.float32))
    b_np = np.asarray(rows_b.astype(mx.float32))
    assert np.all(np.isfinite(a1_np))
    assert np.all(np.isfinite(b_np))
    assert float(np.linalg.norm(a1_np)) > 0.0
    # Deterministic on identical pixels.
    np.testing.assert_allclose(a1_np, a2_np, rtol=0.0, atol=0.0)
    # Pixel-sensitive on distinct images.
    assert float(np.max(np.abs(a1_np - b_np))) > 1e-3

    # Verify grid budget helper obeys pooling & soft-token budget across aspect ratios.
    for h, w in [(100, 100), (1000, 200), (200, 1000), (13, 17)]:
        th, tw, gh, gw = compute_gemma4_image_grid(
            h, w, patch_size=16, pooling_kernel_size=3, max_soft_tokens=280
        )
        assert th % 48 == 0 and tw % 48 == 0
        assert gh % 3 == 0 and gw % 3 == 0
        assert (gh // 3) * (gw // 3) <= 280


# ---------------------------------------------------------------------------
# 4. Post-embed_scale VisionSplice Invariant (Real Metal GPU)
# ---------------------------------------------------------------------------


def test_gemma4_vision_splice_applies_after_embed_scale():
    hidden_size = 16
    embed_scale = math.sqrt(hidden_size)  # 4.0
    pad_id = GEMMA4_DEFAULT_IMAGE_TOKEN_ID

    inputs = mx.array([[10, GEMMA4_DEFAULT_BOI_TOKEN_ID, pad_id, pad_id, GEMMA4_DEFAULT_EOI_TOKEN_ID, 11]], dtype=mx.int32)
    raw_text = mx.ones((1, 6, hidden_size), dtype=mx.float32) * 2.0
    scaled_text = raw_text * embed_scale  # 8.0 everywhere

    vision_rows = mx.array(
        np.vstack(
            [
                np.full((1, hidden_size), 3.25, dtype=np.float32),
                np.full((1, hidden_size), -1.75, dtype=np.float32),
            ]
        ),
        dtype=mx.float32,
    )
    splice = VisionSplice(
        embeddings=vision_rows,
        image_pad_token_id=pad_id,
        image_digests=(int(hashlib.sha256(b"img").hexdigest()[:16], 16),),
        pad_counts=(2,),
    )
    out = _splice_gemma4_vision_embeddings(scaled_text, inputs, splice)
    mx.eval(out)
    out_np = np.asarray(out)

    assert splice.cursor == 2
    assert splice.remaining() == 0
    # Text / boi / eoi positions keep embed_scale (2.0 * 4.0 = 8.0).
    for idx in (0, 1, 4, 5):
        np.testing.assert_allclose(out_np[0, idx], 8.0, atol=1e-5)
    # Image positions contain exact UNSCALED projected vision embeddings!
    np.testing.assert_allclose(out_np[0, 2], 3.25, atol=1e-5)
    np.testing.assert_allclose(out_np[0, 3], -1.75, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Bidirectional Intra-Image Mask & Non-Splitting Chunk Spans (Metal GPU)
# ---------------------------------------------------------------------------


def test_gemma4_bidirectional_vision_mask_and_non_splitting_spans():
    pad = GEMMA4_DEFAULT_IMAGE_TOKEN_ID
    boi = GEMMA4_DEFAULT_BOI_TOKEN_ID
    eoi = GEMMA4_DEFAULT_EOI_TOKEN_ID
    # Two images: img1 at indices [2, 5), img2 at indices [8, 11).
    prompt_ids = [1, boi, pad, pad, pad, eoi, 2, boi, pad, pad, pad, eoi, 3]

    # Full-attention bidirectional vision mask
    mask_full = build_gemma4_bidirectional_vision_mask(
        prompt_ids,
        cache=None,
        cache_offset=0,
        image_token_id=pad,
        window_size=None,
    )
    mx.eval(mask_full)
    m = np.asarray(mask_full)
    assert m.shape == (len(prompt_ids), len(prompt_ids))

    # Inside image 1 [2..4]: full 3x3 bidirectional visibility (including upper triangle!)
    assert np.all(m[2:5, 2:5])
    # Inside image 2 [8..10]: full 3x3 bidirectional visibility
    assert np.all(m[8:11, 8:11])
    # Causal isolation: text before img1 CANNOT see img1; img1 CANNOT see img2!
    assert not np.any(m[0:2, 2:5])
    assert not np.any(m[2:5, 8:11])
    # Causal visibility: img2 and final text CAN see img1.
    assert np.all(m[8:11, 2:5])
    assert np.all(m[12, :13])

    # Sliding-window interaction (window=3): intra-image distance >= 3 masked out
    long_img = [1, boi, pad, pad, pad, pad, pad, eoi, 2]
    mask_sw = build_gemma4_bidirectional_vision_mask(
        long_img,
        cache=None,
        cache_offset=0,
        image_token_id=pad,
        window_size=3,
    )
    mx.eval(mask_sw)
    msw = np.asarray(mask_sw)
    # Token 2 (start of image) sees tokens 2, 3, 4 (distance < 3) but NOT token 5 or 6.
    assert bool(msw[2, 4]) is True
    assert bool(msw[2, 5]) is False
    assert bool(msw[6, 2]) is False
    assert bool(msw[6, 4]) is True

    # Non-splitting chunk spans: even when chunk width straddles image runs,
    # no contiguous image span is ever split across two chunks!
    big_prompt = [1] * 25 + [boi] + [pad] * 18 + [eoi] + [2] * 30 + [boi] + [pad] * 20 + [eoi] + [3] * 10
    spans = gemma4_vision_prefill_spans(big_prompt, width=32, image_token_id=pad)
    assert spans[0][0] == 0 and spans[-1][1] == len(big_prompt)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 == s2
        # Never cut between two adjacent image pad tokens.
        assert not (big_prompt[e1 - 1] == pad and big_prompt[s2] == pad)


# ---------------------------------------------------------------------------
# 6. End-to-End Cached Multi-Turn Image Follow-Up Parity & Non-Aliasing (Metal GPU)
# ---------------------------------------------------------------------------


class _ToyGemma4Layer(nn.Module):
    """Minimal causal / bidirectional-vision attention layer using real MLX KVCache."""

    def __init__(self, hidden_size: int, num_heads: int, layer_type: str) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def __call__(self, h, mask, cache, per_layer_input=None, shared_kv=None, offset=None):
        b, t, d = h.shape
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        sdpa_mask = mask
        if isinstance(sdpa_mask, mx.array):
            while sdpa_mask.ndim < 4:
                sdpa_mask = mx.expand_dims(sdpa_mask, axis=0)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / math.sqrt(self.head_dim), mask=sdpa_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, t, d)
        return h + self.o_proj(out), None, None


class _ToyGemma4TextModel(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_kv_shared_layers=0,
            sliding_window=64,
            use_bidirectional_attention="vision",
            image_token_id=120,
            final_logit_softcapping=None,
        )
        self.embed_scale = math.sqrt(hidden_size)
        self.window_size = 64
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            _ToyGemma4Layer(hidden_size, num_heads=4, layer_type="sliding_attention"),
            _ToyGemma4Layer(hidden_size, num_heads=4, layer_type="full_attention"),
        ]
        self.previous_kvs = [0, 1]
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def _make_masks(self, h, cache):
        t = int(h.shape[1])
        masks = []
        for layer, layer_cache in zip(self.layers, cache):
            offset = int(getattr(layer_cache, "offset", 0) or 0) if layer_cache is not None else 0
            q_pos = mx.arange(offset, offset + t, dtype=mx.int32)[:, None]
            k_pos = mx.arange(offset + t, dtype=mx.int32)[None, :]
            m = k_pos <= q_pos
            if layer.layer_type == "sliding_attention":
                m = m & (q_pos < (k_pos + self.window_size))
            masks.append(m)
        return masks


class _ToyGemma4TargetAdapter(Gemma4TargetAdapter):
    """Uses the REAL Gemma4TargetAdapter forward/mask/splice logic on a 32-dim toy model."""

    def _validate_31b_dense(self) -> None:
        return

    def make_cache(self):
        return [KVCache(), KVCache()]

    def logits_from_hidden(self, hidden):
        return self.text_model.lm_head(self.text_model.norm(hidden))


def test_gemma4_vision_cached_followup_parity_and_no_image_aliasing():
    mx.random.seed(42)
    text_model = _ToyGemma4TextModel(vocab_size=128, hidden_size=32)
    mx.eval(text_model.parameters())

    adapter = _ToyGemma4TargetAdapter(text_model)
    runtime = SimpleNamespace(
        model_path="/synthetic/gemma4_vision_pair",
        mtp_enabled=False,
        target=adapter,
        telemetry=SimpleNamespace(record_cache_delta=lambda **kw: None),
        long_context_policy=None,
        make_cache=adapter.make_cache,
        forward_target=lambda inputs, *, cache=None, phase="unknown", compute_logits=True, include_cache_offset=True, vision_splice=None: adapter.forward_with_state(
            inputs,
            cache=cache,
            phase=phase,
            compute_logits=compute_logits,
            include_cache_offset=include_cache_offset,
            vision_splice=vision_splice,
        ),
    )

    pad_id = 120
    boi_id = 119
    eoi_id = 121
    turn1_ids = [1, 2, boi_id, pad_id, pad_id, pad_id, pad_id, eoi_id, 10, 11]
    turn2_ids = turn1_ids + [20, 21, 22]

    rng = np.random.default_rng(7)
    emb_a = mx.array(rng.normal(0.0, 0.5, size=(4, 32)), dtype=mx.float32)
    emb_b = mx.array(rng.normal(0.0, 0.5, size=(4, 32)), dtype=mx.float32)
    digest_a = int(hashlib.sha256(b"image_alpha_pixels").hexdigest()[:16], 16)
    digest_b = int(hashlib.sha256(b"image_beta_pixels").hexdigest()[:16], 16)

    def _make_splice(emb: mx.array, digest: int) -> VisionSplice:
        return VisionSplice(
            embeddings=emb,
            image_pad_token_id=pad_id,
            image_digests=(digest,),
            pad_counts=(4,),
        )

    bank = SessionBank(max_entries=8)

    # Turn 1: Cold prefill with image A and bank prefix under content-keyed IDs.
    splice_t1 = _make_splice(emb_a, digest_a)
    state_t1 = _restore_or_prefill_gemma4_prompt(
        runtime,
        turn1_ids,
        session_bank=bank,
        require_shared_kv=False,
        vision_splice=splice_t1,
    )
    assert state_t1.cache_hit is False
    assert splice_t1.remaining() == 0

    keyed_t1 = vision_bank_key_ids(turn1_ids, splice_t1)
    assert keyed_t1 is not None and keyed_t1 != turn1_ids
    bank.put(
        runtime=runtime,
        token_ids=keyed_t1,
        cache=state_t1.cache,
        logits=state_t1.logits,
        hidden=state_t1.hidden,
        hidden_variant="gemma4_pre_norm",
        mtp_history_policy=GEMMA4_SESSION_STATE_POLICY,
        extra_state={"gemma4_shared_kv_states": {}, "gemma4_kv_offset": state_t1.kv_offset},
    )

    # Turn 2: Follow-up with SAME image A + suffix [20, 21, 22] MUST hit cache
    # and match a completely cold prefill of turn2_ids with image A!
    splice_t2_warm = _make_splice(emb_a, digest_a)
    state_t2_warm = _restore_or_prefill_gemma4_prompt(
        runtime,
        turn2_ids,
        session_bank=bank,
        require_shared_kv=False,
        vision_splice=splice_t2_warm,
    )
    assert state_t2_warm.cache_hit is True
    assert state_t2_warm.cached_tokens == len(turn1_ids)
    assert state_t2_warm.suffix_tokens == 3

    splice_t2_cold = _make_splice(emb_a, digest_a)
    state_t2_cold = _restore_or_prefill_gemma4_prompt(
        runtime,
        turn2_ids,
        session_bank=None,
        require_shared_kv=False,
        vision_splice=splice_t2_cold,
    )
    mx.eval(state_t2_warm.logits, state_t2_cold.logits)
    np.testing.assert_allclose(
        np.asarray(state_t2_warm.logits.astype(mx.float32)),
        np.asarray(state_t2_cold.logits.astype(mx.float32)),
        rtol=1e-3,
        atol=1e-3,
    )

    # Turn 3: DIFFERENT image B with IDENTICAL token IDs MUST NEVER alias image A's KV!
    splice_t3_bank = _make_splice(emb_b, digest_b)
    state_t3_bank = _restore_or_prefill_gemma4_prompt(
        runtime,
        turn2_ids,
        session_bank=bank,
        require_shared_kv=False,
        vision_splice=splice_t3_bank,
    )
    # Any prefix reuse MUST stop strictly before the image pad run (index <= 3).
    assert state_t3_bank.cached_tokens <= 3

    splice_t3_cold = _make_splice(emb_b, digest_b)
    state_t3_cold = _restore_or_prefill_gemma4_prompt(
        runtime,
        turn2_ids,
        session_bank=None,
        require_shared_kv=False,
        vision_splice=splice_t3_cold,
    )
    mx.eval(state_t3_bank.logits, state_t3_cold.logits)
    logits_b_bank = np.asarray(state_t3_bank.logits.astype(mx.float32))
    logits_b_cold = np.asarray(state_t3_cold.logits.astype(mx.float32))
    logits_a_cold = np.asarray(state_t2_cold.logits.astype(mx.float32))
    np.testing.assert_allclose(logits_b_bank, logits_b_cold, rtol=1e-3, atol=1e-3)
    # Confirm image B logits genuinely differ from image A logits!
    assert float(np.max(np.abs(logits_b_bank - logits_a_cold))) > 1e-3


# ---------------------------------------------------------------------------
# 7. Aspect-Ratio Grid Parity, FP32 Standardization, Real mlx_lm Layers,
#    Sliding-Only Bidirectional Masking & Paired Assistant Vision Generation
# ---------------------------------------------------------------------------


def test_gemma4_vision_grid_matches_aspect_ratio_preserving_budget():
    from transformers.models.gemma4.image_processing_pil_gemma4 import (
        Gemma4ImageProcessorPil,
        get_aspect_ratio_preserving_size,
    )
    from mtplx.vision.gemma4_vision_tower import preprocess_gemma4_image

    cases = [
        (1024, 1024),
        (512, 512),
        (224, 224),
        (768, 768),
        (100, 100),
        (1, 1),
        (1080, 1920),
        (1920, 1080),
        (1200, 1600),
        (1080, 2560),
        (1000, 200),
        (200, 1000),
        (13, 17),
        (5000, 10),
        (10, 5000),
        (480, 640),
    ]
    for h, w in cases:
        want_h, want_w = get_aspect_ratio_preserving_size(
            height=h,
            width=w,
            patch_size=16,
            max_patches=280 * 9,
            pooling_kernel_size=3,
        )
        got_h, got_w, grid_h, grid_w = compute_gemma4_image_grid(
            h, w, patch_size=16, pooling_kernel_size=3, max_soft_tokens=280
        )
        assert (got_h, got_w) == (want_h, want_w), (h, w, (got_h, got_w), (want_h, want_w))
        assert grid_h == got_h // 16 and grid_w == got_w // 16
        assert (grid_h // 3) * (grid_w // 3) <= 280

    # Square images stay square (16x16 = 256 soft tokens, not stretched 16x17).
    assert compute_gemma4_image_grid(1024, 1024) == (768, 768, 48, 48)

    # Pixel-for-pixel preprocessing parity against PIL Gemma 4 processor.
    proc_cfg = {
        "do_convert_rgb": True,
        "do_normalize": False,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "max_soft_tokens": 280,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "resample": 3,
        "rescale_factor": 1.0 / 255.0,
    }
    ref_proc = Gemma4ImageProcessorPil(**proc_cfg)
    rng = np.random.default_rng(20261214)
    for size in ((1024, 1024), (640, 480), (1920, 1080)):
        img = Image.fromarray(rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8))
        ref_out = ref_proc.preprocess(img, return_tensors="np")
        valid = ref_out["image_position_ids"][0, :, 0] >= 0
        ref_patches = ref_out["pixel_values"][0, valid]
        ref_positions = ref_out["image_position_ids"][0, valid]
        ref_soft = int(ref_out["num_soft_tokens_per_image"][0])

        got_patches, got_positions, _grid, got_soft = preprocess_gemma4_image(img, proc_cfg)
        mx.eval(got_patches, got_positions)
        assert got_soft == ref_soft
        assert np.array_equal(np.asarray(got_positions)[0], ref_positions)
        np.testing.assert_allclose(np.asarray(got_patches)[0], ref_patches, rtol=0.0, atol=1e-5)


def test_gemma4_vision_standardization_stays_fp32_without_cancellation_or_fp16_overflow():
    from mtplx.vision.gemma4_vision_tower import Gemma4VisionBackbone

    dim = 16
    root_dim = math.sqrt(float(dim))  # 4.0
    cfg = Gemma4VisionConfig(
        hidden_size=dim,
        intermediate_size=32,
        num_hidden_layers=0,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=4,
        pooling_kernel_size=2,
        position_embedding_size=16,
        standardize=True,
        use_clipped_linears=False,
        text_hidden_size=16,
    )

    # Case 1 (BF16 cancellation): std_bias = -53,760 (real 31B minimum; BF16 ULP = 256).
    # Choose hidden rows whose spatial mean * sqrt(16) = -53,760 + 50 = -53,710.
    # Premature BF16 cast after * sqrt(dim) rounds -53,710 -> -53,760 and wipes the
    # +50 signal to 0.0; staying in fp32 preserves +50 * 0.002 = +0.10.
    backbone_bf16 = Gemma4VisionBackbone(cfg)
    backbone_bf16.std_bias = mx.full((dim,), -53760.0, dtype=mx.bfloat16)
    backbone_bf16.std_scale = mx.full((dim,), 0.002, dtype=mx.bfloat16)
    # Four pooled patches averaging to -53710 / 4 = -13427.5: use [-13440, -13440, -13440, -13376]
    # (exact BF16 values whose exact fp32 mean is -13424.0, * 4 = -53696.0 -> delta = +64.0).
    # In BF16, -53696.0 rounds to -53760.0 (half-to-even at ULP=256), wiping +64.0 to 0.0!
    patch_vals = np.array([-13440.0, -13440.0, -13440.0, -13376.0], dtype=np.float32)
    hidden_bf16 = mx.array(np.repeat(patch_vals[:, None], dim, axis=1)[None, :, :], dtype=mx.bfloat16)
    backbone_bf16.patch_embedder = lambda patches, positions: hidden_bf16
    backbone_bf16.encoder = lambda x, positions: x
    out_bf16 = backbone_bf16(mx.zeros((1, 4, 48)), mx.zeros((1, 4, 2), dtype=mx.int32), grid_h=2, grid_w=2)
    mx.eval(out_bf16)
    assert out_bf16.dtype == mx.bfloat16
    got_bf16 = float(np.asarray(out_bf16.astype(mx.float32))[0, 0, 0])
    # Exact fp32 value: (-53696.0 - (-53760.0)) * 0.002 = +0.128 (BF16 nearest = 0.12793).
    assert abs(got_bf16 - 0.128) < 2e-3, f"expected ~0.128, got {got_bf16} (premature bf16 cancellation)"

    # Case 2 (FP16 overflow): pooled * sqrt(dim) = 70,000 > FP16 max (65,504),
    # std_bias = 65,504 (max finite fp16), leaving finite ~9.0 when kept in fp32.
    backbone_fp16 = Gemma4VisionBackbone(cfg)
    backbone_fp16.std_bias = mx.full((dim,), 65504.0, dtype=mx.float16)
    backbone_fp16.std_scale = mx.full((dim,), 0.002, dtype=mx.float16)
    hidden_fp16 = mx.full((1, 4, dim), 17500.0, dtype=mx.float16)  # 17500 * 4 = 70000 > fp16 max
    backbone_fp16.patch_embedder = lambda patches, positions: hidden_fp16
    backbone_fp16.encoder = lambda x, positions: x
    out_fp16 = backbone_fp16(mx.zeros((1, 4, 48)), mx.zeros((1, 4, 2), dtype=mx.int32), grid_h=2, grid_w=2)
    mx.eval(out_fp16)
    assert out_fp16.dtype == mx.float16
    got_fp16 = np.asarray(out_fp16.astype(mx.float32))
    assert np.all(np.isfinite(got_fp16))
    np.testing.assert_allclose(got_fp16, (70000.0 - 65504.0) * 0.002, rtol=1e-2, atol=1e-2)


def _real_mlx_gemma4_config(
    *,
    layer_types: tuple[str, ...] = (
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ),
    window: int = 8,
    hidden: int = 64,
    vocab: int = 128,
    use_bidirectional_attention: str | None = "vision",
    image_token_id: int = 120,
) -> dict:
    return {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "vocab_size": vocab,
        "boi_token_id": 119,
        "image_token_id": image_token_id,
        "eoi_token_id": 121,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": hidden,
            "num_hidden_layers": len(layer_types),
            "intermediate_size": 2 * hidden,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "global_head_dim": 64,
            "num_global_key_value_heads": 2,
            "attention_k_eq_v": True,
            "sliding_window": window,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "vocab_size": vocab,
            "max_position_embeddings": 8192,
            "final_logit_softcapping": 30.0,
            "layer_types": list(layer_types),
            "tie_word_embeddings": True,
            "use_bidirectional_attention": use_bidirectional_attention,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
        },
    }


def test_gemma4_real_mlx_lm_target_preserves_bidir_config_and_sliding_only_masks(monkeypatch):
    from mlx_lm.models import gemma4 as mlx_gemma4
    from mtplx.backends.gemma4_assistant import Gemma4TensorOffsetRotatingKVCache

    monkeypatch.setattr(Gemma4TargetAdapter, "_validate_31b_dense", lambda self: None)

    raw_cfg = _real_mlx_gemma4_config(use_bidirectional_attention="vision", window=8)
    mx.random.seed(11)
    model = mlx_gemma4.Model(mlx_gemma4.ModelArgs.from_dict(raw_cfg))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())

    # Confirm real mlx_lm ModelArgs drops use_bidirectional_attention on text_model.config
    # while preserving it in target_model.args.text_config.
    assert not hasattr(model.language_model.model.config, "use_bidirectional_attention")
    assert model.args.text_config.get("use_bidirectional_attention") == "vision"

    # Adapter recovers use_bidirectional_attention="vision" both with and without target_config.
    adapter_from_args = Gemma4TargetAdapter(model)
    assert adapter_from_args._use_vision_bidirectional_attention() is True
    adapter_from_cfg = Gemma4TargetAdapter(model, target_config=raw_cfg)
    assert adapter_from_cfg._use_vision_bidirectional_attention() is True

    # Model with use_bidirectional_attention=None keeps bidirectional vision masking OFF.
    off_cfg = _real_mlx_gemma4_config(use_bidirectional_attention=None, window=8)
    off_model = mlx_gemma4.Model(mlx_gemma4.ModelArgs.from_dict(off_cfg))
    assert Gemma4TargetAdapter(off_model)._use_vision_bidirectional_attention() is False

    pad = 120
    prompt = [1, 119, pad, pad, pad, 121, 2, 119, pad, pad, 121, 3]
    inputs = mx.array([prompt], dtype=mx.int32)
    h = mx.zeros((1, len(prompt), 64), dtype=mx.float32)
    splice = VisionSplice(
        image_pad_token_id=pad,
        embeddings=mx.zeros((5, 64), dtype=mx.float32),
        image_digests=(111, 222),
        pad_counts=(3, 2),
    )

    # Check sliding-only vision masking vs causal-only full_attention at cold & warm offsets.
    cache = adapter_from_args.make_cache()
    masks_cold = adapter_from_args._make_vision_aware_masks(inputs, h, cache, vision_splice=splice)
    for layer, mask in zip(model.layers, masks_cold):
        if layer.layer_type == "full_attention":
            # Global layers stay strictly causal (native "causal" string, no dense array).
            assert mask == "causal"
        else:
            assert isinstance(mask, mx.array)
            mx.eval(mask)
            m = np.asarray(mask)
            assert m.shape == (len(prompt), len(prompt))
            assert np.all(m[2:5, 2:5])
            assert np.all(m[8:10, 8:10])
            assert not np.any(m[0:2, 2:5])
            assert not np.any(m[2:5, 8:10])

    # Advance cache past sliding_window (offset=10 > window=8) and check warm vision mask alignment.
    warm_prefix = mx.array([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=mx.int32)
    adapter_from_args.forward_with_state(warm_prefix, cache=cache, phase="prefill", compute_logits=False)
    masks_warm = adapter_from_args._make_vision_aware_masks(inputs, h, cache, vision_splice=splice)
    for layer, mask in zip(model.layers, masks_warm):
        if layer.layer_type == "full_attention":
            assert mask == "causal"
        else:
            assert isinstance(mask, mx.array)
            mx.eval(mask)
            m = np.asarray(mask)
            # Sliding cache keeps window - 1 = 7 cached rows + 12 new rows = 19 keys.
            assert m.shape == (len(prompt), 7 + len(prompt))
            # Bidirectional overlay aligns to trailing new keys [7 : 19].
            assert np.all(m[2:5, 7 + 2 : 7 + 5])
            assert np.all(m[8:10, 7 + 8 : 7 + 10])
            assert not np.any(m[2:5, 7 + 8 : 7 + 10])

    # Pre-allocated fixed-capacity cache places bidirectional block at [offset : offset + n].
    fixed_cache = Gemma4TensorOffsetRotatingKVCache(
        mx.zeros((1, 2, 32, 32), dtype=mx.float32),
        mx.zeros((1, 2, 32, 32), dtype=mx.float32),
        offset=5,
        max_size=32,
    )
    fixed_mask = build_gemma4_bidirectional_vision_mask(
        [1, 119, pad, pad, pad, 121],
        cache=fixed_cache,
        cache_offset=5,
        image_token_id=pad,
        window_size=16,
    )
    mx.eval(fixed_mask)
    fm = np.asarray(fixed_mask)
    assert fm.shape == (6, 32)
    assert np.all(fm[2:5, 5 + 2 : 5 + 5])
    assert not np.any(fm[:, 5 + 6 :])

    # Numerical proof on real mlx_lm layers: sliding_attention sees future tokens inside the
    # same image block, while full_attention has zero future leakage (strictly causal).
    seq = [1, 119, pad, pad, pad, 121, 2]
    seq_arr = mx.array([seq], dtype=mx.int32)
    rng = np.random.default_rng(99)
    emb_base = rng.normal(0.0, 0.4, size=(3, 64)).astype(np.float32)
    emb_mut = emb_base.copy()
    emb_mut[2] += 3.0  # Perturb ONLY the last image token (index 4).

    for layer_kind, expect_future_leak in (("sliding_attention", True), ("full_attention", False)):
        one_cfg = _real_mlx_gemma4_config(layer_types=(layer_kind,), window=8)
        mx.random.seed(17)
        one_model = mlx_gemma4.Model(mlx_gemma4.ModelArgs.from_dict(one_cfg))
        one_model.set_dtype(mx.float32)
        mx.eval(one_model.parameters())
        one_adapter = Gemma4TargetAdapter(one_model)

        out1 = one_adapter.forward_with_state(
            seq_arr,
            cache=one_adapter.make_cache(),
            phase="prefill",
            compute_logits=False,
            vision_splice=VisionSplice(image_pad_token_id=pad, embeddings=mx.array(emb_base)),
        )
        out2 = one_adapter.forward_with_state(
            seq_arr,
            cache=one_adapter.make_cache(),
            phase="prefill",
            compute_logits=False,
            vision_splice=VisionSplice(image_pad_token_id=pad, embeddings=mx.array(emb_mut)),
        )
        mx.eval(out1.hidden, out2.hidden)
        h1 = np.asarray(out1.hidden)
        h2 = np.asarray(out2.hidden)
        first_img_diff = float(np.max(np.abs(h1[0, 2] - h2[0, 2])))
        if expect_future_leak:
            assert first_img_diff > 1e-4, f"sliding layer did not attend bidirectionally: {first_img_diff}"
        else:
            assert first_img_diff == 0.0, f"full_attention layer leaked future image token: {first_img_diff}"


def test_gemma4_vision_prefill_spans_never_splits_images_or_emits_single_row_chunks():
    pad = GEMMA4_DEFAULT_IMAGE_TOKEN_ID
    boi = GEMMA4_DEFAULT_BOI_TOKEN_ID
    eoi = GEMMA4_DEFAULT_EOI_TOKEN_ID

    prompts_and_widths = [
        # Length width + 1 with early image (would leave a 1-token tail without guard).
        ([1, boi] + [pad] * 6 + [eoi] + [2] * 24, 32),
        # Image starting at cursor + 1 (boi at cursor=32, pad at 33).
        ([1] * 32 + [boi] + [pad] * 10 + [eoi] + [2] * 10, 32),
        # Image ending at n - 1 with single trailing eoi.
        ([1] * 10 + [boi] + [pad] * 21 + [eoi], 32),
        # Single giant image wider than chunk width + 1 trailing eoi.
        ([1] * 4 + [boi] + [pad] * 50 + [eoi], 16),
        # Multiple images straddling boundaries.
        ([1] * 25 + [boi] + [pad] * 18 + [eoi] + [2] * 30 + [boi] + [pad] * 20 + [eoi] + [3], 32),
    ]
    for prompt, width in prompts_and_widths:
        spans = gemma4_vision_prefill_spans(prompt, width, image_token_id=pad)
        assert spans[0][0] == 0 and spans[-1][1] == len(prompt)
        for s, e in spans:
            assert (e - s) >= 2, f"1-row chunk emitted: {(s, e)} in {spans}"
        for (_s1, e1), (s2, _e2) in zip(spans, spans[1:]):
            assert e1 == s2
            assert not (prompt[e1 - 1] == pad and prompt[s2] == pad)


def test_gemma4_paired_assistant_vision_generation_parity_chunked_and_warm_cache(monkeypatch):
    from mlx_lm.models import gemma4 as mlx_gemma4
    from mtplx.backends import gemma4_assistant as g4
    from mtplx.sampling import SamplerConfig

    monkeypatch.setattr(g4.Gemma4TargetAdapter, "_validate_31b_dense", lambda self: None)
    monkeypatch.setattr(g4.Gemma4AssistantArgs, "validate_31b_dense", lambda self: None)

    window = 16
    raw_cfg = _real_mlx_gemma4_config(window=window, hidden=64, vocab=128, use_bidirectional_attention="vision")
    mx.random.seed(23)
    target_model = mlx_gemma4.Model(mlx_gemma4.ModelArgs.from_dict(raw_cfg))
    target_model.set_dtype(mx.float32)

    draft_cls, draft_args_cls = g4._assistant_model_classes({})
    draft_text_cfg = dict(raw_cfg["text_config"])
    draft_text_cfg.update(
        {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 4,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        }
    )
    drafter = draft_cls(
        draft_args_cls(backbone_hidden_size=64, text_config=draft_text_cfg)
    )
    drafter.set_dtype(mx.float32)
    mx.eval(target_model.parameters(), drafter.parameters())

    class _Tok:
        eos_token_id = 1
        pad_token_id = 0

        def decode(self, ids, **_kw):
            return " ".join(str(int(t)) for t in ids)

    runtime = Gemma4AssistantRuntime(
        target_model=target_model,
        tokenizer=_Tok(),
        assistant_model=drafter,
        config=g4.Gemma4AssistantRuntimeConfig(
            target_model_path=Path("synthetic-gemma4/target"),
            assistant_model_path=Path("synthetic-gemma4/assistant"),
            draft_block_size=4,
        ),
        target_config=raw_cfg,
    )
    assert runtime.target._use_vision_bidirectional_attention() is True

    pad = 120
    boi = 119
    eoi = 121
    turn1 = [2, 5, 6, 7, 8, boi, pad, pad, pad, pad, eoi, 9, 10, 11, 12, 13, 14]
    turn2 = turn1 + [20, 21, 22, 23]
    rng = np.random.default_rng(77)
    emb_a = mx.array(rng.normal(0.0, 0.5, size=(4, 64)), dtype=mx.float32)
    emb_b = mx.array(rng.normal(0.0, 0.5, size=(4, 64)), dtype=mx.float32)
    digest_a = int(hashlib.sha256(b"paired_img_a").hexdigest()[:16], 16)
    digest_b = int(hashlib.sha256(b"paired_img_b").hexdigest()[:16], 16)

    def _splice(emb: mx.array, digest: int) -> VisionSplice:
        return VisionSplice(
            embeddings=emb,
            image_pad_token_id=pad,
            image_digests=(digest,),
            pad_counts=(4,),
        )

    greedy = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)

    # 1. Paired MTP vs target-only AR greedy parity (whole prompt AND chunked across image).
    monkeypatch.setenv("MTPLX_GEMMA4_PREFILL_CHUNK_TOKENS", "whole")
    ar_whole = g4.generate_gemma4_ar(
        runtime, turn1, max_tokens=10, sampler=greedy, seed=0, vision_splice=_splice(emb_a, digest_a)
    )
    mtp_whole = g4.generate_gemma4_assistant(
        runtime,
        turn1,
        max_tokens=10,
        sampler=greedy,
        seed=0,
        capture_final_state=True,
        vision_splice=_splice(emb_a, digest_a),
    )
    assert mtp_whole.tokens == ar_whole.tokens
    assert mtp_whole.stats.mode == "mtpk"

    # Chunk width = 8 forces multiple chunks around the 4-token image block!
    monkeypatch.setenv("MTPLX_GEMMA4_PREFILL_CHUNK_TOKENS", "8")
    mtp_chunked = g4.generate_gemma4_assistant(
        runtime, turn1, max_tokens=10, sampler=greedy, seed=0, vision_splice=_splice(emb_a, digest_a)
    )
    assert mtp_chunked.tokens == ar_whole.tokens

    # 2. Warm SessionBank follow-up parity (same image hits cache; different image does not alias).
    monkeypatch.setenv("MTPLX_GEMMA4_PREFILL_CHUNK_TOKENS", "whole")
    bank = SessionBank(max_entries=8)
    keyed_t1 = vision_bank_key_ids(turn1, _splice(emb_a, digest_a))
    assert keyed_t1 is not None
    assert mtp_whole.final_state is not None
    bank.put(
        runtime=runtime,
        token_ids=keyed_t1,
        cache=mtp_whole.final_state.prompt_boundary_cache,
        logits=mtp_whole.final_state.prompt_boundary_logits,
        hidden=mtp_whole.final_state.prompt_boundary_hidden,
        hidden_variant="gemma4_pre_norm",
        mtp_history_policy=GEMMA4_SESSION_STATE_POLICY,
        extra_state=mtp_whole.final_state.prompt_boundary_extra_state,
    )

    mtp_t2_warm = g4.generate_gemma4_assistant(
        runtime,
        turn2,
        max_tokens=8,
        sampler=greedy,
        seed=0,
        session_bank=bank,
        vision_splice=_splice(emb_a, digest_a),
    )
    mtp_t2_cold = g4.generate_gemma4_assistant(
        runtime,
        turn2,
        max_tokens=8,
        sampler=greedy,
        seed=0,
        session_bank=None,
        vision_splice=_splice(emb_a, digest_a),
    )
    assert mtp_t2_warm.stats.session_cache_hit is True
    assert mtp_t2_warm.tokens == mtp_t2_cold.tokens

    mtp_t2_b_bank = g4.generate_gemma4_assistant(
        runtime,
        turn2,
        max_tokens=8,
        sampler=greedy,
        seed=0,
        session_bank=bank,
        vision_splice=_splice(emb_b, digest_b),
    )
    mtp_t2_b_cold = g4.generate_gemma4_assistant(
        runtime,
        turn2,
        max_tokens=8,
        sampler=greedy,
        seed=0,
        session_bank=None,
        vision_splice=_splice(emb_b, digest_b),
    )
    assert mtp_t2_b_bank.stats.cached_tokens <= 6
    assert mtp_t2_b_bank.tokens == mtp_t2_b_cold.tokens

    # 3. Compiled verify (mx.compile) must succeed after vision prefill when
    #    use_bidirectional_attention="vision" (no tracer .item() sync when vision_splice=None).
    prefill_cache = [
        KVCache() if layer.layer_type == "full_attention" else g4.Gemma4TensorOffsetRotatingKVCache(
            mx.zeros((1, 2, 32, 32), dtype=mx.float32),
            mx.zeros((1, 2, 32, 32), dtype=mx.float32),
            offset=0,
            max_size=32,
        )
        for layer in target_model.layers
    ]
    runtime.forward_target(
        mx.array([turn1[:12]], dtype=mx.int32),
        cache=prefill_cache,
        phase="prefill",
        compute_logits=False,
        vision_splice=_splice(emb_a, digest_a),
    )
    runtime.prepare_compiled_verify(prefill_cache, reserve_tokens=8)
    monkeypatch.setenv("MTPLX_GEMMA4_COMPILE_VERIFY", "1")
    verified = runtime.verify_block(
        primary_token_id=9,
        draft_token_ids=(10, 11, 12),
        cache=prefill_cache,
        compute_logits=True,
    )
    assert verified.output.logits is not None
    assert runtime.compile_stats["compiled_calls"] >= 1
    assert not runtime.compile_stats["compile_errors"]


def test_gemma4_backend_health_does_not_mark_multimodal_generation_unsupported():
    from mtplx.backends.gemma4_assistant import Gemma4AssistantBackend

    health = Gemma4AssistantBackend().health()
    unsupported = list(health.get("unsupported") or ())
    assert "multimodal generation" not in unsupported
    assert "audio/video generation" in unsupported
