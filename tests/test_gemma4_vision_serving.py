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
