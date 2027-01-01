"""Comprehensive MongrelKV v1/v2 (.mkkv, MHSP, CHSP) test suite for MTPLX.

Runs on Linux x86_64 with real ``mlx-cpu`` + canonical ``mongrelkv`` /
``mongrelkv-mlx`` packages as well as macOS Apple Silicon. Zero hardcoded local
repository paths.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

# On non-macOS test hosts, mtplx.route_tape imports /usr/lib/libSystem.B.dylib
# at module load time for mach_continuous_time(). Shim only that Darwin dylib
# call on Linux so real mtplx.generation / mtplx.server.openai modules execute
# cleanly without modifying unrelated upstream files.
if sys.platform != "darwin":
    _ORIG_CDLL = ctypes.CDLL

    class _LinuxClockShim:
        def mach_timebase_info(self, tb_ptr: Any) -> int:
            tb = tb_ptr._obj
            tb.numer = 1
            tb.denom = 1
            return 0

        @property
        def mach_continuous_time(self) -> Any:
            return _LinuxMonotonicFn()

    class _LinuxMonotonicFn:
        restype: Any = None

        def __call__(self) -> int:
            return time.monotonic_ns()

    def _shimmed_cdll(name: Any, *args: Any, **kwargs: Any) -> Any:
        if name == "/usr/lib/libSystem.B.dylib":
            return _LinuxClockShim()
        return _ORIG_CDLL(name, *args, **kwargs)

    ctypes.CDLL = _shimmed_cdll  # type: ignore[misc]

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
mk = pytest.importorskip("mongrelkv")
TestClient = pytest.importorskip("fastapi.testclient").TestClient
mlx_cache = pytest.importorskip("mlx_lm.models.cache")
KVCache = mlx_cache.KVCache
RotatingKVCache = mlx_cache.RotatingKVCache

from mtplx import cli as mtplx_cli
from mtplx.backends.gemma4_assistant import (
    Gemma4TargetOutput,
    generate_gemma4_ar,
)
from mtplx.generation import SamplerConfig, generate_ar
from mtplx.mongrelkv import (
    MONGRELKV_AVAILABLE,
    MongrelKVCompatibilityError,
    MongrelKVSecurityError,
    MongrelKVServerPolicy,
    MongrelKVValidationError,
    _load_mongrelkv_mlx_hydrate,
    enforce_mongrel_kv_thinking_disabled,
    escape_mtplx_cache_salt,
    extract_mongrel_kv_request_params,
    hydrate_mtplx_prompt_cache,
    load_hmac_key_file,
    prepare_route_mongrel_kv,
)
from mtplx.server import openai as oa
from mtplx.server import responses as responses_api

# ---------------------------------------------------------------------------
# Helpers & Synthetic Real-MLX Models
# ---------------------------------------------------------------------------

def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_conformance_dir() -> Path | None:
    env_dir = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env_dir:
        p = Path(env_dir)
        if (p / "vectors.json").is_file():
            return p
    repo_root = Path(__file__).resolve().parents[1]
    for cand in (
        repo_root / "third_party" / "mongrelkv" / "conformance",
        repo_root.parent / "mongrelkv" / "conformance",
    ):
        if (cand / "vectors.json").is_file():
            return cand
    return None


def _build_mkkv_page_bytes(
    *,
    version: int = 2,
    scope: int = 4,  # fa_5_11_17_23 (global-only)
    n_tokens: int = 8,
    n_kv_heads: int = 1,
    head_dim: int = 64,
    quant: str = "int4_g32",
    seed: int = 7,
) -> bytes:
    rng = np.random.default_rng(seed)
    scope_name = mk.WIRE_ID_TO_SCOPE[scope]
    layer_ids = mk.SCOPE_LAYERS[scope_name]
    layers: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    per_layer_quant: dict[int, str] = {}
    for lid in layer_ids:
        k = rng.normal(0.0, 0.25, size=(n_tokens, n_kv_heads, head_dim)).astype(np.float32)
        v = rng.normal(0.0, 0.25, size=(n_tokens, n_kv_heads, head_dim)).astype(np.float32)
        layers[lid] = (k, v)
        per_layer_quant[lid] = "int8_g32" if lid == 23 else quant
    if version == 1:
        return mk.encode_mkkv_v1(
            scope=scope_name,
            quant=quant,
            n_tokens=n_tokens,
            layers_kv=layers,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=False,
        )
    return mk.encode_mkkv_v2(
        scope=scope_name,
        n_tokens=n_tokens,
        layers_kv=layers,
        layer_quants=per_layer_quant,
        n_kv_heads=n_kv_heads,
        strict_bolt_geometry=False,
    )


def _write_signed_bundle(
    root: Path,
    stem: str,
    page_bytes: bytes,
    *,
    ext: str = ".mkkv",
    hmac_key: bytes = b"mtplx-test-hmac-secret",
    system_prompt: str | None = "You are a helpful assistant.",
    system_prompt_sha256: str | None = None,
    vo_basis_sha256: str | None = None,
    captured_token_origin: int | None = None,
    enable_thinking: bool = False,
    include_raw: bool = True,
    extra_manifest: dict[str, Any] | None = None,
) -> Path:
    page_path = root / f"{stem}{ext}"
    raw_path = root / f"{stem}.raw"
    manifest_path = root / f"{stem}.manifest.json"
    raw_bytes = f"raw-source-for-{stem}".encode()

    page_path.write_bytes(page_bytes)
    if include_raw:
        raw_path.write_bytes(raw_bytes)

    content_hash = _sha256_hex(raw_bytes)
    combined_checksum = mk.compute_combined_page_checksum(raw_bytes, page_bytes)
    quant_label = "mixed_v2"
    dtype_label = "mixed_v2"
    layer_set = [5, 11, 17, 23]
    shape = [4, 8, 1]
    if ext == ".mkkv":
        parsed = mk.parse_mkkv(page_bytes, strict_bolt_geometry=False)
        layer_set = [int(layer.layer_id) for layer in parsed.layers]
        shape = [len(parsed.layers), int(parsed.n_tokens), int(parsed.n_kv_heads)]
        if parsed.is_mixed_v2:
            quant_label = "mixed_v2"
            dtype_label = "mixed_v2"
        else:
            quant_label = str(parsed.page_quant.name).lower()
            dtype_label = {
                "bf16": "bf16",
                "int8_g32": "int8",
                "int4_g32": "int4",
            }[quant_label]
    manifest: dict[str, Any] = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 0,
        "valid_to_ts": 0,
        "content_hash": content_hash,
        "source_byte_ranges": [[0, len(raw_bytes)]],
        "tokenizer_fingerprint": "0" * 64,
        "token_ids": [1, 2, 3],
        "byte_token_map": [[0, 0]],
        "embedder_fingerprint": "0" * 64,
        "representation_kind": "mongrel_kv" if ext == ".mkkv" else ext.lstrip("."),
        "model_fingerprint": "0" * 64,
        "adapter_fingerprint": None,
        "layer_set": layer_set,
        "shape": shape,
        "dtype": dtype_label,
        "quantization": quant_label,
        "position_contract": "prefix_0",
        "payload_reference": page_path.name,
        "checksum": combined_checksum,
        "enable_thinking": enable_thinking,
    }
    if system_prompt_sha256 is not None:
        manifest["system_prompt_sha256"] = system_prompt_sha256
    elif system_prompt is not None:
        manifest["system_prompt_sha256"] = _sha256_hex(system_prompt.encode("utf-8"))
    if vo_basis_sha256 is not None:
        manifest["base_fingerprint"] = {
            "schema": mk.BASE_FINGERPRINT_SCHEMA_V1,
            "vo_basis_sha256": vo_basis_sha256,
            "is_oscar_rv_folded": False,
        }
    if captured_token_origin is not None:
        manifest["captured_token_origin"] = int(captured_token_origin)
    if extra_manifest:
        manifest.update(extra_manifest)

    if hmac_key:
        manifest["manifest_hmac_hex"] = mk.sign_manifest_hmac(manifest, hmac_key)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return page_path


class _MiniGlobalSwaLayer(nn.Module):
    """Minimal real-MLX attention layer supporting both global KVCache and local SWA."""

    def __init__(
        self,
        *,
        hidden_size: int,
        head_dim: int,
        is_sliding: bool,
        rope_dim: int,
        rope_base: float,
        rope_scale: float = 1.0,
    ):
        super().__init__()
        self.is_sliding = is_sliding
        self.head_dim = head_dim
        self.self_attn = SimpleNamespace(
            n_heads=1,
            n_kv_heads=1,
            head_dim=head_dim,
            is_sliding=is_sliding,
            rope=nn.RoPE(rope_dim, traditional=False, base=rope_base, scale=rope_scale),
        )
        self.q_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.o_proj = nn.Linear(head_dim, hidden_size, bias=False)

    def __call__(self, x: mx.array, cache: Any) -> mx.array:
        b, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(b, seq_len, 1, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, seq_len, 1, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, seq_len, 1, self.head_dim).transpose(0, 2, 1, 3)
        q = self.self_attn.rope(q, offset=cache.offset)
        k = self.self_attn.rope(k, offset=cache.offset)
        k, v = cache.update_and_fetch(k, v)
        scale = float(self.head_dim) ** -0.5
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        if seq_len > 1:
            total_k = k.shape[2]
            past = total_k - seq_len
            q_pos = mx.arange(past, total_k)[:, None]
            k_pos = mx.arange(total_k)[None, :]
            mask = mx.where(k_pos <= q_pos, 0.0, -1e9).astype(scores.dtype)
            scores = scores + mask
        probs = mx.softmax(scores, axis=-1)
        out = (probs @ v).transpose(0, 2, 1, 3).reshape(b, seq_len, self.head_dim)
        return x + self.o_proj(out)


class _MiniGemma4Model(nn.Module):
    """Real MLX 24-layer Gemma4-layout model: global [5, 11, 17, 23] + 20 SWA layers."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden_size: int = 32,
        head_dim: int = 64,
        sliding_window: int = 6,
        rope_base: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
    ):
        super().__init__()
        global_ids = {5, 11, 17, 23}
        layer_types = [
            "full_attention" if i in global_ids else "sliding_attention"
            for i in range(24)
        ]
        self.args = SimpleNamespace(
            model_type="gemma4_text",
            num_hidden_layers=24,
            hidden_size=hidden_size,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=head_dim,
            global_head_dim=head_dim,
            sliding_window=sliding_window,
            layer_types=layer_types,
            rope_theta=rope_base,
            partial_rotary_factor=0.5,
            rope_scaling=rope_scaling,
            rope_parameters=rope_parameters,
            vocab_size=vocab_size,
        )
        self.config = self.args
        scale = 1.0
        if isinstance(rope_scaling, dict) and rope_scaling.get("type") == "linear":
            scale = 1.0 / float(rope_scaling["factor"])
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            _MiniGlobalSwaLayer(
                hidden_size=hidden_size,
                head_dim=head_dim,
                is_sliding=(i not in global_ids),
                rope_dim=head_dim // 2,
                rope_base=rope_base,
                rope_scale=scale,
            )
            for i in range(24)
        ]
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def make_cache(self) -> list[Any]:
        return [
            RotatingKVCache(max_size=int(self.args.sliding_window), keep=0)
            if layer.is_sliding
            else KVCache()
            for layer in self.layers
        ]

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None, **_kw: Any) -> mx.array:
        if cache is None:
            cache = self.make_cache()
        h = self.embed(inputs)
        for layer, c in zip(self.layers, cache):
            h = layer(h, c)
        return self.lm_head(h)


class _MiniQwen4HybridModel(nn.Module):
    """Real MLX Qwen4-like hybrid model matching official MHSP fixture geometry."""

    def __init__(
        self,
        *,
        n_layers: int = 2,
        n_kv_heads: int = 2,
        head_dim: int = 64,
        hidden: int = 32,
        vocab_size: int = 1024,
    ):
        super().__init__()
        self.args = SimpleNamespace(
            model_type="qwen4_exp",
            num_hidden_layers=n_layers,
            hidden_size=hidden,
            num_key_value_heads=n_kv_heads,
            head_dim=head_dim,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            vocab_size=vocab_size,
        )
        self.config = self.args
        self.embed = nn.Embedding(vocab_size, hidden)
        # Layer 0 = QSA (KVCache), Layer 1 = GDN (ArraysCache) — matching official MHSP fixtures.
        self.layers = [
            SimpleNamespace(
                is_linear=False,
                self_attn=SimpleNamespace(n_kv_heads=n_kv_heads, head_dim=head_dim),
            ),
            SimpleNamespace(
                is_linear=True,
                linear_attn=SimpleNamespace(
                    n_k=2, n_v=4, dk=16, dv=16, conv_kernel_size=4
                ),
            ),
        ]
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def make_cache(self) -> list[Any]:
        return [KVCache(), mlx_cache.ArraysCache(size=2)]

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None, **_kw: Any) -> mx.array:
        if cache is None:
            cache = self.make_cache()
        h = self.embed(inputs)
        b, seq_len, _ = h.shape
        k = mx.zeros((b, self.args.num_key_value_heads, seq_len, self.args.head_dim), dtype=mx.float32)
        v = mx.ones((b, self.args.num_key_value_heads, seq_len, self.args.head_dim), dtype=mx.float32)
        k_all, v_all = cache[0].update_and_fetch(k, v)
        h = h + mx.mean(k_all.astype(mx.float32)) + mx.mean(v_all.astype(mx.float32))
        if cache[1][1] is not None:
            gdn_bias = mx.mean(cache[1][1].astype(mx.float32))
            h = h + gdn_bias
        return self.lm_head(h)


class _MiniCascade3Model(nn.Module):
    """Real MLX Nemotron-H / Cascade 3 hybrid model matching official CHSP fixture geometry."""

    def __init__(self, *, hidden: int = 32, n_kv_heads: int = 2, head_dim: int = 64):
        super().__init__()
        self.args = SimpleNamespace(
            model_type="nemotron_h",
            num_hidden_layers=3,
            hidden_size=hidden,
            num_attention_heads=4,
            num_key_value_heads=n_kv_heads,
            head_dim=head_dim,
            hybrid_override_pattern="MM*",
            ssm_state_size=16,
            conv_kernel=4,
            mamba_num_heads=4,
            mamba_head_dim=16,
            n_groups=2,
            vocab_size=64,
        )
        self.config = self.args
        self.embed = nn.Embedding(64, hidden)
        self.layers = [
            SimpleNamespace(block_type="M"),
            SimpleNamespace(block_type="M"),
            SimpleNamespace(
                block_type="*",
                mixer=SimpleNamespace(n_kv_heads=n_kv_heads, head_dim=head_dim),
            ),
        ]
        self.lm_head = nn.Linear(hidden, 64, bias=False)

    def make_cache(self) -> list[Any]:
        return [mlx_cache.ArraysCache(size=2), mlx_cache.ArraysCache(size=2), KVCache()]

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None, **_kw: Any) -> mx.array:
        if cache is None:
            cache = self.make_cache()
        h = self.embed(inputs)
        for m_idx in (0, 1):
            if cache[m_idx][1] is not None:
                h = h + mx.mean(cache[m_idx][1].astype(mx.float32))
        b, seq_len, _ = h.shape
        k = mx.zeros((b, self.args.num_key_value_heads, seq_len, self.args.head_dim), dtype=mx.float32)
        v = mx.ones((b, self.args.num_key_value_heads, seq_len, self.args.head_dim), dtype=mx.float32)
        k_all, v_all = cache[2].update_and_fetch(k, v)
        h = h + mx.mean(k_all.astype(mx.float32)) + mx.mean(v_all.astype(mx.float32))
        return self.lm_head(h)


class _SpySessionBank:
    """Fails the test if MongrelKV ever reads from or writes to SessionBank."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def restore(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("restore")
        raise AssertionError("MongrelKV must never read from SessionBank")

    def put(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("put")
        raise AssertionError("MongrelKV must never write to SessionBank")

    def near_prefix_candidates(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("near_prefix_candidates")
        raise AssertionError("MongrelKV must never query SessionBank")


class _SimpleTokenizer:
    eos_token_id = 63
    pad_token_id = 0

    def encode(self, text: str, **_kw: Any) -> list[int]:
        if not text:
            return []
        return [(ord(ch) % 60) + 1 for ch in text]

    def decode(self, tokens: list[int], **_kw: Any) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        **_kw: Any,
    ) -> list[int] | str:
        parts = [f"think={int(bool(enable_thinking))}"]
        for msg in messages:
            parts.append(f"{msg.get('role')}:{msg.get('content') or ''}")
        if add_generation_prompt:
            parts.append("assistant:")
        rendered = "\n".join(parts)
        return self.encode(rendered) if tokenize else rendered


class _MiniMTPLXRuntime:
    """Lightweight real-MLX runtime implementing the MTPLXRuntime contract for generate_ar."""

    def __init__(self, model: nn.Module, model_path: Path) -> None:
        self.model = model
        self.model_path = model_path
        self.backend_id = "qwen4_ar"
        self.mtp_enabled = False
        self.contract = None
        self.tokenizer = _SimpleTokenizer()
        self.config = model.args
        self.counters: dict[str, int] = {}

    def make_cache(self) -> list[Any]:
        return self.model.make_cache()

    def forward_ar(
        self,
        input_ids: mx.array,
        cache: list[Any] | None = None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
        input_embeddings: Any = None,
    ) -> mx.array:
        del return_hidden, hidden_variant, emit_logits, logits_keep, input_embeddings
        return self.model(input_ids, cache=cache)

    def repage_target_prefill_cache(self, cache: Any) -> bool:
        del cache
        return False


class _MiniGemma4Runtime:
    """Lightweight real-MLX runtime matching Gemma4AssistantRuntime for generate_gemma4_ar."""

    def __init__(self, model: _MiniGemma4Model, model_path: Path) -> None:
        self.model = model
        self.model_path = model_path
        self.backend_id = "gemma4_assistant"
        self.mtp_enabled = False
        self.tokenizer = _SimpleTokenizer()
        self.telemetry = SimpleNamespace(to_dict=dict)
        self.target = SimpleNamespace(
            target_model=model,
            language_model=model,
            text_model=model,
            cache_offset=lambda cache: max(int(getattr(c, "offset", 0)) for c in cache),
            forward_ar=self._target_forward,
            logits_from_hidden=lambda hidden: self.model.lm_head(hidden),
        )

    def make_cache(self) -> list[Any]:
        return self.model.make_cache()

    def forward_target(
        self,
        tokens: Any,
        *,
        cache: list[Any],
        phase: str = "decode",
        **_kw: Any,
    ) -> Gemma4TargetOutput:
        if isinstance(tokens, list):
            tokens = mx.array([tokens], dtype=mx.int32)
        return self._target_forward(tokens, cache=cache, phase=phase)

    def _target_forward(
        self,
        tokens: mx.array,
        *,
        cache: list[Any],
        phase: str = "decode",
        **_kw: Any,
    ) -> Gemma4TargetOutput:
        del phase
        h = self.model.embed(tokens)
        for layer, c in zip(self.model.layers, cache):
            h = layer(h, c)
        logits = self.model.lm_head(h)
        mx.eval(logits, h)
        return Gemma4TargetOutput(
            logits=logits,
            hidden=h,
            shared_kv_states={},
            cache_offset=max(int(getattr(c, "offset", 0)) for c in cache),
        )


def _make_server_state(
    *,
    model: nn.Module,
    model_path: Path,
    allowed_dir: Path | None = None,
    hmac_key: bytes | None = None,
    hmac_key_file: Path | None = None,
    paged_kv_quantization: str = "off",
    compute_mode_wire: str = "lossless",
    smode_runtime_context: Any = None,
    context_window: int = 4096,
) -> Any:
    from mtplx.engine.contracts import parse_compute_mode
    from mtplx.profiles import get_profile
    from mtplx.server.dashboard_state import DashboardState

    argv = ["--warmup-tokens", "0", "--model", str(model_path)]
    if allowed_dir is not None:
        argv.extend(["--enable-mongrel-kv-dir", str(allowed_dir)])
    if hmac_key is not None:
        argv.extend(["--mongrel-kv-hmac-key", hmac_key.decode("utf-8")])
    if hmac_key_file is not None:
        argv.extend(["--mongrel-kv-hmac-key-file", str(hmac_key_file)])
    args = oa.parse_args(argv)
    args.paged_kv_quantization = paged_kv_quantization
    policy = MongrelKVServerPolicy.from_args(args)

    from concurrent.futures import Future

    class _SyncExecutor:
        def submit(self, fn: Any, *a: Any, **kw: Any) -> Future:
            fut: Future = Future()
            try:
                fut.set_result(fn(*a, **kw))
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)
            return fut

    rt = _MiniMTPLXRuntime(model, model_path)
    rt.mtp_enabled = True
    state = SimpleNamespace(
        args=args,
        model_id="mtplx-test-model",
        lock=Lock(),
        served_drafter=None,
        runtime=rt,
        profile=get_profile(args.profile),
        context_window=context_window,
        load_time_s=0.1,
        draft_lm_head={"installed": False, "reason": "test"},
        draft_head_identity="test-head",
        template_hash="test-template",
        main_system_prompt_hash=None,
        fast_path_env_status={},
        profile_env_status={},
        mlx_cache_limit_status={"configured": False},
        metal_memory_caps={"applied": False, "reason": "test"},
        mlx_runtime_status={"ok": True, "stock_pypi_layout": True},
        warmup_status={"enabled": False, "ran": False, "tokens": 0},
        last_metrics=[],
        rate_limiter=oa._RateLimiter(0),
        sessions=oa.EngineSessionManager(bank=_SpySessionBank()),
        generation_executor=_SyncExecutor(),
        postcommit_executor=_SyncExecutor(),
        dashboard=DashboardState(),
        mongrel_kv_policy=policy,
        compute_mode=parse_compute_mode(compute_mode_wire),
        smode_runtime_context=smode_runtime_context,
    )
    return state


# ---------------------------------------------------------------------------
# 1. Canonical Package Consumption & Official Conformance (59/59)
# ---------------------------------------------------------------------------

def test_canonical_package_consumption_and_official_conformance():
    assert MONGRELKV_AVAILABLE is True
    hydrate_mod = _load_mongrelkv_mlx_hydrate()
    assert hasattr(hydrate_mod, "prepare_and_hydrate_prompt_cache")
    assert hasattr(hydrate_mod, "hydrate_prompt_cache")

    conf_dir = _find_conformance_dir()
    if conf_dir is None:
        pytest.skip("Official mongrelkv conformance directory not found")

    proc = subprocess.run(
        [sys.executable, "-m", "mongrelkv.cli", "--conformance", str(conf_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Conformance CLI failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. HMAC Key File & Policy Confinement
# ---------------------------------------------------------------------------

def test_hmac_key_file_permissions_and_policy(tmp_path: Path):
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()

    # Valid 0600 file.
    key_file = tmp_path / "secret.key"
    key_file.write_bytes(b"super-secret-hmac-key\n")
    os.chmod(key_file, 0o600)
    assert load_hmac_key_file(key_file) == b"super-secret-hmac-key"

    policy = MongrelKVServerPolicy.from_cli(
        enable_dir=pages_dir, hmac_key_file=key_file
    )
    assert policy.enabled is True
    assert policy.allowed_dir == os.path.realpath(pages_dir)
    assert policy.hmac_key == b"super-secret-hmac-key"

    # Symlinked allowed_dir (like macOS /tmp -> /private/tmp) canonicalizes cleanly.
    link_dir = tmp_path / "pages_symlink"
    link_dir.symlink_to(pages_dir)
    sym_policy = MongrelKVServerPolicy.from_cli(enable_dir=link_dir)
    assert sym_policy.enabled is True
    assert sym_policy.allowed_dir == os.path.realpath(pages_dir)

    # 0644 key file rejected.
    loose_key = tmp_path / "loose.key"
    loose_key.write_bytes(b"secret\n")
    os.chmod(loose_key, 0o644)
    with pytest.raises(MongrelKVSecurityError, match="0600"):
        load_hmac_key_file(loose_key)

    # Symlink key file rejected.
    link_key = tmp_path / "link.key"
    link_key.symlink_to(key_file)
    with pytest.raises(MongrelKVSecurityError, match="symlink"):
        load_hmac_key_file(link_key)

    # POSIX FIFO key file rejected without blocking.
    fifo_key = tmp_path / "fifo.key"
    os.mkfifo(fifo_key, 0o600)
    with pytest.raises(MongrelKVSecurityError, match="regular file"):
        load_hmac_key_file(fifo_key)

    # Empty & oversized key files rejected.
    empty_key = tmp_path / "empty.key"
    empty_key.write_bytes(b"\n")
    os.chmod(empty_key, 0o600)
    with pytest.raises(MongrelKVSecurityError, match="empty"):
        load_hmac_key_file(empty_key)

    big_key = tmp_path / "big.key"
    big_key.write_bytes(b"a" * 5000)
    os.chmod(big_key, 0o600)
    with pytest.raises(MongrelKVSecurityError, match="4096"):
        load_hmac_key_file(big_key)

    # Mutually exclusive key flags & key without dir rejected.
    with pytest.raises(MongrelKVValidationError, match="at most one"):
        MongrelKVServerPolicy.from_cli(
            enable_dir=pages_dir, hmac_key="inline", hmac_key_file=key_file
        )
    with pytest.raises(MongrelKVValidationError, match="require --enable-mongrel-kv-dir"):
        MongrelKVServerPolicy.from_cli(hmac_key="inline")


# ---------------------------------------------------------------------------
# 3. Real mlx-cpu Hydration Parity (MKKV v1/v2 + P_orig + SWA, MHSP, CHSP)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("version,quant", [(1, "bf16"), (1, "int8_g32"), (1, "int4_g32"), (2, "int4_g32")])
def test_mlx_cpu_gemma4_mkkv_hydration_and_continuation(tmp_path: Path, version: int, quant: str):
    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=version, scope=4, n_tokens=8, head_dim=64, quant=quant)
    page_path = _write_signed_bundle(
        tmp_path, f"bolt_v{version}_{quant}", page_bytes, hmac_key=b"", system_prompt=None
    )

    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)
    prepared = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "hello"}],
    )
    assert prepared is not None
    assert prepared.format_name == "mkkv"
    assert prepared.injected_tokens == 8

    cache, continuation, hydration = hydrate_mtplx_prompt_cache(
        model, [1, 2, 3, 4], prepared
    )
    assert continuation == [1, 2, 3, 4]
    assert hydration.n_tokens == 8
    assert sorted(hydration.populated_layers) == [5, 11, 17, 23]

    # Global layers carry 8 hydrated tokens; all 20 SWA layers stay clean & untouched.
    for lid in range(24):
        if lid in {5, 11, 17, 23}:
            assert isinstance(cache[lid], KVCache)
            assert cache[lid].offset == 8
        else:
            assert isinstance(cache[lid], RotatingKVCache)
            assert cache[lid].offset == 0
            assert cache[lid].keys is None

    # Continuation forward pass executes cleanly on real mlx-cpu and produces finite logits.
    logits = model(mx.array([continuation], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    assert logits.shape == (1, 4, 64)
    assert np.all(np.isfinite(np.asarray(logits)))
    for lid in (5, 11, 17, 23):
        assert cache[lid].offset == 12


def test_mlx_cpu_mkkv_pos_offset_p_orig_flat_rope_scaling_and_swa_expiry(tmp_path: Path):
    # Flat rope_scaling={"type": "linear", "factor": 2.0}, sliding_window=6, page n_tokens=8 >= 6.
    model = _MiniGemma4Model(
        head_dim=64,
        sliding_window=6,
        rope_base=10000.0,
        rope_scaling={"type": "linear", "factor": 2.0},
    )
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)

    # Case A: pos_offset == P_orig (4 == 4) => delta_pos == 0 (no RoPE rotation, pre-window SWA cleared).
    p_noop = _write_signed_bundle(
        tmp_path,
        "p_orig_noop",
        page_bytes,
        hmac_key=b"",
        system_prompt=None,
        captured_token_origin=4,
    )
    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)
    prep_noop = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv": {"page": p_noop.name, "pos_offset": 4}},
        endpoint="chat",
        messages=[{"role": "user", "content": "abcdefgh"}],
    )
    assert prep_noop is not None
    assert prep_noop.delta_pos == 0
    cache_noop, cont_noop, _ = hydrate_mtplx_prompt_cache(
        model, [1, 2, 3, 4, 5, 6], prep_noop
    )
    assert cont_noop == [5, 6]
    # Global layer offset = pos_offset(4) + page.n_tokens(8) = 12.
    assert cache_noop[5].offset == 12
    # Pre-window SWA expired because page.n_tokens(8) >= sliding_window(6): reset to clean!
    assert cache_noop[0].offset == 0
    assert cache_noop[0].keys is None
    assert cache_noop[0].values is None

    # Case B: pos_offset != P_orig (6 vs 2 => delta_pos = +4) with linear factor=2.0 => single-pass FP64 RoPE!
    p_rot = _write_signed_bundle(
        tmp_path,
        "p_orig_rot",
        page_bytes,
        hmac_key=b"",
        system_prompt=None,
        captured_token_origin=2,
    )
    prep_rot = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv": {"page": p_rot.name, "pos_offset": 6}},
        endpoint="chat",
        messages=[{"role": "user", "content": "abcdefghij"}],
    )
    assert prep_rot is not None
    assert prep_rot.delta_pos == 4
    cache_rot, cont_rot, _ = hydrate_mtplx_prompt_cache(
        model, [1, 2, 3, 4, 5, 6, 7, 8], prep_rot
    )
    assert cont_rot == [7, 8]
    assert cache_rot[5].offset == 14
    assert cache_rot[0].offset == 0 and cache_rot[0].keys is None

    # Verify rotated keys on layer 5 match canonical FP64 rebase with delta_pos=+4, freq_scale=1/2.0.
    parsed = mk.parse_mkkv(page_bytes, strict_bolt_geometry=False)
    k_raw = parsed.layers[0].k
    k_expected = mk.rebase_partial_rope_keys(
        k_raw.astype(np.float32),
        delta_pos=4,
        rope_dim=32,
        rope_base=10000.0,
        rope_type="neox",
        freq_scale=0.5,
    )
    hydrated_k_slice = np.asarray(cache_rot[5].keys[0, :, 6:14, :].transpose(1, 0, 2), dtype=np.float32)
    np.testing.assert_allclose(hydrated_k_slice, k_expected, rtol=1e-4, atol=1e-4)

    # Case C: Local-layer MKKV (fa_plus_22, scope=5) MUST reject pos_offset > 0 even when pos_offset == P_orig!
    local_bytes = _build_mkkv_page_bytes(version=1, scope=5, n_tokens=8, head_dim=64)
    p_local = _write_signed_bundle(
        tmp_path,
        "local_swa_scope",
        local_bytes,
        hmac_key=b"",
        system_prompt=None,
        captured_token_origin=4,
    )
    with pytest.raises(MongrelKVCompatibilityError, match="local"):
        prepare_route_mongrel_kv(
            state,
            {"mongrel_kv": {"page": p_local.name, "pos_offset": 4}},
            endpoint="chat",
            messages=[{"role": "user", "content": "abcdefgh"}],
        )

    # Case D: Incomplete global coverage (donor_23_only, scope=3) rejected on 4-global model!
    donor23_bytes = _build_mkkv_page_bytes(version=1, scope=3, n_tokens=8, head_dim=64)
    p_donor23 = _write_signed_bundle(
        tmp_path,
        "donor23_incomplete",
        donor23_bytes,
        hmac_key=b"",
        system_prompt=None,
    )
    with pytest.raises(MongrelKVCompatibilityError, match="missing required global"):
        prepare_route_mongrel_kv(
            state,
            {"mongrel_kv_page": p_donor23.name},
            endpoint="chat",
            messages=[{"role": "user", "content": "abcdefgh"}],
        )


def test_mlx_cpu_qwen4_mhsp_and_cascade3_chsp_hydration(tmp_path: Path):
    conf_dir = _find_conformance_dir()
    if conf_dir is None:
        pytest.skip("Official mongrelkv conformance directory not found")

    # 1) Qwen4 MHSP v1 & v2 hydration on real mlx-cpu hybrid model.
    for fname in ("mhsp_v1.mhsp", "mhsp_v2_int8_g32.mhsp", "mhsp_v2_bf16.mhsp"):
        mhsp_bytes = (conf_dir / "positive" / fname).read_bytes()
        dst = tmp_path / fname
        dst.write_bytes(mhsp_bytes)
        q4_model = _MiniQwen4HybridModel(n_layers=2, n_kv_heads=2, head_dim=64, hidden=32)
        q4_state = _make_server_state(model=q4_model, model_path=tmp_path, allowed_dir=tmp_path)
        prep = prepare_route_mongrel_kv(
            q4_state,
            {"mongrel_kv_page": fname},
            endpoint="chat",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert prep is not None and prep.format_name == "mhsp"
        cache, cont, hyd = hydrate_mtplx_prompt_cache(q4_model, [1, 2, 3], prep)
        assert cont == [1, 2, 3]
        assert hyd.n_tokens == 4
        assert isinstance(cache[0], KVCache) and cache[0].offset == 4
        assert isinstance(cache[1], mlx_cache.ArraysCache) and cache[1][1] is not None
        assert cache[1][1].dtype == mx.float32
        logits = q4_model(mx.array([cont], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        assert np.all(np.isfinite(np.asarray(logits)))

        # Reject non-zero pos_offset and non-zero captured_token_origin on MHSP.
        with pytest.raises(MongrelKVCompatibilityError, match="pos_offset"):
            prepare_route_mongrel_kv(
                q4_state,
                {"mongrel_kv": {"page": fname, "pos_offset": 2}},
                endpoint="chat",
                messages=[{"role": "user", "content": "hello"}],
            )
        # Reject Looped Qwen4 with extra loop passes.
        q4_model.args.loop = {"active": True}
        with pytest.raises(MongrelKVCompatibilityError, match="looped"):
            prepare_route_mongrel_kv(
                q4_state,
                {"mongrel_kv_page": fname},
                endpoint="chat",
                messages=[{"role": "user", "content": "hello"}],
            )

    # 2) Cascade 3 / Nemotron-H CHSP v1 & v2 hydration on real mlx-cpu hybrid model.
    for fname in ("chsp_v1.chsp", "chsp_v2_int8_g32.chsp", "chsp_v2_bf16.chsp"):
        chsp_bytes = (conf_dir / "positive" / fname).read_bytes()
        dst = tmp_path / fname
        dst.write_bytes(chsp_bytes)
        c3_model = _MiniCascade3Model(hidden=32, n_kv_heads=2, head_dim=64)
        c3_state = _make_server_state(model=c3_model, model_path=tmp_path, allowed_dir=tmp_path)
        prep = prepare_route_mongrel_kv(
            c3_state,
            {"mongrel_kv_page": fname},
            endpoint="chat",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert prep is not None and prep.format_name == "chsp"
        cache, cont, hyd = hydrate_mtplx_prompt_cache(c3_model, [1, 2, 3], prep)
        assert cont == [1, 2, 3]
        assert hyd.n_tokens == 4
        assert isinstance(cache[0], mlx_cache.ArraysCache) and cache[0][1].dtype == mx.float32
        assert isinstance(cache[1], mlx_cache.ArraysCache) and cache[1][1].dtype == mx.float32
        assert isinstance(cache[2], KVCache) and cache[2].offset == 4
        logits = c3_model(mx.array([cont], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        assert np.all(np.isfinite(np.asarray(logits)))


# ---------------------------------------------------------------------------
# 4. Live generate_ar & generate_gemma4_ar Hydration + SessionBank Isolation
# ---------------------------------------------------------------------------

def test_live_generate_ar_and_generate_gemma4_ar_isolation(tmp_path: Path):
    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)
    page_path = _write_signed_bundle(
        tmp_path, "live_gen", page_bytes, hmac_key=b"", system_prompt=None
    )
    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)
    prepared = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert prepared is not None

    # 1) generate_ar with real mlx-cpu runtime + SpySessionBank (0 bank calls!).
    rt = _MiniMTPLXRuntime(model, tmp_path)
    spy_bank = _SpySessionBank()
    out = generate_ar(
        rt,
        [1, 2, 3, 4],
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        seed=0,
        stop_token_ids={63},
        session_bank=spy_bank,
        session_id="must-be-ignored",
        capture_final_state=True,
        commit_prompt_state_to_bank=True,
        mongrel_kv=prepared,
    )
    assert len(out.tokens) == 3
    assert spy_bank.calls == []
    assert out.stats.cached_tokens == 0
    assert out.stats.session_restore_mode == "mongrel_kv"

    # 2) generate_gemma4_ar with real mlx-cpu Gemma4 runtime + SpySessionBank (0 bank calls!).
    g4_rt = _MiniGemma4Runtime(model, tmp_path)
    g4_spy = _SpySessionBank()
    g4_out = generate_gemma4_ar(
        g4_rt,
        [1, 2, 3, 4],
        max_tokens=3,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        seed=0,
        stop_token_ids={63},
        session_bank=g4_spy,
        capture_final_state=True,
        mongrel_kv=prepared,
    )
    assert len(g4_out.tokens) == 3
    assert g4_out.tokens == out.tokens
    assert g4_spy.calls == []
    assert g4_out.stats.cached_tokens == 0
    assert g4_out.stats.session_restore_mode == "mongrel_kv"

    # 3) generate_ar with pos_offset > 0 on global-only MKKV also runs cleanly with zero SessionBank calls.
    prep_off = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv": {"page": page_path.name, "pos_offset": 2}},
        endpoint="chat",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert prep_off is not None
    out_off = generate_ar(
        rt,
        [1, 2, 3, 4, 5],
        max_tokens=2,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        seed=0,
        stop_token_ids={63},
        session_bank=spy_bank,
        mongrel_kv=prep_off,
    )
    assert len(out_off.tokens) == 2
    assert spy_bank.calls == []
    assert out_off.stats.session_restore_mode == "mongrel_kv"


def test_run_generation_dispatched_forces_solo_ar_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)
    page_path = _write_signed_bundle(
        tmp_path, "dispatch_solo", page_bytes, hmac_key=b"", system_prompt=None
    )
    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)
    state.args.scheduler_mode = "ar_batch"
    prepared = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert prepared is not None

    seen: dict[str, Any] = {}

    def _capture_solo(_st: Any, prompt_ids: list[int], **kwargs: Any) -> dict[str, Any]:
        seen["prompt_ids"] = list(prompt_ids)
        seen["kwargs"] = dict(kwargs)
        return {"text": "ok", "tokens": [1], "prompt_tokens": len(prompt_ids), "completion_tokens": 1}

    monkeypatch.setattr(oa, "_run_generation", _capture_solo)
    monkeypatch.setattr(
        oa,
        "_run_mtp_batch_generation_dispatched",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("MTP batch must be bypassed")),
    )
    monkeypatch.setattr(
        oa,
        "_run_v3_scheduler_generation_dispatched",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("V3 scheduler must be bypassed")),
    )

    oa._run_generation_dispatched(
        state,
        [1, 2, 3, 4],
        batch_key="chat.nonstream",
        generation_mode="mtp",
        session_bank=_SpySessionBank(),
        session_id="sess-1",
        commit_final_state_to_bank=True,
        commit_prompt_prefix_to_bank=True,
        store_prefix_snapshot=True,
        capture_final_state=True,
        mongrel_kv=prepared,
    )
    kw = seen["kwargs"]
    assert kw["generation_mode"] == "ar"
    assert kw["session_bank"] is None
    assert kw["session_id"] is None
    assert kw["commit_final_state_to_bank"] is False
    assert kw["commit_prompt_prefix_to_bank"] is False
    assert kw["store_prefix_snapshot"] is False
    assert kw["capture_final_state"] is False
    assert kw["request_observability"]["scheduler_lane"] == "solo_mongrel_kv"
    assert kw["request_observability"]["ar_batch_bypass_reason"] == "mongrel_kv"


# ---------------------------------------------------------------------------
# 5. Zero MLX Ops on FastAPI Event Loop Trap
# ---------------------------------------------------------------------------

def test_zero_mlx_ops_on_event_loop_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)
    hmac_key = b"event-loop-trap-key"
    page_path = _write_signed_bundle(
        tmp_path,
        "trap_page",
        page_bytes,
        hmac_key=hmac_key,
        system_prompt="System instruction.",
    )
    state = _make_server_state(
        model=model,
        model_path=tmp_path,
        allowed_dir=tmp_path,
        hmac_key=hmac_key,
    )

    def _forbid_mlx(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("MLX array/eval MUST NEVER execute during FastAPI event-loop pre-flight")

    monkeypatch.setattr(mx, "array", _forbid_mlx)
    monkeypatch.setattr(mx, "eval", _forbid_mlx)

    prepared = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv": {"page": page_path.name, "pos_offset": 0}},
        endpoint="chat",
        messages=[
            {"role": "system", "content": "System instruction."},
            {"role": "user", "content": "Hello"},
        ],
    )
    assert prepared is not None
    assert prepared.injected_tokens == 8


# ---------------------------------------------------------------------------
# 6. Live FastAPI TestClient Across All 4 Endpoints + Adversarial 400 Matrix
# ---------------------------------------------------------------------------

def test_fastapi_live_endpoints_and_adversarial_security_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    vo_hash = "ab" * 32
    (model_dir / "mindfall_base_fingerprint.json").write_text(
        json.dumps(
            {
                "schema": mk.BASE_FINGERPRINT_SCHEMA_V1,
                "vo_basis_sha256": vo_hash,
                "is_oscar_rv_folded": False,
            }
        ),
        encoding="utf-8",
    )

    hmac_key = b"mtplx-fastapi-hmac-key"
    key_file = tmp_path / "hmac.key"
    key_file.write_bytes(hmac_key + b"\n")
    os.chmod(key_file, 0o600)

    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)

    # Signed page bound to explicit system prompt & base fingerprint.
    signed_page = _write_signed_bundle(
        pages_dir,
        "signed_sys",
        page_bytes,
        hmac_key=hmac_key,
        system_prompt="Strict system prompt.",
        vo_basis_sha256=vo_hash,
    )
    # Signed page bound to sha256("") — MUST still be blocked on /v1/completions!
    empty_sys_page = _write_signed_bundle(
        pages_dir,
        "signed_empty_sys",
        page_bytes,
        hmac_key=hmac_key,
        system_prompt="",
        vo_basis_sha256=vo_hash,
    )
    # Signed page with NO system_prompt_sha256 (allowed on /v1/completions).
    nosys_page = _write_signed_bundle(
        pages_dir,
        "signed_nosys",
        page_bytes,
        hmac_key=hmac_key,
        system_prompt=None,
        vo_basis_sha256=vo_hash,
    )
    # Signed page missing .raw sidecar.
    missing_raw_page = _write_signed_bundle(
        pages_dir,
        "missing_raw",
        page_bytes,
        hmac_key=hmac_key,
        system_prompt=None,
        vo_basis_sha256=vo_hash,
        include_raw=False,
    )
    # Outside secret + symlink + POSIX FIFO.
    outside_page = outside_dir / "secret.mkkv"
    outside_page.write_bytes(page_bytes)
    (pages_dir / "symlink_escape.mkkv").symlink_to(outside_page)
    os.mkfifo(pages_dir / "fifo_trap.mkkv", 0o600)

    # Capture dispatches without requiring Metal threads on Linux while verifying
    # exact solo AR isolation flags & zero MLX ops on event loop!
    captured_dispatches: list[dict[str, Any]] = []

    def _fake_dispatch(state: Any, prompt_ids: list[int], **kwargs: Any) -> dict[str, Any]:
        captured_dispatches.append({"prompt_ids": list(prompt_ids), "kwargs": dict(kwargs)})
        cb = kwargs.get("token_callback")
        if callable(cb):
            cb([1, 2])
        return {
            "text": "OK",
            "tokens": [1, 2],
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": 2,
            "finish_reason": "stop",
            "generation_mode": kwargs.get("generation_mode") or "ar",
            "stats": {
                "cached_tokens": 0,
                "session_cache_hit": False,
                "restore_mode": "mongrel_kv" if kwargs.get("mongrel_kv") is not None else "cold",
            },
        }

    monkeypatch.setattr(oa, "_run_generation_dispatched", _fake_dispatch)

    # A) Disabled by default: normal requests work; mongrel_kv fails closed 400.
    disabled_state = _make_server_state(model=model, model_path=model_dir, allowed_dir=None)
    disabled_client = TestClient(oa.create_app(disabled_state))

    ok_default = disabled_client.post(
        "/v1/chat/completions",
        json={"model": "mtplx-test-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert ok_default.status_code == 200
    assert captured_dispatches[-1]["kwargs"].get("mongrel_kv") is None

    denied_default = disabled_client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv_page": signed_page.name,
        },
    )
    assert denied_default.status_code == 400
    assert "disabled" in denied_default.text.lower()

    # B) Enabled via symlinked root + 0600 HMAC key file!
    symlink_root = tmp_path / "pages_root_link"
    symlink_root.symlink_to(pages_dir)
    state = _make_server_state(
        model=model,
        model_path=model_dir,
        allowed_dir=symlink_root,
        hmac_key_file=key_file,
    )
    client = TestClient(oa.create_app(state))

    # 1) Valid signed non-stream & stream /v1/chat/completions!
    for stream_flag in (False, True):
        captured_dispatches.clear()
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "mtplx-test-model",
                "stream": stream_flag,
                "messages": [
                    {"role": "system", "content": "Strict system prompt."},
                    {"role": "user", "content": "What is the answer?"},
                ],
                "mongrel_kv": {"page": signed_page.name, "pos_offset": 0},
            },
        )
        assert resp.status_code == 200, resp.text
        assert len(captured_dispatches) == 1
        kw = captured_dispatches[0]["kwargs"]
        assert kw["generation_mode"] == "ar"
        assert kw["session_bank"] is None
        assert kw["session_id"] is None
        assert kw["mongrel_kv"] is not None
        assert kw["mongrel_kv"].injected_tokens == 8
        assert kw["request_observability"]["mongrel_kv_cache_salt"].startswith("mongrelkv:")
        if not stream_flag:
            body = resp.json()
            usage = body["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            assert cached <= usage["prompt_tokens"]

    # 2) Valid signed /v1/messages (Anthropic) — both non-stream & stream!
    for stream_flag in (False, True):
        captured_dispatches.clear()
        anth_ok = client.post(
            "/v1/messages",
            json={
                "model": "mtplx-test-model",
                "max_tokens": 16,
                "stream": stream_flag,
                "system": [{"type": "text", "text": "Strict system prompt."}],
                "messages": [{"role": "user", "content": "Answer now."}],
                "mongrel_kv": {"page": signed_page.name},
            },
        )
        assert anth_ok.status_code == 200, anth_ok.text
        assert captured_dispatches[0]["kwargs"]["mongrel_kv"] is not None
        assert captured_dispatches[0]["kwargs"]["generation_mode"] == "ar"

    # 3) Valid signed /v1/completions (unbound system prompt)!
    for stream_flag in (False, True):
        captured_dispatches.clear()
        comp_ok = client.post(
            "/v1/completions",
            json={
                "model": "mtplx-test-model",
                "prompt": "Hello world",
                "max_tokens": 8,
                "stream": stream_flag,
                "mongrel_kv_page": nosys_page.name,
            },
        )
        assert comp_ok.status_code == 200, comp_ok.text
        assert captured_dispatches[0]["kwargs"]["mongrel_kv"] is not None
        assert captured_dispatches[0]["kwargs"]["generation_mode"] == "ar"

    # 4) /v1/completions MUST reject ANY system_prompt_sha256 — INCLUDING sha256("")!
    for bound_name in (signed_page.name, empty_sys_page.name):
        r = client.post(
            "/v1/completions",
            json={
                "model": "mtplx-test-model",
                "prompt": "Hello world",
                "stream": True,
                "mongrel_kv_page": bound_name,
            },
        )
        assert r.status_code == 400, f"Expected 400 for {bound_name}, got {r.status_code}"

    # 5) /v1/completions echo+logprobs rejected!
    r_echo = client.post(
        "/v1/completions",
        json={
            "model": "mtplx-test-model",
            "prompt": "Hello world",
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "mongrel_kv_page": nosys_page.name,
        },
    )
    assert r_echo.status_code == 400

    # 6) /v1/responses rejects MongrelKV AND escapes spoofed prompt_cache_key!
    r_resp_mk = client.post(
        "/v1/responses",
        json={
            "model": "mtplx-test-model",
            "input": "Hello",
            "mongrel_kv_page": nosys_page.name,
        },
    )
    assert r_resp_mk.status_code == 400
    assert "responses" in r_resp_mk.text.lower()

    conv = responses_api.translate_request(
        responses_api.ResponsesRequest(
            model="mtplx-test-model",
            input="Hello",
            prompt_cache_key="mongrelkv:spoofed-salt",
        )
    )
    assert conv.chat["metadata"]["session_id"] == "standard:mongrelkv:spoofed-salt"
    assert escape_mtplx_cache_salt("plain-salt") == "plain-salt"

    # 7) ALL Thinking / Reasoning / Budget / output_config / chat_template_kwargs bypasses -> HTTP 400 pre-stream!
    thinking_vectors = [
        {"enable_thinking": True},
        {"enable_thinking": "true"},
        {"reasoning_effort": "low"},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "auto"},
        {"effort": "high"},
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        {"thinking": {}},
        {"thinking": {"type": "disabled", "budget_tokens": 64}},
        {"reasoning": {"effort": "medium"}},
        {"reasoning": {"enabled": True}},
        {"reasoning": {"max_tokens": 256}},
        {"output_config": {"effort": "high"}},
        {"thinking_budget": 128},
        {"thinking_token_budget": 128},
        {"max_thinking_tokens": 128},
        {"reasoning_budget": 128},
        {"budget_tokens": 128},
        {"preserve_thinking": True},
        {"chat_template_kwargs": "not-a-dict"},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"chat_template_kwargs": {"preserve_thinking": True}},
        {"chat_template_kwargs": {"reasoning_effort": "high"}},
    ]
    for vec in thinking_vectors:
        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "mtplx-test-model",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "Strict system prompt."},
                    {"role": "user", "content": "Hi"},
                ],
                "mongrel_kv_page": signed_page.name,
                **vec,
            },
        )
        assert r_chat.status_code == 400, f"/v1/chat/completions failed to reject {vec}"
        assert not r_chat.headers.get("content-type", "").startswith("text/event-stream")

        r_comp = client.post(
            "/v1/completions",
            json={
                "model": "mtplx-test-model",
                "prompt": "Hi",
                "mongrel_kv_page": nosys_page.name,
                **vec,
            },
        )
        assert r_comp.status_code == 400, f"/v1/completions failed to reject {vec}"

    # Anthropic /v1/messages pre-translation thinking/output_config & non-text system checks!
    for anth_vec in (
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        {"thinking": {}},
        {"output_config": {"effort": "high"}},
        {"reasoning_effort": "low"},
        {"chat_template_kwargs": {"enable_thinking": True}},
    ):
        r_anth = client.post(
            "/v1/messages",
            json={
                "model": "mtplx-test-model",
                "max_tokens": 16,
                "stream": True,
                "system": "Strict system prompt.",
                "messages": [{"role": "user", "content": "Hi"}],
                "mongrel_kv_page": signed_page.name,
                **anth_vec,
            },
        )
        assert r_anth.status_code == 400, f"/v1/messages failed to reject {anth_vec}"

    # Non-text Anthropic system block rejected pre-translation!
    r_anth_sys = client.post(
        "/v1/messages",
        json={
            "model": "mtplx-test-model",
            "max_tokens": 16,
            "system": [{"type": "image", "source": {"type": "base64", "data": "AA=="}}],
            "messages": [{"role": "user", "content": "Hi"}],
            "mongrel_kv_page": signed_page.name,
        },
    )
    assert r_anth_sys.status_code == 400

    # Non-text OpenAI system block & untyped Anthropic source media dict rejected!
    r_oai_sys = client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Strict system prompt."},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    ],
                },
                {"role": "user", "content": "Hi"},
            ],
            "mongrel_kv_page": signed_page.name,
        },
    )
    assert r_oai_sys.status_code == 400

    r_untyped_media = client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "messages": [
                {"role": "system", "content": "Strict system prompt."},
                {
                    "role": "user",
                    "content": [
                        {"source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                    ],
                },
            ],
            "mongrel_kv_page": signed_page.name,
        },
    )
    assert r_untyped_media.status_code == 400

    # Multimodal media rejected on /v1/chat/completions and /v1/messages!
    r_mm_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "messages": [
                {"role": "system", "content": "Strict system prompt."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    ],
                },
            ],
            "mongrel_kv_page": signed_page.name,
        },
    )
    assert r_mm_chat.status_code == 400

    # 8) Confinement, sidecar binding, system prompt mismatch, multi-page, and pos_offset >= prompt_len -> 400!
    adversarial_pages = [
        "../outside/secret.mkkv",
        str(outside_page),
        "symlink_escape.mkkv",
        "fifo_trap.mkkv",
        missing_raw_page.name,
    ]
    for bad_page in adversarial_pages:
        r_bad = client.post(
            "/v1/chat/completions",
            json={
                "model": "mtplx-test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
                "mongrel_kv_page": bad_page,
            },
        )
        assert r_bad.status_code == 400, f"Failed to reject adversarial page {bad_page!r}"

    # Wrong system prompt fails 400!
    r_wrong_sys = client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "messages": [
                {"role": "system", "content": "Tampered system prompt."},
                {"role": "user", "content": "Hi"},
            ],
            "mongrel_kv_page": signed_page.name,
        },
    )
    assert r_wrong_sys.status_code == 400

    # Multi-page rejected!
    r_multi = client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "mongrel_kv_pages": [signed_page.name],
        },
    )
    assert r_multi.status_code == 400

    # pos_offset >= prompt_ids rejected pre-stream!
    r_off_oob = client.post(
        "/v1/chat/completions",
        json={
            "model": "mtplx-test-model",
            "stream": True,
            "messages": [
                {"role": "system", "content": "Strict system prompt."},
                {"role": "user", "content": "Hi"},
            ],
            "mongrel_kv": {"page": signed_page.name, "pos_offset": 9999},
        },
    )
    assert r_off_oob.status_code == 400

    # 9) Active paged_kv_quantization or S-Mode rejected 400!
    q8_state = _make_server_state(
        model=model,
        model_path=model_dir,
        allowed_dir=pages_dir,
        hmac_key=hmac_key,
        paged_kv_quantization="q8",
    )
    q8_client = TestClient(oa.create_app(q8_state))
    assert (
        q8_client.post(
            "/v1/chat/completions",
            json={
                "model": "mtplx-test-model",
                "messages": [
                    {"role": "system", "content": "Strict system prompt."},
                    {"role": "user", "content": "Hi"},
                ],
                "mongrel_kv_page": signed_page.name,
            },
        ).status_code
        == 400
    )

    smode_state = _make_server_state(
        model=model,
        model_path=model_dir,
        allowed_dir=pages_dir,
        hmac_key=hmac_key,
        compute_mode_wire="smode",
    )
    smode_client = TestClient(oa.create_app(smode_state))
    assert (
        smode_client.post(
            "/v1/chat/completions",
            json={
                "model": "mtplx-test-model",
                "messages": [
                    {"role": "system", "content": "Strict system prompt."},
                    {"role": "user", "content": "Hi"},
                ],
                "mongrel_kv_page": signed_page.name,
            },
        ).status_code
        == 400
    )


# ---------------------------------------------------------------------------
# 7. CLI Argument Parsing & Request Extraction Unit Checks
# ---------------------------------------------------------------------------

def test_cli_serve_and_openai_parser_flags(tmp_path: Path):
    # Direct server parser defaults to disabled.
    default_srv = oa.parse_args(["--warmup-tokens", "0"])
    assert default_srv.enable_mongrel_kv_dir is None
    assert default_srv.mongrel_kv_hmac_key is None
    assert default_srv.mongrel_kv_hmac_key_file is None

    # Direct server parser accepts all 3 opt-in flags.
    srv = oa.parse_args(
        [
            "--warmup-tokens",
            "0",
            "--enable-mongrel-kv-dir",
            str(tmp_path),
            "--mongrel-kv-hmac-key-file",
            str(tmp_path / "k.secret"),
        ]
    )
    assert srv.enable_mongrel_kv_dir == str(tmp_path)
    assert srv.mongrel_kv_hmac_key_file == str(tmp_path / "k.secret")

    # Public CLI `mtplx serve` & `mtplx start` parsers accept all 3 opt-in flags.
    parser = mtplx_cli.build_parser()
    for subcmd in ("serve", "start"):
        parsed = parser.parse_args(
            [
                subcmd,
                "--enable-mongrel-kv-dir",
                str(tmp_path),
                "--mongrel-kv-hmac-key",
                "my-secret",
            ]
        )
        assert parsed.enable_mongrel_kv_dir == str(tmp_path)
        assert parsed.mongrel_kv_hmac_key == "my-secret"

    # Parameter extraction rejects conflicting & malformed inputs.
    assert extract_mongrel_kv_request_params({}) is None
    with pytest.raises(MongrelKVValidationError, match="not both"):
        extract_mongrel_kv_request_params(
            {"mongrel_kv": {"page": "a.mkkv"}, "mongrel_kv_page": "b.mkkv"}
        )
    with pytest.raises(MongrelKVValidationError, match="Unknown key"):
        extract_mongrel_kv_request_params({"mongrel_kv": {"page": "a.mkkv", "extra": 1}})
    with pytest.raises(MongrelKVValidationError, match="pos_offset"):
        extract_mongrel_kv_request_params({"mongrel_kv": {"page": "a.mkkv", "pos_offset": True}})
    with pytest.raises(MongrelKVValidationError, match="pos_offset"):
        extract_mongrel_kv_request_params(
            {"mongrel_kv": {"page": "a.mkkv", "pos_offset": 0x1_0000_0000}}
        )

    # Server-level chat_template_args enabling thinking rejected.
    with pytest.raises(MongrelKVCompatibilityError, match="thinking"):
        enforce_mongrel_kv_thinking_disabled(
            {},
            server_args=SimpleNamespace(chat_template_args='{"enable_thinking": true}'),
        )

    # Regression checks: CHSP hybrid_override_pattern 'A' attention char & non-finite RoPE factor.
    from mtplx.mongrelkv import validate_mtplx_mongrelkv_compatibility

    conf_dir = _find_conformance_dir()
    if conf_dir is not None:
        chsp_loaded = mk.load_mongrelkv_page(
            "chsp_v2_int8_g32.chsp",
            allowed_dir=str(conf_dir / "positive"),
        )
        chsp_hdr = chsp_loaded.page.header
        pat_a = ("M" * int(chsp_hdr.n_mamba)) + ("A" * int(chsp_hdr.n_attn))
        state_a = SimpleNamespace(
            args=SimpleNamespace(paged_kv_quantization="off"),
            compute_mode=SimpleNamespace(wire_name="lossless"),
            smode_runtime_context=None,
            runtime=SimpleNamespace(
                config={
                    "num_key_value_heads": int(chsp_hdr.n_kv_heads),
                    "hybrid_override_pattern": pat_a,
                }
            ),
        )
        validate_mtplx_mongrelkv_compatibility(
            state_a, chsp_loaded, pos_offset=0, captured_token_origin=0
        )
        state_a_bad = SimpleNamespace(
            args=SimpleNamespace(paged_kv_quantization="off"),
            compute_mode=SimpleNamespace(wire_name="lossless"),
            smode_runtime_context=None,
            runtime=SimpleNamespace(
                config={
                    "num_key_value_heads": int(chsp_hdr.n_kv_heads),
                    "hybrid_override_pattern": pat_a + "A",
                }
            ),
        )
        with pytest.raises(MongrelKVCompatibilityError, match="hybrid_override_pattern"):
            validate_mtplx_mongrelkv_compatibility(
                state_a_bad, chsp_loaded, pos_offset=0, captured_token_origin=0
            )

        mkkv_loaded = mk.load_mongrelkv_page(
            "mkkv_v1_int4_g32.mkkv",
            allowed_dir=str(conf_dir / "positive"),
        )
        state_nan_rope = SimpleNamespace(
            args=SimpleNamespace(paged_kv_quantization="off"),
            compute_mode=SimpleNamespace(wire_name="lossless"),
            smode_runtime_context=None,
            runtime=SimpleNamespace(
                config={
                    "num_hidden_layers": 24,
                    "num_key_value_heads": int(mkkv_loaded.page.n_kv_heads),
                    "rope_scaling": {"rope_type": "linear", "factor": float("nan")},
                }
            ),
        )
        with pytest.raises(MongrelKVCompatibilityError, match="non-finite"):
            validate_mtplx_mongrelkv_compatibility(
                state_nan_rope, mkkv_loaded, pos_offset=16, captured_token_origin=0
            )


def test_gemma4_shared_kv_rollback_cache_offset_cli_forwarding_and_effective_tokens():
    """Regression coverage for:
    1) _clear_expired_prewindow_swa_caches clears Gemma4RollbackRotatingKVCache (non-RotatingKVCache subclass).
    2) validate_mtplx_mongrelkv_compatibility accounts for Gemma 4 num_kv_shared_layers.
    3) Gemma4TargetAdapter.cache_offset / cache_position use max offset across layers.
    4) _with_server_policy_args forwards all 3 MongrelKV CLI flags for `mtplx start`.
    5) _prefill_mongrel_kv_prompt_state binds effective context tokens including injected_tokens."""
    from mtplx.backends.gemma4_assistant import (
        Gemma4RollbackRotatingKVCache,
        Gemma4TargetAdapter,
    )
    from mtplx.commands.public import _with_server_policy_args
    from mtplx.mongrelkv import (
        _clear_expired_prewindow_swa_caches,
        validate_mtplx_mongrelkv_compatibility,
    )

    # 1) Gemma4RollbackRotatingKVCache must be reset when injected_tokens >= max_size
    rb = Gemma4RollbackRotatingKVCache(max_size=8, keep=0)
    rb.update_and_fetch(mx.ones((1, 1, 4, 4)), mx.ones((1, 1, 4, 4)))
    assert rb.offset == 4 and rb.keys is not None
    _clear_expired_prewindow_swa_caches([rb], injected_tokens=8, pos_offset=4)
    assert rb.keys is None and rb.values is None and rb.offset == 0
    assert getattr(rb, "_last_update", None) is None

    # 2) Gemma 4 num_kv_shared_layers: 42 total layers, 18 shared -> owning layers 0..23
    layer_types = ["sliding_attention"] * 42
    for lid in (5, 11, 17, 23, 29, 35, 41):
        layer_types[lid] = "full_attention"
    blob = _build_mkkv_page_bytes(
        version=2, scope=4, n_tokens=8, n_kv_heads=2, head_dim=32
    )
    parsed = mk.parse_mongrelkv_page(blob)
    loaded_fake = SimpleNamespace(page=parsed, format_name="mkkv")
    state_g4 = SimpleNamespace(
        args=SimpleNamespace(paged_kv_quantization="off"),
        compute_mode=SimpleNamespace(wire_name="lossless"),
        smode_runtime_context=None,
        runtime=SimpleNamespace(
            config={
                "num_hidden_layers": 42,
                "num_kv_shared_layers": 18,
                "layer_types": layer_types,
                "num_global_key_value_heads": 2,
                "global_head_dim": 32,
            }
        ),
    )
    validate_mtplx_mongrelkv_compatibility(
        state_g4, loaded_fake, pos_offset=0, captured_token_origin=0
    )

    # 3) Gemma4TargetAdapter.cache_offset and cache_position return max across layers
    adapter = object.__new__(Gemma4TargetAdapter)
    swa0 = Gemma4RollbackRotatingKVCache(max_size=8, keep=0)
    glob = KVCache()
    glob.offset = 64
    assert adapter.cache_offset([swa0, glob]) == 64
    assert adapter.cache_position([swa0, glob]) == 64

    # 4) _with_server_policy_args forwards all 3 MongrelKV CLI flags
    src = SimpleNamespace(
        enable_mongrel_kv_dir="/tmp/mk_pages",
        mongrel_kv_hmac_key="hexkey",
        mongrel_kv_hmac_key_file="/tmp/mk.key",
    )
    dst = _with_server_policy_args(SimpleNamespace(), src)
    assert dst.enable_mongrel_kv_dir == "/tmp/mk_pages"
    assert dst.mongrel_kv_hmac_key == "hexkey"
    assert dst.mongrel_kv_hmac_key_file == "/tmp/mk.key"

    # 5) _answer_room and _run_prefill_admission accept effective_prompt_tokens
    import inspect
    assert "effective_prompt_tokens" in inspect.signature(oa._answer_room).parameters
    assert (
        "effective_prompt_tokens"
        in inspect.signature(oa._prefill_admission_shed).parameters
    )
    assert (
        "effective_prompt_tokens"
        in inspect.signature(oa._run_prefill_admission).parameters
    )


def test_prepare_route_skips_redundant_resolve_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """prepare_route_mongrel_kv must rely on load_mongrelkv_page's confined open (no double open+fstat)."""
    import mtplx.mongrelkv as mk_mod

    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)
    page_path = _write_signed_bundle(
        tmp_path, "single_open", page_bytes, hmac_key=b"", system_prompt=None
    )
    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)

    assert not hasattr(mk_mod, "resolve_mongrelkv_page_path")

    def _fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("resolve_mongrelkv_page_path must not be called before load_mongrelkv_page")

    monkeypatch.setattr(mk, "resolve_mongrelkv_page_path", _fail_if_called)

    prepared = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "hello"}],
    )
    assert prepared is not None
    assert prepared.resolved_path == prepared.loaded_page.source_path
    assert prepared.resolved_path.resolve() == page_path.resolve()


def test_gemma4_30l_60l_e2b_scope8_and_fail_closed(tmp_path: Path):
    """scope_id=8 ('generic_global') works for 30L/60L/E2B and 24L page fails closed on 30L/60L."""
    import struct
    from mtplx.mongrelkv import (
        _load_mongrelkv_page_compat,
        _parse_mkkv_scope8_compat,
        validate_mtplx_mongrelkv_compatibility,
    )

    def _mk_scope8(
        ver: int, nkv: int, ntok: int, lids: list[int], hd: int, v1_glob: int = 1
    ) -> bytes:
        out = bytearray()
        out.extend(
            struct.pack(
                "<4sHBBHHIHH",
                b"MKKV",
                ver,
                8,
                0 if ver == 1 else 0xFF,
                0,
                nkv,
                ntok,
                len(lids),
                0,
            )
        )
        dlen = ntok * nkv * hd * 2
        payload = b"\x80\x3f" * (dlen // 2)
        for lid in lids:
            if ver == 1:
                out.extend(struct.pack("<HHBBIIII", lid, hd, v1_glob, 0, dlen, dlen, 0, 0))
            else:
                out.extend(struct.pack("<HHBBBBIIII", lid, hd, 1, 0, 0, 0, dlen, dlen, 0, 0))
            out.extend(payload)
            out.extend(payload)
        return bytes(out)

    # 30L, 60L, E2B accept scope_id=8 (with RoPE pos_offset > 0)
    for n_layers, n_shared, nkv, lids, ver in (
        (30, 0, 2, [5, 11, 17, 23, 29], 2),
        (60, 0, 4, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59], 1),
        (35, 20, 1, [4, 9, 14], 2),
    ):
        wire = _mk_scope8(ver, nkv, 4, lids, 512)
        page_path = tmp_path / f"g4_{n_layers}.mkkv"
        page_path.write_bytes(wire)
        loaded = _load_mongrelkv_page_compat(page_path.name, allowed_dir=tmp_path)
        assert loaded.page.scope == "generic_global"
        assert loaded.page.layer_ids == tuple(lids)
        assert not loaded.page.has_local_layers

        lt = ["sliding_attention"] * n_layers
        for idx in lids:
            lt[idx] = "full_attention"
        state = SimpleNamespace(
            args=SimpleNamespace(paged_kv_quantization="off"),
            compute_mode=SimpleNamespace(wire_name="lossless"),
            smode_runtime_context=None,
            runtime=SimpleNamespace(
                config={
                    "num_hidden_layers": n_layers,
                    "num_kv_shared_layers": n_shared,
                    "layer_types": lt,
                    "num_global_key_value_heads": nkv,
                    "num_key_value_heads": nkv * 4,
                    "global_head_dim": 512,
                }
            ),
        )
        validate_mtplx_mongrelkv_compatibility(
            state, loaded, pos_offset=8, captured_token_origin=0
        )

    # 24L fa_5_11_17_23 page MUST fail closed on Gemma 4 30L and 60L
    page_24l = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=4, n_kv_heads=2, head_dim=512)
    loaded_24l = SimpleNamespace(page=mk.parse_mongrelkv_page(page_24l), format_name="mkkv")
    lt30 = ["full_attention" if i in (5, 11, 17, 23, 29) else "sliding_attention" for i in range(30)]
    state_30 = SimpleNamespace(
        args=SimpleNamespace(paged_kv_quantization="off"),
        compute_mode=SimpleNamespace(wire_name="lossless"),
        smode_runtime_context=None,
        runtime=SimpleNamespace(
            config={
                "num_hidden_layers": 30,
                "layer_types": lt30,
                "num_global_key_value_heads": 2,
                "global_head_dim": 512,
            }
        ),
    )
    with pytest.raises(MongrelKVCompatibilityError, match="missing required global"):
        validate_mtplx_mongrelkv_compatibility(state_30, loaded_24l, pos_offset=0, captured_token_origin=0)

    # Negative scope_id=8 cases
    with pytest.raises(MongrelKVValidationError, match="strict_bolt_geometry"):
        _parse_mkkv_scope8_compat(_mk_scope8(2, 2, 2, [5, 11], 64), strict_bolt_geometry=True)
    for bad in (
        _mk_scope8(2, 2, 2, [11, 5], 64),
        _mk_scope8(1, 2, 2, [5, 11], 64, v1_glob=0),
        _mk_scope8(2, 2, 2, [], 64),
        _mk_scope8(2, 1, 1, list(range(65)), 32),
    ):
        with pytest.raises(MongrelKVValidationError):
            _parse_mkkv_scope8_compat(bad)


def test_scope8_fallback_path_and_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """I3 P0 regression: forced scope_id=8 fallback must use confined dirfd reads and valid kwargs."""
    import struct
    import mtplx.mongrelkv as mk_mod
    from mtplx.mongrelkv import _load_mongrelkv_page_compat

    def _mk_scope8_v2(nkv: int, ntok: int, lids: list[int], hd: int) -> bytes:
        out = bytearray()
        out.extend(
            struct.pack("<4sHBBHHIHH", b"MKKV", 2, 8, 0xFF, 0, nkv, ntok, len(lids), 0)
        )
        dlen = ntok * nkv * hd * 2
        payload = b"\x80\x3f" * (dlen // 2)
        for lid in lids:
            out.extend(struct.pack("<HHBBBBIIII", lid, hd, 1, 0, 0, 0, dlen, dlen, 0, 0))
            out.extend(payload)
            out.extend(payload)
        return bytes(out)

    wire = _mk_scope8_v2(1, 4, [5, 11, 17, 23], 64)
    hmac_key = b"scope8-fallback-secret"
    page_path = _write_signed_bundle(
        tmp_path,
        "scope8_fb",
        wire,
        hmac_key=hmac_key,
        system_prompt="Scope8 fallback prompt.",
    )
    good_sha = _sha256_hex(wire)
    good_crc = mk.compute_crc32(wire)

    def _simulate_older_mongrelkv(*_args: Any, **_kwargs: Any) -> Any:
        raise MongrelKVValidationError("Unknown MKKV scope_id 8")

    monkeypatch.setattr(mk_mod, "load_mongrelkv_page", _simulate_older_mongrelkv)

    loaded = _load_mongrelkv_page_compat(
        page_path.name,
        allowed_dir=tmp_path,
        hmac_key=hmac_key,
        expected_crc32=good_crc,
        expected_sha256=good_sha,
        require_manifest=True,
        require_checksum=True,
        decode_tensors=False,
    )
    assert loaded.page.scope == "generic_global"
    assert loaded.page.layer_ids == (5, 11, 17, 23)
    assert not loaded.page.has_decoded_tensors
    assert loaded.sha256 == good_sha
    assert loaded.crc32 == good_crc
    assert loaded.nbytes == len(wire)

    with pytest.raises(mk.MongrelKVIntegrityError):
        _load_mongrelkv_page_compat(
            page_path.name,
            allowed_dir=tmp_path,
            hmac_key=hmac_key,
            expected_crc32=good_crc ^ 1,
            expected_sha256=good_sha,
            require_manifest=True,
            require_checksum=True,
        )
    with pytest.raises(mk.MongrelKVIntegrityError):
        _load_mongrelkv_page_compat(
            page_path.name,
            allowed_dir=tmp_path,
            hmac_key=hmac_key,
            expected_crc32=good_crc,
            expected_sha256=("0" if good_sha[0] != "0" else "1") + good_sha[1:],
            require_manifest=True,
            require_checksum=True,
        )


def test_python_route_crc32_and_sha256_pins(tmp_path: Path):
    """I3: Python routes enforce expected_crc32 and expected_sha256 in object and flat forms."""
    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64)
    page_path = _write_signed_bundle(
        tmp_path,
        "pinned_route",
        page_bytes,
        hmac_key=b"",
        system_prompt="Pinned system prompt.",
    )
    good_sha = _sha256_hex(page_bytes)
    good_crc = mk.compute_crc32(page_bytes)
    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)

    # Object form with hex CRC32 + SHA-256 succeeds
    prep_obj = prepare_route_mongrel_kv(
        state,
        {
            "mongrel_kv": {
                "page": page_path.name,
                "expected_crc32": f"{good_crc:08x}",
                "expected_sha256": good_sha.upper(),
            }
        },
        endpoint="chat",
        messages=[
            {"role": "system", "content": "Pinned system prompt."},
            {"role": "user", "content": "hi"},
        ],
    )
    assert prep_obj is not None
    assert prep_obj.request_params.expected_crc32 == good_crc
    assert prep_obj.request_params.expected_sha256 == good_sha

    # Flat form with integer CRC32 + SHA-256 succeeds
    prep_flat = prepare_route_mongrel_kv(
        state,
        {
            "mongrel_kv_page": page_path.name,
            "mongrel_kv_crc32": good_crc,
            "mongrel_kv_sha256": good_sha,
        },
        endpoint="chat",
        messages=[
            {"role": "system", "content": "Pinned system prompt."},
            {"role": "user", "content": "hi"},
        ],
    )
    assert prep_flat is not None

    # Mismatched CRC32 fails closed
    with pytest.raises(mk.MongrelKVError):
        prepare_route_mongrel_kv(
            state,
            {
                "mongrel_kv": {
                    "page": page_path.name,
                    "expected_crc32": good_crc ^ 0xFF,
                    "expected_sha256": good_sha,
                }
            },
            endpoint="chat",
            messages=[
                {"role": "system", "content": "Pinned system prompt."},
                {"role": "user", "content": "hi"},
            ],
        )

    # Mismatched SHA-256 fails closed
    bad_sha = ("a" if good_sha[0] != "a" else "b") + good_sha[1:]
    with pytest.raises(mk.MongrelKVError):
        prepare_route_mongrel_kv(
            state,
            {
                "mongrel_kv_page": page_path.name,
                "mongrel_kv_expected_sha256": bad_sha,
            },
            endpoint="chat",
            messages=[
                {"role": "system", "content": "Pinned system prompt."},
                {"role": "user", "content": "hi"},
            ],
        )

    # Malformed & conflicting pin selectors fail closed
    for bad_req in (
        {"mongrel_kv": {"page": page_path.name, "expected_crc32": True}},
        {"mongrel_kv": {"page": page_path.name, "expected_crc32": "zzzzzzzz"}},
        {"mongrel_kv": {"page": page_path.name, "expected_sha256": "deadbeef"}},
        {"mongrel_kv": {"page": page_path.name, "crc32": good_crc, "expected_crc32": good_crc}},
        {"mongrel_kv": {"page": page_path.name, "sha256": good_sha, "expected_sha256": good_sha}},
        {"mongrel_kv_crc32": good_crc},
        {"mongrel_kv": {"page": page_path.name}, "mongrel_kv_sha256": good_sha},
    ):
        with pytest.raises(mk.MongrelKVError):
            extract_mongrel_kv_request_params(bad_req)


def test_zero_cpu_fp32_dequant_digest_immutable_and_hydrated_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """I6/I7: zero CPU FP32 dequant, TOCTOU-safe digest cache, opt-in immutable cache, bounded MLX cache."""
    from mongrelkv import mkkv as _mk_mkkv
    from mtplx.mongrelkv import (
        get_mtplx_mongrel_kv_cache,
        invalidate_mtplx_hydrated_cache,
        invalidate_mtplx_immutable_page_cache,
        warmup_mtplx_mongrel_kv_mlx,
    )

    model = _MiniGemma4Model(head_dim=64, sliding_window=6)
    page_bytes_a = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64, seed=11)
    page_bytes_b = _build_mkkv_page_bytes(version=2, scope=4, n_tokens=8, head_dim=64, seed=29)
    page_path = _write_signed_bundle(
        tmp_path, "cached_page", page_bytes_a, hmac_key=b"", system_prompt=None
    )
    # Pre-generate replacement bundle B before forbidding CPU FP32 dequant.
    stage_b = tmp_path / "_stage_b"
    stage_b.mkdir()
    _write_signed_bundle(
        stage_b, "cached_page", page_bytes_b, hmac_key=b"", system_prompt=None
    )
    bundle_a_bytes = {
        name: (tmp_path / name).read_bytes()
        for name in ("cached_page.mkkv", "cached_page.manifest.json", "cached_page.raw")
    }
    bundle_b_bytes = {
        name: (stage_b / name).read_bytes()
        for name in ("cached_page.mkkv", "cached_page.manifest.json", "cached_page.raw")
    }

    # Forbid CPU FP32 dequant during both preflight and delta_pos==0 MLX hydration.
    def _forbid_cpu_dequant(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("CPU FP32 dequantize_mkkv_tensor must not be called")

    monkeypatch.setattr(_mk_mkkv, "dequantize_mkkv_tensor", _forbid_cpu_dequant)
    monkeypatch.setattr(mk, "dequantize_mkkv_tensor", _forbid_cpu_dequant)

    # 1. Default mode: immutable_page_cache=False (TOCTOU-safe digest cache + hydrated MLX cache).
    state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)
    assert state.mongrel_kv_policy.immutable_page_cache is False

    prep1 = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "turn 1"}],
        tenant_id="tenant-alpha",
    )
    assert prep1 is not None
    assert not prep1.loaded_page.page.has_decoded_tensors
    pcache = get_mtplx_mongrel_kv_cache(state)
    assert pcache is not None
    assert pcache.stats["digest_misses"] == 1
    assert pcache.stats["digest_hits"] == 0

    _, _, hyd1 = hydrate_mtplx_prompt_cache(model, [1, 2, 3], prep1)
    assert hyd1.extra_metadata.get("hydrated_cache_hit") is False
    assert pcache.stats["hydrated_misses"] == 1

    # Second identical request hits BOTH TOCTOU-safe digest cache AND hydrated MLX cache.
    prep2 = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "turn 2"}],
        tenant_id="tenant-alpha",
    )
    assert prep2 is not None
    assert pcache.stats["digest_hits"] == 1
    _, _, hyd2 = hydrate_mtplx_prompt_cache(model, [1, 2, 3], prep2)
    assert hyd2.extra_metadata.get("hydrated_cache_hit") is True
    assert pcache.stats["hydrated_hits"] == 1

    # Different tenant MUST NOT share hydrated MLX cache entry.
    prep_other_tenant = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "turn 3"}],
        tenant_id="tenant-beta",
    )
    assert prep_other_tenant is not None
    _, _, hyd_beta = hydrate_mtplx_prompt_cache(model, [1, 2, 3], prep_other_tenant)
    assert hyd_beta.extra_metadata.get("hydrated_cache_hit") is False

    # Mutating page bytes on disk in default mode MUST be detected immediately (TOCTOU-safe):
    # 1) Tampering page without updating manifest fails closed immediately (no stale cache hit).
    page_path.write_bytes(page_bytes_b)
    with pytest.raises(mk.MongrelKVIntegrityError):
        prepare_route_mongrel_kv(
            state,
            {"mongrel_kv_page": page_path.name},
            endpoint="chat",
            messages=[{"role": "user", "content": "after tamper"}],
            tenant_id="tenant-alpha",
        )
    assert pcache.stats["digest_misses"] == 2

    # 2) Replacing the full bundle cleanly serves the new digest without stale reuse.
    for name, data in bundle_b_bytes.items():
        (tmp_path / name).write_bytes(data)
    prep_mut = prepare_route_mongrel_kv(
        state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "after clean replace"}],
        tenant_id="tenant-alpha",
    )
    assert prep_mut is not None
    assert prep_mut.loaded_page.sha256 == _sha256_hex(page_bytes_b)
    assert pcache.stats["digest_misses"] == 3

    # 2. Opt-in immutable_page_cache=True skips disk re-read on warm hit and still enforces pins.
    for name, data in bundle_a_bytes.items():
        (tmp_path / name).write_bytes(data)
    imm_state = _make_server_state(model=model, model_path=tmp_path, allowed_dir=tmp_path)
    imm_state.mongrel_kv_policy = MongrelKVServerPolicy.from_cli(
        enable_dir=tmp_path,
        immutable_page_cache=True,
        hydrated_cache_max_entries=4,
        hydrated_cache_max_bytes=64 * 1024 * 1024,
    )
    imm_state.mongrel_kv_cache = None
    prep_imm1 = prepare_route_mongrel_kv(
        imm_state,
        {"mongrel_kv_page": page_path.name},
        endpoint="chat",
        messages=[{"role": "user", "content": "imm 1"}],
        tenant_id="t1",
    )
    assert prep_imm1 is not None
    imm_cache = get_mtplx_mongrel_kv_cache(imm_state)
    assert imm_cache.stats["immutable_misses"] == 1

    _, _, hyd_imm1 = hydrate_mtplx_prompt_cache(model, [1, 2, 3], prep_imm1)
    assert hyd_imm1.extra_metadata.get("hydrated_cache_hit") is False

    prep_imm2 = prepare_route_mongrel_kv(
        imm_state,
        {
            "mongrel_kv": {
                "page": page_path.name,
                "expected_crc32": mk.compute_crc32(page_bytes_a),
                "expected_sha256": _sha256_hex(page_bytes_a),
            }
        },
        endpoint="chat",
        messages=[{"role": "user", "content": "imm 2"}],
        tenant_id="t1",
    )
    assert prep_imm2 is not None
    assert prep_imm2.raw_blob is None
    assert imm_cache.stats["immutable_hits"] == 1
    _, _, hyd_imm2 = hydrate_mtplx_prompt_cache(model, [1, 2, 3], prep_imm2)
    assert hyd_imm2.extra_metadata.get("hydrated_cache_hit") is True

    # Per-request bad CRC32 still fails closed on an immutable cache hit!
    with pytest.raises(mk.MongrelKVError):
        prepare_route_mongrel_kv(
            imm_state,
            {
                "mongrel_kv": {
                    "page": page_path.name,
                    "expected_crc32": mk.compute_crc32(page_bytes_a) ^ 1,
                }
            },
            endpoint="chat",
            messages=[{"role": "user", "content": "imm bad crc"}],
            tenant_id="t1",
        )

    assert invalidate_mtplx_immutable_page_cache(imm_state) == 1
    assert invalidate_mtplx_hydrated_cache(imm_state) == 1
    assert len(imm_cache.immutable_path_cache) == 0
    assert len(imm_cache.hydrated_cache) == 0

    # 3. Startup MLX dequant warmup (Issue 11) succeeds and is idempotent.
    w1 = warmup_mtplx_mongrel_kv_mlx(force=True)
    assert w1["mlx_available"] is True
    assert w1["warmed"] is True
    w2 = warmup_mtplx_mongrel_kv_mlx()
    assert w2["mlx_available"] is True
    assert w2["warmed"] is False
    assert w2.get("already_warmed") is True


def test_hydrated_cache_2gib_default():
    """Verify MTPLX default hydrated cache byte cap is 2 GiB (16 entries)."""
    import argparse

    from mtplx.cli import _add_mongrel_kv_args
    from mtplx.mongrelkv import (
        _DEFAULT_HYDRATED_CACHE_MAX_BYTES,
        _DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        MongrelKVServerPolicy,
    )

    two_gib = 2 * 1024 * 1024 * 1024
    assert _DEFAULT_HYDRATED_CACHE_MAX_BYTES == two_gib
    assert _DEFAULT_HYDRATED_CACHE_MAX_ENTRIES == 16

    pol = MongrelKVServerPolicy()
    assert pol.hydrated_cache_max_bytes == two_gib
    assert pol.hydrated_cache_max_entries == 16

    parser = argparse.ArgumentParser()
    _add_mongrel_kv_args(parser)
    ns = parser.parse_args([])
    assert ns.mongrel_kv_hydrated_cache_bytes == two_gib
    assert ns.mongrel_kv_hydrated_cache_entries == 16
