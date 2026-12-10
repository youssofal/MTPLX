"""Configuration, validation, and sidecar discovery for Inkling DFlash2 drafters."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

DFLASH2_MODE_ENV = "MTPLX_INKLING_DFLASH2"
DFLASH2_PATH_ENV = "MTPLX_INKLING_DFLASH2_PATH"
DFLASH2_QUANT_BITS_ENV = "MTPLX_INKLING_DFLASH2_BITS"
DFLASH2_TREE_WIDTH_ENV = "MTPLX_INKLING_DFLASH2_TREE_WIDTH"
SPECULATION_EXPLICIT_ENV = "MTPLX_SPECULATION_MODE_EXPLICIT"
DEFAULT_HF_REPO_ID = "incoai/Inkling-2-Mini-DFlash2"

_OFF_VALUES = ("", "0", "off", "false", "no", "none")
_ON_VALUES = ("1", "on", "true", "yes")
_VALID_QUANT_BITS = (4, 6, 8)
_VALID_SOFTCAP_MODES = ("before_correction", "after_correction")
_VALID_LAYER_TYPES = ("sliding_attention", "full_attention")
_IN_DIR_SUBDIR = "drafter"


def _int_field(mapping: dict[str, Any], key: str, *, default: int | None = None) -> int:
    raw = mapping.get(key, default)
    if raw is None:
        raise ValueError(f"Missing required DFlash2 config field: {key!r}")
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"DFlash2 config field {key!r} must be an integer, got {raw!r}")
    return int(raw)


def _float_field(mapping: dict[str, Any], key: str, *, default: float | None = None) -> float:
    raw = mapping.get(key, default)
    if raw is None:
        raise ValueError(f"Missing required DFlash2 config field: {key!r}")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"DFlash2 config field {key!r} must be a number, got {raw!r}")
    return float(raw)


def _contract_section(data: dict[str, Any]) -> dict[str, Any]:
    """Return merged DFlash2 contract fields (nested ``dflash_config`` overrides root)."""
    nested = data.get("dflash_config")
    merged: dict[str, Any] = {}
    for key in (
        "block_size",
        "mask_token_id",
        "target_layer_ids",
        "conv_group_size",
        "conv_kernel_size",
        "selector_rank",
        "selector_top_k",
        "selector_softcap_mode",
        "final_logit_softcapping",
        "output_multiplier",
    ):
        if key in data:
            merged[key] = data[key]
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


def is_dflash2_config(data: Any) -> bool:
    """Return True when ``data`` declares a DFlash2 draft model config."""
    if not isinstance(data, dict):
        return False
    archs = data.get("architectures")
    has_arch = isinstance(archs, list) and any(
        isinstance(a, str) and a == "DFlash2DraftModel" for a in archs
    )
    contract = _contract_section(data)
    has_triple = (
        isinstance(contract.get("block_size"), int)
        and isinstance(contract.get("mask_token_id"), int)
        and isinstance(contract.get("target_layer_ids"), list)
        and len(contract["target_layer_ids"]) > 0
    )
    if not has_triple:
        return False
    has_dflash2_modules = (
        isinstance(contract.get("selector_rank"), int) and contract["selector_rank"] > 0
    ) or (
        isinstance(contract.get("conv_kernel_size"), int) and contract["conv_kernel_size"] > 0
    )
    return bool(has_arch or has_dflash2_modules)


def dflash2_mode(default: str = "auto") -> str:
    """Resolve ``MTPLX_INKLING_DFLASH2`` into ``"auto"``, ``"on"``, or ``"off"``.

    - ``"auto"`` (default): gated on the resolved compute/speculation mode via
      :func:`dflash2_load_requested` (stays on bundled DSpark under default
      lossless; attaches DFlash2 under S-Mode or ``--speculation block-drafter``).
    - ``"on"``: explicitly request local DFlash2 discovery.
    - ``"off"``: disable DFlash2 even if S-Mode or a sidecar is present.
    """
    raw = os.environ.get(DFLASH2_MODE_ENV)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm == "auto":
        return "auto"
    if norm in _ON_VALUES:
        return "on"
    if norm in _OFF_VALUES:
        return "off"
    raise ValueError(
        f"{DFLASH2_MODE_ENV} must be auto, on, or off; got {raw!r}"
    )


def _is_non_lossless_compute_mode(raw: str | None) -> bool:
    if raw is None:
        return False
    text = str(raw).strip()
    if not text:
        return False
    try:
        from mtplx.engine.contracts import ComputeMode, parse_compute_mode

        return parse_compute_mode(text) != ComputeMode.LOSSLESS
    except Exception:
        norm = text.lower().replace("-", "_")
        return norm in {"smode_std", "smode_standard", "standard", "s_mode", "smode", "smode_extreme", "extreme", "on", "1", "true"}


def dflash2_load_requested(
    *,
    compute_mode: str | None = None,
    speculation_mode: str | None = None,
) -> tuple[bool, str]:
    """Return ``(should_discover, reason)`` for Inkling load-time DFlash2 discovery.

    On all Apple Silicon Macs (M1-M5+) with >= 32 GiB effective RAM, default
    lossless launches (``speculation=auto``, ``MTPLX_INKLING_DFLASH2``
    unset/``auto``) discover DFlash2 automatically and fall back cleanly to
    bundled DSpark when weights are absent/offline. Smaller (< 32 GiB) Macs
    stay on DSpark in default lossless unless explicitly opted in. Explicit
    ``--speculation mtp``/``off`` or ``MTPLX_INKLING_DFLASH2=off`` always
    selects DSpark; ambient/pack-supplied ``MTPLX_SPECULATION_MODE=block-drafter``
    without ``MTPLX_SPECULATION_MODE_EXPLICIT`` remains rejected under lossless.
    """
    env_mode = dflash2_mode(default="auto")
    if env_mode == "off":
        return False, "env_off"
    if env_mode == "on":
        return True, "env_on"

    raw_compute = (
        compute_mode
        if compute_mode is not None
        else os.environ.get("MTPLX_COMPUTE_MODE")
    )
    smode_active = _is_non_lossless_compute_mode(raw_compute)

    if speculation_mode is not None and str(speculation_mode).strip():
        norm_spec = str(speculation_mode).strip().lower().replace("_", "-")
        if norm_spec in {"off", "ar", "none", "mtp", "dspark"}:
            return False, f"speculation_{norm_spec}"
        if norm_spec in {"block-drafter", "block", "dflash2"}:
            return True, "speculation_block_drafter"
    else:
        env_spec = os.environ.get("MTPLX_SPECULATION_MODE")
        if env_spec is not None and str(env_spec).strip():
            norm_spec = str(env_spec).strip().lower().replace("_", "-")
            if norm_spec in {"off", "ar", "none", "mtp", "dspark"}:
                return False, f"speculation_{norm_spec}"
            if norm_spec in {"block-drafter", "block", "dflash2"}:
                explicit_opt_in = (
                    str(os.environ.get(SPECULATION_EXPLICIT_ENV) or "").strip().lower()
                    in _ON_VALUES
                )
                if smode_active or explicit_opt_in:
                    return True, "speculation_block_drafter"
                return False, "lossless_requires_smode_or_explicit_opt_in"

    if smode_active:
        return True, "s_mode"

    try:
        from mtplx.nax_detect import lossless_default_dflash2_eligible

        if lossless_default_dflash2_eligible("inkling2_loop"):
            return True, "lossless_default_dflash2"
    except Exception:
        pass

    return False, "lossless_default"


def dflash2_dir_has_weights(directory: str | os.PathLike[str]) -> bool:
    """Return True iff ``directory`` contains readable non-zero ``.safetensors`` weights."""
    root = Path(directory)
    if not root.is_dir():
        return False
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        shards = {
            name for name in weight_map.values() if isinstance(name, str) and name.strip()
        }
        if not shards:
            return False
        for name in shards:
            shard = root / name
            try:
                if not (shard.is_file() and shard.stat().st_size > 0):
                    return False
            except OSError:
                return False
        return True
    try:
        for candidate in root.glob("*.safetensors"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                return True
    except OSError:
        return False
    return False


_AUTO_QUANT_BITS: Any = object()


def _default_dflash2_quant_bits() -> int:
    """Default 4-bit on >=65-core dual-die GPUs, keeping original 8-bit on <=64 cores."""
    try:
        from mtplx.kernels.moe_persistent_m27 import gpu_core_count

        if int(gpu_core_count()) >= 65:
            return 4
    except Exception:
        pass
    return 8


def dflash2_quant_bits(default: int | None = _AUTO_QUANT_BITS) -> int | None:
    """Load-time affine quantization bit width for DFlash2 draft projections only.

    Controlled by ``MTPLX_INKLING_DFLASH2_BITS`` (``4``, ``6``, ``8``, or ``off``).
    Defaults to 4-bit group-64 on >=65-core GPUs (cutting 5-layer draft projection
    traffic from ~379 MB to ~201 MB per round) and keeps the original 8-bit group-64
    default on <=64-core Macs while leaving target model weights completely untouched.
    """
    raw = os.environ.get(DFLASH2_QUANT_BITS_ENV)
    if raw is None:
        return _default_dflash2_quant_bits() if default is _AUTO_QUANT_BITS else default
    norm = raw.strip().lower()
    if norm in _OFF_VALUES:
        return None
    try:
        bits = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"{DFLASH2_QUANT_BITS_ENV} must be off or one of {_VALID_QUANT_BITS}; got {raw!r}"
        ) from exc
    if bits not in _VALID_QUANT_BITS:
        raise ValueError(
            f"{DFLASH2_QUANT_BITS_ENV} must be off or one of {_VALID_QUANT_BITS}; got {bits}"
        )
    return bits


def configured_tree_width_cap() -> int | None:
    """Optional user ceiling from ``MTPLX_INKLING_DFLASH2_TREE_WIDTH``."""
    raw = os.environ.get(DFLASH2_TREE_WIDTH_ENV, "").strip()
    if not raw:
        return None
    try:
        width = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{DFLASH2_TREE_WIDTH_ENV} must be an integer >= 2; got {raw!r}"
        ) from exc
    if width < 2 or width > 32:
        raise ValueError(f"{DFLASH2_TREE_WIDTH_ENV} must be in [2, 32]; got {width}")
    return width


@dataclass(frozen=True)
class DFlash2Config:
    """Validated specification of an Inkling DFlash2 sidecar draft model."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    layer_types: tuple[str, ...]
    vocab_size: int
    unpadded_vocab_size: int | None
    is_causal: bool

    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    num_target_layers: int | None

    conv_group_size: int = 0
    conv_kernel_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0
    selector_softcap_mode: str = "before_correction"
    final_logit_softcapping: float = 0.0
    output_multiplier: float = 1.0
    dtype: str = "bfloat16"
    architectures: tuple[str, ...] = ("DFlash2DraftModel",)
    source_path: Path | None = None

    @property
    def num_draft_positions(self) -> int:
        return self.block_size - 1

    @property
    def conv_groups(self) -> int:
        if self.conv_group_size <= 0:
            return 0
        return self.hidden_size // self.conv_group_size

    @property
    def has_dynamic_conv(self) -> bool:
        return self.conv_kernel_size > 0 and self.conv_group_size > 0

    @property
    def has_selector(self) -> bool:
        return self.selector_rank > 0 and self.selector_top_k > 1

    @property
    def effective_vocab_size(self) -> int:
        if self.unpadded_vocab_size is not None:
            return min(self.vocab_size, self.unpadded_vocab_size)
        return self.vocab_size

    @property
    def kv_bytes_per_token(self) -> int:
        """Dense BF16 KV cache bytes per stored context token across all draft layers."""
        return self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 2

    @property
    def max_context_kv_bytes(self) -> int:
        """O(1) upper bound on persistent sliding ContextKv bytes at any sequence length."""
        return self.sliding_window * self.kv_bytes_per_token

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        source_path: Path | None = None,
        target_vocab_size: int | None = None,
    ) -> DFlash2Config:
        if not isinstance(data, dict):
            raise ValueError("DFlash2 config must be a JSON object")
        contract = _contract_section(data)

        is_causal = bool(data.get("is_causal", False))
        if is_causal:
            raise ValueError("DFlash2 requires bidirectional block attention (is_causal=false)")

        hidden_size = _int_field(data, "hidden_size")
        num_hidden_layers = _int_field(data, "num_hidden_layers")
        num_attention_heads = _int_field(data, "num_attention_heads")
        num_key_value_heads = _int_field(data, "num_key_value_heads", default=num_attention_heads)
        head_dim = _int_field(data, "head_dim")
        intermediate_size = _int_field(data, "intermediate_size")
        rms_norm_eps = _float_field(data, "rms_norm_eps", default=1e-6)
        vocab_size = _int_field(data, "vocab_size")

        rope_theta = 10000.0
        if "rope_theta" in data and data["rope_theta"] is not None:
            rope_theta = _float_field(data, "rope_theta")
        rope_params = data.get("rope_parameters")
        if isinstance(rope_params, dict) and rope_params.get("rope_theta") is not None:
            rope_theta = _float_field(rope_params, "rope_theta")

        raw_window = data.get("sliding_window")
        sliding_window = 0 if raw_window is None else _int_field(data, "sliding_window")

        raw_layer_types = data.get("layer_types")
        if raw_layer_types is None:
            default_lt = "sliding_attention" if sliding_window > 0 else "full_attention"
            layer_types = tuple(default_lt for _ in range(num_hidden_layers))
        else:
            if not isinstance(raw_layer_types, list) or len(raw_layer_types) != num_hidden_layers:
                raise ValueError(
                    f"layer_types length must match num_hidden_layers ({num_hidden_layers})"
                )
            for entry in raw_layer_types:
                if entry not in _VALID_LAYER_TYPES:
                    raise ValueError(f"Unsupported DFlash2 layer type: {entry!r}")
            layer_types = tuple(str(entry) for entry in raw_layer_types)

        if any(lt == "sliding_attention" for lt in layer_types) and sliding_window <= 0:
            raise ValueError("sliding_window must be > 0 when sliding_attention layers are present")

        block_size = _int_field(contract, "block_size")
        if block_size < 2:
            raise ValueError(f"DFlash2 block_size must be >= 2, got {block_size}")
        mask_token_id = _int_field(contract, "mask_token_id")
        if mask_token_id < 0 or mask_token_id >= vocab_size:
            raise ValueError(
                f"mask_token_id {mask_token_id} out of bounds for vocab_size {vocab_size}"
            )

        raw_tids = contract.get("target_layer_ids")
        if not isinstance(raw_tids, list) or not raw_tids:
            raise ValueError("DFlash2 target_layer_ids must be a non-empty ascending list")
        target_layer_ids = tuple(int(v) for v in raw_tids)
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0
            for v in raw_tids
        ):
            raise ValueError(f"Invalid target_layer_ids: {raw_tids!r}")
        for i in range(1, len(target_layer_ids)):
            if target_layer_ids[i] <= target_layer_ids[i - 1]:
                raise ValueError(
                    f"DFlash2 target_layer_ids must be strictly ascending, got {target_layer_ids}"
                )

        conv_group_size = _int_field(contract, "conv_group_size", default=0)
        conv_kernel_size = _int_field(contract, "conv_kernel_size", default=0)
        if (conv_group_size > 0) != (conv_kernel_size > 0):
            raise ValueError("conv_group_size and conv_kernel_size must be declared together")
        if conv_group_size > 0 and hidden_size % conv_group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by conv_group_size ({conv_group_size})"
            )

        selector_rank = _int_field(contract, "selector_rank", default=0)
        selector_top_k = _int_field(contract, "selector_top_k", default=0)
        if (selector_rank > 0) != (selector_top_k > 1):
            raise ValueError("selector_rank (> 0) and selector_top_k (> 1) must be declared together")

        softcap_mode = str(contract.get("selector_softcap_mode", "before_correction"))
        if softcap_mode not in _VALID_SOFTCAP_MODES:
            raise ValueError(
                f"selector_softcap_mode must be one of {_VALID_SOFTCAP_MODES}; got {softcap_mode!r}"
            )

        raw_cap = contract.get("final_logit_softcapping")
        final_logit_softcapping = 0.0 if raw_cap is None else float(raw_cap)
        if final_logit_softcapping < 0.0:
            raise ValueError(f"final_logit_softcapping must be >= 0, got {final_logit_softcapping}")

        output_multiplier = _float_field(contract, "output_multiplier", default=1.0)
        if output_multiplier <= 0.0:
            raise ValueError(f"output_multiplier must be > 0, got {output_multiplier}")

        if num_attention_heads <= 0 or num_key_value_heads <= 0 or num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by num_key_value_heads ({num_key_value_heads})"
            )

        raw_num_target = data.get("num_target_layers")
        num_target_layers = None if raw_num_target is None else int(raw_num_target)
        archs = tuple(str(a) for a in (data.get("architectures") or ("DFlash2DraftModel",)))

        unpadded = int(target_vocab_size) if target_vocab_size is not None else None
        if unpadded is not None and unpadded <= 0:
            raise ValueError(f"target_vocab_size must be > 0, got {target_vocab_size}")

        return cls(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            sliding_window=sliding_window,
            layer_types=layer_types,
            vocab_size=vocab_size,
            unpadded_vocab_size=unpadded,
            is_causal=is_causal,
            block_size=block_size,
            mask_token_id=mask_token_id,
            target_layer_ids=target_layer_ids,
            num_target_layers=num_target_layers,
            conv_group_size=conv_group_size,
            conv_kernel_size=conv_kernel_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            selector_softcap_mode=softcap_mode,
            final_logit_softcapping=final_logit_softcapping,
            output_multiplier=output_multiplier,
            dtype=str(data.get("dtype") or data.get("torch_dtype") or "bfloat16"),
            architectures=archs,
            source_path=source_path,
        )

    @classmethod
    def from_dir(
        cls,
        directory: str | os.PathLike[str],
        *,
        target_vocab_size: int | None = None,
    ) -> DFlash2Config:
        root = Path(directory)
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"DFlash2 config not found at {cfg_path}")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls.from_dict(data, source_path=root, target_vocab_size=target_vocab_size)

    def validate_against_target(
        self,
        target_text_config: dict[str, Any],
        *,
        num_layer_visits: int | None = None,
    ) -> None:
        """Validate shape and capture-tap compatibility against an Inkling target config."""
        target_hidden = int(target_text_config["hidden_size"])
        if self.hidden_size != target_hidden:
            raise ValueError(
                f"DFlash2 hidden_size ({self.hidden_size}) != target hidden_size ({target_hidden})"
            )
        target_vocab = int(
            target_text_config.get("unpadded_vocab_size")
            or target_text_config["vocab_size"]
        )
        padded_vocab = int(target_text_config["vocab_size"])
        if self.mask_token_id >= padded_vocab:
            raise ValueError(
                f"DFlash2 mask_token_id ({self.mask_token_id}) >= target vocab_size ({padded_vocab})"
            )
        if self.vocab_size < target_vocab:
            raise ValueError(
                f"DFlash2 codebook vocab_size ({self.vocab_size}) < target vocab ({target_vocab})"
            )
        if num_layer_visits is None:
            loop = target_text_config.get("loop_config")
            if isinstance(loop, dict):
                start = int(loop["core_start"])
                end = int(loop["core_end"])
                passes = int(loop["num_passes"])
                layers = int(target_text_config["num_hidden_layers"])
                num_layer_visits = start + (end - start) * passes + (layers - end)
            else:
                num_layer_visits = int(target_text_config["num_hidden_layers"])
        # Inkling captures post-residual hidden states at visit indices and final_norm at num_layer_visits.
        if self.target_layer_ids[-1] != num_layer_visits:
            raise ValueError(
                f"Inkling DFlash2 target_layer_ids must end at final_norm visit {num_layer_visits}; "
                f"got {self.target_layer_ids}"
            )
        if any(tid < 0 or tid > num_layer_visits for tid in self.target_layer_ids):
            raise ValueError(
                f"DFlash2 target_layer_ids {self.target_layer_ids} out of range [0, {num_layer_visits}]"
            )


def _probe_dflash2_dir(directory: Path, *, require_weights: bool = False) -> bool:
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not is_dflash2_config(data):
        return False
    if require_weights and not dflash2_dir_has_weights(directory):
        return False
    return True


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key in ("HF_HUB_CACHE",):
        val = os.environ.get(env_key, "").strip()
        if val:
            roots.append(Path(val))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / "Models" / "hf" / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in roots:
        if root not in seen:
            seen.add(root)
            unique.append(root)
    return unique


def resolve_hf_cache_snapshot(
    repo_id: str = DEFAULT_HF_REPO_ID,
    *,
    cache_roots: list[Path] | tuple[Path, ...] | None = None,
    require_weights: bool = False,
) -> Path | None:
    """Resolve a locally cached Hugging Face snapshot for ``repo_id`` without network calls."""
    folder = "models--" + repo_id.replace("/", "--")
    for root in (cache_roots if cache_roots is not None else _hf_cache_roots()):
        repo_dir = Path(root) / folder
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                rev = ref_main.read_text(encoding="utf-8").strip()
            except OSError:
                rev = ""
            if rev:
                candidate = snapshots_dir / rev
                if _probe_dflash2_dir(candidate, require_weights=require_weights):
                    return candidate
        candidates = sorted(
            (
                p
                for p in snapshots_dir.iterdir()
                if p.is_dir() and _probe_dflash2_dir(p, require_weights=require_weights)
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def resolve_dflash2_dir(
    model_dir: str | os.PathLike[str] | None = None,
    *,
    explicit_path: str | os.PathLike[str] | None = None,
    allow_hf_cache: bool = True,
    repo_id: str = DEFAULT_HF_REPO_ID,
    cache_roots: list[Path] | tuple[Path, ...] | None = None,
    require_weights: bool = False,
) -> Path | None:
    """Locate a DFlash2 sidecar directory in priority order.

    1. ``explicit_path`` argument (raises ``FileNotFoundError`` / ``ValueError`` if invalid).
    2. ``MTPLX_INKLING_DFLASH2_PATH`` environment variable.
    3. ``<model_dir>/drafter`` if its ``config.json`` declares ``DFlash2DraftModel``.
    4. Unique direct subdirectory of ``<model_dir>`` declaring DFlash2.
    5. Local HF cache snapshot for ``incoai/Inkling-2-Mini-DFlash2`` when ``allow_hf_cache=True``.
    """
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Explicit DFlash2 directory does not exist: {path}")
        if not _probe_dflash2_dir(path):
            raise ValueError(f"Directory does not contain a valid DFlash2 config.json: {path}")
        if require_weights and not dflash2_dir_has_weights(path):
            raise FileNotFoundError(f"DFlash2 directory is missing .safetensors weights: {path}")
        return path

    env_path = os.environ.get(DFLASH2_PATH_ENV, "").strip()
    if env_path:
        if env_path.lower() in _OFF_VALUES:
            return None
        path = Path(env_path).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"{DFLASH2_PATH_ENV} directory does not exist: {path}")
        if not _probe_dflash2_dir(path):
            raise ValueError(f"{DFLASH2_PATH_ENV} does not contain a valid DFlash2 config.json: {path}")
        if require_weights and not dflash2_dir_has_weights(path):
            raise FileNotFoundError(f"{DFLASH2_PATH_ENV} directory is missing .safetensors weights: {path}")
        return path

    if model_dir is not None:
        base = Path(model_dir)
        own = base / _IN_DIR_SUBDIR
        if _probe_dflash2_dir(own, require_weights=require_weights):
            return own
        if base.is_dir():
            matches = [
                child
                for child in sorted(base.iterdir())
                if child.is_dir()
                and child.name != _IN_DIR_SUBDIR
                and _probe_dflash2_dir(child, require_weights=require_weights)
            ]
            if len(matches) == 1:
                return matches[0]

    if allow_hf_cache:
        flat_name = repo_id.replace("/", "--")
        mtplx_roots = []
        env_models = os.environ.get("MTPLX_MODELS_DIR", "").strip()
        if env_models:
            mtplx_roots.append(Path(env_models).expanduser())
        mtplx_roots.append(Path.home() / ".mtplx" / "models")
        if cache_roots is None:
            for mroot in mtplx_roots:
                cand = mroot / flat_name
                if _probe_dflash2_dir(cand, require_weights=require_weights):
                    return cand
        return resolve_hf_cache_snapshot(
            repo_id=repo_id,
            cache_roots=cache_roots,
            require_weights=require_weights,
        )
    return None
