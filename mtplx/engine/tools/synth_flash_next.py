"""A Flash-Next with the real pack's geometry and packing, random weights, in memory.

Kernel choice in this family is fenced by shape and by packing: the fused
projections need width 2,560, the routing kernels need 512 experts, the verify
lane needs the 48-layer geometry, and the quantized products pick their kernel
by bits and group size.  A model at tiny width launches other kernels, so it
cannot say what the real pack launches and cannot bit-test a kernel the real
pack runs.

This module builds the real geometry without the real weights:

* every tensor has the shape, dtype and packing a shipped pack gives it,
  filled with seeded random values in a sane range.  Two recipes
  (``RECIPES``): Optimized Speed (``Model.quant_predicate``: 4-bit group 32
  body; 8-bit group 64 embeddings, head, GDN output projection, router,
  shared expert and indexer projection) and Bare Speed (4-bit group 64 body,
  head and embeddings; 8-bit group 64 router and indexer projection only;
  its draft head keeps 4-bit group 32 experts, as the pack's sidecar does).
  Both keep the hyper-connection mixes and n-gram projections in bfloat16;
* the 48 layers alias the arrays of four (two GDN layers, the GDN layer with
  the n-gram layer, one attention layer), all MoE blocks alias one set of 512
  experts, and the embedding and the head alias one table, so the process
  holds about 3 GB where the pack holds 87;
* it is then loaded by ``mtplx.runtime.load`` itself (only the read from disk
  is replaced), with the environment the server stamps for the real pack, so
  sanitize-time fusion, the fixed verify route, the routing kernels and the
  draft head are installed by the product's own code.

``shape`` (wherever a model is built here) swaps Flash-Next's sizes for a
candidate shape's release sizes (``mtplx.backends.candidate_shapes``): the same
builder, with the width, the depth, routed experts or a dense MLP, n-gram
rows or none, and the head's depth all read from the shape's config.  That is
how a shape nobody has published yet gets its launch counts and kernel times.

Nothing here reads a model pack.  Outputs are meaningless as text; they are
real as arithmetic, which is what bit tests and launch counts need.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

MARKER = "mtplx_synthetic_flash_next"
REAL_NGRAM_BASE = 20_000_000

ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000,
    "rope_type": "default",
}

# The launch line `mtplx serve` resolves for Flash-Next Optimized Speed
# (2.12.3, dry run), minus host, port and paths.
SERVE_ARGV = [
    "--backend-id", "native_mtp", "--depth", "3", "--generation-mode", "mtp", "--profile", "turbo",
    "--reasoning-mode", "auto", "--preserve-thinking", "auto", "--verify-strategy", "batched",
    "--verify-core", "linear-gdn-from-conv-tape", "--draft-lm-head-bits", "4",
    "--draft-lm-head-group-size", "64", "--draft-lm-head-mode", "affine", "--scheduler-mode", "serial",
    "--model-id", "mtplx-flash-next-optimized-speed", "--paged-kv-quantization", "off",
    "--ssd-session-cache", "off", "--draft-temperature", "1.0", "--draft-top-p", "0.95",
    "--draft-top-k", "20", "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
    "--reasoning-parser", "qwen3", "--reasoning-effort", "xhigh",
]

#: The packs whose packing the synthetic model can carry, by catalog name.
OPTIMIZED_SPEED = "optimized-speed"
BARE_SPEED = "bare-speed"
RECIPES = (OPTIMIZED_SPEED, BARE_SPEED)

#: Modules every recipe keeps in bfloat16 (``Model.quant_predicate``'s list).
_KEEP_BF16 = (
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
    "ple.key_proj",
    "ple.value_proj",
    "ngram_embedding",
)
#: Bare Speed's only 8-bit trunk modules (its config.json: ``eight_bit``).
_BARE_EIGHT = ("mlp.gate", "indexer.index_qk_proj")


def _check_recipe(recipe: str) -> str:
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}; one of {RECIPES}")
    return recipe


def base_group_size(recipe: str) -> int:
    """The pack-wide group size of the 4-bit body."""

    return 64 if _check_recipe(recipe) == BARE_SPEED else 32


def trunk_rule(recipe: str, model):
    """``(path, module) -> False | True | {bits, group_size}`` for the recipe's trunk."""

    if _check_recipe(recipe) == OPTIMIZED_SPEED:
        return model.quant_predicate

    def predicate(path: str, module):
        if not hasattr(module, "to_quantized"):
            return False
        if any(path.endswith(s) or s in path for s in _KEEP_BF16):
            return False
        if any(path.endswith(s) for s in _BARE_EIGHT):
            return {"bits": 8, "group_size": 64}
        return True

    return predicate


def draft_head_rule(recipe: str, weight_key: str):
    """``(bits, group)`` of a draft-head weight (``mtp.``-less key), or None for bfloat16.

    Optimized Speed is the forge's rule.  Bare Speed's sidecar (read from the
    pack's safetensors header): experts 4-bit group 32, router and indexer
    projection 8-bit group 64, shared expert, its gate and the attention
    projections 4-bit group 64.
    """

    from mtplx.commands.forge_qwen4_exp import QSA_PROJ_SUFFIXES, mtp_module_rule

    if _check_recipe(recipe) == OPTIMIZED_SPEED:
        return mtp_module_rule(weight_key, mtp_bits=4, mtp_group=32, qsa_8bit=False)
    if "switch_mlp." in weight_key:
        return (4, 32)
    if any(weight_key.endswith(s + ".weight") for s in _BARE_EIGHT):
        return (8, 64)
    shared = ("shared_expert_gate", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj")
    if any(weight_key.endswith(s + ".weight") for s in (*shared, *QSA_PROJ_SUFFIXES)):
        return (4, 64)
    return None


def model_id(recipe: str, shape=None) -> str:
    """The catalog id of the pack the synthetic model stands for."""

    return f"mtplx-{shape.name if shape is not None else 'flash-next'}-{_check_recipe(recipe)}"


def serve_argv(recipe: str, shape=None) -> list[str]:
    """``SERVE_ARGV`` with the pack's catalog id."""

    argv = list(SERVE_ARGV)
    argv[argv.index("--model-id") + 1] = model_id(recipe, shape)
    return argv


def runtime_json(recipe: str, shape=None) -> dict[str, Any]:
    out = json.loads(json.dumps(RUNTIME_JSON))
    out["public_model_id"] = model_id(recipe, shape)
    return out


RUNTIME_JSON = {
    "arch_id": "qwen4-next",
    "mtp_contract": {
        "base_hidden_variant": "post_norm",
        "concat_order": "embedding_hidden",
        "hidden_variant": "post_norm",
        "mtp_position_mode": "cache",
        "mtp_quant_group_size": 64,
        "mtp_quant_mode": "affine",
    },
    "mtp_depth_max": 3,
    "mtp_sidecar": "prequantized-mlx-affine-qwen-moe-switch-mlx",
    "public_model_id": "mtplx-flash-next-optimized-speed",
    "recommended_profile": "turbo",
    "sampler": {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
}


def text_config(*, layers: int = 48, vocab: int = 248_320, ngram_base: int = 1024, shape=None) -> dict[str, Any]:
    """The text config of a pack at real geometry.

    Flash-Next's by default (``TextArgs`` defaults are its sizes); with
    ``shape`` (a ``candidate_shapes.Shape``), that candidate's release sizes
    under its own ``model_type``, which fixes the depth itself.
    """

    from mtplx.models.qwen4_exp import TextArgs

    if shape is None:
        args = TextArgs(
            num_hidden_layers=layers,
            vocab_size=vocab,
            ple_layer_ids=[2],
            ple_embed_dim=2560,
            ngram_vocab_size_base=ngram_base,
            ngram_sidecar=True,
            eos_token_id=248_044,
            rope_parameters=dict(ROPE),
        )
    else:
        published = dict(shape.text_config(), vocab_size=vocab, eos_token_id=248_044, rope_parameters=dict(ROPE))
        if published.get("ple_layer_ids"):
            published.update(ngram_vocab_size_base=ngram_base, ngram_sidecar=True)
        args = TextArgs.from_dict(published)
    cfg = asdict(args)
    cfg["dtype"] = "bfloat16"
    return cfg


def pack_config(text: dict[str, Any], quantization: dict[str, Any], shape=None) -> dict[str, Any]:
    sidecars = {"mtp_file": "mtp.safetensors"}
    if text.get("ple_layer_ids"):
        sidecars["ngram_file"] = "ngram-table.safetensors"
    return {
        "architectures": [shape.architecture if shape is not None else "Qwen4ExpForConditionalGeneration"],
        "model_type": shape.model_type if shape is not None else "qwen4_exp",
        "image_token_id": 248_056,
        "video_token_id": 248_057,
        "vision_start_token_id": 248_053,
        "vision_end_token_id": 248_054,
        "language_model_only": False,
        "tie_word_embeddings": False,
        "mlx_lm_extra_tensors": sidecars,
        "text_config": text,
        "quantization": quantization,
        "quantization_config": quantization,
        MARKER: {"note": "random weights, real geometry; never a model pack"},
    }


# ------------------------------------------------------------------ weights


class _Source:
    """Seeded random tensors in the packing MLX's affine quantizer writes."""

    def __init__(self, seed: int) -> None:
        self._seed = int(seed)
        self._n = 0

    def _rng(self) -> np.random.Generator:
        self._n += 1
        return np.random.default_rng([self._seed, self._n])

    def packed(self, shape: tuple[int, ...], bits: int, group: int):
        """``(weight, scales, biases)`` of a quantized ``[..., out, in]`` matrix.

        Values land in about +-1/sqrt(in), each group with its own range, as a
        quantized initialisation would.
        """

        import mlx.core as mx

        *lead, out, fan_in = shape
        if fan_in % group or (fan_in * bits) % 32:
            raise ValueError(f"cannot pack {shape} at {bits} bits, group {group}")
        rng = self._rng()
        words = rng.integers(0, 2**32, size=(*lead, out, fan_in * bits // 32), dtype=np.uint32)
        bound = 1.0 / math.sqrt(fan_in)
        span = bound * rng.uniform(0.7, 1.3, size=(*lead, out, fan_in // group)).astype(np.float32)
        scales = (2.0 * span / float(2**bits - 1)).astype(np.float32)
        biases = (-span).astype(np.float32)
        return (
            mx.array(words),
            mx.array(scales).astype(mx.bfloat16),
            mx.array(biases).astype(mx.bfloat16),
        )

    def dense(self, shape: tuple[int, ...], dtype):
        import mlx.core as mx

        bound = 1.0 / math.sqrt(shape[-1] if len(shape) < 3 else shape[1])
        values = self._rng().uniform(-bound, bound, size=shape).astype(np.float32)
        return mx.array(values).astype(dtype)

    def gain(self, shape: tuple[int, ...], dtype):
        import mlx.core as mx

        values = (1.0 + 0.1 * self._rng().standard_normal(shape)).astype(np.float32)
        return mx.array(values).astype(dtype)


_EXPERT = ".mlp.switch_mlp."


def _check_aliasing(args) -> None:
    """The aliasing below assumes Flash-Next's rhythm: three recurrent layers
    and an attention layer, repeated, with n-gram rows at the second layer or
    nowhere.  A model of another rhythm would alias the wrong arrays."""

    layer_types = list(args.layer_types)
    rhythm = ["linear_attention"] * 3 + ["full_attention"]
    if any(kind != rhythm[index % 4] for index, kind in enumerate(layer_types)) or len(layer_types) < 4:
        raise ValueError("the synthetic model aliases four layers: it needs three recurrent layers then an attention layer, repeated")
    if list(args.ple_layer_ids) not in ([], [2]):
        raise ValueError(f"the synthetic model keeps n-gram rows at the second layer or nowhere, not {list(args.ple_layer_ids)}")


def _layer_base(index: int, layer_types: list[str]) -> int:
    """The unique layer whose arrays layer ``index`` aliases."""

    if index < 4:
        return index
    if layer_types[index] != "linear_attention":
        return 3
    return 0 if (index // 4) % 2 == 0 else 2


def _module_weights(source: _Source, module, path: str, rule, shared: dict[str, Any]) -> dict[str, Any]:
    """Synthetic tensors of one module that carries a ``weight``."""

    import mlx.core as mx

    out: dict[str, Any] = {}
    shape = tuple(int(v) for v in module.weight.shape)
    if rule:
        bits, group = int(rule["bits"]), int(rule["group_size"])
        key = None
        if _EXPERT in path:
            # One set of experts for every MoE block; gate and up share one
            # tensor (they have the same shape), which the fused gate+up
            # module then reads twice.
            leaf = path.rsplit(".", 1)[1]
            key = ("expert", "gate_up" if leaf in ("gate_proj", "up_proj") else leaf, shape, bits, group)
        elif path.endswith("embed_tokens") or path.endswith("lm_head"):
            key = ("vocab", shape, bits, group)
        if key is not None and key in shared:
            packed = shared[key]
        else:
            packed = source.packed(shape, bits, group)
            if key is not None:
                shared[key] = packed
        out[f"{path}.weight"], out[f"{path}.scales"], out[f"{path}.biases"] = packed
        return out
    if path.endswith(".conv1d"):
        out[f"{path}.weight"] = source.dense(shape, mx.bfloat16)
    elif len(shape) == 1:
        out[f"{path}.weight"] = source.gain(shape, mx.bfloat16)
    else:
        out[f"{path}.weight"] = source.dense(shape, mx.bfloat16)
    return out


def synth_trunk_weights(
    model, *, seed: int, shared: dict[str, Any], recipe: str = OPTIMIZED_SPEED
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Weights for every trunk parameter, and the pack's quantization map."""

    import mlx.core as mx
    from mlx.utils import tree_flatten

    source = _Source(seed)
    args = model.language_model.args
    layer_types = list(args.layer_types)
    predicate = trunk_rule(recipe, model)
    base_group = base_group_size(recipe)
    modules = dict(model.named_modules())
    quantization: dict[str, Any] = {"group_size": base_group, "bits": 4, "mode": "affine"}
    weights: dict[str, Any] = {}
    unique: dict[str, dict[str, Any]] = {}  # tensors of the unique layers, by path below the layer

    def rule_for(path: str, module) -> dict[str, int] | None:
        decision = predicate(path, module)
        if decision is False:
            return None
        if isinstance(decision, dict):
            quantization[path] = {"bits": int(decision["bits"]), "group_size": int(decision["group_size"])}
            return decision
        return {"bits": 4, "group_size": base_group}

    layer_prefix = "language_model.model.layers."

    def layer_of(path: str) -> tuple[int | None, str]:
        if not path.startswith(layer_prefix):
            return None, path
        head, _, below = path[len(layer_prefix):].partition(".")
        return int(head), below

    # The four unique layers first; the layers that alias them afterwards.
    ordered = sorted(modules.items(), key=lambda item: ((layer_of(item[0])[0] or 0) >= 4, item[0]))
    for path, module in ordered:
        if "weight" not in module:
            continue
        index, below = layer_of(path)
        rule = rule_for(path, module) if hasattr(module, "to_quantized") else None
        if index is not None and index >= 4:
            base = _layer_base(index, layer_types)
            for name, value in unique[str(base)].items():
                if name.startswith(below + "."):
                    weights[f"{layer_prefix}{index}.{name}"] = value
            continue
        made = _module_weights(source, module, path, rule, shared)
        weights.update(made)
        if index is not None:
            bucket = unique.setdefault(str(index), {})
            for name, value in made.items():
                bucket[name[len(f"{layer_prefix}{index}."):]] = value

    # Parameters that are not a module's ``weight``: recurrence constants,
    # the n-gram layer's convolution and its hash tables.
    for key, value in tree_flatten(model.parameters()):
        if key in weights or key.rsplit(".", 1)[0] + ".scales" in weights:
            continue
        index = None
        if key.startswith(layer_prefix):
            head, below = key[len(layer_prefix):].split(".", 1)
            index = int(head)
            if index >= 4:
                base = _layer_base(index, layer_types)
                weights[key] = weights[f"{layer_prefix}{base}.{below}"]
                continue
        if key.endswith("ple.conv_weight"):
            weights[key] = source.dense(tuple(value.shape), mx.bfloat16)
        elif not mx.issubdtype(value.dtype, mx.floating) or key.endswith("A_log"):
            weights[key] = value  # hash tables stay integer; A_log stays float32
        else:
            weights[key] = value.astype(mx.bfloat16)
    return weights, quantization


def _alias_after_sanitize(weights: dict[str, Any], layer_types: list[str]) -> None:
    """After sanitize: aliasing layers read their unique layer's fused tensors.

    Sanitize concatenates projections per layer (gate with up, the GDN input
    projections).  The sources are shared tensors, so the results are equal,
    and one lazy concatenation per layer would be one buffer per layer.
    """

    prefix = "language_model.model.layers."
    for key in list(weights):
        if not key.startswith(prefix):
            continue
        head, _, below = key[len(prefix):].partition(".")
        index = int(head)
        if below.startswith("mlp.switch_mlp."):
            source = f"{prefix}0.{below}"
        elif index >= 4:
            source = f"{prefix}{_layer_base(index, layer_types)}.{below}"
        else:
            continue
        if source in weights:
            weights[key] = weights[source]


def build_model(
    config: dict[str, Any],
    *,
    seed: int = 7,
    workdir: Path | None = None,
    shared: dict | None = None,
    recipe: str = OPTIMIZED_SPEED,
):
    """The trunk, loaded the way ``mlx_lm.utils.load_model`` loads a pack."""

    import mlx.core as mx
    import mlx.nn as nn

    from mtplx.models.qwen4_exp import Model, ModelArgs

    shared = {} if shared is None else shared
    # The modules' own initial values stay for the parameters the builder does
    # not replace (hyper-connection mixes, recurrence constants): seed them,
    # so two processes build the same model bit for bit.
    mx.random.seed(seed)
    model = Model(ModelArgs.from_dict(config))
    _check_aliasing(model.language_model.args)
    weights, quantization = synth_trunk_weights(model, seed=seed, shared=shared, recipe=recipe)
    weights = model.sanitize(weights)
    _alias_after_sanitize(weights, list(model.language_model.args.layer_types))

    def predicate(path: str, module) -> Any:
        if path in quantization:
            return quantization[path]
        if not hasattr(module, "to_quantized"):
            return False
        return f"{path}.scales" in weights

    nn.quantize(model, group_size=base_group_size(recipe), bits=4, mode="affine", class_predicate=predicate)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    if workdir is not None and model.language_model.args.ple_layer_ids:
        write_ngram_sidecar(model, Path(workdir), seed=seed)
        model.post_weight_load(Path(workdir))
    object.__setattr__(model, "_mtplx_synth_shared", shared)
    object.__setattr__(model, "_mtplx_synth_quantization", quantization)
    object.__setattr__(model, "_mtplx_synth_recipe", recipe)
    return model


def write_ngram_sidecar(model, folder: Path, *, seed: int) -> Path:
    """A small n-gram table in the production layout (4-bit, group 32)."""

    import mlx.core as mx

    table = next(layer for layer in model.layers if "ple" in layer).ple.ple_embedding.ngram_embedding
    rows, dim = int(table.rows), int(table.dim)
    weight, scales, biases = _Source(seed + 1).packed((rows, dim), 4, 32)
    path = folder / "ngram-table.safetensors"
    mx.save_safetensors(
        str(path),
        {"ngram.weight": weight, "ngram.scales": scales, "ngram.biases": biases},
        metadata={"ngram_bits": "4", "ngram_group_size": "32", "rows": str(rows), "dim": str(dim)},
    )
    return path


def attach_synthetic_mtp(model, *, seed: int = 11, recipe: str | None = None) -> bool:
    """The draft head with the recipe the pack's sidecar carries (``draft_head_rule``).

    Optimized Speed: 4-bit group 32 experts and attention projections, 8-bit
    group 64 router, shared expert and indexer projection, bfloat16 elsewhere;
    its experts alias the trunk's, so the head adds its own attention layer
    only.  Bare Speed's head keeps 4-bit group 32 experts beside a group 64
    trunk, so it holds its own set of experts.
    """

    import mlx.core as mx
    import mlx.nn as nn

    from mtplx.models.qwen4_exp import Qwen4ExpMTP

    recipe = recipe or getattr(model, "_mtplx_synth_recipe", OPTIMIZED_SPEED)
    args = model.language_model.args
    shared = getattr(model, "_mtplx_synth_shared", {})
    mx.random.seed(seed)  # the head's own initial values, as in build_model
    mtp = Qwen4ExpMTP(args)
    source = _Source(seed)
    weights: dict[str, Any] = {}
    rules: dict[str, dict[str, int]] = {}
    for path, module in sorted(dict(mtp.named_modules()).items()):
        if "weight" not in module:
            continue
        rule = None
        if hasattr(module, "to_quantized"):
            decided = draft_head_rule(recipe, path + ".weight")
            if decided is not None:
                rule = {"bits": int(decided[0]), "group_size": int(decided[1])}
                rules[path] = rule
        weights.update(_module_weights(source, module, path, rule, shared))
    from mlx.utils import tree_flatten

    for key, value in tree_flatten(mtp.parameters()):
        if key not in weights and key.rsplit(".", 1)[0] + ".scales" not in weights:
            weights[key] = value.astype(mx.bfloat16) if mx.issubdtype(value.dtype, mx.floating) else value

    # As attach_mtp does: the expert block's gate and up as one pack each.
    from mtplx.models.qwen4_exp import _fuse_mtp_gate_up

    _fuse_mtp_gate_up(mtp, weights)
    nn.quantize(mtp, group_size=64, bits=8, class_predicate=lambda path, _module: rules.get(path, False))
    mtp.load_weights(list(weights.items()), strict=True)
    mtp.eval()
    model.language_model.mtp = mtp
    return True


# ------------------------------------------------------------- product load


class _Tokenizer:
    """Enough of a tokenizer for the runtime; token ids are the interface here."""

    eos_token_id = 248_044
    eos_token_ids = {248_044, 248_046}
    chat_template = None

    def decode(self, tokens, **_kwargs) -> str:
        return " ".join(str(int(token)) for token in tokens)

    def encode(self, text, **_kwargs) -> list[int]:
        return [int(part) for part in str(text).split() if part.isdigit()]


def lane_environment(pack: Path, *, recipe: str = OPTIMIZED_SPEED, shape=None) -> dict[str, str]:
    """What the server stamps into the environment for this pack, by its own code."""

    from mtplx.backends.registry import load_runtime_contract
    from mtplx.server import openai as server

    args = server.parse_args(["--model", str(pack), "--host", "127.0.0.1", "--port", "18499", *serve_argv(recipe, shape)])
    contract, _error = load_runtime_contract(pack)
    model_overrides = dict(contract.runtime_env_overrides or {}) if contract is not None else {}
    return dict(server._server_runtime_env_overrides(args, model_overrides))


def write_pack_stub(
    folder: Path, *, layers: int = 48, vocab: int = 248_320, recipe: str = OPTIMIZED_SPEED, shape=None
) -> dict[str, Any]:
    """The pack's small files: the config the product's predicates read."""

    from mtplx.models.qwen4_exp import Model, ModelArgs

    folder.mkdir(parents=True, exist_ok=True)
    real = text_config(layers=layers, vocab=vocab, ngram_base=REAL_NGRAM_BASE, shape=shape)
    # The quantization map is the recipe applied to the module tree; no tensor
    # is evaluated to compute it.
    skeleton = Model(ModelArgs.from_dict(pack_config(text_config(layers=layers, vocab=vocab, shape=shape), {}, shape)))
    quantization: dict[str, Any] = {"group_size": base_group_size(recipe), "bits": 4, "mode": "affine"}
    predicate = trunk_rule(recipe, skeleton)
    for path, module in skeleton.named_modules():
        if hasattr(module, "to_quantized"):
            decision = predicate(path, module)
            if isinstance(decision, dict):
                quantization[path] = {"bits": int(decision["bits"]), "group_size": int(decision["group_size"])}
    config = pack_config(real, quantization, shape)
    (folder / "config.json").write_text(json.dumps(config, indent=1))
    (folder / "mtplx_runtime.json").write_text(json.dumps(runtime_json(recipe, shape), indent=1))
    return config


def _install_arrays_cache_fix() -> None:
    """The server's first step: the leak-free GDN state container, everywhere.

    The server installs it before the model module is imported.  Here that
    module may already be loaded, holding the stock class by name, and the
    verify bank would then refuse the model's own containers.
    """

    import sys

    import mlx_lm.models.cache as cache_module

    from mtplx.arrays_cache_patch import install_arrays_cache_fix

    install_arrays_cache_fix()
    module = sys.modules.get("mtplx.models.qwen4_exp")
    if module is not None:
        module.ArraysCache = cache_module.ArraysCache


def load_runtime(
    workdir: Path | None = None,
    *,
    layers: int = 48,
    vocab: int = 248_320,
    seed: int = 7,
    mtp: bool = True,
    env: dict[str, str] | None = None,
    draft_head: bool = True,
    recipe: str = OPTIMIZED_SPEED,
    shape=None,
):
    """``mtplx.runtime.load`` on the synthetic model, as the server loads the pack.

    ``env`` is applied after the server's own stamps (use it to flip a switch
    under test).  ``recipe`` picks the pack whose packing it carries
    (``RECIPES``); ``shape`` a candidate shape at its release sizes instead
    of Flash-Next.  Returns ``(runtime, report)``.
    """

    _install_arrays_cache_fix()
    workdir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="mtplx-synth-"))
    config = write_pack_stub(workdir, layers=layers, vocab=vocab, recipe=recipe, shape=shape)

    from mtplx.profiles import apply_profile_env

    stamps = lane_environment(workdir, recipe=recipe, shape=shape)
    apply_profile_env("turbo", runtime_env_overrides=stamps)
    os.environ.setdefault("MTPLX_SSD_SESSION_CACHE", "off")
    for key, value in (env or {}).items():
        os.environ[key] = str(value)

    from mtplx import runtime as runtime_module
    from mtplx.mtp_patch import MTPContract

    shared: dict[str, Any] = {}

    def load_base(path: Path, loaded_config: dict[str, Any]):
        local = dict(loaded_config)
        if local["text_config"].get("ple_layer_ids"):
            local["text_config"] = dict(local["text_config"], ngram_vocab_size_base=1024)
        model = build_model(local, seed=seed, workdir=Path(path), shared=shared, recipe=recipe)
        # The sidecar read is the only part of attach_mtp replaced: the head is
        # built, quantized and published the same way.
        model.attach_mtp = lambda _path: attach_synthetic_mtp(model, seed=seed + 4, recipe=recipe)
        return model, _Tokenizer()

    original = runtime_module._load_base_model
    runtime_module._load_base_model = load_base
    try:
        rt = runtime_module.load(
            workdir,
            mtp=mtp,
            contract=MTPContract(mtp_quant_group_size=64, mtp_quant_mode="affine"),
        )
    finally:
        runtime_module._load_base_model = original

    report = {"stamps": stamps, "workdir": str(workdir), "config": config, "recipe": recipe}
    lane_plan = getattr(rt, "qwen4_lane_plan", None)
    if lane_plan is not None:
        report["lane_plan"] = lane_plan.report()
    if mtp and draft_head and getattr(rt, "mtp_enabled", False):
        from mtplx.draft_lm_head import _install_draft_lm_head

        report["draft_head"] = _install_draft_lm_head(rt, bits=4, group_size=64, mode="affine")
    return rt, report


# ------------------------------------------------------------------ a round


IMAGE_PAD = 248_056
IMAGE_TOKENS = 16
IMAGE_GRID = (1, 8, 8)


def image_prompt(*, seed: int = 1234, lead: int = 6, tail: int = 26, width: int = 2560):
    """``(ids, splice)`` of a prompt with one image in it.

    The image is the rows a vision tower would emit (seeded random rows at the
    model's width) spliced over its pad tokens, with the request's M-RoPE table
    and delta, the way the server hands an image turn to the decode loop.  No
    tower is built: everything after the tower is the product's.
    """

    import mlx.core as mx

    from mtplx.vision.mrope import build_mrope_positions
    from mtplx.vision.splice import VisionSplice

    rng = np.random.default_rng(seed)
    ids = [int(v) for v in rng.integers(1000, 200_000, size=lead)]
    ids += [IMAGE_PAD] * IMAGE_TOKENS
    ids += [int(v) for v in rng.integers(1000, 200_000, size=tail)]
    table, delta = build_mrope_positions(
        ids, image_token_id=IMAGE_PAD, image_grids=[IMAGE_GRID], spatial_merge_size=2
    )
    rows = mx.array(rng.standard_normal((IMAGE_TOKENS, width)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    mx.eval(rows)
    splice = VisionSplice(
        image_pad_token_id=IMAGE_PAD,
        embeddings=rows,
        image_digests=(1,),
        pad_counts=(IMAGE_TOKENS,),
        image_grids=(IMAGE_GRID,),
        mrope_table=mx.array(table),
        mrope_delta=int(delta),
    )
    return ids, splice


def generate(
    rt,
    *,
    prompt_tokens: int = 48,
    max_tokens: int = 24,
    seed: int = 1234,
    image: bool = False,
    **overrides,
):
    """One generation through the product loop with the server's arguments.

    ``image`` makes it an image turn (``image_prompt``).
    """

    import mtplx.generation as generation
    from mtplx.sampling import SamplerConfig

    native = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    rng = np.random.default_rng(seed)
    prompt = [int(v) for v in rng.integers(1000, 200_000, size=prompt_tokens)]
    if image:
        width = int(rt.model.language_model.args.hidden_size)
        prompt, splice = image_prompt(seed=seed, tail=max(8, prompt_tokens - 6 - IMAGE_TOKENS), width=width)
        overrides = dict(overrides, vision_splice=splice)
    kwargs: dict[str, Any] = dict(
        max_tokens=max_tokens,
        sampler=native,
        draft_sampler=native,
        speculative_depth=3,
        seed=seed,
        mtp_hidden_variant="post_norm",
        mtp_cache_policy="persistent",
        mtp_history_policy="committed",
        verify_strategy="batched",
        verify_core="linear-gdn-from-conv-tape",
        draft_core="stock",
        stop_token_ids=set(),
    )
    kwargs.update(overrides)
    return generation.generate_mtpk(rt, prompt, **kwargs)


def census_round(
    *,
    rounds: int = 6,
    backend: str = "auto",
    layers: int = 48,
    vocab: int = 248_320,
    prompt_tokens: int = 48,
    seed: int = 7,
    recipe: str = OPTIMIZED_SPEED,
    shape=None,
):
    """A census of steady rounds on the synthetic model, marked by phase."""

    import mlx.core as mx

    import mtplx.graphbank as graphbank
    from mtplx.backends.geometry import Geometry
    from mtplx.engine.tools import census

    rt, report = load_runtime(layers=layers, vocab=vocab, seed=seed, recipe=recipe, shape=shape)
    notes = [
        f"synthetic {shape.name if shape is not None else 'Flash-Next'} ({recipe} packing), layers aliasing 4: "
        + Geometry.from_config(report["config"]).describe(),
        "lane stamps: " + ", ".join(f"{k}={v}" for k, v in sorted(report["stamps"].items())),
    ]
    declined = (report.get("lane_plan") or {}).get("declined") or {}
    notes += [f"fast path this pack does not get: {name} ({verdict['why']})" for name, verdict in declined.items()]
    # Warm every kernel and trace outside the tape.
    generate(rt, prompt_tokens=prompt_tokens, max_tokens=3 * 4, seed=seed)

    tape = census.tape(backend)
    state = {"verify": 0, "draft": 0, "commit": 0}
    bank_cls = graphbank.CompiledVerifyBank
    real_forward = bank_cls._forward_installed_fixed_m4
    real_draft = rt.draft_mtp
    model = rt.model
    real_commit = model.commit_verified_window

    def forward(self, input_ids, *args, **kwargs):
        width = int(input_ids.shape[-1])
        tape.mark("state pending from the last round")
        mx.eval(self._fixed_m4_state_leaves())
        tape.mark(f"verify forward, {width} rows")
        state["verify"] += 1
        try:
            return real_forward(self, input_ids, *args, **kwargs)
        finally:
            tape.mark("accept and host")

    def draft(*args, **kwargs):
        tape.mark("draft steps")
        state["draft"] += 1
        return real_draft(*args, **kwargs)

    def commit(cache, *args, **kwargs):
        tape.mark("commit")
        state["commit"] += 1
        try:
            return real_commit(cache, *args, **kwargs)
        finally:
            mx.eval(graphbank.cache_array_tree(cache))
            tape.mark("accept and host")

    bank_cls._forward_installed_fixed_m4 = forward
    rt.draft_mtp = draft
    model.commit_verified_window = commit
    try:
        with tape:
            tape.mark("prefill and warmup rounds")
            out = generate(rt, prompt_tokens=prompt_tokens, max_tokens=4 * rounds, seed=seed + 1)
    finally:
        bank_cls._forward_installed_fixed_m4 = real_forward
        rt.draft_mtp = real_draft
        model.commit_verified_window = real_commit
    result = tape.result()
    stats = getattr(out, "stats", None)
    bank = ((getattr(stats, "graphbank", None) or {}).get("compiled_verify") or {}) if stats is not None else {}
    notes.append(
        f"rounds on the tape: {state['verify']} verify forwards, {state['draft']} draft steps, "
        f"{state['commit']} commits by replay; tokens {len(getattr(out, 'tokens', []) or [])}; "
        f"compiled verify calls {bank.get('compiled_calls')}, fallbacks {bank.get('fallback_calls')}"
    )
    notes.append("counts in each column are totals over those rounds; divide by the number of rounds")
    return result, notes


# ------------------------------------------------------------ fingerprints


def _checksum(array) -> list[int]:
    """Two position-sensitive 32-bit sums over an array's bytes, on the GPU."""

    import mlx.core as mx

    if array is None:
        return [0, 0, 0]
    unsigned = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint32}[array.dtype.size]
    flat = mx.contiguous(array).reshape(-1)
    words = (flat.astype(mx.uint8) if array.dtype == mx.bool_ else mx.view(flat, unsigned)).astype(mx.uint32)
    weights = (mx.arange(words.size, dtype=mx.uint32) % 65_521) + 1
    a, b = mx.sum(words), mx.sum(words * weights)
    mx.eval(a, b)
    return [int(words.size), int(a.item()), int(b.item())]


class _Done(Exception):
    pass


def fingerprint(
    *,
    rounds: int = 6,
    widths: tuple[int, ...] = (1, 2, 3, 5, 6, 7, 8, 9, 13, 17, 25),
    layers: int = 48,
    vocab: int = 248_320,
    seed: int = 7,
    prompt_tokens: int = 48,
    image: bool = False,
    recipe: str = OPTIMIZED_SPEED,
    shape=None,
) -> dict[str, Any]:
    """Checksums of everything a verify forward returns, round by round.

    ``rounds`` rounds of the product loop at the native sampler, then one
    forward of the installed verify step at each of ``widths`` rows (the way
    a copy window replays it).  Each record holds the checksums of the logits,
    the hidden stream, every state leaf and every capture.  Two runs that
    differ only in a switch must give equal records for that switch to be
    class A; the tokens of the rounds are compared too.
    """

    import mlx.core as mx

    import mtplx.graphbank as graphbank

    rt, report = load_runtime(layers=layers, vocab=vocab, seed=seed, recipe=recipe, shape=shape)
    records: list[dict[str, Any]] = []
    bank_cls = graphbank.CompiledVerifyBank
    real_forward = bank_cls._forward_installed_fixed_m4
    state = {"rounds": 0}

    def record(bank, tag: str, width: int, logits, hidden, cache) -> None:
        leaves = bank._fixed_m4_state_leaves()
        captures = []
        for entry in cache:
            for name in ("_mtplx_verify_rows", "_mtplx_verify_ple"):
                captures.extend(getattr(entry, name, None) or ())
        mx.eval(logits, hidden, *leaves, *captures)
        records.append(
            {
                "tag": tag,
                "width": width,
                "logits": _checksum(logits),
                "hidden": _checksum(hidden),
                "state": [_checksum(leaf) for leaf in leaves],
                "captures": [_checksum(c) for c in captures],
            }
        )

    def forward(self, input_ids, host_input_ids, completion_tokens, committed_count, cache):
        out = real_forward(self, input_ids, host_input_ids, completion_tokens, committed_count, cache)
        state["rounds"] += 1
        if "positions" not in state:
            delta = getattr(self, "_rope_delta_value", None)
            state["positions"] = "text" if delta is None else f"image, rotary delta {int(delta)}"
        record(self, f"round {state['rounds']}", int(input_ids.shape[-1]), out[0], out[1], cache)
        if state["rounds"] < rounds:
            return out
        # Other widths on the same bank: the verify step traced at that width,
        # fed like a copy window, with a ledger that covers what it writes.
        ledger = [int(t) for t in completion_tokens[: int(committed_count)]]
        ledger += [int(t) for t in host_input_ids]
        rng = np.random.default_rng(seed + 99)
        for width in widths:
            ids = [int(v) for v in rng.integers(1000, 200_000, size=width)]
            extra = real_forward(self, mx.array([ids]), tuple(ids), tuple(ledger), len(ledger), cache)
            record(self, f"extra {width} rows", width, extra[0], extra[1], cache)
            ledger += ids
        raise _Done()

    bank_cls._forward_installed_fixed_m4 = forward
    tokens: list[int] = []
    try:
        try:
            generate(
                rt,
                prompt_tokens=prompt_tokens,
                max_tokens=4 * (rounds + 4),
                seed=seed + 1,
                image=image,
                token_callback=lambda new: tokens.extend(int(t) for t in new),
            )
        except _Done:
            pass
    finally:
        bank_cls._forward_installed_fixed_m4 = real_forward
    from mtplx.kernels import launch_cuts

    return {
        "switch": os.environ.get(launch_cuts.ENV, ""),
        "recipe": recipe,
        "image": bool(image),
        "positions": state.get("positions"),
        "cuts": launch_cuts.report(),
        "tokens": tokens,
        "records": records,
    }


def compare_fingerprints(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    """Differences between two fingerprint runs; empty when they are the same bits."""

    problems: list[str] = []
    if left["tokens"] != right["tokens"]:
        problems.append("token streams differ")
    if len(left["records"]) != len(right["records"]):
        problems.append(f"record counts differ: {len(left['records'])} and {len(right['records'])}")
    for a, b in zip(left["records"], right["records"]):
        for key in ("logits", "hidden", "state", "captures"):
            if a[key] != b[key]:
                if isinstance(a[key][0], list):
                    bad = [i for i, (x, y) in enumerate(zip(a[key], b[key])) if x != y]
                    problems.append(f"{a['tag']}: {key} differ at leaves {bad[:8]} ({len(bad)} of {len(a[key])})")
                else:
                    problems.append(f"{a['tag']}: {key} differ")
    return problems


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if argv and argv[0] == "fingerprint":
        parser = argparse.ArgumentParser(description="Checksums of the verify forward's outputs, per round and width.")
        parser.add_argument("--out", required=True)
        parser.add_argument("--rounds", type=int, default=6)
        parser.add_argument("--widths", default="1,2,3,5,6,7,8,9,13,17,25")
        parser.add_argument("--image", action="store_true", help="an image turn (rows spliced in, M-RoPE delta)")
        parser.add_argument(
            "--prompt-tokens",
            type=int,
            default=48,
            help="context length; 16,384 or more puts the fixed bank on the rows-gather attention lane",
        )
        parser.add_argument("--recipe", choices=RECIPES, default=OPTIMIZED_SPEED, help="whose packing the model carries")
        parser.add_argument("--shape", help=_SHAPE_HELP)
        args = parser.parse_args(argv[1:])
        from mtplx.engine.tools import census

        census.refuse_if_held()
        widths = tuple(int(v) for v in args.widths.split(",") if v.strip())
        result = fingerprint(
            rounds=args.rounds, widths=widths, image=args.image, prompt_tokens=args.prompt_tokens, recipe=args.recipe,
            shape=_shape(args.shape),
        )
        Path(args.out).write_text(json.dumps(result))
        print(json.dumps({"records": len(result["records"]), "tokens": len(result["tokens"]),
                          "positions": result["positions"],
                          "cuts": {k: (v["proven"], v["engaged"], v["declined"]) for k, v in result["cuts"].items()}}))
        return 0
    if argv and argv[0] == "compare":
        left, right = (json.loads(Path(path).read_text()) for path in argv[1:3])
        problems = compare_fingerprints(left, right)
        print(json.dumps({"left_switch": left["switch"], "right_switch": right["switch"],
                          "records": len(left["records"]), "tokens": len(left["tokens"]),
                          "same_bits": not problems, "problems": problems[:20]}, indent=1))
        return 0 if not problems else 1
    parser = argparse.ArgumentParser(description="Build the synthetic Flash-Next and run a short generation.")
    parser.add_argument("--layers", type=int, default=48)
    parser.add_argument("--vocab", type=int, default=248_320)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--prompt-tokens", type=int, default=48)
    parser.add_argument("--recipe", choices=RECIPES, default=OPTIMIZED_SPEED, help="whose packing the model carries")
    parser.add_argument("--shape", help=_SHAPE_HELP)
    args = parser.parse_args(argv)
    from mtplx.engine.tools import census

    census.refuse_if_held()
    import mlx.core as mx

    from mtplx.engine import sites

    rt, report = load_runtime(layers=args.layers, vocab=args.vocab, recipe=args.recipe, shape=_shape(args.shape))
    out = generate(rt, max_tokens=args.max_tokens, prompt_tokens=args.prompt_tokens)
    stats = out.stats
    bank = (getattr(stats, "graphbank", None) or {}).get("compiled_verify") or {}
    print(json.dumps({
        "tokens": len(out.tokens),
        "active_gb": round(mx.get_active_memory() / 1e9, 2),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
        "stamps": report["stamps"],
        "lane_plan": report.get("lane_plan"),
        "compiled_verify": {k: bank.get(k) for k in ("calls", "compiled_calls", "fallback_calls", "traces")},
        "fixed_m4": bank.get("fixed_m4"),
        # What /health says of the engine: how many calls each site replayed, and why the others were not.
        "engine": sites.process_report(),
    }, indent=1, default=str))
    return 0


_SHAPE_HELP = "a candidate shape at its release sizes (mtplx.backends.candidate_shapes) instead of Flash-Next"


def _shape(name: str | None):
    from mtplx.backends import candidate_shapes

    return candidate_shapes.BY_NAME[name] if name else None


if __name__ == "__main__":
    raise SystemExit(main())
