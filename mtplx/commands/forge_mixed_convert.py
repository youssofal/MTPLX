"""Mixed-precision convert driver for Forge ``module_overrides`` recipes.

Runs as a subprocess of ``mtplx forge build`` so the conversion keeps the same
memory isolation as the flat ``mlx_lm convert`` lane. The recipe's
``module_overrides`` entries each carry a module-path ``suffix`` (matched with
``str.endswith``), optional ``layers`` (decoder indices parsed from
``.layers.<n>.`` in the path), and quantization params. First matching
override wins; unmatched quantizable modules fall back to the recipe body
params (``True`` from the predicate).

The predicate is called by ``mlx_lm.utils.quantize_model`` with
``(path, module)``; returning a dict routes those params to ``to_quantized``
and records the per-module entry in ``config["quantization"]``. An override
with ``"quantize": false`` returns ``False`` so sensitive modules remain in
their source precision.

A recipe's ``rounding`` is ``"plain"`` (the default: each group's whole range,
as ``mlx_lm`` rounds) or ``"clip"`` (each group's range chosen for the least
rounding error, ``mtplx.quant_rounding``); both write the same layout. Clipped
rounding evaluates each quantized module as soon as it is built, so its peak is
the quantized model plus one module's source, like plain rounding's.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Callable

from mtplx.quant_rounding import ROUNDINGS, clipping_predicate, evaluate_each_module

_LAYER_INDEX_RE = re.compile(r"\.layers\.(\d+)\.")


def build_predicate(recipe: dict[str, Any]) -> Callable[[str, Any], bool | dict[str, Any]]:
    raw_body_mode = str(recipe.get("body_mode") or "affine").strip().lower()
    # mlx.nn.Linear.to_quantized accepts affine/mxfp4/nvfp4 only; Hadamard
    # rotation is applied around affine quantization, not as a to_quantized mode.
    override_default_mode = "affine" if raw_body_mode == "hadamard" else raw_body_mode
    overrides: list[
        tuple[str, frozenset[int] | None, bool | dict[str, Any]]
    ] = []
    for entry in recipe.get("module_overrides") or []:
        if not isinstance(entry, dict):
            raise SystemExit("module_overrides entries must be objects")
        suffix = str(entry.get("suffix") or "").strip()
        if not suffix:
            raise SystemExit("module_overrides entries need a non-empty suffix")
        raw_layers = entry.get("layers")
        layer_set = (
            frozenset(int(index) for index in raw_layers) if raw_layers is not None else None
        )
        params: bool | dict[str, Any]
        if entry.get("quantize") is False:
            params = False
        else:
            params = {
                "bits": int(entry.get("bits") or 8),
                "group_size": int(entry.get("group_size") or 64),
                "mode": str(entry.get("mode") or override_default_mode),
            }
        overrides.append((suffix, layer_set, params))

    def predicate(path: str, module: Any) -> bool | dict[str, Any]:
        del module
        for suffix, layer_set, params in overrides:
            if not path.endswith(suffix):
                continue
            if layer_set is not None:
                match = _LAYER_INDEX_RE.search(path)
                if match is None or int(match.group(1)) not in layer_set:
                    continue
            return dict(params) if isinstance(params, dict) else params
        return True

    return predicate


_HADAMARD_EXCLUDED_SUFFIXES = ("embed_tokens", "lm_head")


def _set_module_by_path(root: Any, dotted_path: str, replacement: Any) -> None:
    parts = dotted_path.split(".")
    cur = root
    for part in parts[:-1]:
        if part.isdigit() and isinstance(cur, (list, tuple)):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    leaf = parts[-1]
    if leaf.isdigit() and isinstance(cur, list):
        cur[int(leaf)] = replacement
    elif isinstance(cur, dict):
        cur[leaf] = replacement
    else:
        setattr(cur, leaf, replacement)


def _hadamard_quantize_model_hook(
    stock_quantize_model: Callable[..., Any],
    *,
    body: dict[str, Any],
) -> Callable[..., Any]:
    """Explicit opt-in block-32 Hadamard rotated affine quantizer for ``mlx_lm`` trunks.

    Keeps ``embed_tokens``, ``lm_head``, and ``>= 8``-bit overrides unrotated
    so draft LM heads and embeddings keep their standard affine layout.
    """

    def wrapped(
        model: Any,
        config: dict[str, Any],
        group_size: int | None,
        bits: int | None,
        mode: str = "affine",
        quant_predicate: Callable[[str, Any], Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        import mlx.core as mx
        import mlx.nn as nn

        from mtplx.quant_hadamard import (
            HADAMARD_SIGNS_SUFFIX,
            HadamardRotatedQuantizedLinear,
            HadamardRotatedSwitchQuantizedLinear,
            hadamard_quantize_affine,
        )

        del mode
        eff_bits = int(bits or body["bits"])
        eff_group = int(group_size or body["group_size"])
        if eff_bits >= 8:
            raise SystemExit("Hadamard rotation applies to <8-bit builds only; use body_mode 'affine' for 8-bit")

        rotated_targets: dict[str, tuple[int, int]] = {}
        for path, module in model.named_modules():
            if not path or any(path == s or path.endswith(f".{s}") for s in _HADAMARD_EXCLUDED_SUFFIXES):
                continue
            is_lin = isinstance(module, nn.Linear)
            is_sw = type(module).__name__ == "SwitchLinear"
            if not (is_lin or is_sw):
                continue
            w = getattr(module, "weight", None)
            if w is None or getattr(w, "ndim", 0) not in (2, 3):
                continue
            decision = quant_predicate(path, module) if quant_predicate is not None else True
            if decision is False:
                continue
            if decision is True:
                m_bits, m_gs = eff_bits, eff_group
            elif isinstance(decision, dict):
                m_bits = int(decision.get("bits", eff_bits))
                m_gs = int(decision.get("group_size", eff_group))
                if m_bits >= 8:
                    continue
            else:
                continue
            in_dim = int(w.shape[-1])
            if in_dim % 32 != 0 or in_dim % m_gs != 0:
                continue
            rotated_targets[path] = (m_bits, m_gs)

        def non_rotated_predicate(path: str, module: Any) -> Any:
            if path in rotated_targets:
                return False
            return quant_predicate(path, module) if quant_predicate is not None else True

        model, config = stock_quantize_model(
            model,
            config,
            eff_group,
            eff_bits,
            mode="affine",
            quant_predicate=non_rotated_predicate,
        )

        quant_cfg = config.setdefault("quantization", {"bits": eff_bits, "group_size": eff_group, "mode": "affine"})
        hadamard_modules: dict[str, dict[str, Any]] = {}
        mod_map = dict(model.named_modules())
        for path in sorted(rotated_targets):
            m_bits, m_gs = rotated_targets[path]
            module = mod_map[path]
            w = module.weight
            res = hadamard_quantize_affine(
                w,
                bits=m_bits,
                group_size=m_gs,
                block_size=32,
                sign_mode="sandwich",
                seed=path,
                signs_dtype=mx.int8,
                als_iters=3,
            )
            if isinstance(module, nn.Linear):
                out_d, in_d = int(w.shape[0]), int(w.shape[1])
                qmod = nn.QuantizedLinear(
                    in_d,
                    out_d,
                    bias=("bias" in module and module.bias is not None),
                    group_size=m_gs,
                    bits=m_bits,
                    mode="affine",
                )
                qmod.weight = res.weight
                qmod.scales = res.scales
                qmod.biases = res.biases
                if "bias" in module and module.bias is not None:
                    qmod.bias = module.bias
                wrapper: Any = HadamardRotatedQuantizedLinear(
                    qmod,
                    block_size=32,
                    sign_mode="sandwich",
                    signs=res.signs,
                    signs_dtype=mx.int8,
                )
            else:
                from mlx_lm.models.switch_layers import QuantizedSwitchLinear

                n_exp, out_d, in_d = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
                qmod = QuantizedSwitchLinear(
                    in_d,
                    out_d,
                    n_exp,
                    bias=("bias" in module and module.bias is not None),
                    group_size=m_gs,
                    bits=m_bits,
                    mode="affine",
                )
                qmod.weight = res.weight
                qmod.scales = res.scales
                qmod.biases = res.biases
                if "bias" in module and module.bias is not None:
                    qmod.bias = module.bias
                wrapper = HadamardRotatedSwitchQuantizedLinear(
                    qmod,
                    block_size=32,
                    sign_mode="sandwich",
                    signs=res.signs,
                    signs_dtype=mx.int8,
                )
            mx.eval(res.weight, res.scales, res.biases, res.signs)
            _set_module_by_path(model, path, wrapper)
            quant_cfg[path] = {"bits": m_bits, "group_size": m_gs, "mode": "affine"}
            hadamard_modules[path] = {
                "axis": "in",
                "block_size": 32,
                "sign_mode": "sandwich",
                "signs_dtype": "int8",
            }
            del res
            mx.clear_cache()

        config["quantization_config"] = quant_cfg
        if hadamard_modules:
            config["hadamard"] = {
                "enabled": True,
                "block_size": 32,
                "sign_mode": "sandwich",
                "signs_dtype": "int8",
                "signs_suffix": HADAMARD_SIGNS_SUFFIX,
                "modules": hadamard_modules,
            }
        return model, config

    return wrapped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mtplx-forge-mixed-convert")
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--recipe-json", required=True)
    parser.add_argument("--dtype", default=None, choices=[None, "float16"], nargs="?")
    args = parser.parse_args(argv)

    recipe = json.loads(args.recipe_json)
    if not isinstance(recipe, dict):
        raise SystemExit("--recipe-json must decode to an object")
    raw_body_bits = recipe.get("body_bits")
    body_bits = int(4 if raw_body_bits is None else raw_body_bits)
    if body_bits <= 0:
        raise SystemExit("module_overrides recipes require body_bits > 0")
    raw_mode = str(recipe.get("body_mode") or "affine").strip().lower()
    body = {
        "bits": body_bits,
        "group_size": int(recipe.get("body_group_size") or 64),
        "mode": raw_mode,
    }
    if body["mode"] == "hadamard" and body["bits"] >= 8:
        raise SystemExit("Hadamard rotation applies to <8-bit builds only; use body_mode 'affine' for 8-bit")
    rounding = str(recipe.get("rounding") or "plain")
    if rounding not in ROUNDINGS:
        raise SystemExit(f"rounding must be one of {', '.join(ROUNDINGS)}, not {rounding!r}")
    predicate = build_predicate(recipe)
    if rounding == "clip" and body["mode"] != "hadamard":
        predicate = clipping_predicate(predicate, body=body)

    import importlib

    from mlx_lm.convert import convert

    renamed = _name_the_module_of_a_renamed_trunk(Path(args.source))
    # ``convert`` quantizes through its module's ``quantize_model``; clipped
    # rounding and explicit Hadamard opt-in hook that entry point cleanly.
    stock = importlib.import_module("mlx_lm.convert")
    quantize_model = stock.quantize_model
    q_mode = "affine" if body["mode"] == "hadamard" else body["mode"]
    if body["mode"] == "hadamard":
        stock.quantize_model = _hadamard_quantize_model_hook(quantize_model, body=body)
    elif rounding == "clip":
        stock.quantize_model = evaluate_each_module(quantize_model)
    try:
        convert(
            hf_path=args.source,
            mlx_path=args.destination,
            quantize=True,
            q_bits=body["bits"],
            q_group_size=body["group_size"],
            q_mode=q_mode,
            dtype=args.dtype,
            quant_predicate=predicate,
        )
    finally:
        stock.quantize_model = quantize_model
    if renamed:
        _write_the_pack_under_the_familys_name(Path(args.destination))
    return 0


def _name_the_module_of_a_renamed_trunk(source: Path) -> bool:
    """A plain trunk published under a new ``model_type`` has no module of
    that name in mlx-lm.  Its config's contents say which module reads it
    (``mtplx.backends.signature``); point the new name at that module for
    this process, so the converter builds the right model.  False when the
    source is under a name mlx-lm knows, or is not such a trunk."""

    from mtplx.backends import signature
    from mtplx.runtime import _install_architectures_declared_module_alias

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if signature.renamed_plain_trunk(config) is None:
        return False
    return _install_architectures_declared_module_alias(config)


def _write_the_pack_under_the_familys_name(destination: Path) -> None:
    """The pack carries the family's own ``model_type``: every name check in
    the product, and every released build, already serves it."""

    from mtplx.backends import signature

    path = destination / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(signature.under_own_name(config), indent=4, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
