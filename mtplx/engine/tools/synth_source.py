"""A checkpoint as its publisher would upload it, for any candidate shape.

The census and the forge read upstream repositories: shards under the
publisher's tensor names and layouts (experts packed gate-with-up, the
convolutions channels-first, norm gains stored as their distance from one),
the n-gram table as shards, the draft head under ``mtp.``, the vision tower
under ``model.visual.``, all beneath a ``model_type`` of the publisher's
choosing.  No Qwen 4 repository exists to rehearse on, so this writes one for
any config:

* ``write``: seeded random tensors, for a suite-sized config.  What the tests
  take through the census and the forge into a pack that loads and runs.
* ``describe``: the same checkpoint as safetensors headers with no data
  behind them: every tensor's name, dtype and shape, which is all the census
  reads.  A release-sized checkpoint is a few hundred kilobytes this way.

Nothing here reads a model pack, and no output means anything as text.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

from mtplx.backends import candidate_shapes, signature

MARKER = "mtplx_synthetic_source"
SAMPLER = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
CHAT_TEMPLATE = (
    "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{%- endfor %}"
    "{#- <think> </think> <tool_call> </tool_call> <tool_response> -#}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}"
)

_NGRAM_SHARD = "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
_NGRAM_SHARDS = 2
_EXPERTS = ".mlp.switch_mlp."
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json")
_DTYPE_NAMES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "int64": "I64", "int32": "I32", "uint32": "U32"}


def tensors(config: Mapping[str, Any], *, seed: int = 0, draft_head: bool = True, vision: bool = True) -> dict[str, Any]:
    """Every tensor of the checkpoint ``config`` describes, under upstream
    names and layouts, as arrays nothing has evaluated yet."""

    import mlx.core as mx

    mx.random.seed(seed)
    out = _hyper_trunk(config, draft_head) if signature.is_qwen4(config) else _plain_trunk(config, draft_head)
    if vision:
        out.update(tower_tensors(config))
    return out


def _hyper_trunk(config: Mapping[str, Any], draft_head: bool) -> dict[str, Any]:
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP

    built = json.loads(json.dumps(dict(config)))
    if built["text_config"].get("ple_layer_ids"):
        built["text_config"]["ngram_sidecar"] = True  # the table is shards here, never a parameter
    model = Model(ModelArgs.from_dict(built))
    args = model.language_model.args

    out = _published(model)
    for layer in sorted(index - 1 for index in args.ple_layer_ids):
        table = model.layers[layer].ple.ple_embedding.ngram_embedding
        rows = int(table.rows)
        for index, count in enumerate(_split(rows, _NGRAM_SHARDS)):
            out[_NGRAM_SHARD.format(layer=layer, index=index)] = _random((count, int(table.dim)))
    if draft_head:
        head = _upstream(_parameters(Qwen4ExpMTP(args)), prefix_from="", prefix_to="")
        out.update({"mtp." + name: value for name, value in head.items()})
    return out


def _plain_trunk(config: Mapping[str, Any], draft_head: bool) -> dict[str, Any]:
    """The dense precedent's trunk: written without its draft head only,
    which is the case the release day's fallback has to be rehearsed on."""

    import mlx_lm.models.qwen3_5 as plain

    if signature.family(config) != signature.QWEN3_5 or draft_head:
        raise ValueError("a synthetic source is a hyper-connection trunk, or a plain dense trunk without its draft head")
    return _published(plain.Model(plain.ModelArgs.from_dict(dict(config))))


def _published(model: Any) -> dict[str, Any]:
    """A text model's parameters where a publisher puts them."""

    out = _upstream(_parameters(model), prefix_from="language_model.model.", prefix_to="model.language_model.")
    out["lm_head.weight"] = out.pop("language_model.lm_head.weight")
    return out


def tower_tensors(config: Mapping[str, Any]) -> dict[str, Any]:
    """The vision tower ``config`` declares, under a publisher's names; none without one."""

    if not isinstance(config.get("vision_config"), Mapping):
        return {}
    from mtplx.vision.qwen3_vl_tower import Qwen3VLVisionConfig, Qwen3VLVisionTower

    out = {}
    tower = Qwen3VLVisionTower(Qwen3VLVisionConfig.from_dict(dict(config["vision_config"])))
    for name, value in _parameters(tower).items():
        if name == "patch_embed.proj.weight":
            value = value.transpose(0, 4, 1, 2, 3)  # channels first, as a publisher stores it
        out["model.visual." + name] = value
    return out


def write(
    folder: Path | str,
    config: Mapping[str, Any],
    *,
    seed: int = 0,
    draft_head: bool = True,
    vision: bool = True,
    tokenizer_from: Path | str | None = None,
    shards: int = 3,
) -> Path:
    """The checkpoint on disk, with data.  For suite-sized configs."""

    import mlx.core as mx

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    made = tensors(config, seed=seed, draft_head=draft_head, vision=vision)
    index: dict[str, str] = {}
    names = list(made)
    for number in range(shards):
        chunk = {name: made[name] for name in names[number::shards]}
        if not chunk:
            continue
        filename = f"model-{number + 1:05d}-of-{shards:05d}.safetensors"
        mx.save_safetensors(str(folder / filename), chunk)
        index.update({name: filename for name in chunk})
    _write_small_files(folder, config, index, tokenizer_from=tokenizer_from)
    return folder


def describe(folder: Path | str, config: Mapping[str, Any], *, draft_head: bool = True, vision: bool = True) -> Path:
    """The checkpoint as headers only: names, dtypes and shapes, no data."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    made = tensors(config, draft_head=draft_head, vision=vision)
    header: dict[str, Any] = {"__metadata__": {MARKER: "headers only: no tensor data follows"}}
    offset = 0
    for name, value in made.items():
        dtype = _DTYPE_NAMES[str(value.dtype).rsplit(".", 1)[-1]]
        nbytes = int(value.size) * int(value.itemsize)
        header[name] = {
            "dtype": dtype,
            "shape": [int(dim) for dim in value.shape],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    filename = "model-00001-of-00001.safetensors"
    with (folder / filename).open("wb") as handle:
        handle.write(len(encoded).to_bytes(8, "little"))
        handle.write(encoded)
    _write_small_files(folder, config, {name: filename for name in made}, tokenizer_from=None)
    return folder


# ----------------------------------------------------------------- layouts


def _parameters(module: Any) -> dict[str, Any]:
    """The module's parameters with seeded random values in a publisher's dtypes."""

    import mlx.core as mx
    from mlx.utils import tree_flatten

    out = {}
    for name, value in tree_flatten(module.parameters()):
        if not mx.issubdtype(value.dtype, mx.floating) or name.endswith("A_log"):
            out[name] = value  # hash constants stay integer; the recurrence's decay stays float32
        else:
            out[name] = _random(tuple(value.shape))
    return out


def _random(shape: tuple[int, ...]) -> Any:
    import mlx.core as mx

    return (mx.random.normal(shape) * 0.03).astype(mx.bfloat16)


def _upstream(parameters: Mapping[str, Any], *, prefix_from: str, prefix_to: str) -> dict[str, Any]:
    """Runtime names and layouts back to the publisher's.

    The inverse of the loader's ``sanitize``, kept apart from it on purpose:
    a census that passes proves the loader maps this layout, not that two
    copies of one function agree.  Random values near zero are already a
    norm gain in its stored form (the distance from one).
    """

    import mlx.core as mx

    out: dict[str, Any] = {}
    experts: dict[str, dict[str, Any]] = {}
    for name, value in parameters.items():
        if prefix_from and name.startswith(prefix_from):
            name = prefix_to + name[len(prefix_from) :]
        if _EXPERTS in name:
            block, projection = name.split(_EXPERTS)
            experts.setdefault(block, {})[projection] = value
        elif name.endswith("ple.conv_weight"):
            out[name[: -len("conv_weight")] + "conv1d.weight"] = value.swapaxes(1, 2)
        elif name.endswith("linear_attn.conv1d.weight"):
            out[name] = value.swapaxes(1, 2)
        else:
            out[name] = value
    for block, parts in experts.items():
        # One tensor of every expert's gate rows followed by its up rows.
        out[f"{block}.mlp.experts.gate_up_proj"] = mx.concatenate(
            [parts["gate_proj.weight"], parts["up_proj.weight"]], axis=1
        )
        out[f"{block}.mlp.experts.down_proj"] = parts["down_proj.weight"]
    return out


def _split(total: int, parts: int) -> list[int]:
    base = total // parts
    return [base] * (parts - 1) + [total - base * (parts - 1)]


def _write_small_files(
    folder: Path, config: Mapping[str, Any], index: Mapping[str, str], *, tokenizer_from: Path | str | None
) -> None:
    published = dict(config)
    published[MARKER] = "random weights; never a model"
    (folder / "config.json").write_text(json.dumps(published, indent=1), encoding="utf-8")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {MARKER: True}, "weight_map": dict(sorted(index.items()))}, indent=1), encoding="utf-8"
    )
    (folder / "generation_config.json").write_text(json.dumps(SAMPLER, indent=1), encoding="utf-8")
    (folder / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
    vision = config.get("vision_config")
    if isinstance(vision, Mapping):
        (folder / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "patch_size": vision["patch_size"],
                    "merge_size": vision["spatial_merge_size"],
                    "temporal_patch_size": vision["temporal_patch_size"],
                }
            ),
            encoding="utf-8",
        )
    if tokenizer_from is not None:
        for name in _TOKENIZER_FILES:
            source = Path(tokenizer_from) / name
            if source.is_file():
                shutil.copy2(source, folder / name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("shape", choices=sorted(candidate_shapes.BY_NAME))
    parser.add_argument("--out", required=True, help="folder to write the checkpoint into")
    parser.add_argument("--release-size", action="store_true", help="release geometry, as headers only (no data)")
    parser.add_argument("--no-draft-head", action="store_true", help="a size that ships without MTP heads")
    parser.add_argument("--tokenizer-from", help="copy tokenizer files from this folder")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    shape = candidate_shapes.BY_NAME[args.shape]
    try:
        if args.release_size:
            folder = describe(args.out, shape.config(), draft_head=not args.no_draft_head)
        else:
            folder = write(
                args.out,
                shape.config(tiny=True),
                seed=args.seed,
                draft_head=not args.no_draft_head,
                tokenizer_from=args.tokenizer_from,
            )
    except ValueError as refusal:
        parser.error(str(refusal))
    print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
