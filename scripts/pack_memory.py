#!/usr/bin/env python3
"""How long a chat each pack has room for on a Mac: the engine's own memory plan, without loading anything.

    .venv/bin/python scripts/pack_memory.py               print it for every pack and every size of Mac
    .venv/bin/python scripts/pack_memory.py --collect     read the packs on Hugging Face again first

The plan is asked the way a server asks it when it starts (``ServerState``, mtplx/server/openai.py), for a Mac as
Apple sells it: no raised limit, Default mode, the separate drafter wherever ``drafter_choice`` uses it. What it needs
to know about the packs is in ``tests/fixtures/pack_memory.json``: their configs, the size of their weights, the header
of their n-gram table. ``tests/test_every_mac_has_room.py`` asks it for every Mac.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

FACTS = REPO_ROOT / "tests/fixtures/pack_memory.json"

# The sizes Macs come in, in GB.
MACS = (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)

# What a server of 3.2.0 reported in /health (26 December 2026) and no file says beforehand: the bytes the separate
# drafter takes with its cache, and what every Inkling chat holds beside its tokens (the engine's buffers and the
# arrays the load leaves behind), without that drafter and with it.
MEASURED = {
    "drafter": {"qwen4_moe": 488_131_072, "inkling2_loop": 689_633_792},
    "inkling_fixed": {"heads": 803_926_682, "drafter": 1_087_802_992},
}


def plan_on(pack: dict[str, Any], config: dict[str, Any], gib: int, *, drafts: bool = True) -> Any | None:
    """The plan a server makes for ``pack`` on a Mac with ``gib`` GB; None where the engine refuses the pack.

    ``drafts`` is False for a pack without heads that guess ahead, which needs less working memory.
    """

    from mtplx import memory_plan as mp
    from mtplx.backends import signature
    from mtplx.drafter_choice import choose_drafter
    from mtplx.server import openai as server

    ram = gib * mp.GIB
    placement = mp.expert_placement(config, pack["weights"], total_ram_bytes=ram)
    if placement is not None and placement.mode == "refuse":
        return None
    weights = pack["weights"] if placement is None else placement.resident_bytes
    kind = str(config.get("model_type") or "")
    block = choose_drafter(kind, memory_bytes=ram, tensor_units=False).uses_block
    text = config.get("text_config") or config

    floor = None
    if kind == "laguna":
        from mtplx.models.laguna_config import LAGUNA_S_2_1_MIN_RESIDENT_BYTES as floor
    elif placement is not None or signature.is_qwen4(config):
        floor = weights + server._resident_floor_margin_bytes(ram)

    inputs: dict[str, Any] = {
        "total_ram_bytes": ram,
        "wired_limit_bytes": 0,
        "model_weights_bytes": weights,
        "model_max_context": int(text.get("max_position_embeddings") or text.get("model_max_length") or 262_144),
        "kv_bytes_per_token": mp.dense_kv_bytes_per_token_from_config(config) or mp.DEFAULT_DENSE_KV_BYTES_PER_TOKEN,
        "aux_bytes_per_token": mp.qsa_aux_bytes_per_token_from_config(config),
        "mtp_history_bytes_per_token": mp.mtp_history_bytes_per_token_from_config(config),
        "resident_floor_bytes": floor,
        "tight_machine_measured": mp.measured_on_tight_machine(pack.get("contract"), weights),
        "ple_pinned_metadata_bytes": _table_in_memory(pack, weights, ram),
        "block_drafter_bytes": MEASURED["drafter"][kind] if block else 0,
    }
    if signature.is_nemochonk(config):
        inputs["fixed_cache_bytes"] = mp.gdn_state_bytes_from_config(config)
        head = mp.resolve_nemochonk_draft_head_layout(config, mtp_enabled=True)
        inputs["coarse_draft_vocab_bytes"] = int(head.shared_shortlist_bytes or 0)
    if kind == "inkling2_loop":
        runtime = _inkling(config)
        inputs["aux_bytes_per_token"] = runtime.draft_footprint.full_bytes_per_token
        inputs["fixed_cache_bytes"] = MEASURED["inkling_fixed"]["drafter" if block else "heads"]
        # What its attention copies per token on a chip without tensor units; an M5 copies nothing.
        inputs["attention_kv_copy_bytes_per_token"] = 4 * text["num_key_value_heads"] * text["head_dim"]
        server._family_reserve_inputs(runtime, inputs, mp.plan_memory)
    if not drafts and not block and inputs["aux_bytes_per_token"] == 0:
        inputs["runtime_transients_bytes"] = mp.ar_only_runtime_transients_bytes(config)
    if "runtime_transients_bytes" not in inputs:
        inputs["runtime_transients_bytes"] = mp.measured_runtime_transients_bytes(config, ram)
    plan = mp.plan_memory(**inputs)
    # A Mac below the floor does not load the pack at all (``_apply_metal_memory_caps``).
    if floor and floor + mp.system_reserve_bytes(ram) > ram:
        return None
    return plan


def _table_in_memory(pack: dict[str, Any], weights: int, ram: int) -> int:
    """Bytes of the n-gram table the loader keeps in memory, by its own rule: it reads the table's header, no more."""

    from mtplx.ple_row_gather import resolve_ple_pin_policy

    if not pack.get("table"):
        return 0
    at, header = 0, {}
    for name, (dtype, shape, size) in pack["table"].items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(header).encode()
    with tempfile.TemporaryDirectory() as folder:
        table = Path(folder) / "ngram-table.safetensors"
        table.write_bytes(struct.pack("<Q", len(raw)) + raw)
        rule = resolve_ple_pin_policy(total_ram_bytes=ram, model_weights_bytes=weights, ngram_path=table)
    return rule.meta_bytes if rule.pin_metadata else 0


def _inkling(config: dict[str, Any]) -> Any:
    """Inkling's runtime without its weights: what its own rules for the plan read."""

    import mlx.core as mx

    from mtplx.models.inkling.layout import cache_footprint, layer_visits
    from mtplx.models.inkling.runtime import InklingRuntime

    text, local = config["text_config"], set(config["text_config"]["local_layer_ids"])
    runtime = object.__new__(InklingRuntime)
    runtime.target_footprint = cache_footprint(text)
    runtime.draft_footprint = cache_footprint(config["mtp_config"], draft=True)
    runtime.model = SimpleNamespace(
        config=text,
        visit_order=layer_visits(text),
        layers=[SimpleNamespace(sliding=i in local) for i in range(text["num_hidden_layers"])],
        embed_tokens=SimpleNamespace(weight=SimpleNamespace(dtype=mx.bfloat16)),
    )
    return runtime


def rooms(sizes: Iterable[int] = MACS, facts: dict[str, Any] | None = None) -> dict[str, dict[int, int]]:
    """Every pack of the catalog: tokens of the longest chat on a Mac of each size, 0 where the pack does not fit."""

    from mtplx.model_catalog import OFFICIAL_CATALOG

    facts = facts or json.loads(FACTS.read_text())
    kept = {key: os.environ.pop(key) for key in list(os.environ) if key.startswith("MTPLX_")}
    try:
        found: dict[str, dict[int, int]] = {}
        for model in OFFICIAL_CATALOG:
            pack = facts["packs"][model.id]
            config = facts["configs"][pack["config"]]
            plans = {gib: plan_on(pack, config, gib, drafts=not model.ar_only) for gib in sizes}
            found[model.id] = {g: p.context_window_fit if p is not None and p.model_fits else 0 for g, p in plans.items()}
        return found
    finally:
        os.environ.update(kept)


# -- Reading the packs --------------------------------------------------------


def _get(url: str, first: int | None = None) -> bytes:
    import urllib.request

    ask = urllib.request.Request(url, headers={"User-Agent": "python", **({"Range": f"bytes=0-{first - 1}"} if first else {})})
    with urllib.request.urlopen(ask, timeout=60) as reply:
        return reply.read()


def _trimmed(config: dict[str, Any]) -> dict[str, Any]:
    """The config without what no memory rule reads: long lists of layers' formats, recipes, the picture tower."""

    keep = {k: v for k, v in config.items() if not isinstance(v, (dict, list)) or k in {
        "text_config", "mtp_config", "moe", "dsa", "gdp", "mtp", "layer_types", "sliding_window"}}
    packing = config.get("quantization")
    if isinstance(packing, dict) and str(config.get("model_type")) == "qwen4_exp":
        # Which experts can stay on the SSD depends on their own format; one entry stands for all when all are alike.
        kinds = {k: v for k, v in packing.items() if ".mlp.switch_mlp." in k}
        alike = {json.dumps(v, sort_keys=True) for v in kinds.values()}
        keep["quantization"] = json.loads(alike.pop()) if len(alike) == 1 else kinds
    if "mtplx_nemochonk_precision" in config:  # its draft heads need a table of their own unless the output is 4-bit
        keep["mtplx_nemochonk_precision"] = {"output.weight": config["mtplx_nemochonk_precision"].get("output.weight")}
    keep.update({k: config[k] for k in ("hadamard",) if k in config})
    return keep


def collect() -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    from mtplx.engine_session import _is_ngram_table_filename, _is_optional_drafter_path
    from mtplx.model_catalog import OFFICIAL_CATALOG

    def read(model: Any) -> tuple[str, dict[str, Any], dict[str, Any]]:
        repo = model.hf_model_id
        files = {f["path"]: f["size"] for f in json.loads(_get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")) if f["type"] == "file"}
        base = f"https://huggingface.co/{repo}/resolve/main"
        # Gemma is a pair of two models without a config at the top: the server then plans with the defaults, too.
        config = json.loads(_get(f"{base}/config.json")) if "config.json" in files else {}
        shards = {name: size for name, size in files.items() if name.endswith(".safetensors")}
        tables = [name for name in shards if _is_ngram_table_filename(Path(name).name)]
        pack: dict[str, Any] = {"weights": sum(
            size for name, size in shards.items()
            if name not in tables and not _is_optional_drafter_path(Path("/p"), Path("/p") / name))}
        for name in tables:
            raw = _get(f"{base}/{name}", 1 << 16)
            header = json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])
            for key, entry in header.items():
                if key != "__metadata__":
                    a, b = entry["data_offsets"]
                    old = pack.setdefault("table", {}).get(key)
                    pack["table"][key] = [entry["dtype"], entry["shape"], b - a + (old[2] if old else 0)]
        if "mtplx_runtime.json" in files:
            evidence = json.loads(_get(f"{base}/mtplx_runtime.json")).get("memory_evidence")
            if evidence:
                pack["contract"] = {"memory_evidence": {
                    "pack": {"weights_bytes": evidence["pack"]["weights_bytes"]},
                    "rows": [{"completed": r["completed"], "within_engine_budget": r["within_engine_budget"],
                              "planner": {"tight_machine": r["planner"].get("tight_machine")}}
                             for r in evidence["rows"] if (r.get("planner") or {}).get("tight_machine")][:1]}}
        return model.id, pack, config

    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(read, OFFICIAL_CATALOG))
    facts: dict[str, Any] = {"configs": {}, "packs": {}}
    for name, pack, config in found:
        small = _trimmed(config)
        for gib in MACS:  # nothing the plan reads may be lost
            assert _same(plan_on(pack, config, gib), plan_on(pack, small, gib)), (name, gib)
        pack["config"] = hashlib.sha256(json.dumps(small, sort_keys=True).encode()).hexdigest()[:8]
        facts["configs"][pack["config"]] = small
        facts["packs"][name] = pack
    return facts


def _same(a: Any, b: Any) -> bool:
    return (a is None) == (b is None) and (a is None or a.to_dict() == b.to_dict())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        FACTS.write_text(json.dumps(collect(), sort_keys=True, separators=(",", ":")) + "\n")
    print("GB".ljust(40), *(f"{gib:>9}" for gib in MACS))
    for name, room in rooms().items():
        print(name.ljust(40), *(f"{room[gib]:>9,}" for gib in MACS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
