"""The FP16 sibling of a Qwen 4 pack through the whole server: what M1 and M2 owners will run.

A suite-sized pack of a shape with n-gram rows is built the release day's way (``test_cache_proof_shapes_tiny``:
the forge's lane with its 4-bit table, the grafted tower, the stamp), and its FP16 sibling is derived from it
(``mtplx/commands/forge_fp16.py``). The sibling is then served by the tree's own server, each process with its
own HOME and request log, all on one SSD folder, each running the cache proof cell: with the engine off, with it
on, and with every compiled verify call checked against the eager forward bit for bit
(``MTPLX_COMPILED_VERIFY=parity2``, the fixed-width lane's own parity instrument: its admission refuses
``parity``, whose eager double run it does not have). The same again with M2 routing: MLX choosing the kernels of GPU generation
14 and every MTPLX lane the paths of the Macs without tensor units (the M1-M4 rehearsal switch). Every round must
take the compiled verify step with the n-gram rows staged from the sibling's float16 table.

Needs the GPU and ``TINY_FLASH_NEXT_PACKS`` (for the real tokenizer); a big job.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest
from test_cache_proof_shapes_tiny import TOKENIZER, build_pack

from mtplx.backends import candidate_shapes
from mtplx.commands import forge_fp16
from mtplx.engine.tools import cache_proof

pytestmark = [
    pytest.mark.skipif(not mx.metal.is_available(), reason="the compiled verify step needs the GPU"),
    pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").is_file(), reason="set TINY_FLASH_NEXT_PACKS (the real tokenizer)"),
]

M2_ROUTING = {"MLX_METAL_GPU_ARCH": "applegpu_g14s", "MTPLX_FORCE_GPU_FAMILY_FALLBACK": "1"}
PARITY = {"MTPLX_COMPILED_VERIFY": "parity2"}
#: (boot, engine, environment), in order, on one SSD folder per routing.
BOOTS = {
    "this-mac": (("01-engine-off", "0", {}), ("02-engine-on", "auto", {}), ("03-parity", "0", PARITY)),
    "m2-routing": (("01-engine-on", "auto", M2_ROUTING), ("02-parity", "0", {**M2_ROUTING, **PARITY})),
}


def _safetensors(folder: Path) -> dict[str, dict[str, dict]]:
    return {str(path.relative_to(folder)): forge_fp16.read_header(path)[1] for path in sorted(folder.rglob("*.safetensors"))}


def _bytes(path: Path, info: dict) -> bytes:
    length, _ = forge_fp16.read_header(path)
    first, last = info["data_offsets"]
    with path.open("rb") as stream:
        stream.seek(8 + length + first)
        return stream.read(last - first)


@pytest.fixture(scope="module")
def sibling(tmp_path_factory):
    root = tmp_path_factory.mktemp("fp16")
    parent = build_pack(candidate_shapes.DENSE_NGRAM, root / "build")
    pack = root / "Qwen4-27B-MTPLX-Optimized-Speed-FP16"
    manifest = forge_fp16.derive(parent, pack, log=lambda _line: None)
    return parent, pack, manifest


@pytest.fixture(scope="module", params=sorted(BOOTS))
def window(request, sibling, tmp_path_factory):
    from cache_proof_server import run_isolated

    _parent, pack, _manifest = sibling
    root = tmp_path_factory.mktemp(f"fp16-{request.param}")
    results = {}
    for boot, engine, env in BOOTS[request.param]:
        results[boot] = run_isolated(pack=pack, window=root / "window", boot=boot, engine=engine, env=env)
    (root / "window" / "VERDICT.md").write_text(cache_proof.render_window(root / "window"))
    return request.param, root / "window", results


def test_the_sibling_is_its_parents_model_in_float16(sibling):
    parent, pack, manifest = sibling
    before, after = _safetensors(parent), _safetensors(pack)
    assert sorted(before) == sorted(after) and any("ngram" in name for name in after)
    for name, header in after.items():
        for tensor, info in header.items():
            if tensor == "__metadata__":
                continue
            assert info["dtype"] != "BF16", (name, tensor)
            old = before[name][tensor]
            assert info["shape"] == old["shape"] and info["data_offsets"] == old["data_offsets"]
            if old["dtype"] != "BF16":  # packed words and float32 state: the parent's bytes
                assert info["dtype"] == old["dtype"] and _bytes(pack / name, info) == _bytes(parent / name, old), (name, tensor)
    ngram = next(header for name, header in after.items() if "ngram" in name)
    assert (ngram["ngram.scales"]["dtype"], ngram["ngram.biases"]["dtype"], ngram["ngram.weight"]["dtype"]) == ("F16", "F16", "U32")
    assert manifest["summary"]["values"]["overflow"] == 0


def test_every_cache_case_holds_on_the_sibling(window):
    routing, _folder, results = window
    for boot, result in results.items():
        failing = {name: case["faults"] for name, case in result["cases"].items() if case["faults"]}
        assert failing == {}, (routing, boot)
        assert result["cases"]["image"]["ok"] is not None, (routing, boot, result["cases"]["image"])  # Law 1


def test_a_later_process_restores_the_siblings_conversations_with_their_answers(window):
    routing, _folder, results = window
    boots = list(results)
    for index, later in enumerate(boots[1:], start=1):
        restored = results[later]["cases"]["restart"]["restored"]
        assert [fact["saved_by"] for fact in restored] == boots[:index], (routing, later)
        assert all(fact["source"] == "ssd" and fact["same_answer"] for fact in restored), (routing, later, restored)


def test_every_round_takes_the_compiled_step_with_rows_staged_from_the_float16_table(window):
    routing, folder, results = window
    checked = 0
    for boot in results:
        rows = [json.loads(line) for line in (folder / boot / "requests.jsonl").read_text().splitlines() if line.strip()]
        verified = [row["compiled_verify"] for row in rows if (row.get("compiled_verify") or {}).get("compiled_calls")]
        assert verified, (routing, boot)
        for bank in verified:
            assert bank.get("fallback_calls", 0) == 0, (routing, boot, bank.get("fallback_reasons"))
            assert (bank.get("fixed_m4") or {}).get("aux_route") == "staged_sidecar", (routing, boot, bank.get("fixed_m4"))
        if "parity" in boot:
            assert sum(bank.get("parity2_calls", 0) for bank in verified) > 0, (routing, boot)
            assert sum(bank.get("parity2_divergent_calls", 0) for bank in verified) == 0, (routing, boot, [bank.get("parity2_first_divergence") for bank in verified])
            checked += 1
    assert checked == 1


def test_the_engine_replays_the_siblings_rounds(window):
    routing, _folder, results = window
    (boot,) = [name for name in results if name.endswith("engine-on")]
    steps = [s for s in results[boot]["steps"] if s["rounds"].get("reported") and s["rounds"]["rounds"]]
    replayable = sum(s["rounds"]["rounds"] - s["rounds"]["owed"] for s in steps)
    replayed = sum(s["rounds"]["engine"] for s in steps)
    assert replayable > 0 and replayed / replayable >= 0.9, (routing, replayed, replayable)
    assert all(not s["rounds"]["other"] for s in steps), [(s["label"], s["rounds"]["other"]) for s in steps if s["rounds"]["other"]]
