"""What a start checks before it is ready, and what it leaves alone."""

import pytest

from mtplx.kernels import first_use, launch_cuts, moe_grouped_verify


def test_a_qwen4_start_leaves_the_dense_packs_kernels_alone(monkeypatch):
    launch_cuts.load_all()
    asked = []
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(launch_cuts, "_VERDICT", {})
    monkeypatch.setattr(launch_cuts, "_PROBES", {name: lambda name=name: asked.append(name) for name in launch_cuts.CUTS})
    launch_cuts.prove_all()
    assert "qsa_rows_attend" in asked and not launch_cuts.DENSE_TRUNK & set(asked)
    # A dense pack still proves its own on first use, and a renamed cut cannot fall out of the list unseen.
    assert all(launch_cuts.serves(name) for name in sorted(launch_cuts.DENSE_TRUNK))
    assert launch_cuts.DENSE_TRUNK <= set(asked)


def test_a_load_check_is_made_at_the_first_start_and_read_back_at_the_next(tmp_path):
    made = []

    @first_use.remembered("demo", lambda rows, seed: [rows, seed])
    def check(rows, seed):
        made.append(rows)
        if rows == 7:
            raise RuntimeError("the GPU was busy")
        return "one bit differs" if rows == 5 else None

    def start(identity):
        with first_use.loading(first_use.ProofCache(identity, tmp_path)):
            return [check(rows, 1) for rows in (2, 5)]

    assert start({"mac": 1}) == start({"mac": 1}) == [None, "one bit differs"]
    assert made == [2, 5]  # the refusal is read back too
    start({"mac": 2})  # another chip, macOS, build or pack
    assert check(2, 1) is None and made == [2, 5, 2, 5, 2]  # outside a load it always runs
    for _ in range(2):
        with first_use.loading(first_use.ProofCache({"mac": 1}, tmp_path)):
            assert "busy" in check(7, 1)
    assert made[-2:] == [7, 7]  # what could not finish is no answer


def _expert_start(proofs, wrong):
    """One start of three expert layers of one kind: the widths each ran its check at, and the widths it serves."""
    kinds, ran, serves = {}, [], []
    with first_use.loading(proofs):
        for index in range(3):
            own = moe_grouped_verify._Verdicts([], set(), set(), ({}, {}, {}))
            ran.append([])
            rows = list(range(1, 9))
            for m in moe_grouped_verify._widths_to_check(rows, lambda m: m > 3, kinds.get("kind"), own, [3, index, "kind"]):
                ran[-1].append(m)
                if (index, m) in wrong:
                    own.failures[0][m] = wrong[index, m]
                else:
                    own.passing.append(m)
            kinds.setdefault("kind", own)
            serves.append(own.passing)
    return ran, serves


def test_a_later_start_checks_one_expert_layer_and_reads_the_others_back(tmp_path):
    def start(wrong):
        return _expert_start(first_use.ProofCache({"mac": 1}, tmp_path), wrong)

    wrong = {(2, 1): "bit mismatch at M=1"}
    ran, serves = start(wrong)
    assert ran == [list(range(1, 9)), [1, 4], [1, 4, 2, 3, 5, 6, 7, 8]]
    assert start(wrong) == ([[1, 4], [], []], serves)
    # The Mac answers differently now: nothing it said before counts, for any layer.
    ran, serves = start({(0, 1): "bit mismatch at M=1"})
    assert ran[1:] == [[1, 2, 4], [1, 2, 4]] and serves[0] == list(range(2, 9))
    assert start({(0, 1): "bit mismatch at M=1"})[1] == serves


@pytest.mark.parametrize("why,kept", [("bit mismatch at M=2", True), ("RuntimeError: out of memory", False)])
def test_an_expert_width_that_could_not_be_checked_is_checked_again(tmp_path, why, kept):
    _expert_start(first_use.ProofCache({"mac": 1}, tmp_path), {(1, 1): why})
    ran, serves = _expert_start(first_use.ProofCache({"mac": 1}, tmp_path), {})
    assert (ran[1] == []) is kept and (1 in serves[1]) is not kept


def test_health_names_what_this_mac_refused(monkeypatch):
    from types import SimpleNamespace

    from mtplx.server import openai

    for ledger, empty in (("_VERDICT", {}), ("_DECLINED", {}), ("_AT_INSTALL", set())):
        monkeypatch.setattr(launch_cuts, ledger, empty)
    monkeypatch.setenv(launch_cuts.ENV, "a,-hc_mixer_row")
    launch_cuts._VERDICT.update(moe_shared="other bits", gdn_rows="", hc_mixer_row="switched off, so it is not missed")
    launch_cuts.declined("moe_grouped_verify", "bit mismatch at M=13 (auto)", at_install=True)
    launch_cuts.declined("moe_grouped_verify", "bit mismatch at M=13 (auto)", at_install=True)
    launch_cuts.declined("gdn_commit", "install: the decay differs")
    launch_cuts.declined("gdn_rows", "a call it was never meant for")
    assert openai._health_degradation_payload(SimpleNamespace())["refused_kernels"] == {
        "gdn_commit": ["install: the decay differs"], "moe_grouped_verify": ["bit mismatch at M=13 (auto)"], "moe_shared": ["other bits"],
    }
