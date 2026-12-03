"""The shared round's proof book (``fast.proofs``): a passed proof read by the next launch, everything else
proved again (CPU, no model)."""

import json
import os
from types import SimpleNamespace

import pytest

from mtplx import lane_explain
from mtplx.models.inkling.fast import proofs, routes, shared, shared_draft

IDENTITY = {"format": proofs.FORMAT, "pack_cache": {"build": "b1", "files": [["model.safetensors", 10, 7]]},
            "recipe": "r1", "macos": "26.4 (25E100)", "engine": "package", "switches": {}}
STEP = (8, False, (2,))
WIDE = (21, True, (8, 1))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in list(os.environ):
        if name.startswith(proofs.SWITCH_PREFIXES) or name in (proofs.BOOK_ENV, proofs.DIR_ENV):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(proofs, "_MEMORY", [])


def _book(tmp_path, identity=IDENTITY):
    return proofs.ProofBook(identity, tmp_path)


def test_a_passed_proof_is_read_by_the_next_launch(tmp_path):
    first = _book(tmp_path)
    assert first.state == "new" and first.verdict("step", STEP) is None
    with routes.capture_counts() as box:
        first.record("step", STEP, True)
        first.record("step", WIDE, True)
        first.record("draft", 3, True)
    assert box["proofs.book.proved.step"] == 2 and box["proofs.book.written"] == 3
    assert first.verdict("step", STEP) is True and first.report()["proved_this_launch"] == {"step": 2, "draft": 1}
    assert first.report()["reused_this_launch"] == {"step": 0, "draft": 0}
    saved = json.loads(first.path.read_text())
    assert saved["step"] == [[21, True, [8, 1]], [8, False, [2]]] and saved["draft"] == [3]
    second = _book(tmp_path)
    assert second.state == "read" and second.path == first.path
    assert second.report()["read"] == {"step": 2, "draft": 1}
    with routes.capture_counts() as box:
        assert second.verdict("step", STEP) is True and second.verdict("step", WIDE) is True
        assert second.verdict("step", STEP) is True                    # a key read once counts once
        assert second.verdict("draft", 3) is True and second.verdict("draft", 4) is None
    assert box["proofs.book.reused.step"] == 2 and box["proofs.book.reused.draft"] == 1
    assert second.report()["proved_this_launch"] == {"step": 0, "draft": 0}


def test_a_refusal_is_never_written(tmp_path):
    first = _book(tmp_path)
    first.record("step", STEP, False)
    assert first.verdict("step", STEP) is False
    assert not first.path.exists()
    first.record("step", WIDE, True)
    first.record("step", STEP, False)
    second = _book(tmp_path)
    assert second.verdict("step", STEP) is None and second.verdict("step", WIDE) is True


def test_a_changed_key_is_another_book(tmp_path):
    _book(tmp_path).record("step", STEP, True)
    for field, value in (("macos", "26.4 (25E101)"), ("recipe", "r2"), ("engine", "ab" * 32),
                         ("switches", {"MTPLX_INKLING_SHARED_GATHER": "0"}),
                         ("pack_cache", {"build": "b2", "files": [["model.safetensors", 10, 7]]})):
        other = _book(tmp_path, {**IDENTITY, field: value})
        assert other.path != _book(tmp_path).path and other.state == "new", field
        assert other.verdict("step", STEP) is None, field


def test_an_edited_book_is_set_aside_then_written_fresh(tmp_path, capsys):
    first = _book(tmp_path)
    first.record("step", STEP, True)
    saved = json.loads(first.path.read_text())
    saved["step"].append([32, False, [8, 8, 8, 8]])                    # a shape no launch proved
    first.path.write_text(json.dumps(saved))
    edited = _book(tmp_path)
    assert edited.state == "set_aside" and edited.why == "checksum"
    assert edited.verdict("step", STEP) is None and edited.verdict("step", (32, False, (8, 8, 8, 8))) is None
    assert "set aside (checksum)" in capsys.readouterr().out
    edited.record("step", WIDE, True)                                  # the next pass writes a fresh book
    fresh = _book(tmp_path)
    assert fresh.state == "read" and fresh.verdict("step", WIDE) is True
    assert fresh.verdict("step", STEP) is None and fresh.verdict("step", (32, False, (8, 8, 8, 8))) is None


@pytest.mark.parametrize("damage, why", [
    (lambda raw, _: raw[: len(raw) // 2], "not_json"),
    (lambda raw, _: b"", "not_json"),
    (lambda raw, _: b"[1, 2]", "format"),
    (lambda raw, _: json.dumps({**json.loads(raw), "extra": 1}).encode(), "layout"),
    (lambda raw, _: json.dumps({**json.loads(raw), "format": 2}).encode(), "format"),
    (lambda _raw, other: other, "identity"),
])
def test_a_book_cut_short_or_of_another_identity_is_set_aside(tmp_path, damage, why):
    book = _book(tmp_path)
    book.record("step", STEP, True)
    elsewhere = tmp_path / "elsewhere"
    other = proofs.ProofBook({**IDENTITY, "recipe": "r9"}, elsewhere)
    other.record("step", WIDE, True)
    book.path.write_bytes(damage(book.path.read_bytes(), other.path.read_bytes()))
    again = _book(tmp_path)
    assert again.state == "set_aside" and again.why == why
    assert again.verdict("step", STEP) is None and again.verdict("step", WIDE) is None


def test_an_entry_that_is_no_shape_sets_the_book_aside_even_with_its_checksum(tmp_path):
    book = _book(tmp_path)
    book.record("step", STEP, True)
    saved = json.loads(book.path.read_text())
    saved["step"].append([0, True])
    saved["checksum"] = proofs._checksum(saved["identity"], saved["step"], saved["draft"])
    book.path.write_text(json.dumps(saved))
    again = _book(tmp_path)
    assert again.state == "set_aside" and again.why == "entries" and again.verdict("step", STEP) is None


def test_the_switch_turns_the_book_off(tmp_path, monkeypatch):
    monkeypatch.setenv(proofs.BOOK_ENV, "0")
    monkeypatch.setenv(proofs.DIR_ENV, str(tmp_path))
    rt = SimpleNamespace(kernel_proofs=SimpleNamespace(identity=IDENTITY["pack_cache"]))
    book = proofs.book_for(rt)
    assert rt.shared_proofs is book and book.report()["enabled"] is False and book.why == "off"
    book.record("step", STEP, True)
    assert book.verdict("step", STEP) is True and list(tmp_path.iterdir()) == []


def test_a_verdict_holds_for_the_switches_it_was_proved_under(tmp_path, monkeypatch):
    book = _book(tmp_path)
    book.record("step", STEP, True)
    monkeypatch.setenv("MTPLX_INKLING_SHARED_GATHER", "0")
    assert book.verdict("step", STEP) is None
    book.record("step", WIDE, True)                       # under the new switches: memory only
    assert book.verdict("step", WIDE) is True and book.report()["switches_changed"] is True
    monkeypatch.delenv("MTPLX_INKLING_SHARED_GATHER")
    assert book.verdict("step", STEP) is True and book.verdict("step", WIDE) is None
    assert _book(tmp_path).verdict("step", WIDE) is None
    # the book's own switches are no kernel switches
    monkeypatch.setenv(proofs.DIR_ENV, str(tmp_path))
    assert book.verdict("step", STEP) is True


def test_books_and_verdicts_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(proofs, "MAX_BOOKS", 3)
    paths = []
    for i in range(5):
        book = _book(tmp_path, {**IDENTITY, "recipe": f"r{i}"})
        book.record("step", STEP, True)
        os.utime(book.path, (1_000_000 + i, 1_000_000 + i))
        paths.append(book.path)
    (tmp_path / "notes.txt").write_text("not a book")
    assert sorted(p.name for p in tmp_path.glob("*.json")) == sorted(p.name for p in paths[2:])
    assert (tmp_path / "notes.txt").exists()
    monkeypatch.setattr(proofs, "MAX_VERDICTS", 2)
    book = _book(tmp_path, {**IDENTITY, "recipe": "small"})
    with routes.capture_counts() as box:
        book.record("step", STEP, True)
        book.record("step", WIDE, True)
        book.record("draft", 2, True)
    assert box["proofs.book.full"] == 1 and book.verdict("draft", 2) is True
    assert _book(tmp_path, {**IDENTITY, "recipe": "small"}).verdict("draft", 2) is None


def test_a_book_that_cannot_be_written_keeps_its_proofs_in_memory(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    book = proofs.ProofBook(IDENTITY, blocker / "books")
    book.record("step", STEP, True)
    book.record("step", WIDE, True)
    assert book.verdict("step", STEP) is True and book.report()["write_failures"] == 2
    assert capsys.readouterr().out.count("could not be written") == 1


def test_a_runtimes_identity(monkeypatch):
    monkeypatch.setattr(proofs, "macos_build", lambda: "26.4 (25E100)")
    monkeypatch.setattr(proofs, "engine_identity", lambda: "package")
    monkeypatch.setenv("MTPLX_INKLING_STREAMS_ATTEND", "1")
    monkeypatch.setenv("MTPLX_PORT", "8080")                          # not a kernel switch
    model = SimpleNamespace(proof_pack=lambda device: (None, "recipe-digest"))
    rt = SimpleNamespace(kernel_proofs=SimpleNamespace(identity={"build": "b"}), model=model)
    identity, why = proofs.identity_of(rt)
    assert why is None and identity == {"format": proofs.FORMAT, "pack_cache": {"build": "b"},
                                        "recipe": "recipe-digest", "macos": "26.4 (25E100)", "engine": "package",
                                        "switches": {"MTPLX_INKLING_STREAMS_ATTEND": "1"}}
    assert proofs.identity_of(SimpleNamespace(kernel_proofs=SimpleNamespace(identity=None))) == (
        None, "no_pack_identity")
    monkeypatch.setattr(proofs, "macos_build", lambda: None)
    assert proofs.identity_of(rt) == (None, "no_macos_build")
    assert proofs.open_for(rt).report()["enabled"] is False


def test_the_shared_steps_verdicts_go_through_the_book(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "_CAP", {"rows": shared.MAX_ROWS})
    book = _book(tmp_path)
    key = shared.key_of([4, 4], attend=True)
    assert shared.verdict(key, book) is None
    with routes.capture_counts() as box:
        shared.record_verdict(key, True, None, book)
        shared.record_dispatch_refusal(9, "test", shared.key_of([5, 4], attend=True), book)
    assert box["shared.proof.r8a2.proved"] == 1
    assert _book(tmp_path).verdict("step", tuple(key)) is True
    assert _book(tmp_path).verdict("step", tuple(shared.key_of([5, 4], attend=True))) is None
    assert shared.verdict(key) is None                                 # the process's memory book is another book


def test_a_drafter_count_read_from_the_book_is_not_proved_again(tmp_path, monkeypatch):
    first = _book(tmp_path)
    first.record("draft", 2, True)
    checked = []
    monkeypatch.setattr(shared_draft, "_propose", lambda drafter, target, plans: ["got"] * len(plans))
    monkeypatch.setattr(shared_draft, "_check", lambda *a: checked.append(len(a[2])) or (True, None))
    assert shared_draft.propose_streams(None, None, [1, 2], book=_book(tmp_path)) == ["got", "got"]
    assert checked == []
    assert shared_draft.propose_streams(None, None, [1, 2, 3], book=_book(tmp_path)) == ["got"] * 3
    assert checked == [3] and _book(tmp_path).verdict("draft", 3) is True


def test_doctor_explain_says_what_was_read_and_proved():
    def lines(book):
        report = lane_explain.build_explain_report(health={"inkling_fast": {"shared_proofs": book}},
                                                   server_url="http://127.0.0.1:1", tensor_units={})
        return [x for x in lane_explain.render_explain_lines(report) if "shared-round proofs" in x]

    read = {"state": "read", "path": "/b/x.json", "read": {"step": 37, "draft": 3},
            "proved_this_launch": {"step": 2, "draft": 0}, "refused_this_launch": {"step": 0, "draft": 0}}
    assert lines(read) == ["inkling shared-round proofs: 40 read from disk, 2 proved this launch; book /b/x.json"]
    off = {"state": "memory", "why": "off", "read": {}, "proved_this_launch": {"step": 5}}
    assert lines(off) == ["inkling shared-round proofs: 0 read from disk, 5 proved this launch; off "
                          "(MTPLX_INKLING_PROOF_BOOK=0): every launch proves every shape"]
    aside = {"state": "set_aside", "why": "checksum", "path": "/b/x.json", "read": {},
             "proved_this_launch": {"step": 1}, "refused_this_launch": {"step": 1}}
    assert "set aside (checksum)" in lines(aside)[0] and "1 refused this launch" in lines(aside)[0]
    assert lines({"state": "not_opened"}) == []
