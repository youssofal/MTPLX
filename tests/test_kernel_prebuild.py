"""Kernels handed to macOS beside the load are the ones MLX asks for."""

from __future__ import annotations

import json
import lzma
import os
import runpy
import time
from importlib.metadata import version
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

from mtplx import kernel_prebuild as kp

KERNEL = """
template <typename T>
[[kernel]] void custom_kernel_twice(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = 2 * x[i];
}
template [[host_name("custom_kernel_twice_f")]] [[kernel]] decltype(custom_kernel_twice<float>) custom_kernel_twice<float>;
"""
FRONT = "#include <metal_stdlib>\nusing namespace metal;\n"
RECORDER = Path(__file__).resolve().parents[1] / "scripts" / "record_kernel_texts.py"


def _unseen(i: int) -> list:
    word = f"twice_{os.getpid()}_{time.time_ns()}_{i}"
    return [0, [f"custom_kernel_{word}_f"], FRONT + KERNEL.replace("twice", word)]


def _file(path: Path, kernels: list, mlx: str | None = None) -> Path:
    with lzma.open(path, "wt") as out:
        out.write(json.dumps({"mlx": mlx or version("mlx")}) + "\n")
        out.writelines(json.dumps(kernel) + "\n" for kernel in kernels)
    return path


@pytest.fixture
def start(tmp_path, monkeypatch):
    """A start of a pack whose texts ``start.file`` holds, on a Mac that has built nothing."""

    def begin():
        said: list[str] = []
        monkeypatch.setattr(kp, "_begun", False)
        thread = kp.begin(tmp_path, say=said.append)
        if thread is not None:
            thread.join()
        return said

    begin.file = tmp_path / "kernels.xz"
    monkeypatch.setattr(kp, "texts_file", lambda _path: begin.file)
    monkeypatch.setattr(kp.Path, "home", lambda: tmp_path)
    monkeypatch.delenv(kp.OFF_ENV, raising=False)
    return begin


def test_the_app_search_path_without_sbin_builds_them_too(start, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    _file(start.file, [_unseen(i) for i in range(8)])
    assert start()[-1].startswith("Metal kernels built in")


def test_every_kernel_is_built_and_the_next_start_asks_for_a_few(start, monkeypatch) -> None:
    kernels = [_unseen(i) for i in range(12)]
    # The first programs a model makes are of the library that ships with MLX: they say nothing about the texts.
    _file(start.file, [[0, ["no_program_of_mlx"], None]] * 6 + kernels + [[0, ["nothing"], "this is no kernel"]])
    made = []
    build = kp._Metal.build

    def watched(self, text, math_mode, names, library=None):
        done = build(self, text, math_mode, names, library)
        made.append((names[0], done))
        return done

    monkeypatch.setattr(kp._Metal, "build", watched)
    first, last = start()
    # The app shows "Getting this version ready for your Mac" from this line: DaemonSupervisor looks for these words.
    assert "kernels beside the load, once per Mac" in first and last.startswith("Metal kernels built in")
    assert sorted(made) == sorted([(k[1][0], True) for k in kernels] + [("nothing", False)] + [("no_program_of_mlx", False)] * 6)
    made.clear()
    monkeypatch.setattr(kp, "KNOWN_S", 60.0)
    assert start() == []
    assert [name for name, _ in made] == [k[1][0] for k in kernels[:kp.PROBES]]
    # macOS has thrown its kernels away: they are built again.
    made.clear()
    monkeypatch.setattr(kp, "KNOWN_S", 0.0)
    start()
    assert {name for name, _ in made} == {k[1][0] for k in kernels} | {"nothing", "no_program_of_mlx"}


def test_a_program_mlx_makes_from_given_answers_is_made_by_its_name() -> None:
    import mlx.core as mx

    metal = kp._Metal()
    library = metal.library(Path(mx.__file__).parent / "lib" / "mlx.metallib")
    plain = "steel_gemm_fused_nt_float32_float32_bm32_bn32_bk16_wm2_wn2"
    answers = "_has_batch_n_use_out_source_n_do_axpby_n_align_M_t_align_N_t_align_K_n"
    assert metal.build(None, 0, [plain + answers], library)
    assert not metal.build(None, 0, ["no_such_function" + answers], library)
    assert not metal.build(None, 0, [plain], library)  # without its answers Metal would end this process
    assert metal.build(None, 0, ["vn_copyfloat32float32"], library)


def test_a_pack_without_a_list_takes_the_one_of_its_family(start, monkeypatch, tmp_path) -> None:
    start.file = tmp_path / "tiny-float16-0000aaaa-plain.xz"
    made = []
    monkeypatch.setattr(kp, "build", lambda metal, kernels, threads, seen: made.append(list(kernels)) or {"known": True})
    for other in ("tiny-bfloat16-1111bbbb-plain.xz", "tiny-float16-1111bbbb-tensor-units.xz", "tall-float16-1111bbbb-plain.xz"):
        _file(tmp_path / other, [_unseen(0)])
    start()
    assert made == []
    kernels = [_unseen(1)]
    _file(tmp_path / "tiny-float16-1111bbbb-plain.xz", kernels)
    start()
    assert made == [kernels]


def test_texts_of_another_mlx_are_left_alone(start, monkeypatch) -> None:
    _file(start.file, [_unseen(0)], mlx="0.0.1")
    monkeypatch.setattr(kp._Metal, "build", lambda *_: pytest.fail("built a text MLX will not ask for"))
    start()


def test_a_damaged_file_leaves_the_load_as_it_was(start, caplog) -> None:
    start.file.write_bytes(b"not xz")
    start()
    assert "one by one" in caplog.text
    start.file.unlink()
    assert start() == []


def test_the_file_is_named_by_what_decides_the_texts(tmp_path, monkeypatch) -> None:
    def name(quantization: dict, dtype: str = "float16") -> str:
        config = {"model_type": "tiny", "text_config": {"dtype": dtype}, "quantization": quantization}
        (tmp_path / "config.json").write_text(json.dumps(config))
        return kp.texts_file(tmp_path).name

    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    four = {"bits": 4, "group_size": 32, "layers.0.mlp": {"bits": 8, "group_size": 64}}
    assert name(four).startswith("tiny-float16-") and name(four).endswith("-plain.xz")
    # Which layer is stored how does not matter, only the ways there are.
    assert name(four) == name({"bits": 4, "group_size": 32, "layers.7.mlp": {"bits": 8, "group_size": 64}, "layers.8.mlp": False})
    assert len({name(four), name({"bits": 4, "group_size": 32}), name(four, "bfloat16")}) == 3
    assert kp.texts_file(tmp_path / "nothing here") is None


def test_the_command_line_names_the_model() -> None:
    assert kp.model_of(["serve", "--port", "1", "--model", "/a b"]) == "/a b"
    assert kp.model_of(["serve", "--model=/a"]) == "/a"
    assert kp.model_of(["serve", "--model"]) is None


def test_the_recorder_writes_what_the_start_reads(tmp_path, monkeypatch) -> None:
    recorder = runpy.run_path(str(RECORDER))
    math_mode, names, text = _unseen(0)
    wider = text.replace("2 * x[i]", "3 * x[i]")  # one kernel at another width: another text, the same name
    (tmp_path / "notes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
        {"program": "vn_copyfloat32float32"}, {"math": 0, "text": "never made into a program"}, {"math": math_mode, "text": text},
        {"program": names[0]}, {"math": math_mode, "text": text}, {"program": names[0]}, {"math": math_mode, "text": wider},
        {"program": names[0]})))
    monkeypatch.setattr(kp, "texts_file", lambda _model: tmp_path / "kernels" / "tiny.xz")
    path = recorder["pack"]("a pack", [str(tmp_path / "notes.jsonl")])
    assert list(kp.read(path)) == [[0, ["vn_copyfloat32float32"], None], [math_mode, names, text], [math_mode, names, wider]]


def test_a_download_builds_the_kernels_of_the_pack_it_fetches(monkeypatch, capsys, tmp_path) -> None:
    from types import SimpleNamespace

    import mtplx.hf_loader as hf_loader
    from mtplx.commands import public

    asked = []
    monkeypatch.setattr(kp, "begin", lambda path, threads: asked.append((path, threads)))

    def pull(model, *, progress_callback, **_):
        progress_callback({"event": "start", "path": str(tmp_path)})
        progress_callback({"event": "complete", "path": str(tmp_path)})
        return {"repo_id": model, "path": str(tmp_path), "size_bytes": 1, "validation": {"ok": True}}

    monkeypatch.setattr(hf_loader, "pull_model", pull)
    public.cmd_pull_public(SimpleNamespace(model="somebody/a-pack", progress_json=True, json=False))
    assert asked == [(str(tmp_path), 2)] * 2
    assert [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()][:3] == ["resolving", "start", "complete"]
