"""Kernels handed to macOS before the load are the ones MLX asks for."""

from __future__ import annotations

import json
import lzma
import os
import time

import pytest

mx = pytest.importorskip("mlx.core")

from mtplx import kernel_prebuild as kp

KERNEL = """
template <typename T>
[[kernel]] void custom_kernel_twice(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = 2 * x[i];
}
template [[host_name("custom_kernel_twice_f")]] [[kernel]] decltype(custom_kernel_twice<float>) custom_kernel_twice<float>;
"""


def _pack(tmp_path, monkeypatch, kernels):
    file = tmp_path / "kernels.xz"
    with lzma.open(file, "wt") as out:
        out.writelines(json.dumps(kernel) + "\n" for kernel in kernels)
    monkeypatch.setattr(kp, "texts_file", lambda _path: file)
    monkeypatch.setattr(kp, "_done", False)
    monkeypatch.delenv(kp.OFF_ENV, raising=False)
    from mtplx.engine import runtime

    monkeypatch.setattr(runtime, "_REASON", None)


def _unseen(i: int) -> str:
    return KERNEL.replace("twice", f"twice_{os.getpid()}_{time.time_ns()}_{i}")


def test_kernels_macos_never_saw_are_all_built_and_then_known(monkeypatch) -> None:
    monkeypatch.setattr(kp, "KNOWN_S", 0.0)  # nothing counts as known
    kernels = [("safe", _unseen(i)) for i in range(12)] + [("safe", "this is no kernel"), ("fast", KERNEL)]
    made = kp.build(kernels, threads=2)
    assert (made["known"], made["built"], made["refused"]) == (False, 13, 1)
    monkeypatch.setattr(kp, "KNOWN_S", 60.0)
    made = kp.build(kernels)
    assert (made["known"], made["built"]) == (True, kp.PROBES)  # a look at the first few is enough


def test_the_file_is_named_by_family_number_format_and_kind_of_mac(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny", "text_config": {"dtype": "float16"}}))
    assert kp.texts_file(tmp_path).name == "kernels-tiny-float16-plain.xz"
    assert kp.texts_file(tmp_path / "nothing here") is None


def test_a_load_builds_them_once_and_never_after_the_engine_began_to_watch(tmp_path, monkeypatch) -> None:
    from mtplx.engine import runtime

    _pack(tmp_path, monkeypatch, [["safe", KERNEL]])
    seen = []
    monkeypatch.setattr(kp, "build", lambda kernels, say: seen.append(len(list(kernels))) or {})
    monkeypatch.setattr(runtime, "_REASON", "")
    kp.before_load(tmp_path)
    assert seen == []
    monkeypatch.setattr(runtime, "_REASON", None)
    kp.before_load(tmp_path)
    kp.before_load(tmp_path)
    assert seen == [1]


def test_a_damaged_file_leaves_the_load_as_it_was(tmp_path, monkeypatch, caplog) -> None:
    _pack(tmp_path, monkeypatch, [])
    (tmp_path / "kernels.xz").write_bytes(b"not xz")
    kp.before_load(tmp_path)
    assert "one by one" in caplog.text
