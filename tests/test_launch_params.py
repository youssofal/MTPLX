# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A kernel's few numbers come from one kept array, so a recorded step never sees another buffer's old bytes."""

import ast
from pathlib import Path

import mlx.core as mx
import pytest

from mtplx.kernels.launch_params import launch_params

KERNELS = Path(__file__).parents[1] / "mtplx/kernels"


def test_the_same_words_are_the_same_array():
    words = (3, 0, 0xFFFFFFFF, 0x80000000)
    assert launch_params(*words) is launch_params(*words)
    assert launch_params(*words).tolist() == list(words) and launch_params(*words).dtype == mx.uint32
    assert launch_params(0, 1, dtype=mx.float32).dtype == mx.float32 != launch_params(0, 1).dtype


@pytest.mark.parametrize("path", sorted(KERNELS.glob("nemochonk_*.py")), ids=lambda path: path.stem)
def test_nano_kernels_never_make_a_new_one(path):
    fresh = [
        node.lineno for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "mx.array" and isinstance(node.args[0], ast.List)
    ]
    assert not fresh, f"use launch_params(...) in {path.name}, lines {fresh}"
