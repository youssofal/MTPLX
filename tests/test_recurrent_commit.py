"""The recurrent layers' commit in one launch against the two launches it replaces.

Layers of the model library's own class at a reduced size (four value heads
on two key heads of 128, 1,024 convolution channels): every width from one to
six captured rows and every count of kept rows, both states bit for bit; the
install, the hook in the capture-commit walker on captures a real verify
forward made, the counters, the switch, the fallbacks.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from mtplx import gdn_capture  # noqa: E402
from mtplx.kernels import launch_cuts, recurrent_commit  # noqa: E402
from tests.a3b_tiny_synth import tiny_model  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the kernel is a Metal kernel")

#: Heads of 128 (what the kernel is written for), two value heads a key head as on the 35B.
HEADS = dict(linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=128, linear_value_head_dim=128)
SWITCH_ON = f"a,+{recurrent_commit.CUT}"
SWITCH_OFF = f"a,-{recurrent_commit.CUT}"
CASES = [(rows, kept) for rows in recurrent_commit.WIDTHS for kept in range(1, rows + 1)]


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
    launch_cuts.reset_for_tests()
    recurrent_commit.reset_state()
    yield
    launch_cuts.reset_for_tests()
    recurrent_commit.reset_state()


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=3, **HEADS)


def _layers(model):
    return [layer.linear_attn for layer in model.language_model.model.layers if getattr(layer, "linear_attn", None) is not None]


def _sizes(gdn) -> recurrent_commit.Sizes:
    weight = gdn.conv1d.weight
    return recurrent_commit._sizes(gdn, int(weight.shape[1]) - 1, weight.dtype, mx.float32)


class _Entry(list):
    """A recurrent layer's cache entry as the verify forward and the commit use it: [convolution state, state]."""

    @property
    def state(self):
        return list(self)

    def advance(self, rows):
        self.rows = getattr(self, "rows", 0) + int(rows)


def _round(gdn, sizes, rows: int, seed: int):
    """One verify forward of ``rows`` rows on the tape lane: the layer's cache entry and what it captured."""

    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, rows, int(gdn.hidden_size)), key=keys[0]) * 2.0).astype(sizes.dtype)
    conv_state = mx.random.normal((1, sizes.keep, sizes.conv_dim), key=keys[1]).astype(sizes.dtype)
    state = mx.random.normal((1, sizes.heads_v, 128, 128), key=keys[2]) * 0.25
    entry = _Entry([conv_state, state])
    out, capture = gdn_capture.gdn_forward_with_capture(gdn, x, cache=entry, capture_backend="linear_gdn_from_conv_tape")
    mx.eval(out, *[value for value in capture.values() if isinstance(value, mx.array)])
    assert "tape" in capture
    return entry, capture


def _committed(gdn, sizes, rows: int, kept: int, seed: int):
    entry, capture = _round(gdn, sizes, rows, seed)
    assert gdn_capture.commit_captured_prefix([entry], {0: capture}, kept, rows)
    mx.eval(entry[0], entry[1])
    return entry[0], entry[1]


def test_sizes_are_read_from_the_layer_and_from_a_captures_meta(model):
    gdn = _layers(model)[0]
    sizes = _sizes(gdn)
    assert (sizes.conv_dim, sizes.key_dim, sizes.heads_v, sizes.heads_k, sizes.keep) == (1024, 256, 4, 2, 3)
    assert recurrent_commit._sizes(gdn_capture._gdn_tape_meta(gdn), 3, sizes.dtype, mx.float32) == sizes
    assert recurrent_commit._sizes(gdn_capture._gdn_tape_meta(gdn), 3, mx.float32, mx.float32) is None
    small = _layers(tiny_model(seed=1))[0]  # heads of 64
    assert _sizes(small) is None


@pytest.mark.parametrize("rows,kept", CASES)
def test_every_width_and_every_count_of_kept_rows_gives_the_two_launches_bits(model, rows, kept):
    sizes = _sizes(_layers(model)[1])
    assert recurrent_commit.prove(sizes, rows, kept, 70 + 10 * rows + kept) is None


def test_install_serves_the_layers_and_the_walker_commits_in_one_launch(model, monkeypatch):
    report = recurrent_commit.install(model)
    assert report["layers"] == 3 and report["served"] == len(CASES) and report["declined"] == {}
    assert report["proof_seconds"] > 0
    gdn = _layers(model)[2]
    sizes = _sizes(gdn)
    commits = 0
    for rows, kept in ((1, 1), (2, 1), (4, 2), (4, 4), (6, 5)):
        monkeypatch.setenv(launch_cuts.ENV, SWITCH_OFF)
        want = _committed(gdn, sizes, rows, kept, 30 + rows)
        monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
        got = _committed(gdn, sizes, rows, kept, 30 + rows)
        commits += 1
        assert tuple(got[0].shape) == (1, sizes.keep, sizes.conv_dim) and tuple(got[1].shape) == (1, sizes.heads_v, 128, 128)
        assert all(recurrent_commit._same(left, right) for left, right in zip(want, got)), (rows, kept)
    counted = launch_cuts.report()[recurrent_commit.CUT]
    assert counted["proven"] is True and counted["engaged"] == commits and counted["declined"] == {}
    assert len(recurrent_commit.engagement()["engaged"]) == commits
    # A case that was not proven at model build keeps the two launches, counted.
    monkeypatch.setattr(recurrent_commit, "_PROVEN", {sizes: recurrent_commit._PROVEN[sizes] - {(3, 2)}})
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_OFF)
    want = _committed(gdn, sizes, 3, 2, 44)
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
    got = _committed(gdn, sizes, 3, 2, 44)
    assert all(recurrent_commit._same(left, right) for left, right in zip(want, got))
    counted = launch_cuts.report()[recurrent_commit.CUT]
    assert counted["engaged"] == commits and counted["declined"] == {"3 rows, 2 kept: not proven at model build": 1}


def test_the_switch_off_and_other_layers_keep_the_two_launches(monkeypatch):
    small = tiny_model(seed=2)  # heads of 64: not this kernel's
    report = recurrent_commit.install(small)
    assert report["layers"] == 0 and list(report["declined"]) == ["3 layer(s)"]
    fits = tiny_model(seed=4, **HEADS)
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_OFF)
    assert recurrent_commit.install(fits)["declined"] == {"all": "switch off"}
    gdn = _layers(fits)[0]
    _entry, capture = _round(gdn, _sizes(gdn), 2, 9)
    monkeypatch.setenv(launch_cuts.ENV, SWITCH_ON)
    assert recurrent_commit.commit(capture, 1) is None  # nothing was proven for this model
    assert launch_cuts.report()[recurrent_commit.CUT]["engaged"] == 0


def test_the_registered_cut_is_class_a_and_off_by_default():
    launch_cuts.load_all()
    assert launch_cuts.CUTS[recurrent_commit.CUT][0] == "A"
    assert recurrent_commit.CUT not in launch_cuts.DEFAULT_ON
    assert "mtplx.kernels.recurrent_commit" in launch_cuts.HOMES
