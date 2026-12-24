"""One layer of a kind is checked at every width, the others at one width of each schedule."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from mtplx.kernels.moe_grouped_verify import _Verdicts, _widths_to_check

ROWS = list(range(1, 17))


def _layer(first=None, refuses=(), unstaged=()):
    """Run the check of one layer that refuses the widths ``refuses``. Returns the widths asked and its verdicts."""

    own, asked = _Verdicts([], set(), set(), ({}, {}, {})), []
    for m in _widths_to_check(ROWS, lambda m: (m <= 3, m > 10), first, own):
        asked.append(m)
        if m in refuses:
            own.failures[0][m] = "differs"
            continue
        own.passing.append(m)
        if m in unstaged:
            own.failures[1][m] = "differs"
        elif m >= 5:
            own.staged.add(m)
    return asked, own


def test_the_first_layer_of_a_kind_runs_every_width() -> None:
    asked, first = _layer()
    assert asked == ROWS and first.passing == ROWS


def test_a_later_layer_shows_its_weights_once_a_schedule_and_binds_the_same_widths() -> None:
    _, first = _layer()
    asked, own = _layer(first)
    assert asked == [1, 4, 11] and own == first


def test_a_refusal_is_a_layers_own() -> None:
    # What the first layer was refused, the next one is asked itself.
    _, first = _layer(refuses=(7,), unstaged=(12,))
    asked, own = _layer(first)
    assert asked == [1, 4, 7, 11, 12]
    assert own.passing == ROWS and own.staged == set(range(5, 17)) and not any(own.failures)
    asked, own = _layer(first, refuses=(7,), unstaged=(12,))
    assert asked == [1, 4, 7, 11, 12] and own == first


def test_a_layer_that_fails_what_the_first_passed_is_checked_at_every_width() -> None:
    _, first = _layer()
    for wrong in ({"refuses": (4, 9)}, {"unstaged": (11, 13)}):
        asked, own = _layer(first, **wrong)
        assert asked[:3] == [1, 4, 11] and sorted(asked) == ROWS
        assert sorted(own.passing) == [m for m in ROWS if m not in wrong.get("refuses", ())]
        assert own.staged == {m for m in range(5, 17) if m not in (*wrong.get("refuses", ()), *wrong.get("unstaged", ()))}
