"""What a group round may cost: page lookups per token."""

from __future__ import annotations

import pytest

from mtplx.kernels import qsa_rows_attend


def test_paged_value_read_looks_a_page_up_once_per_token() -> None:
    source, why = qsa_rows_attend._library_templates_paged()
    if source is None:
        pytest.skip(why)
    # Two loops over tokens, one lookup each, none inside a column loop.
    assert source.count("mtplx_page_table[mtplx_page]") == 2
    assert source.count("inter[tn] = mtplx_row[tn];") == 2
    for loop in source.split("for (int tn = 0; tn < TN; tn++) {")[1:]:
        assert "mtplx_page_table" not in loop.split("}")[0]
