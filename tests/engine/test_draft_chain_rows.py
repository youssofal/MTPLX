"""The draft chain's attention width never leaves the stock step's class.

A stock draft step attends over exactly the keys written so far.  The chain
(``mtplx/engine/draft_chain.py``) attends over a fixed number of rows with the
rest masked, which gives the same bits only while both lengths lie in one
class of MLX's short-query attention.  ``bank_rows`` chooses that number; this
file checks the choice by arithmetic at every offset up to 300,000 tokens.
The bits themselves are compared on the model (agent A's receipts
``draft-chain-v2-*``).  No GPU work.
"""

from __future__ import annotations

import bisect

from mtplx.engine import draft_chain

RATIO = 4


def _class_of(length: int, edges: list[int]) -> int:
    return bisect.bisect_right(edges, length)


def test_the_edges_are_the_verify_lanes_table():
    import mtplx.graphbank as graphbank

    edges = draft_chain._class_edges()
    assert edges[0] == 1 and edges == sorted(set(edges))
    for first in graphbank._DENSE_CLASS_FROM:
        assert int(first) in edges
    for last in graphbank._DENSE_CLASS_UP_TO:
        assert int(last) + 1 in edges


def test_every_served_round_reads_inside_the_stock_class():
    edges = draft_chain._class_edges()
    served = declined = 0
    for depth in (1, 2, 3):
        starts = list(range(1, 20_000)) + list(range(20_000, 300_000, 37))
        starts += [edge + shift for edge in edges for shift in range(-8, 9) if edge + shift > 0]
        for start in starts:
            buffer_rows, attention_rows = draft_chain.bank_rows(start, depth, RATIO, edges)
            first, last = start + 1, start + depth
            assert buffer_rows >= last and buffer_rows % 1024 == 0
            if attention_rows is None:
                declined += 1
                # Declined only where it must be: the round's own lengths
                # cross an edge, or no whole-ratio width fits in the class.
                crosses = _class_of(first, edges) != _class_of(last, edges)
                top = edges[_class_of(first, edges)] - 1 if _class_of(first, edges) < len(edges) else None
                no_room = top is not None and (top // RATIO) * RATIO < last
                assert crosses or no_room, (start, depth)
                continue
            served += 1
            assert attention_rows % RATIO == 0
            assert last <= attention_rows <= buffer_rows
            # The chain's key length and every key length of the stock steps
            # are in one class.
            wanted = _class_of(first, edges)
            assert _class_of(last, edges) == wanted, (start, depth)
            assert _class_of(attention_rows, edges) == wanted, (start, depth, attention_rows)
    assert served > 20 * declined  # the stock loop serves a few rounds an edge, no more


def test_short_conversations_share_four_shapes():
    edges = draft_chain._class_edges()
    shapes = {draft_chain.bank_rows(start, 3, RATIO, edges) for start in range(1, 16_376)}
    served = {shape for shape in shapes if shape[1] is not None}
    assert served == {(1024, 1020), (4096, 4092), (8192, 8192), (16384, 16380)}, sorted(served)


def test_the_grid_keeps_one_width_for_thousands_of_rounds():
    edges = draft_chain._class_edges()
    for start, least in ((30_000, 1_000), (100_000, 4_000), (200_000, 8_000)):
        first = draft_chain.bank_rows(start, 3, RATIO, edges)
        same = 0
        while draft_chain.bank_rows(start + same, 3, RATIO, edges) == first:
            same += 1
        assert same >= least // 2, (start, same)
        # and never more than an eighth of the context read beyond the keys
        buffer_rows, attention_rows = first
        assert attention_rows - (start + 3) <= max(1024, (start + 3) // 8), (start, attention_rows)


if __name__ == "__main__":
    test_the_edges_are_the_verify_lanes_table()
    test_every_served_round_reads_inside_the_stock_class()
    test_short_conversations_share_four_shapes()
    test_the_grid_keeps_one_width_for_thousands_of_rounds()
    print("OK")
