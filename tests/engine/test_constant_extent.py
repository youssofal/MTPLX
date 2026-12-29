"""Read extents are a property of the sole consumer, never of equal prefixes."""

import struct

import pytest

from mtplx.engine import builder
from mtplx.engine.site import compare_structure
from mtplx.kernels.gdn_batched_commit import COMMIT_KERNEL


def _launch(name, bindings, inline=(), grid=(1, 1, 1), indirect=None):
    return (1, name, True, "", bindings, list(inline), [], True, grid, (1, 1, 1), False, "", [], indirect)


def _build(data, *steps, changed=False):
    return builder.build_ir(
        {"steps": steps, "buffers": [(0, 100, len(data), data, changed), (1, 200, 256, None),
                                      (2, 300, 256, None)]},
        read_buffer=lambda *_: None, pin_slot=lambda p: 0 if p == 200 else -1,
        inputs=[], outputs=[],
    )


def _copy(**kwargs):
    return _launch("gg1_copyint32int32", [(0, 0, 0, "r"), (1, 2, 4, "w")],
                   [(3, bytes(8)), (4, bytes(8))], **kwargs)


def _commit():
    return _launch(f"custom_kernel_{COMMIT_KERNEL}__float",
                   [(j, 0 if j == 10 else 1 if j < 11 else 2, 0, "r" if j < 11 else "w")
                    for j in range(13)])


def _pooled():
    return _launch("custom_kernel_mtplx_qsa_verify_pooled_scores_h4_d128_r4_div0__float",
                   [(i, 1, 0, "r") for i in (0, 2, 4, 5)] + [(6, 0, 0, "r"), (7, 2, 0, "w")],
                   [(1, bytes(16)), (3, bytes(12))])


@pytest.mark.parametrize("launch,width,allocation", [(_commit, 36, 48), (_commit, 36, 72), (_copy, 4, 6), (_pooled, 4, 6)])
def test_only_unread_allocation_slack_is_excluded(launch, width, allocation):
    step = launch()
    live = bytes(range(width))
    padded = live + b"x" * (allocation - width)
    a, b = _build(live, step), _build(padded, step)
    assert a.signature() == b.signature() and compare_structure(a, b, same_bytes=True) is None
    assert next(buf for buf in b.buffers if buf.role == "const").data == live
    changed = _build(live[:-1] + b"!", step)
    assert changed.signature() != a.signature() and compare_structure(changed, a, same_bytes=True)
    with pytest.raises(builder.Refused, match="const_changed"):
        _build(padded, step, changed=True)


def test_unknown_access_additional_reader_or_seed_keeps_all_bytes():
    data = bytes(range(48))
    other = _launch("observe", [(0, 0, 4, "r")])
    alias = _commit()
    alias[4][0] = (0, 0, 0, "r")
    offset = _commit()
    offset[4][10] = (10, 0, 4, "r")
    for steps in ((other,), (_copy(grid=(2, 1, 1)),), (alias,), (offset,), (_commit(), other),
                  (_commit(), _launch("indirect", [], indirect=(0, 0))),
                  (_copy(), _launch("overwrite", [(0, 0, 0, "w")]))):
        buf, = [b for b in _build(data, *steps).buffers if b.data is not None]
        assert buf.data == data and buf.nbytes == len(data)


def _offset(*strides, axes=(2,)):
    return _launch("compute_dynamic_offset_int32", [(0, 0, 0, "r"), (1, 2, 0, "w")],
                   [(2, struct.pack(f"<{len(strides)}q", *strides)), (3, struct.pack(f"<{len(axes)}i", *axes)),
                    (4, struct.pack("<i", len(axes)))])


def test_a_stride_the_offset_kernel_never_reads_is_no_part_of_a_recording():
    """It multiplies ``indices[i] * strides[axes[i]]``. The other strides are whatever the array's history left."""

    one, other = (_build(bytes(4), _offset(batch, 3072, 128, 1)) for batch in (393216, 524288))
    assert one.signature() == other.signature() and compare_structure(one, other) is None
    assert struct.unpack("<4q", dict(one.steps[0].inline)[2]) == (0, 0, 128, 0)
    for read in (_offset(393216, 3072, 256, 1), _offset(393216, 3072, 128, 1, axes=(1,)), _offset(393216, 3072, 128, 1, axes=(0, 2))):
        changed = _build(bytes(4), read)
        assert changed.signature() != one.signature() and compare_structure(one, changed)
