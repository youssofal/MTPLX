import mlx.core as mx
import pytest

from mtplx.engine import runtime
from mtplx.engine.site import compare_structure
from mtplx.kernels import launch_cuts


@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
def test_history_update_records_identical_dispatches_and_preserves_borrowed_bits(dtype):
    if not runtime.available() or not hasattr(runtime.native_module(), "write_history_rows"):
        pytest.skip("requires the native Metal history-row writer")
    engine = runtime.Engine()
    write = runtime.native_module().write_history_rows
    heads, capacity, width, rows = 2, 256, 128, 4
    shape = (1, heads, capacity, width)
    bits = mx.random.randint(0, 65536, shape, key=mx.random.key(17)).astype(mx.uint16)
    patch = mx.random.randint(0, 65536, (1, rows, heads, width), key=mx.random.key(24))
    patch = patch.astype(mx.uint16).view(dtype).transpose(0, 2, 1, 3)
    original = bits.view(dtype)
    mx.eval(original, patch)
    recordings = []
    for borrowed, pos in ((True, 0), (False, capacity - rows)):
        bank = engine.clone_layout(original)
        offset = mx.array(pos, mx.int32)
        mx.eval(offset)
        refs = engine.describe([bank, patch, offset])
        before = bank if borrowed else None
        engine.record_begin(label="history rows")
        try:
            updated = write(bank, patch, offset)
            del bank
            mx.eval(updated)
        finally:
            trace = engine.record_end()
        ir = engine.build(trace, inputs=refs, outputs=[updated], name="history rows")
        recordings.append(ir)
        assert [s.kernel_name for s in ir.steps] == ["custom_kernel_mtplx_write_history_rows"]
        assert engine.seal(ir).clobbered_inputs == ([] if borrowed else [0])
        expected = mx.slice_update(original, patch, offset, axes=(2,))
        assert launch_cuts.bits_equal(expected, updated)
        if borrowed:
            assert launch_cuts.bits_equal(before, original)
    assert compare_structure(*recordings) is None
