"""Digests of a large array's bytes, chunk by chunk, on the GPU.

A first-use check that runs a program on the conversation's own state banks
instead of private copies of them (``ReplaySite``, in-place check) has to
show that the program changed nothing outside the rows it was meant to
write. Copying a bank to compare it is what that check exists to avoid (at
262K tokens the banks are 7.4 GB), so each bank is read once before and once
after, as one 64-bit digest per 32 KiB chunk, and only the chunks that hold
the round's own rows are copied and compared byte for byte.

The digest of a chunk is two 32-bit sums of a mixing function of every
32-bit word and its position (order does not matter, so the threads of a
group can add in any order and the result is the same bits every time). A
changed word changes both sums except with probability about 2^-64.
"""

from __future__ import annotations

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CHUNK_BYTES = 32768
_WORDS = CHUNK_BYTES // 4
_THREADS = 256

_SOURCE = _METAL["_SOURCE"]

_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="mtplx_chunk_digest",
            input_names=["x", "sizes"],
            output_names=["out"],
            source=_SOURCE,
        )
    return _KERNEL


def chunks(nbytes: int) -> int:
    """How many chunks an array of ``nbytes`` bytes has."""

    return (int(nbytes) + CHUNK_BYTES - 1) // CHUNK_BYTES


def supported(array: mx.array) -> bool:
    """A digest reads the array's bytes as 32-bit words: it must be laid out
    row by row and a whole number of words long."""

    return (
        array.nbytes > 0
        and array.nbytes % 4 == 0
        and array.nbytes // 4 < 2**32
        and array.dtype.size in (1, 2, 4, 8)
    )


def digest(array: mx.array) -> mx.array:
    """Lazy ``[chunks, 2]`` uint32: the digest of every 32 KiB chunk of ``array``'s bytes.

    The array is read where it lives (a row-contiguous array is not copied).
    """

    words = int(array.nbytes) // 4
    count = chunks(array.nbytes)
    sizes = mx.array([words, _WORDS], dtype=mx.uint32)
    (out,) = _kernel()(
        inputs=[array, sizes],
        grid=(count * _THREADS, 1, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(count * 2,)],
        output_dtypes=[mx.uint32],
    )
    return out.reshape(count, 2)


def chunk_copy(array: mx.array, chunk_indices: list[int]) -> mx.array:
    """Lazy copy of the given 32 KiB chunks of ``array``'s bytes, one after another."""

    flat = array.reshape(-1).view(mx.uint32)
    total = int(flat.size)
    runs: list[tuple[int, int]] = []
    for index in chunk_indices:
        if runs and index == runs[-1][1]:
            runs[-1] = (runs[-1][0], index + 1)
        else:
            runs.append((index, index + 1))
    parts = [
        flat[start * _WORDS : min(stop * _WORDS, total)] for start, stop in runs
    ]
    joined = mx.concatenate(parts) if len(parts) > 1 else parts[0]
    # A new buffer, never a view of the bank: the bank changes afterwards.
    return mx.bitwise_or(joined, mx.array(0, dtype=mx.uint32))


def window_chunks(shape: tuple[int, ...], itemsize: int, axis: int, start: int, rows: int) -> list[int]:
    """The chunks holding rows ``[start, start + rows)`` of ``axis`` of a
    row-contiguous array of ``shape``."""

    axis = axis % len(shape)
    lead = 1
    for extent in shape[:axis]:
        lead *= int(extent)
    row_bytes = int(itemsize)
    for extent in shape[axis + 1:]:
        row_bytes *= int(extent)
    length = int(shape[axis])
    stop = min(length, int(start) + int(rows))
    start = max(0, int(start))
    found: set[int] = set()
    if stop <= start:
        return []
    for block in range(lead):
        first = (block * length + start) * row_bytes
        last = (block * length + stop) * row_bytes - 1
        found.update(range(first // CHUNK_BYTES, last // CHUNK_BYTES + 1))
    return sorted(found)


__all__ = ["CHUNK_BYTES", "chunk_copy", "chunks", "digest", "supported", "window_chunks"]
