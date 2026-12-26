"""Multi-axis (M-RoPE) position tables for vision requests.

Qwen-VL-family models rope image tokens at (t, h, w) grid positions while
text tokens advance all three axes together; text after an image resumes at
max+1, so the image occupies max(frames, rows, cols) positions rather than
one per token ("position contraction"). Serving image tokens with plain
sequential positions diverges from training.

The table is a pure function of the expanded prompt (ids + per-image grids):
it is recomputed per request and never persisted in cache state, so warm
restores stay format-stable. Decode continues with equal-axes positions at
sequence_index + delta, which is exactly plain rope shifted by delta — the
scalar decode path stays untouched.

Algorithm adapted from mlx-vlm's get_rope_index (MIT, Prince Canuma and
contributors), simplified to batch-1 text+image serving (no attention-mask
padding, no video).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mtplx.token_ids import token_numbers

# The tag that keys banked image prefixes roped through this table and delta
# (see mtplx.vision.splice.vision_bank_key_ids). It names how the ROWS of a
# banked entry were positioned, so it changes whenever that changes.
#
# v1 was implicit: builds 2.10.1 to 2.11.3 wrote these entries under the same
# unsalted key as sequentially roped ones. Those builds opened the position
# scope around the main verify forward only, so the rows their copy rounds,
# repairs, lazy bonus commits and final commits wrote sit |delta| positions
# off, inside entries nothing else tells apart. v2 entries are written with
# every trunk forward inside the scope. A v1 entry can no longer match at or
# past an image; nothing is deleted, it ages out through normal eviction.
BANK_KEY_SCHEME = "qwen4_mrope_v2"


def build_mrope_positions(
    input_ids: Sequence[int],
    *,
    image_token_id: int,
    image_grids: Sequence[tuple[int, int, int]],
    spatial_merge_size: int,
    video_token_id: int | None = None,
    video_grids: Sequence[tuple[int, int, int]] | None = None,
    second_per_grid_ts: Sequence[float] | None = None,
    tokens_per_second: float = 2.0,
    start_pos: int = 0,
) -> tuple[np.ndarray, int] | None:
    """Return (positions [3, len] int32, rope_delta) or None when unbuildable.

    ``image_grids`` and optional ``video_grids`` are raw ``(t, h, w)`` patch
    grids in prompt order; the LLM sees ``h//merge x w//merge`` tokens per
    frame. Interleaved image and video pads are supported when matching grids
    are supplied. Returns ``None`` (caller falls back to plain sequential rope)
    when a video pad is present without matching ``video_grids`` or any pad
    layout disagrees with the supplied grids — never a wrong table.

    ``start_pos`` anchors the initial 3-axis coordinate for incremental
    multi-turn media appended after a cached prefix.
    """

    ids = token_numbers(input_ids)
    n = len(ids)
    vid_id = int(video_token_id) if video_token_id is not None else None
    vid_grids = list(video_grids) if video_grids is not None else []
    img_grids = list(image_grids)

    has_video_pads = vid_id is not None and bool((ids == vid_id).any())
    if has_video_pads and not vid_grids:
        return None
    if vid_grids and vid_id is None:
        return None

    merge = max(1, int(spatial_merge_size))
    img_id = int(image_token_id)
    chunks: list[np.ndarray] = []
    st = 0
    next_pos = int(start_pos)
    img_idx = 0
    vid_idx = 0

    def next_pad(pads: np.ndarray, start: int) -> int:
        """The first of these positions at or after ``start``; ``n`` when none is."""
        at = int(np.searchsorted(pads, start))
        return int(pads[at]) if at < len(pads) else n

    img_pads = np.flatnonzero(ids == img_id)
    vid_pads = np.flatnonzero(ids == vid_id) if has_video_pads else img_pads[:0]
    while img_idx < len(img_grids) or vid_idx < len(vid_grids):
        next_img = next_pad(img_pads, st) if img_idx < len(img_grids) else n
        next_vid = next_pad(vid_pads, st) if vid_idx < len(vid_grids) else n
        if (img_idx < len(img_grids) and next_img == n) or (
            vid_idx < len(vid_grids) and next_vid == n
        ):
            return None

        if next_img <= next_vid and img_idx < len(img_grids):
            is_video = False
            ed = next_img
            pad_id = img_id
            t, h, w = img_grids[img_idx]
            img_idx += 1
            sec_per_grid = None
        else:
            is_video = True
            ed = next_vid
            pad_id = int(vid_id)  # type: ignore[arg-type]
            t, h, w = vid_grids[vid_idx]
            sec_per_grid = (
                float(second_per_grid_ts[vid_idx])
                if second_per_grid_ts is not None and vid_idx < len(second_per_grid_ts)
                else None
            )
            vid_idx += 1

        llm_t = int(t)
        llm_h = int(h) // merge
        llm_w = int(w) // merge
        block = llm_t * llm_h * llm_w
        if block <= 0 or ed + block > n or not (ids[ed : ed + block] == pad_id).all():
            return None

        text_len = ed - st
        if text_len:
            text = np.arange(next_pos, next_pos + text_len, dtype=np.int32)
            chunks.append(np.broadcast_to(text, (3, text_len)).copy())
            next_pos += text_len

        if is_video and sec_per_grid is not None:
            frame_ts = np.round(
                np.arange(llm_t, dtype=np.float64)
                * sec_per_grid
                * float(tokens_per_second)
            ).astype(np.int32)
            t_idx = np.repeat(frame_ts, llm_h * llm_w)
            t_span = int(frame_ts[-1]) + 1 if llm_t > 0 else 0
        else:
            t_idx = np.repeat(np.arange(llm_t, dtype=np.int32), llm_h * llm_w)
            t_span = llm_t
        h_idx = np.tile(
            np.repeat(np.arange(llm_h, dtype=np.int32), llm_w), llm_t
        )
        w_idx = np.tile(np.arange(llm_w, dtype=np.int32), llm_t * llm_h)
        chunks.append(np.stack([t_idx, h_idx, w_idx]) + next_pos)
        next_pos += max(t_span, llm_h, llm_w)
        st = ed + block

    if img_id in ids[st:]:
        # More image pads than grids: layout mismatch, refuse rather than mis-rope.
        return None
    if vid_id is not None and vid_id in ids[st:]:
        # More video pads than grids: layout mismatch, refuse rather than mis-rope.
        return None
    tail = n - st
    if tail:
        text = np.arange(next_pos, next_pos + tail, dtype=np.int32)
        chunks.append(np.broadcast_to(text, (3, tail)).copy())
        next_pos += tail

    if not chunks:
        return None
    table = np.concatenate(chunks, axis=1).astype(np.int32)
    if table.shape != (3, n):
        return None
    delta = int(next_pos - (int(start_pos) + n))
    return table, delta


def build_mrope_positions_incremental(
    new_input_ids: Sequence[int],
    *,
    prior_seq_len: int,
    prior_rope_delta: int = 0,
    image_token_id: int,
    image_grids: Sequence[tuple[int, int, int]] = (),
    spatial_merge_size: int = 2,
    video_token_id: int | None = None,
    video_grids: Sequence[tuple[int, int, int]] | None = None,
    second_per_grid_ts: Sequence[float] | None = None,
    tokens_per_second: float = 2.0,
) -> tuple[np.ndarray, int] | None:
    """Compute M-RoPE positions for newly appended tokens after a cached prefix.

    When a later conversation turn adds new image/video media after cached
    turns (which already hold ``prior_seq_len`` tokens with cumulative
    ``prior_rope_delta``), the new suffix starts at
    ``start_pos = prior_seq_len + prior_rope_delta`` and updates the cumulative
    delta to ``prior_rope_delta + suffix_delta``.
    """

    start_pos = int(prior_seq_len) + int(prior_rope_delta)
    built = build_mrope_positions(
        new_input_ids,
        image_token_id=image_token_id,
        image_grids=image_grids,
        spatial_merge_size=spatial_merge_size,
        video_token_id=video_token_id,
        video_grids=video_grids,
        second_per_grid_ts=second_per_grid_ts,
        tokens_per_second=tokens_per_second,
        start_pos=start_pos,
    )
    if built is None:
        return None
    table, step_delta = built
    return table, int(prior_rope_delta) + int(step_delta)
