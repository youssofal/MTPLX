"""Private prompt state for a Qwen4 row in the continuous scheduler."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from mtplx.attention_context import vision_rope
from mtplx.vision.splice import VisionSplice, mrope_rope_state, vision_bank_key_ids


class VisionPrompt:
    """The model reads pad ids, the session bank reads pixel keys, both use one cursor."""

    def __init__(self, slot: Any, splice: VisionSplice):
        self.splice = replace(splice, cursor=0)
        self.rope = mrope_rope_state(splice)
        self.keys = vision_bank_key_ids(slot.prompt_ids, splice)
        if slot.prompt_ids.count(splice.image_pad_token_id) != splice.total_rows:
            raise ValueError("Qwen4 vision row count does not match the expanded prompt")
        if self.rope is not None:
            table, slot.rope_delta = self.rope
            if table is not None:
                # When the server asks once more, text follows the prompt the table was made for. It stands at index + delta.
                axes, covered = table.shape
                if axes != 3 or covered > slot.prompt_len or splice.image_pad_token_id in slot.prompt_ids[covered:]:
                    raise ValueError("Qwen4 vision positions do not cover the expanded prompt")

    def scope(self):
        return vision_rope(*self.rope) if self.rope is not None else nullcontext()

    def bind(self, slot: Any, cache: list[Any]) -> None:
        """Reconstruct the cursor and attach this request's positions even on a full hit."""
        pad = self.splice.image_pad_token_id
        self.splice.cursor = slot.prompt_ids[:slot.prompt_tokens_done].count(pad)
        if self.rope is not None:
            for entry in cache:
                if hasattr(entry, "ratio"):
                    entry._mtplx_vision_rope = self.rope
                    start = slot.prompt_len // entry.ratio * entry.ratio
                    if pad in slot.prompt_ids[start:]:
                        slot.metadata["vision_tail_block_in_image"] = True

    def embeddings(self, embed_tokens: Any, ids: Any, chunk: list[int]) -> Any | None:
        """Use the host's pad locations. No device mask reduction or readback."""
        pad = self.splice.image_pad_token_id
        if pad not in chunk:
            return None
        import mlx.core as mx

        positions = [i for i, token in enumerate(chunk) if token == pad]
        start = self.splice.cursor
        end = start + len(positions)
        if end > self.splice.total_rows:
            raise ValueError("Qwen4 vision prefill exhausted the image rows")
        embedded = embed_tokens(ids)
        embedded[0, mx.array(positions, dtype=mx.int32), :] = (
            self.splice.embeddings[start:end].astype(embedded.dtype)
        )
        self.splice.cursor = end
        return embedded

    def finish(self, slot: Any) -> None:
        if self.splice.remaining():
            raise ValueError("Qwen4 vision prefill left unconsumed image rows")
        slot.metadata["v3_vision_rows"] = self.splice.cursor
