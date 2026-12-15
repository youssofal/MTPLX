# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-free MTP runtime for generation tests (no weights, no native engine).

The target row is the same at every position (token 1 wins) and the MTP head
always drafts ``mtp_token``. A test can replace ``model._logits``.
"""

from __future__ import annotations

import mlx.core as mx


def tiny_mtpk_runtime(*, mtp_token: int = 1):
    """Stub runtime in the style of tests/test_generation_sustained.py."""
    from pathlib import Path
    from types import SimpleNamespace

    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    class TinyTokenizer:
        def decode(self, tokens, **_kwargs):
            return "".join(str(int(token)) for token in tokens)

    class TinyMTPModel:
        def __init__(self):
            self.mtp = SimpleNamespace(_mtplx_lora_targets=[])
            self.capture_calls: list[int] = []
            self.mtp_token = int(mtp_token)

        def make_cache(self):
            return []

        def make_mtp_cache(self):
            return []

        def _logits(self, length: int):
            logits = mx.zeros((1, length, 4), dtype=mx.float32)
            return logits + mx.array([0.0, 1.0, 0.0, 0.0], dtype=mx.float32)

        def __call__(
            self,
            input_ids,
            *,
            cache=None,
            return_hidden: bool = False,
            hidden_variant: str | None = None,
            **_kwargs,
        ):
            length = int(input_ids.shape[1])
            hidden = mx.zeros((1, length, 2), dtype=mx.float32)
            if return_hidden:
                return self._logits(length), hidden
            return self._logits(length)

        def mtp_forward(
            self,
            hidden_states,
            next_token_ids,
            *,
            mtp_cache=None,
            concat_order=None,
            return_hidden: bool = False,
            mtp_hidden_variant: str | None = None,
            position_offset=None,
        ):
            length = int(next_token_ids.shape[1])
            hidden = mx.zeros((1, length, 2), dtype=mx.float32)
            logits = mx.zeros((1, length, 4), dtype=mx.float32)
            logits = logits + mx.eye(4, dtype=mx.float32)[self.mtp_token]
            if return_hidden:
                return logits, hidden
            return logits

        def mtp_update_cache(self, hidden_states, next_token_ids, **_kwargs):
            return hidden_states

    model = TinyMTPModel()
    rt = MTPLXRuntime(
        model=model,
        tokenizer=TinyTokenizer(),
        model_path=Path("tiny"),
        mtp_enabled=True,
        contract=MTPContract(),
    )

    def capture_stub(
        input_ids,
        cache=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        capture_backend: str | None = None,
    ):
        length = int(input_ids.shape[1])
        model.capture_calls.append(length)
        hidden = mx.zeros((1, length, 2), dtype=mx.float32)
        if return_hidden:
            return model._logits(length), hidden, {}
        return model._logits(length), {}

    rt.forward_ar_capture = capture_stub
    return rt, model
