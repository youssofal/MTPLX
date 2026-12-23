# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The first word of an answer in a group follows the same law as every later one, however the stream came to write.

CPU only: the real scheduler, driver, bank of saved chats and grammar around a tiny model (``test_shared_reads``).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.constrained import constraint_spec_from_response_format
from mtplx.engine.contracts import StopReason
from mtplx.sampling import SamplerConfig
from tests.test_group_penalties import _law
from tests.test_shared_reads import machine, model, prompt  # noqa: F401 (fixtures)

IDS = prompt(5, 200)
#: How a stream comes to write its first word, and the prompts that are read for it.
WAYS = {"alone": [200], "beside a writer": [40, 200], "read with another": [450], "restored whole": []}


def _answer(m, way, tokenizer=None, **wants):
    """The stream ``one``, brought to its first word in one of the ways there are, and on to its end."""
    if way == "beside a writer":
        m.writer()
    if way == "restored whole":
        m.save("one", IDS)
    m.runtime.tokenizer = tokenizer
    slots = [m.ask("one", IDS, **wants)]
    if way == "read with another":
        slots.append(m.ask("other", prompt(6, 250)))
    m.finish(*slots)
    assert m.forwards == WAYS[way] and slots[0].error is None
    return slots[0]


def _by_the_law(model, sampler, words):  # noqa: F811
    """The reference: the model alone, one word at a time, only what it wrote itself counted as written."""
    cache, said = model.make_cache(), []
    row = model(mx.array([IDS]), cache=cache)[0, -1]
    while len(said) < words:
        said.append(int(np.argmax(_law(row, sampler, IDS, said))))
        row = model(mx.array([said[-1:]]), cache=cache)[0, -1]
    return said


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("penalties", [
    dict(frequency_penalty=0.5),
    dict(presence_penalty=0.7),
    dict(presence_penalty=0.7, frequency_penalty=0.3, repetition_penalty=1.3),  # the last one does read the prompt
], ids=lambda penalties: "+".join(penalties))
def test_the_prompt_does_not_count_as_written(machine, model, way, penalties):  # noqa: F811
    sampler = SamplerConfig(temperature=0.0, **penalties)
    assert _answer(machine(), way, out=12, sampler=sampler).emitted_tokens == _by_the_law(model, sampler, 12)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("budget", [1, 8])
def test_a_document_of_one_token_ends_after_it(machine, way, budget):  # noqa: F811
    from tests.test_constrained import _tiny_hf_tokenizer

    tokenizer, text = _tiny_hf_tokenizer()
    mark = constraint_spec_from_response_format({"type": "json_schema", "json_schema": {
        "name": "mark", "schema": {"type": "integer", "minimum": 1, "maximum": 5}}})
    one = _answer(machine(), way, tokenizer, out=budget, grammar=mark)
    assert len(one.emitted_tokens) == 1 and text[one.emitted_tokens[0]] in "12345"
    assert one.stop_reason == StopReason.EOS and one.metadata["constraint_completed"] is True
