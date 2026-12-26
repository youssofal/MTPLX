"""After a tool result an answer that is empty, or only leftover markup, is asked for once more, with a turn added to the
prompt. A picture in the chat must not stop that, and a complete answer must not be taken for leftovers."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.attention_context import vision_rope
from mtplx.batching.qwen4_vision import VisionPrompt
from mtplx.models.qwen4_exp import QSACache
from mtplx.server import openai
from mtplx.vision.mrope import build_mrope_positions
from mtplx.vision.splice import VisionSplice

PAD = 99
SERVED = [1, 2, PAD, PAD, PAD, PAD, 3, 4]


def _picture(ids):
    table, delta = build_mrope_positions(ids, image_token_id=PAD, image_grids=[(1, 4, 4)], spatial_merge_size=2)
    return VisionSplice(
        PAD, mx.zeros((4, 1)), image_digests=(42,), pad_counts=(4,), image_grids=((1, 4, 4),),
        mrope_table=mx.array(table), mrope_delta=delta,
    )


def _slot(ids):
    return SimpleNamespace(prompt_ids=ids, prompt_len=len(ids), rope_delta=0)


def test_the_turn_that_is_added_stands_where_a_table_for_the_whole_prompt_puts_it():
    """With several chats at once the second pass of a chat with a picture ended in a server error."""

    from test_qwen4_vision_mrope import _tiny_attention

    longer = [*SERVED, 5, 6, 7, 8, 9]
    attention, x = _tiny_attention(), mx.random.normal((1, len(longer), 128), key=mx.random.key(3))
    out = []
    for ids in (SERVED, longer):  # the table of the first pass, and one made for the second
        slot, cache = _slot(longer), QSACache(4)
        prompt = VisionPrompt(slot, _picture(ids))
        cache._mtplx_vision_rope = prompt.rope
        with vision_rope(*prompt.rope):
            # The second read begins inside the first table and ends behind it.
            rows = [attention(x[:, a:b], cache) for a, b in ((0, 5), (5, 11), (11, 13))]
        out.append((mx.concatenate(rows, axis=1), cache.kv.keys[:, :, : len(longer)], slot.rope_delta))
    assert out[0][2] == out[1][2] == -2
    assert mx.array_equal(out[0][0], out[1][0]).item() and mx.array_equal(out[0][1], out[1][1]).item()


@pytest.mark.parametrize("served, prompt", [(SERVED, SERVED[:-1]), (SERVED[:6], [*SERVED[:6], 3, PAD])])
def test_a_table_that_misses_a_picture_or_is_too_long_is_refused(served, prompt):
    splice = _picture(served)
    splice.embeddings = mx.zeros((prompt.count(PAD), 1))
    with pytest.raises(ValueError, match="do not cover"):
        VisionPrompt(_slot(prompt), splice)


def _call(name, **values):
    given = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in values.items())
    return f"<tool_call>\n<function={name}>\n{given}</function>\n</tool_call>"


@pytest.mark.parametrize("text, query", [
    ("我来搜索一下。", "东京 天气 明天"), ("検索します。", "東京の天気"), ("Сейчас поищу.", "погода в Москве"),
    ("سأبحث الآن.", "الطقس غدا"), ("मैं खोजता हूँ।", "दिल्ली मौसम"), ("I look it up.", "Tokyo weather"),
])
def test_a_text_with_a_call_is_an_answer_in_every_script(text, query):
    """Only the letters A to Z counted: the client got the text and the call of both passes."""

    answer = f"{text}\n\n{_call('web_search', query=query)}"
    assert openai._tool_fed_degenerate_completion_reason(answer) is None


@pytest.mark.parametrize("leftover", ["</parameter>\n</function>\n</tool_call>", "2</parameter>\n</tool_call>", "东京</parameter>", "src/app.py</parameter>"])
def test_leftover_markup_is_still_asked_for_again(leftover):
    assert openai._tool_fed_degenerate_completion_reason(leftover) == "orphan_tool_control_markup"
