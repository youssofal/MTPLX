"""CPU-only checks for the two stored-reasoning indexing conventions."""

from mtplx.tokenizers.qwen4_encoder import splice_stored_reasoning


def _messages():
    return [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
        {"role": "user", "content": "next question"},
    ]


def test_sparse_message_index_mapping_does_not_restore_to_other_turn():
    messages = _messages()
    result = splice_stored_reasoning(messages, {1: "first-marker"})
    assert result[1]["reasoning_content"] == "first-marker"
    assert "reasoning_content" not in result[3]
    assert messages == _messages()


def test_message_index_mapping_restores_each_matching_turn_only():
    result = splice_stored_reasoning(_messages(), {1: "first-marker", 3: "second-marker"})
    assert result[1]["reasoning_content"] == "first-marker"
    assert result[3]["reasoning_content"] == "second-marker"


def test_assistant_ordinal_sequence_retains_sparse_entries():
    result = splice_stored_reasoning(_messages(), [None, "second-marker"])
    assert "reasoning_content" not in result[1]
    assert result[3]["reasoning_content"] == "second-marker"


def test_explicit_reasoning_and_preserve_thinking_false_stay_unchanged():
    messages = _messages()
    messages[1]["reasoning_content"] = "client-marker"
    result = splice_stored_reasoning(messages, {1: "stored-marker"})
    assert result[1]["reasoning_content"] == "client-marker"
    assert "reasoning_content" not in result[3]
    assert splice_stored_reasoning(messages, {3: "second-marker"}, preserve_thinking=False) == messages
