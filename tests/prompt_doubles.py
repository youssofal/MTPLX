"""Helpers for tests that drive the batched server driver with a small stand-in model."""


def read_in_one_go(model, x, cache, input_embeddings=None):
    """``read_steps`` for a stand-in without layers to pause between: one plain forward."""
    if input_embeddings is None:
        return model(x, cache=cache)
    return model(x, cache=cache, input_embeddings=input_embeddings)
    yield  # makes this a generator, like the real one
