"""Regression for AR warmup dict receipt in _warmup_native_rounds."""

from __future__ import annotations

from mtplx.server import openai as server


def _ar_zeroed_verify_result(rounds: int = 7) -> dict:
    """Exact envelope shape produced by AR _run_generation_steps after verify_calls=0."""
    return {
        "tok_s": 55.0,
        "stats": {
            "generation_mode": "ar",
            "verify_calls": 0,
            "verify_total_rounds": 0,
            "native_rounds": {
                "rounds": rounds,
                "native": 0,
                "mlx": rounds,
                "native_share": 0.0,
                "engine": "on",
                "mlx_reasons": {"no_compiled_lane": rounds},
            },
        },
    }


def test_ar_warmup_dict_receipt_reports_zero_and_skips_second_attempt():
    calls: list[tuple[int, int]] = []

    def _run(budget: int, idx: int) -> dict:
        calls.append((budget, idx))
        return _ar_zeroed_verify_result(rounds=budget - 1)

    _, sealed, native_cnt, attempts = server._run_sealed_warmup(
        _run, context_tokens=2560, require_draft=False
    )
    assert calls == [(16, 0)]
    assert (sealed, native_cnt, attempts) == (False, 0, 1)


def test_speculative_warmup_with_dict_receipt_still_retries_and_does_not_claim_sealed():
    calls: list[int] = []

    def _run(budget: int, _idx: int) -> dict:
        calls.append(budget)
        return {
            "tok_s": 40.0,
            "stats": {
                "generation_mode": "mtp",
                "verify_calls": 0,
                "draft_native_rounds": 0,
                "native_rounds": {
                    "rounds": 4,
                    "native": 0,
                    "mlx": 4,
                    "native_share": 0.0,
                    "engine": "on",
                    "mlx_reasons": {"no_compiled_lane": 4},
                },
            },
        }

    _, sealed, native_cnt, attempts = server._run_sealed_warmup(
        _run, context_tokens=2560, require_draft=True
    )
    assert calls == [16, 24]
    assert (sealed, native_cnt, attempts) == (False, 0, 2)


def test_ar_warmup_dict_receipt_with_compiled_verify_preserves_native_count():
    gen = {
        "stats": {
            "generation_mode": "ar",
            "verify_calls": 0,
            "native_rounds": {
                "rounds": 4,
                "native": 4,
                "mlx": 0,
                "native_share": 1.0,
                "engine": "on",
                "mlx_reasons": {},
            },
        }
    }
    assert server._warmup_native_rounds(gen, require_draft=False) == (True, 4, False)
