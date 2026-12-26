"""A chat on the SSD outlives an update: 3.2 finds what public 3.1.0 saved, and 3.1.0 what 3.2 saved.

3.1.0 names a chat by schema and digest alone. 3.2 had begun to add compute mode and layout, and passed over every
older chat. The names below are the ones real servers wrote for one chat with Qwen4-35B, digests shortened.
"""

from pathlib import Path

import mlx.core as mx
import pytest

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.session_bank import SessionBank, build_bank_policy_fingerprint

BASE = "template=fa5c7fb06ab489f8;thinking=1;mtp_history_policy=committed;draft_head=dc350fd786120c26"
LOSSLESS, SMODE = "75d8515d", "0c1b2a39"
FROM_310 = f"{BASE};bsv=3;epd={LOSSLESS}"
SPELLED_OUT = f"{BASE};bsv=3;compute_mode=lossless;kv_layout=token_major;epd={LOSSLESS}"
SMODE_310 = f"{BASE};bsv=3;epd={SMODE}"
IDS = list(range(1200))


class _Attention:
    def __init__(self, state=(None, None)):
        self.state, self.meta_state = state, None

    def is_trimmable(self):
        return True


class _Recurrent:
    meta_state = ("owned_recurrent_state", "persistent_eval")

    def __init__(self, state=(None, None)):
        self.state = list(state)

    def is_trimmable(self):
        return False

    def replace_state(self, value):
        self.state = list(value)


class _Runtime:
    model_path, mtp_enabled = Path("models/example"), True

    def make_cache(self):
        return [_Attention(), _Recurrent()]


@pytest.fixture(autouse=True)
def _processor():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def _bank(folder, mode=None, digest=None):
    """The store as a 3.2 server sets it up; without ``mode`` the way 3.1.0 did."""

    cold = SessionBankColdTier(base_dir=folder, mode="on", min_prefix_tokens=2)
    bank = SessionBank(max_entries=4, max_bytes=1 << 28, per_session_max_bytes=1 << 28, cold_tier=cold)
    bank.execution_profile_digest = digest
    if mode is not None:
        bank.compute_mode, bank.kv_layout = mode, "token_major"
    return bank, cold


def _save(folder, name):
    bank, cold = _bank(folder)
    rows = [mx.random.normal((1, 2, 1200, 8)).astype(mx.bfloat16) for _ in range(2)]
    point = CacheSnapshot(states=(None, (mx.ones((1, 3, 8)), mx.ones((1, 2, 8, 8)))), meta_states=(None, ("boundary",)))
    try:
        entry = bank.put(
            runtime=_Runtime(), token_ids=IDS, cache=[_Attention(tuple(rows)), _Recurrent(point.states[1])],
            logits=mx.zeros((1, 32)), hidden=None, session_id="chat", mtp_history_policy="committed", snapshot_epoch=1200,
            draft_head_identity="dc350fd786120c26", policy_fingerprint=name, gdn_boundaries=[(1024, point, None)],
        )
        assert entry is not None and cold.flush(timeout_s=30.0) is True
    finally:
        cold.close()


def _found(folder, mode, digest):
    """What a server finds on the SSD: the whole chat when it goes on, the saved point when its ending changed."""

    bank, cold = _bank(folder, mode, digest)
    names = dict(mtp_history_policy="committed", draft_head_identity="dc350fd786120c26", policy_fingerprint=BASE, require_mtp_history=False)
    try:
        near = bank.near_prefix_candidates(
            [*range(1050), 99001, 99002], block_size=256, block_min_matched_tokens=512, allow_block_prefix=True,
            model_path="models/example", mtp_enabled=True, require_suffix_token=True, **names,
        )
        whole = bank.restore(_Runtime(), [*IDS, 7, 8], **names)
        return (
            whole.entry.prefix_len if whole is not None else 0,
            near[0][0].gdn_boundaries[0][0] if near else 0,
        )
    finally:
        cold.close()


@pytest.mark.parametrize("name", [FROM_310, SPELLED_OUT], ids=["public 3.1.0", "a test build before 3.2.0"])
def test_a_lossless_chat_is_found_after_the_update(tmp_path, name):
    _save(tmp_path, name)
    assert _found(tmp_path, "lossless", LOSSLESS) == (1200, 1024)


@pytest.mark.parametrize(
    "name, mode, digest",
    [(FROM_310, "smode_std", SMODE), (SMODE_310, "lossless", LOSSLESS), (SMODE_310, "smode_std", SMODE)],
    ids=["lossless for S-Mode", "S-Mode for lossless", "S-Mode of 3.1.0, which does not say its layout"],
)
def test_a_chat_kept_in_another_way_is_not(tmp_path, name, mode, digest):
    _save(tmp_path, name)
    assert _found(tmp_path, mode, digest) == (0, 0)


def test_the_name_of_a_lossless_chat_is_the_one_310_gives_it():
    plain = dict(bank_schema_version=3, compute_mode="lossless", kv_layout="token_major", execution_profile_digest=LOSSLESS)
    assert build_bank_policy_fingerprint(BASE, **plain) == FROM_310
    assert build_bank_policy_fingerprint(SPELLED_OUT, **plain) == FROM_310
    packed = build_bank_policy_fingerprint(BASE, **{**plain, "compute_mode": "smode_std", "kv_layout": "qsa_sym_int8", "execution_profile_digest": SMODE})
    assert packed == f"{BASE};bsv=3;compute_mode=smode_std;kv_layout=qsa_sym_int8;epd={SMODE}"
