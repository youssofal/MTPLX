from mtplx.commands.forge import _is_benign_family_verify_decline


def test_request_start_is_benign_cold_start_lifecycle_decline():
    assert _is_benign_family_verify_decline("request_start")
    assert _is_benign_family_verify_decline("native_site:request_start")
    assert _is_benign_family_verify_decline("dflash2_draft_request_start")
    assert _is_benign_family_verify_decline("dflash2_verify_request_start")
