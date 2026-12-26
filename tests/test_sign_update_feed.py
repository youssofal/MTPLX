"""scripts/sign_update_feed.sh with stand-ins for Sparkle's two tools: which key it accepts, and that no unsigned feed gets out."""

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "sign_update_feed.sh"
pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="uses macOS tools")

KEYS = '#!/bin/bash\n[[ -n "${KEYCHAIN_KEY:-}" ]] && echo "$KEYCHAIN_KEY" || { echo "no key" >&2; exit 1; }\n'
APPCAST = """#!/bin/bash
[[ "$*" == *--help* ]] && { echo "--download-url-prefix --full-release-notes-url"; exit 0; }
echo "$*" >> "$CALLS"
folder="${@: -1}"
[[ -n "${REFUSED:-}" ]] && echo "key not found in the Keychain"
signature='sparkle:edSignature="abc" '
[[ -n "${UNSIGNED:-}" ]] && signature=
echo "<item><link>https://mtplx.com/releases/MTPLX-9.8.7.html</link><enclosure ${signature}/></item>" > "$folder/appcast.xml"
"""


@pytest.fixture
def release(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    tools = repo / "apps/MTPLXApp/.build/artifacts/sparkle/Sparkle/bin"
    for folder in (repo / "scripts", tools, out / "sparkle-archives", out / "site/releases"):
        folder.mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nversion = "9.8.7"\n')
    shutil.copy(SCRIPT, repo / "scripts")
    for name, body in (("generate_keys", KEYS), ("generate_appcast", APPCAST)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)

    def run(verb, **env):
        clean = {k: v for k, v in os.environ.items() if "SPARKLE" not in k and not k.startswith("MTPLX_")}
        return subprocess.run([str(repo / "scripts" / SCRIPT.name), verb, str(out)], capture_output=True, text=True,
                              env={**clean, "CALLS": str(tmp_path / "calls"), "MTPLX_SPARKLE_PUBLIC_ED_KEY": "right", **env})

    run.out, run.calls = out, tmp_path / "calls"
    return run


def app_trusts(release, key):
    (release.out / "MTPLX.app/Contents").mkdir(parents=True)
    (release.out / "MTPLX.app/Contents/Info.plist").write_bytes(plistlib.dumps({"SUPublicEDKey": key}))


def test_no_key_and_no_permission_to_ask_for_it(release):
    done = release("check")
    assert done.returncode == 1 and "signing key missing" in done.stderr


def test_the_look_at_the_key_writes_nothing(release):
    done = release("check", MTPLX_SPARKLE_ALLOW_KEYCHAIN="1", KEYCHAIN_KEY="right")
    assert done.returncode == 0, done.stderr
    assert not list((release.out / "sparkle-archives").iterdir()) and not list((release.out / "site/releases").iterdir())


@pytest.mark.parametrize("env, says", [
    ({"KEYCHAIN_KEY": "another"}, "not the one the app trusts"),
    ({"KEYCHAIN_KEY": "right", "REFUSED": "1"}, "may not read the Sparkle key"),
])
def test_a_key_that_cannot_sign_stops_before_the_gates(release, env, says):
    done = release("check", MTPLX_SPARKLE_ALLOW_KEYCHAIN="1", **env)
    assert done.returncode == 1 and says in done.stderr


def test_signed_later_it_asks_the_built_app_which_key_it_trusts(release):
    app_trusts(release, "the app's")
    assert release("sign", MTPLX_SPARKLE_ALLOW_KEYCHAIN="1", KEYCHAIN_KEY="right").returncode == 1
    done = release("sign", MTPLX_SPARKLE_ALLOW_KEYCHAIN="1", KEYCHAIN_KEY="the app's")
    assert done.returncode == 0, done.stderr


def test_the_feed_is_signed_and_leads_to_the_notes(release):
    (release.out / "sparkle-archives/old.xml").write_text("a feed of an earlier try")
    done = release("sign", MTPLX_SPARKLE_PRIVATE_KEY_FILE="/a/key")
    assert done.returncode == 0, done.stderr
    feed = (release.out / "site/releases/appcast.xml").read_text()
    assert "sparkle:edSignature" in feed and "https://mtplx.com/releases/notes/v9.8.7.html" in feed
    assert "/releases/download/v9.8.7/" in release.calls.read_text() and "--ed-key-file /a/key" in release.calls.read_text()


def test_an_unsigned_feed_is_an_error(release):
    done = release("sign", MTPLX_SPARKLE_PRIVATE_KEY_FILE="/a/key", UNSIGNED="1")
    assert done.returncode == 1 and "missing Sparkle EdDSA signature" in done.stderr
