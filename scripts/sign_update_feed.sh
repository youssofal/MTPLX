#!/usr/bin/env bash
# Sparkle's part of a Mac release: the key in the Keychain signs the DMG, and the update feed is written.
#
#   scripts/sign_update_feed.sh check OUT_ROOT   may both of Sparkle's tools read the key? macOS asks for the password here
#   scripts/sign_update_feed.sh sign OUT_ROOT    sign the DMG in OUT_ROOT and write OUT_ROOT/site/releases/appcast.xml
#
# scripts/release_macos_v1.sh calls both. With MTPLX_SPARKLE_SIGN_LATER=1 it calls neither: a release can then be built while
# nobody is there to answer the Keychain, and `sign` finishes it in seconds. The settings are the release script's own.
set -euo pipefail

VERB="${1:-}"
OUT_ROOT="${2:-}"
if [[ "$VERB" != "check" && "$VERB" != "sign" ]] || [[ ! -d "$OUT_ROOT" ]]; then
  echo "usage: sign_update_feed.sh check|sign OUT_ROOT" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_ROOT="$ROOT/apps/MTPLXApp"
VERSION="${MTPLX_RELEASE_VERSION:-$(/usr/bin/awk -F'"' '/^version = / { print $2; exit }' "$ROOT/pyproject.toml")}"
RELEASE_TAG="${MTPLX_RELEASE_TAG:-v$VERSION}"
GITHUB_ASSET_BASE="${MTPLX_GITHUB_ASSET_BASE:-https://github.com/${MTPLX_GITHUB_REPO:-youssofal/MTPLX}/releases/download/$RELEASE_TAG}"
RELEASE_NOTES_URL="https://mtplx.com/releases/notes/v$VERSION.html"
SPARKLE_ARCHIVES="$OUT_ROOT/sparkle-archives"
FEED="$OUT_ROOT/site/releases/appcast.xml"
SPARKLE_PRIVATE_KEY="${MTPLX_SPARKLE_PRIVATE_KEY:-${SPARKLE_PRIVATE_KEY:-}}"
SPARKLE_PRIVATE_KEY_FILE="${MTPLX_SPARKLE_PRIVATE_KEY_FILE:-${SPARKLE_PRIVATE_KEY_FILE:-}}"
SPARKLE_KEY_ACCOUNT="${MTPLX_SPARKLE_KEY_ACCOUNT:-ed25519}"

if [[ -z "$SPARKLE_PRIVATE_KEY" && -z "$SPARKLE_PRIVATE_KEY_FILE" && "${MTPLX_SPARKLE_ALLOW_KEYCHAIN:-0}" != "1" ]]; then
  echo "error: Sparkle appcast signing key missing; set MTPLX_SPARKLE_PRIVATE_KEY or MTPLX_SPARKLE_PRIVATE_KEY_FILE" >&2
  echo "note: set MTPLX_SPARKLE_ALLOW_KEYCHAIN=1 only for interactive local signing, because Keychain access can block unattended releases" >&2
  exit 1
fi

sparkle_tool() {
  local tool
  tool="$(/usr/bin/find "$APP_ROOT/.build" -path "*/bin/$1" -type f -print 2>/dev/null | /usr/bin/head -n 1)"
  if [[ -z "$tool" ]]; then
    echo "error: Sparkle $1 tool not found under $APP_ROOT/.build" >&2
    exit 1
  fi
  printf '%s' "$tool"
}
GENERATE_APPCAST="$(sparkle_tool generate_appcast)"
GENERATE_KEYS="$(sparkle_tool generate_keys)"

if [[ -z "$SPARKLE_PRIVATE_KEY" && -z "$SPARKLE_PRIVATE_KEY_FILE" ]]; then
  # The Keychain knows a program by its exact build: after a Sparkle update
  # it asks for the password once for each of the two tools.
  echo "Reading the Sparkle key from the Keychain (allow both tools if macOS asks)"
  # A built app says itself which key it trusts; before the build the release script does.
  if [[ -d "$OUT_ROOT/MTPLX.app" ]]; then
    TRUSTED="$(/usr/libexec/PlistBuddy -c 'Print :SUPublicEDKey' "$OUT_ROOT/MTPLX.app/Contents/Info.plist")"
  else
    TRUSTED="${MTPLX_SPARKLE_PUBLIC_ED_KEY:?the public key the app will trust}"
  fi
  KEYCHAIN_PUBLIC_KEY="$("$GENERATE_KEYS" -p --account "$SPARKLE_KEY_ACCOUNT")"
  if [[ "$KEYCHAIN_PUBLIC_KEY" != "$TRUSTED" ]]; then
    echo "error: the Sparkle key in the Keychain is not the one the app trusts" >&2
    echo "  keychain[$SPARKLE_KEY_ACCOUNT]: $KEYCHAIN_PUBLIC_KEY" >&2
    echo "  app: $TRUSTED" >&2
    exit 1
  fi
  # On an empty folder: it reads the key first and, without one, goes on
  # and writes an unsigned feed.
  EMPTY="$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/mtplx-feed-probe.XXXXXX")"
  FEED_PROBE="$("$GENERATE_APPCAST" --account "$SPARKLE_KEY_ACCOUNT" "$EMPTY" 2>&1 || true)"
  /bin/rm -rf "$EMPTY"
  if [[ "$FEED_PROBE" == *"not found in the Keychain"* ]]; then
    echo "error: generate_appcast may not read the Sparkle key; the feed would go out unsigned" >&2
    exit 1
  fi
fi
[[ "$VERB" == "sign" ]] || exit 0

/bin/rm -f "$SPARKLE_ARCHIVES"/*.xml  # a feed from an earlier try would only be updated
APPCAST_ARGS=()
if "$GENERATE_APPCAST" --help 2>&1 | /usr/bin/grep -q -- '--download-url-prefix'; then
  APPCAST_ARGS+=(--download-url-prefix "$GITHUB_ASSET_BASE/")
fi
if "$GENERATE_APPCAST" --help 2>&1 | /usr/bin/grep -q -- '--full-release-notes-url'; then
  APPCAST_ARGS+=(--full-release-notes-url "$RELEASE_NOTES_URL")
fi

if [[ -n "$SPARKLE_PRIVATE_KEY" ]]; then
  printf '%s' "$SPARKLE_PRIVATE_KEY" | "$GENERATE_APPCAST" --ed-key-file - "${APPCAST_ARGS[@]}" "$SPARKLE_ARCHIVES"
elif [[ -n "$SPARKLE_PRIVATE_KEY_FILE" ]]; then
  "$GENERATE_APPCAST" --ed-key-file "$SPARKLE_PRIVATE_KEY_FILE" "${APPCAST_ARGS[@]}" "$SPARKLE_ARCHIVES"
else
  "$GENERATE_APPCAST" --account "$SPARKLE_KEY_ACCOUNT" "${APPCAST_ARGS[@]}" "$SPARKLE_ARCHIVES"
fi

APPCAST_SOURCE="$(
  /usr/bin/find "$SPARKLE_ARCHIVES" -maxdepth 1 -name '*.xml' -type f -print | /usr/bin/head -n 1
)"
if [[ -z "$APPCAST_SOURCE" ]]; then
  echo "error: generate_appcast did not produce an XML appcast" >&2
  exit 1
fi
/usr/bin/ditto --norsrc "$APPCAST_SOURCE" "$FEED"

/usr/bin/python3 - "$FEED" "$RELEASE_NOTES_URL" "$VERSION" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
release_notes_url = sys.argv[2]
version = sys.argv[3]
xml = path.read_text(encoding="utf-8")
replacements = [
    f"https://mtplx.com/releases/MTPLX-{version}.html",
    f"https://mtplx.com/releases/notes/MTPLX-{version}.html",
]
for old in replacements:
    xml = xml.replace(old, release_notes_url)
if release_notes_url not in xml:
    raise SystemExit("error: appcast does not contain the expected release notes URL")
path.write_text(xml, encoding="utf-8")
PY

if ! /usr/bin/grep -q 'sparkle:edSignature' "$FEED"; then
  echo "error: appcast is missing Sparkle EdDSA signature" >&2
  exit 1
fi
echo "Signed update feed: $FEED"
