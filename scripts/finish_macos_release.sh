#!/usr/bin/env bash
# The second half of a Mac release: Apple's check of the signed app, the disk image, Apple's check of that, and the files for
# the website and the update feed.
#
#   scripts/finish_macos_release.sh check       does Apple accept the login?
#   scripts/finish_macos_release.sh OUT_ROOT    the folder with the signed MTPLX.app
#
# scripts/release_macos_v1.sh calls both. With MTPLX_RELEASE_STOP_AFTER_APP=1 it ends before the second call: until then
# nothing has left this Mac. Running it again starts over. The settings are the release script's own.
set -euo pipefail

NOTARY_LOGIN=()
if [[ -n "${MTPLX_NOTARY_PROFILE:-}" ]]; then
  NOTARY_LOGIN=(--keychain-profile "$MTPLX_NOTARY_PROFILE")
elif [[ -n "${MTPLX_ASC_KEY:-}" && -n "${MTPLX_ASC_KEY_ID:-}" && -n "${MTPLX_ASC_ISSUER_ID:-}" ]]; then
  NOTARY_LOGIN=(--key "$MTPLX_ASC_KEY" --key-id "$MTPLX_ASC_KEY_ID" --issuer "$MTPLX_ASC_ISSUER_ID")
fi
if [[ "${MTPLX_SKIP_NOTARIZATION:-0}" != "1" ]]; then
  if [[ "${#NOTARY_LOGIN[@]}" == "0" ]]; then
    echo "error: notarization credentials missing; set MTPLX_NOTARY_PROFILE or App Store Connect key env" >&2
    exit 1
  fi
  if ! xcrun notarytool history "${NOTARY_LOGIN[@]}" >/dev/null; then
    echo "error: Apple's notary service refused the login above" >&2
    exit 1
  fi
fi
[[ "${1:-}" != "check" ]] || exit 0

OUT_ROOT="${1:-}"
APP_BUNDLE="$OUT_ROOT/MTPLX.app"
CODESIGN_IDENTITY="${MTPLX_CODESIGN_IDENTITY:-${MTPLX_DEVELOPER_ID_APPLICATION:-}}"
if [[ ! -d "$APP_BUNDLE" || -z "$CODESIGN_IDENTITY" ]]; then
  echo "usage: MTPLX_CODESIGN_IDENTITY=... finish_macos_release.sh OUT_ROOT (the folder with the signed MTPLX.app)" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP_BUNDLE/Contents/Info.plist")"
APP_BUILD="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$APP_BUNDLE/Contents/Info.plist")"
RELEASE_TAG="${MTPLX_RELEASE_TAG:-v$VERSION}"
GITHUB_ASSET_BASE="${MTPLX_GITHUB_ASSET_BASE:-https://github.com/${MTPLX_GITHUB_REPO:-youssofal/MTPLX}/releases/download/$RELEASE_TAG}"
DMG="$OUT_ROOT/MTPLX-$VERSION.dmg"
DMG_STAGE="$OUT_ROOT/dmg-stage"
APP_NOTARY_ZIP="$OUT_ROOT/MTPLX-$VERSION.app.zip"
PYTOOLS_VENV="$OUT_ROOT/python-tools-venv"
SITE_OUT="$OUT_ROOT/site"
RELEASES_OUT="$SITE_OUT/releases"
NOTES_OUT="$RELEASES_OUT/notes"
SPARKLE_ARCHIVES="$OUT_ROOT/sparkle-archives"
RELEASE_NOTES_MD="$ROOT/docs/releases/v$VERSION.md"

submit_notarization() {
  xcrun notarytool submit "$1" "${NOTARY_LOGIN[@]}" --wait
}

if [[ "${MTPLX_SKIP_NOTARIZATION:-0}" != "1" ]]; then
  echo "Submitting app for notarization"
  /usr/bin/ditto -c -k --keepParent --norsrc "$APP_BUNDLE" "$APP_NOTARY_ZIP"
  submit_notarization "$APP_NOTARY_ZIP"
  xcrun stapler staple "$APP_BUNDLE"
  xcrun stapler validate "$APP_BUNDLE"
  /usr/sbin/spctl --assess --type execute --verbose "$APP_BUNDLE"
fi

echo "Creating DMG"
/bin/rm -rf "$DMG_STAGE"
/bin/mkdir -p "$DMG_STAGE"
/usr/bin/ditto --norsrc "$APP_BUNDLE" "$DMG_STAGE/MTPLX.app"
/bin/ln -s /Applications "$DMG_STAGE/Applications"
/usr/bin/xattr -rc "$DMG_STAGE" >/dev/null 2>&1 || true
/usr/bin/find "$DMG_STAGE" -depth -exec /usr/bin/xattr -c {} + >/dev/null 2>&1 || true

/usr/bin/hdiutil create \
  -volname "MTPLX $VERSION" \
  -srcfolder "$DMG_STAGE" \
  -ov \
  -format UDZO \
  "$DMG"

/usr/bin/codesign --force --timestamp --sign "$CODESIGN_IDENTITY" "$DMG"
/usr/bin/codesign --verify --deep --strict --verbose=4 "$APP_BUNDLE"

if [[ "${MTPLX_SKIP_NOTARIZATION:-0}" != "1" ]]; then
  echo "Submitting DMG for notarization"
  submit_notarization "$DMG"
  xcrun stapler staple "$DMG"
  xcrun stapler validate "$DMG"
  /usr/sbin/spctl --assess --type execute --verbose "$APP_BUNDLE"
  /usr/sbin/spctl --assess --type open --context context:primary-signature --verbose "$DMG"
else
  echo "warning: notarization skipped; this artifact is not release-ready" >&2
fi

DMG_SHA256="$(/usr/bin/shasum -a 256 "$DMG" | /usr/bin/awk '{print $1}')"
DMG_SIZE="$(/usr/bin/stat -f%z "$DMG")"
printf '%s  %s\n' "$DMG_SHA256" "$(basename "$DMG")" > "$DMG.sha256"

RELEASE_NOTES_URL="https://mtplx.com/releases/notes/v$VERSION.html"
DMG_URL="$GITHUB_ASSET_BASE/$(basename "$DMG")"

# Sparkle's "what's new" dialog and the hosted notes page render the real
# release notes authored in docs/releases/v$VERSION.md, which the release
# script has checked. scripts/render_release_notes.py owns the page template,
# readable in light and dark mode (#367), and the rehearsal kit renders through
# the same file, so do not inline a template copy here again.
"$PYTOOLS_VENV/bin/python" "$ROOT/scripts/render_release_notes.py" \
  "$RELEASE_NOTES_MD" "$NOTES_OUT/v$VERSION.html" "$VERSION"

"$PYTOOLS_VENV/bin/python" - "$RELEASES_OUT/latest.json" "$VERSION" "$APP_BUILD" "$DMG_URL" "$DMG_SHA256" "$DMG_SIZE" "$RELEASE_NOTES_URL" <<'PY'
import datetime
import json
import sys

path, version, build, dmg_url, sha, size, notes = sys.argv[1:]
payload = {
    "app_version": version,
    "app_build": build,
    "minimum_cli_version": version,
    "recommended_cli_version": version,
    "dmg_url": dmg_url,
    "dmg_sha256": sha,
    "dmg_size_bytes": int(size),
    "pypi_version": version,
    "homebrew_formula_version": version,
    "release_notes_url": notes,
    "published_at": datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY

/usr/bin/ditto --norsrc "$DMG" "$SPARKLE_ARCHIVES/$(basename "$DMG")"
/usr/bin/ditto --norsrc "$NOTES_OUT/v$VERSION.html" "$SPARKLE_ARCHIVES/MTPLX-$VERSION.html"
/usr/bin/ditto --norsrc "$NOTES_OUT/v$VERSION.html" "$NOTES_OUT/MTPLX-$VERSION.html"

if [[ "${MTPLX_SPARKLE_SIGN_LATER:-0}" != "1" ]]; then
  "$ROOT/scripts/sign_update_feed.sh" sign "$OUT_ROOT"
else
  echo "The update feed is NOT signed yet. Before anything is published: scripts/sign_update_feed.sh sign $OUT_ROOT"
fi

cat > "$SITE_OUT/download.html" <<HTML
<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=$DMG_URL">
<title>Download MTPLX</title>
<p><a href="$DMG_URL">Download MTPLX $VERSION</a></p>
HTML

cat <<SUMMARY

Release artifact staged locally.
DMG: $DMG
SHA256: $DMG_SHA256
Size: $DMG_SIZE
Website payload: $SITE_OUT

Nothing has been published by this script.
SUMMARY
