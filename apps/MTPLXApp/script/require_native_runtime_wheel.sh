#!/usr/bin/env bash
# Fails unless an app bundle ships the native runtime wheels.
#
# A release bundle carries two wheels: the baseline in
# Contents/Resources/Runtime and the one for newer macOS in Runtime/Native,
# beside the selector that picks between them on the Mac the app lands on.
# Both carry the compiled engine (mtplx/_engine*.so). A bundle built with a
# pure-Python wheel in either place installs and runs: every model is then
# served on the slower MLX path, and nothing at build time says so.
#
# usage: require_native_runtime_wheel.sh <App.app>
set -euo pipefail

bundle="${1:?usage: require_native_runtime_wheel.sh <App.app>}"
runtime="$bundle/Contents/Resources/Runtime"

shopt -s nullglob
baseline=("$runtime/"mtplx-*.whl)
native=("$runtime/Native/"mtplx-*.whl)
if (( ${#baseline[@]} == 0 )); then
  echo "error: public release bundle has no runtime wheel under Contents/Resources/Runtime" >&2
  echo "set MTPLX_RUNTIME_WHEEL to the release wheel (absolute path)" >&2
  exit 1
fi
if (( ${#native[@]} == 0 )); then
  echo "error: public release bundle has no native runtime wheel under Contents/Resources/Runtime/Native" >&2
  echo "set MTPLX_NATIVE_RUNTIME_WHEEL to the native mtplx wheel (absolute path)" >&2
  exit 1
fi
for wheel in "${baseline[@]}" "${native[@]}"; do
  # The listing is read whole before it is searched, so an early match
  # cannot end the pipe under the lister and fail the check.
  members="$(/usr/bin/unzip -Z1 "$wheel" 2>/dev/null || true)"
  if ! /usr/bin/grep -Eq '^mtplx/_engine[^/]*\.so$' <<<"$members"; then
    echo "error: $(basename "$wheel") has no compiled engine (mtplx/_engine*.so); it is a pure-Python wheel" >&2
    exit 1
  fi
done
if [[ ! -f "$runtime/select_runtime_wheel.py" ]]; then
  echo "error: public release bundle has no wheel selector at Contents/Resources/Runtime/select_runtime_wheel.py" >&2
  exit 1
fi
