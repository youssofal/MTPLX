#!/usr/bin/env bash
# The release's first gate: the whole Python suite, in one process, on this commit.
#
#   scripts/run_release_suite.sh ENGINE    ENGINE is this tree's compiled engine; without it a skipped engine test counts as failed
#
# It takes the better part of an hour. If it ran to its end and something was red, the next start on the same commit names what was
# red and runs that, twice, instead of everything. The tests that compare two kernels by the clock may simply do that. For any
# other, somebody must have read why it was red and written it down. A run that was cut off or died proves nothing, and neither
# does one on another commit: then everything runs again.
set -euo pipefail

ENGINE="${1:?usage: run_release_suite.sh ENGINE}"
cd "$(dirname "$0")/.."
COMMIT="$(git rev-parse HEAD)"
# Beside the checkout's own git data: not in the tree, and out of the way of anybody's pytest in this folder.
NOTE="$(git rev-parse --absolute-git-dir)/release-suite"  # "red COMMIT" or "green COMMIT", then every test that was red once on it
BY_THE_CLOCK='tests/test_smode_int8_nax_and_moe_w4a8.py::test_gpu_*_speedup*'
run() {
  INKLING_TEST_ENGINE="$ENGINE" MTPLX_THERMALFORGE_FORBID_LIVE=1 .venv/bin/python -m pytest -q -rs -o "cache_dir=$NOTE.cache" "$@"
}

if [[ "$(head -n 1 "$NOTE" 2>/dev/null)" == *" $COMMIT" ]]; then
  red=() unread=0
  while IFS= read -r test; do
    reason="$(TEST="$test " awk 'index($0, ENVIRON["TEST"]) == 1 { print substr($0, length(ENVIRON["TEST"]) + 1) }' "$NOTE.why" 2>/dev/null || true)"
    [[ "$test" != $BY_THE_CLOCK ]] || reason="compares two kernels by the clock"
    echo "Red once on this commit: $test  (${reason:-nobody has said why})"
    [[ -n "$reason" ]] || unread=1
    red+=("$test")
  done < <(tail -n +2 "$NOTE")
  if [[ "$(head -n 1 "$NOTE")" == red* ]]; then
    [[ "$unread" == 0 ]] || { echo "error: read why, write a line \"TEST reason\" into $NOTE.why, then start again" >&2; exit 1; }
    run "${red[@]}"
    run "${red[@]}"
    sed -i '' "1s/^red/green/" "$NOTE"
  fi
  echo "The whole suite is green on this commit"
  exit 0
fi

/bin/rm -rf "$NOTE" "$NOTE.why" "$NOTE.cache"
status=0
run || status=$?
case "$status" in  # pytest: 0 green, 1 tests failed; anything else means that it did not get to its end
  0) echo "green $COMMIT" > "$NOTE" ;;
  1) names="$(.venv/bin/python -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))))' "$NOTE.cache/v/cache/lastfailed")"
    printf 'red %s\n%s\n' "$COMMIT" "$names" > "$NOTE" ;;
esac
exit "$status"
