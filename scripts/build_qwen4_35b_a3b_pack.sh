#!/bin/bash
# Build Qwen4-35B-A3B-MTPLX-Optimized-Speed and its FP16 sibling.
# See docs/plans/2026-12-04-qwen4-35b-a3b-optimized-speed-fp16.md.
#
# Each step is skipped when its output is already there, so a rerun resumes.
#
# Environment:
#   MODEL_ROOT     where the source and the packs go   (default ~/.mtplx/models)
#   FORGE_OUT      forge progress root                  (default ~/.mtplx/forge)
#   MIN_FREE_GIB   free space needed before a download  (default 150)
#   CLEAN_SOURCE=1 is a no-op in this version (it deletes nothing). Delete
#                  the downloaded bf16 source by hand if you need the space.
#   SKIP_TUNE=1    do not run `mtplx tune --retune`
#   PY             the mtplx venv python                 (default repo .venv)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
MTPLX="${MTPLX:-${REPO_DIR}/.venv/bin/mtplx}"

SOURCE_REPO="Qwen/Qwen4-35B-A3B"
RECIPE="qwen4-35b-a3b-optimized-speed"
PARENT="Qwen4-35B-A3B-MTPLX-Optimized-Speed"
CHILD="${PARENT}-FP16"
CHILD_ID="mtplx-qwen4-35b-a3b-optimized-speed-fp16"
RUN_ID="${RUN_ID:-q4-35b-a3b-speed}"

MODEL_ROOT="${MODEL_ROOT:-${HOME}/.mtplx/models}"
FORGE_OUT="${FORGE_OUT:-${HOME}/.mtplx/forge}"
MIN_FREE_GIB="${MIN_FREE_GIB:-150}"
LOG_DIR="${FORGE_OUT}/${RUN_ID}-logs"
mkdir -p "${MODEL_ROOT}" "${FORGE_OUT}" "${LOG_DIR}"

PARENT_DIR="${MODEL_ROOT}/${PARENT}"
CHILD_DIR="${MODEL_ROOT}/${CHILD}"

say() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }
free_gib() { df -g "${MODEL_ROOT}" | awk 'NR==2 {print $4}'; }
pack_done() { [[ -f "$1/mtplx_runtime.json" && -f "$1/config.json" ]]; }

run_step() {
  local name="$1"; shift
  say "step ${name}: $*"
  "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
  local rc=${PIPESTATUS[0]}
  [[ ${rc} -eq 0 ]] || die "step ${name} failed (exit ${rc}), log ${LOG_DIR}/${name}.log"
}

# The downloaded source: a folder under MODEL_ROOT with a qwen4_moe config and
# no MTPLX runtime contract.
# NOTE: this heuristic can match any unconverted qwen4_moe folder under
# MODEL_ROOT. Prefer `mtplx forge day-zero`, which deletes only the exact path
# from its download receipt.
find_source_dir() {
  local d
  for d in "${MODEL_ROOT}"/*/; do
    d="${d%/}"
    [[ -f "${d}/config.json" && ! -f "${d}/mtplx_runtime.json" ]] || continue
    grep -q '"qwen4_moe"' "${d}/config.json" && { echo "${d}"; return 0; }
  done
  return 1
}

say "model root ${MODEL_ROOT}, free $(free_gib) GiB, logs ${LOG_DIR}"
[[ -x "${MTPLX}" ]] || die "mtplx not found at ${MTPLX}"

# 1. Census must say GO.
run_step census "${MTPLX}" forge census "${SOURCE_REPO}"
grep -q '^  GO:' "${LOG_DIR}/census.log" || die "census did not say GO"

# 2. BF16 Optimized Speed pack.
if pack_done "${PARENT_DIR}"; then
  say "skip build: ${PARENT_DIR} exists"
else
  # A pack folder without mtplx_runtime.json is a failed earlier run. Forge
  # would not reuse it and would write a second copy as "${PARENT}-1".
  if [[ -d "${PARENT_DIR}" ]]; then
    say "removing unstamped pack from a failed run: ${PARENT_DIR}"
    rm -rf -- "${PARENT_DIR}"
  fi
  if ! find_source_dir >/dev/null; then
    free="$(free_gib)"
    (( free >= MIN_FREE_GIB )) || die "only ${free} GiB free on ${MODEL_ROOT}, need ${MIN_FREE_GIB} GiB (source ~106 GiB + pack ~34 GiB + margin)"
  fi
  run_step build "${MTPLX}" forge build \
    --repo "${SOURCE_REPO}" \
    --model-root "${MODEL_ROOT}" \
    --out "${FORGE_OUT}" \
    --run-id "${RUN_ID}" \
    --recipe "${RECIPE}" \
    --branded-name "${PARENT}" \
    --verification full-load
  pack_done "${PARENT_DIR}" || die "build finished but ${PARENT_DIR} has no mtplx_runtime.json"
fi

# 3. CLEAN_SOURCE does nothing in this version. The forge download receipt
# has no source folder key, so the script cannot find the exact source path.
# Delete the bf16 source by hand if you need the space.
if [[ "${CLEAN_SOURCE:-0}" == "1" ]]; then
  say "CLEAN_SOURCE is a no-op in this version"
fi

# 4. FP16 sibling for M1 and M2 (APFS clones, rewrites only bf16 regions).
if pack_done "${CHILD_DIR}"; then
  say "skip fp16: ${CHILD_DIR} exists"
else
  run_step fp16 "${MTPLX}" forge fp16 "${PARENT_DIR}" "${CHILD_DIR}" \
    --public-model-id "${CHILD_ID}"
fi

# 5. Verify and inspect the FP16 pack.
run_step verify "${MTPLX}" forge verify "${CHILD_DIR}"
run_step inspect "${MTPLX}" forge inspect "${CHILD_DIR}"
run_step model-inspect "${MTPLX}" inspect "${CHILD_DIR}"

# 6. Pick the MTP depth for this Mac.
if [[ "${SKIP_TUNE:-0}" != "1" ]]; then
  run_step tune "${MTPLX}" tune --model "${CHILD_DIR}" --retune --yes
fi

du -sh "${PARENT_DIR}" "${CHILD_DIR}" | tee "${LOG_DIR}/sizes.log"
say "done. free $(free_gib) GiB. serve with: ${MTPLX} serve --model ${CHILD_DIR}"
