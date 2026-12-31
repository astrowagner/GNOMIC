#!/usr/bin/env bash
# Reduce the low-gain sequences of UT 2026-12-31 (Procyon and Alcor, SX only).
#
# Usage
#   bash code/run_lowgain_ut20261231.sh ROOT check|mask|reduce|tpe [Procyon|Alcor] [WORKERS]
#
#   ROOT     folder that holds Procyon_UT20261231/raw, Alcor_UT20261231/raw, SKY_UT20261231 and Darks_UT20261231
#            (sort_night.py); the products go to ROOT/reduction/
#   check    count the files and list the settings; writes nothing
#   mask     bad-pixel mask from the sky and dark files (ROOT/reduction/calib_master_UT20261231/); a finished mask is passed over
#   reduce   reduce-gnomic TARGET_UT20261231 (ROOT/reduction/TARGET_UT20261231/); a run that stopped goes on
#   tpe      klip-tpe-gnomic on the finished reduction; a run that stopped goes on. Needs CONTRASTS, one injected contrast per
#            annulus, such as CONTRASTS="2e-3 3e-4": take them from check_products.py
#   WORKERS  worker processes, default 8
#
# Uses GNOMIC_VENV (default ~/venvs/gnomic-kliptpe). Raw data are only read, and nothing is deleted.
set -euo pipefail
usage() { echo "usage: $0 ROOT check|mask|reduce|tpe [Procyon|Alcor] [WORKERS]" >&2; exit 2; }
[[ $# -ge 2 && -d "$1" ]] || usage
ROOT="$(cd "$1" && pwd)"
WHAT="$2"
TARGET="${3:-Procyon}"
WORKERS="${4:-8}"
case "${WHAT}" in check|mask|reduce|tpe) ;; *) usage ;; esac
case "${TARGET}" in Procyon|Alcor) ;; *) usage ;; esac
[[ "${WORKERS}" =~ ^[0-9]+$ ]] || usage
CODE="$(cd "$(dirname "$0")" && pwd)"
BIN="${GNOMIC_VENV:-${HOME:?}/venvs/gnomic-kliptpe}/bin"
RED="${ROOT:?}/reduction"
MASK="${RED:?}/calib_master_UT20261231/gnomic_badpix_master_UT20261231.fits"
SET="${TARGET:?}_UT20261231"
OUT="${RED:?}/${SET:?}"
ARGS=("${SET}" --workers "${WORKERS}" --set data_root="${ROOT:?}" --set out_root="${RED:?}" --set badpix="${MASK:?}")
case "${WHAT}" in
  check)
    for d in Procyon_UT20261231/raw Alcor_UT20261231/raw SKY_UT20261231 Darks_UT20261231; do
      echo "${d}: $(find "${ROOT:?}/${d:?}" -name 'GNOMIC_UT20261231_*.fits' | wc -l) files"
    done
    "${BIN:?}/reduce-gnomic" "${ARGS[@]}" --dry-run ;;
  mask)
    if [[ -f "${MASK:?}" ]]; then echo "mask done already"
    else "${BIN:?}/python" "${CODE:?}/make_lowgain_badpix.py" --sky "${ROOT:?}/SKY_UT20261231" --darks "${ROOT:?}/Darks_UT20261231" \
           --out "${RED:?}/calib_master_UT20261231" --tag master_UT20261231 --workers "${WORKERS}"; fi ;;
  reduce)
    [[ -f "${MASK:?}" ]] || { echo "make the mask first" >&2; exit 1; }
    if [[ -f "${OUT:?}/summary.json" ]]; then echo "reduction done already"
    elif [[ -d "${OUT:?}" ]]; then "${BIN:?}/reduce-gnomic" "${ARGS[@]}" --resume
    else "${BIN:?}/reduce-gnomic" "${ARGS[@]}"; fi ;;
  tpe)
    [[ -f "${OUT:?}/summary.json" ]] || { echo "finish the reduction first" >&2; exit 1; }
    [[ -n "${CONTRASTS:-}" ]] || { echo "set CONTRASTS, one per annulus (check_products.py prints them)" >&2; exit 2; }
    read -r -a CON <<< "${CONTRASTS}"
    MORE=()
    if [[ -d "${OUT:?}/klip_tpe/run_${SET:?}_binned" ]]; then MORE=(--resume); fi
    "${BIN:?}/klip-tpe-gnomic" "${OUT:?}" --tag binned --workers "${WORKERS}" --n-iter 5000 2500 --n-init 250 --pixel-bin 5 \
      --n-remeasure 8 --filter-max 150 --use-contrast "${CON[@]}" ${MORE[@]+"${MORE[@]}"} ;;
esac
echo "done: ${WHAT}"
