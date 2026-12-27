#!/usr/bin/env bash
# Reduce the complete Procyon sequence of UT 2026-12-19 and optimize KLIP on it.
#
# Usage
#   bash code/run_procyon_ut20261219_all.sh calib|reduce|prep|tpe [WORKERS]
#
#   calib    bad-pixel mask with the response limits 0.7 and 1.4, from the statistics that the first mask of the night
#            saved (reduction/calib_UT20261219_v2/); a finished mask is passed over
#   reduce   reduce-gnomic Procyon_UT20261219_all (reduction/Procyon_UT20261219_all/); a run that stopped goes on
#   prep     calib, then reduce
#   tpe      klip-tpe-gnomic on the finished reduction, from the start (klip_tpe/run_Procyon_UT20261219_all_comb/);
#            a run that stopped goes on
#   WORKERS  worker processes, default 12
#
# calib and reduce need the gnomic environment (source ~/venvs/gnomic/bin/activate); tpe uses ~/venvs/gnomic-kliptpe.
# Raw data and earlier results are only read, and nothing is deleted. The reduction takes about 80 GB.
set -euo pipefail
WHAT="${1:-}"
WORKERS="${2:-12}"
ROOT="/Volumes/RAID64TB/GNOMIC"
RED="${ROOT:?}/reduction"
CODE="$(cd "$(dirname "$0")" && pwd)"
OUT="${RED:?}/Procyon_UT20261219_all"
case "${WHAT}" in calib|reduce|prep|tpe) ;; *) echo "usage: $0 calib|reduce|prep|tpe [WORKERS]"; exit 2 ;; esac
[[ "${WORKERS}" =~ ^[0-9]+$ ]] || { echo "WORKERS must be a number"; exit 2; }

if [[ "${WHAT}" == calib || "${WHAT}" == prep ]]; then
  if [[ -f "${RED:?}/calib_UT20261219_v2/MD5SUMS_UT20261219_v2.txt" ]]; then
    echo "bad-pixel mask done already"
  else
    python3 "${CODE:?}/make_badpix_mask.py" --tag UT20261219_v2 --workers "${WORKERS}" \
      --darks folder=UT20261218,kind=DARK,ut=20261219,files=1-66 \
      --long-darks folder=DARKS_UT20261218/raw,kind=,ut=20261218 \
      --sky folder=UT20261218,kind=SCIENCE,target=Procyon,files=1484-1523 \
      --stats-from "${RED:?}/calib_UT20261219/work_UT20261219" \
      --compare "${ROOT:?}/data/old/COLD_TEST_20261216/reduction/calib/master_badpix.fits" \
      --low-resp 0.7 --high-resp 1.4
  fi
fi
if [[ "${WHAT}" == reduce || "${WHAT}" == prep ]]; then
  if [[ -f "${OUT:?}/summary.json" ]]; then
    echo "reduction done already"
  elif [[ -d "${OUT:?}" ]]; then
    reduce-gnomic Procyon_UT20261219_all --workers "${WORKERS}" --resume
  else
    reduce-gnomic Procyon_UT20261219_all --workers "${WORKERS}"
  fi
fi
if [[ "${WHAT}" == tpe ]]; then
  [[ -f "${OUT:?}/summary.json" ]] || { echo "finish the reduction first: $0 reduce"; exit 1; }
  MORE=()
  if [[ -d "${OUT:?}/klip_tpe/run_Procyon_UT20261219_all_comb" ]]; then MORE=(--resume); fi
  "${HOME:?}/venvs/gnomic-kliptpe/bin/klip-tpe-gnomic" "${OUT:?}" --tag comb --workers "${WORKERS}" \
    --n-iter 5000 2500 --n-init 250 --filter-max 63 --use-contrast 1.5e-3 2e-4 1.2e-4 1.4e-4 1.2e-4 2.5e-4 ${MORE[@]+"${MORE[@]}"}
fi
echo "done: ${WHAT}"
