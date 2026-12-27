#!/usr/bin/env bash
# Reduce the Merak nodding sequence of UT 2026-12-25: calibration, reduction, nodding check.
#
# Usage
#   bash code/run_merak_ut20261225.sh [calib|reduce|nods|all|wide|tpe] [WORKERS]
#
#   calib    master dark and bad-pixel mask from the night's 400 darks (reduction/calib_UT20261225/)
#   reduce   reduce-gnomic Merak_UT20261225 (reduction/Merak_UT20261225/; continues a run that stopped)
#   nods     nod_strategy.py (reduction/nod_strategy_Merak_UT20261225/; continues a reading that stopped)
#   wide     the same coadds, stars and angles with 4.7 arcsec cuts for KLIP-TPE (reduction/Merak_UT20261225_wide/): radius
#            440 px, unstable detector areas left out, bins of 33 coadds, two per visit to a nod; continues a run that stopped
#   tpe      klip-tpe-gnomic on the finished wide reduction (its own environment, ~/venvs/gnomic-kliptpe); continues a run
#            that stopped
#   all      the first three in order (default); a finished step is passed over
#   WORKERS  worker processes, default 24
#
# Needs the gnomic environment (source ~/venvs/gnomic/bin/activate). Raw data are only read, and nothing is
# deleted. The coadds take about 65 GB in reduction/Merak_UT20261225/work/, the calibration 20 GB.
set -euo pipefail
WHAT="${1:-all}"
WORKERS="${2:-24}"
ROOT="/Volumes/RAID64TB/GNOMIC"
RED="${ROOT:?}/reduction"
CODE="$(cd "$(dirname "$0")" && pwd)"
case "${WHAT}" in calib|reduce|nods|all|wide|tpe) ;; *) echo "usage: $0 [calib|reduce|nods|all|wide|tpe] [WORKERS]"; exit 2 ;; esac

if [[ "${WHAT}" == calib || "${WHAT}" == all ]]; then
  if [[ -f "${RED:?}/calib_UT20261225/MD5SUMS_UT20261225.txt" ]]; then
    echo "calibration done already"
  else
    python3 "${CODE:?}/make_badpix_mask.py" --tag UT20261225 --workers "${WORKERS}" \
      --darks folder=Darks_UT20261225,kind=,ut=20261225,files=1935-2334 \
      --long-darks folder=UT20261224/raw,kind=,ut=20261224,files=507-516 \
      --sky folder=Merak_UT20261225/raw,kind=,ut=20261225,files=600-699 \
      --open-sky folder=Procyon_UT20261225/raw,kind=,ut=20261225,files=21-30 \
      --outside "${RED:?}/calib_UT20261219/gnomic_badpix_UT20261219.fits" \
      --compare "${ROOT:?}/data/old/COLD_TEST_20261216/reduction/calib/master_badpix.fits" \
      --low-resp 0.7 --high-resp 1.4
  fi
fi
if [[ "${WHAT}" == reduce || "${WHAT}" == all ]]; then
  if [[ -f "${RED:?}/Merak_UT20261225/summary.json" ]]; then
    echo "reduction done already"
  elif [[ -d "${RED:?}/Merak_UT20261225" ]]; then
    reduce-gnomic Merak_UT20261225 --workers "${WORKERS}" --resume
  else
    reduce-gnomic Merak_UT20261225 --workers "${WORKERS}"
  fi
fi
if [[ "${WHAT}" == nods || "${WHAT}" == all ]]; then
  python3 "${CODE:?}/nod_strategy.py" extract Merak_UT20261225 --workers "${WORKERS}"
  python3 "${CODE:?}/nod_strategy.py" analyze Merak_UT20261225
fi
WIDE="${RED:?}/Merak_UT20261225_wide"
if [[ "${WHAT}" == wide ]]; then
  [[ -f "${RED:?}/Merak_UT20261225/summary.json" ]] || { echo "finish the reduction first: $0 reduce"; exit 1; }
  ARGS=(--workers "${WORKERS}" --set out_suffix=_wide --set radius=440 --set unstable_ratio=2.5 --set prebin=33)
  if [[ -f "${WIDE:?}/summary.json" ]]; then
    echo "wide reduction done already"
  elif [[ -d "${WIDE:?}" ]]; then
    reduce-gnomic Merak_UT20261225 "${ARGS[@]}" --resume
  else
    reduce-gnomic Merak_UT20261225 "${ARGS[@]}"
  fi
fi
if [[ "${WHAT}" == tpe ]]; then
  [[ -f "${WIDE:?}/summary.json" ]] || { echo "finish the wide reduction first: $0 wide"; exit 1; }
  MORE=()
  if [[ -d "${WIDE:?}/klip_tpe/run_Merak_UT20261225_wide_comb" ]]; then MORE=(--resume); fi
  "${HOME:?}/venvs/gnomic-kliptpe/bin/klip-tpe-gnomic" "${WIDE:?}" --tag comb --workers "${WORKERS}" \
    --n-iter 5000 2500 --n-init 250 --filter-max 63 --use-contrast 1.2e-3 4e-4 4e-4 4e-4 4e-4 5e-4 ${MORE[@]+"${MORE[@]}"}
fi
echo "done: ${WHAT}"
