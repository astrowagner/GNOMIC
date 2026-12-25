#!/usr/bin/env bash
# Reduce the Merak nodding sequence of UT 2026-12-25: calibration, reduction, nodding check.
#
# Usage
#   bash code/run_merak_ut20261225.sh [calib|reduce|nods|all] [WORKERS]
#
#   calib    master dark and bad-pixel mask from the night's 400 darks (reduction/calib_UT20261225/)
#   reduce   reduce-gnomic Merak_UT20261225 (reduction/Merak_UT20261225/; continues a run that stopped)
#   nods     nod_strategy.py (reduction/nod_strategy_Merak_UT20261225/; continues a reading that stopped)
#   all      the three in order (default); a finished step is passed over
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
case "${WHAT}" in calib|reduce|nods|all) ;; *) echo "usage: $0 [calib|reduce|nods|all] [WORKERS]"; exit 2 ;; esac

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
echo "done: ${WHAT}"
