#!/usr/bin/env bash
# Reduce the Merak nodding sequence of UT 2026-12-25 on a computer that holds only its Merak and dark files.
#
# Usage
#   bash code/run_merak_ut20261225_local.sh ROOT [check|calib|reduce|wide|tpe] [WORKERS]
#
#   ROOT     folder that holds Merak_UT20261225/ and Darks_UT20261225/, with the files in each folder itself or in
#            its raw/ subfolder; the products go to ROOT/reduction/
#   check    count the files and list the settings; writes nothing (default)
#   calib    master dark and bad-pixel mask (ROOT/reduction/calib_UT20261225_local/)
#   reduce   reduce-gnomic Merak_UT20261225 (ROOT/reduction/Merak_UT20261225/); continues a run that stopped
#   wide     the same coadds, stars and angles with 440 px cuts for KLIP-TPE (ROOT/reduction/Merak_UT20261225_v4/);
#            continues a run that stopped
#   tpe      klip-tpe-gnomic on the finished wide reduction (from ~/venvs/gnomic-kliptpe); continues a run that stopped
#   WORKERS  worker processes, default 8
#
# The settings are those of run_merak_ut20261225.sh. The mask differs: without the files of other nights and stars it has
# no HOT flag, and no response flags behind the field stops or within 32 px of their edges; every pixel with a dark above
# 7000 ADU is masked instead (of 339,000 such pixels in the lit field, one responds normally). Needs the gnomic environment
# (source ~/venvs/gnomic/bin/activate). GNOMIC_STATS_FROM, when set, is the work folder of an earlier calib step, to save
# reading its files again. Raw data are only read, and nothing is deleted.
set -euo pipefail
usage() { echo "usage: $0 ROOT [check|calib|reduce|wide|tpe] [WORKERS]" >&2; exit 2; }
[[ $# -ge 1 && -d "$1" ]] || usage
ROOT="$(cd "$1" && pwd)"
WHAT="${2:-check}"
WORKERS="${3:-8}"
case "${WHAT}" in check|calib|reduce|wide|tpe) ;; *) usage ;; esac
CODE="$(cd "$(dirname "$0")" && pwd)"
RED="${ROOT:?}/reduction"
CAL="${RED:?}/calib_UT20261225_local"
WIDE="${RED:?}/Merak_UT20261225_v4"

# Print a set's folder relative to ROOT: its raw/ subfolder where there is one.
folder_of() {
  if [[ -d "${ROOT:?}/$1/raw" ]]; then echo "$1/raw"
  elif [[ -d "${ROOT:?}/$1" ]]; then echo "$1"
  else echo "no folder ${ROOT:?}/$1" >&2; return 1; fi
}

# Count a set's files with numbers FIRST to LAST: count_files FOLDER FIRST LAST
count_files() {
  local n=0 k
  for ((k = $2; k <= $3; k++)); do
    if compgen -G "${ROOT:?}/$1/GNOMIC_UT20261225_$(printf '%05d' "$k").fits*" > /dev/null; then n=$((n + 1)); fi
  done
  echo "$n"
}

if [[ "${WHAT}" != tpe ]]; then
  MERAK="$(folder_of Merak_UT20261225)"
  DARKS="$(folder_of Darks_UT20261225)"
  NM="$(count_files "${MERAK}" 562 1928)"
  ND="$(count_files "${DARKS}" 1935 2334)"
  echo "Merak nodding files: ${NM} of 1367 in ${MERAK}; darks: ${ND} of 400 in ${DARKS}"
  ARGS=(Merak_UT20261225 --workers "${WORKERS}" --set data_root="${ROOT:?}" --set out_root="${RED:?}" --set folder="${MERAK}"
        --set dark="${CAL:?}/gnomic_master_dark_UT20261225.fits" --set badpix="${CAL:?}/gnomic_badpix_UT20261225.fits")
fi
if [[ "${WHAT}" == check ]]; then
  reduce-gnomic "${ARGS[@]}" --dry-run
  exit 0
fi
if [[ "${WHAT}" == calib || "${WHAT}" == reduce ]]; then
  [[ "${NM}" == 1367 && "${ND}" == 400 ]] || { echo "files are missing; nothing done" >&2; exit 1; }
fi
if [[ "${WHAT}" == calib ]]; then
  if [[ -f "${CAL:?}/MD5SUMS_UT20261225.txt" ]]; then
    echo "calibration done already"
  else
    mkdir -p "${RED:?}"
    python3 "${CODE:?}/make_badpix_mask.py" --tag UT20261225 --workers "${WORKERS}" --data-root "${ROOT:?}" --out "${CAL:?}" \
      --darks "folder=${DARKS},kind=,ut=20261225,files=1935-2334" \
      --sky "folder=${MERAK},kind=,ut=20261225,files=600-699" \
      --low-resp 0.7 --high-resp 1.4 --stuck-adu 7000 ${GNOMIC_STATS_FROM:+--stats-from "${GNOMIC_STATS_FROM}"}
  fi
fi
if [[ "${WHAT}" == reduce ]]; then
  [[ -f "${CAL:?}/MD5SUMS_UT20261225.txt" ]] || { echo "make the calibration first: $0 ROOT calib" >&2; exit 1; }
  if [[ -f "${RED:?}/Merak_UT20261225/summary.json" ]]; then
    echo "reduction done already"
  elif [[ -d "${RED:?}/Merak_UT20261225" ]]; then
    reduce-gnomic "${ARGS[@]}" --resume
  else
    reduce-gnomic "${ARGS[@]}"
  fi
fi
if [[ "${WHAT}" == wide ]]; then
  [[ -f "${RED:?}/Merak_UT20261225/summary.json" ]] || { echo "finish the reduction first: $0 ROOT reduce" >&2; exit 1; }
  ARGS+=(--set out_suffix=_v4 --set radius=440 --set unstable_ratio=2.5 --set prebin=33)
  if [[ -f "${WIDE:?}/summary.json" ]]; then
    echo "wide reduction done already"
  elif [[ -d "${WIDE:?}" ]]; then
    reduce-gnomic "${ARGS[@]}" --resume
  else
    reduce-gnomic "${ARGS[@]}"
  fi
fi
if [[ "${WHAT}" == tpe ]]; then
  [[ -f "${WIDE:?}/summary.json" ]] || { echo "finish the wide reduction first: $0 ROOT wide" >&2; exit 1; }
  MORE=()
  if [[ -d "${WIDE:?}/klip_tpe/run_Merak_UT20261225_v4_binned" ]]; then MORE=(--resume); fi
  "${HOME:?}/venvs/gnomic-kliptpe/bin/klip-tpe-gnomic" "${WIDE:?}" --tag binned --workers "${WORKERS}" \
    --n-iter 5000 2500 --n-init 250 --pixel-bin 5 --n-remeasure 8 --filter-max 150 --use-contrast 2.5e-3 3.9e-4 2.6e-4 3.9e-4 4.7e-4 4.9e-4 ${MORE[@]+"${MORE[@]}"}
fi
echo "done: ${WHAT}"
