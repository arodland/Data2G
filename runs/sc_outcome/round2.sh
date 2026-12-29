#!/bin/bash
# Outcome-model rows (#609), round 2: steered by the round 1 student (r1s.npz), held at cells. round2.sh <part>
#   a: where round 1 lost to the stand-in or the installed model (judge seeds 30000-30011; chat.sh for the chat cells)
#   b: CELLS, retrain_regret's highest
set -euo pipefail
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/sc_outcome; J=${J:-14}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5 DATA2G_SINGLE_CARRIER=1
export DATA2G_OUTCOME_MODEL=$PWD/$O/r1s.npz
run() {  # name, sessions, first seed, cells, flags
  local name=$1 n=$2 f=$3 cells=$4 t=$SECONDS; shift 4
  $PY tools/with_native.py scripts/session_data.py --agc --cells "$cells" "$@" --sessions $n --first $f --jobs $J \
    --out $O/session_data_$name.csv > $O/session_data_$name.log 2>&1
  echo "$name: $n sessions, $(($(wc -l < $O/session_data_$name.csv) - 1)) rows, $((SECONDS - t)) s"
}
git rev-parse HEAD
case $1 in
a) run sc2_loss 420 28800000 mpg:-8,mpp:-8,hilat-m:10,hilat-m:20,lowlat-d:10,awgn:-8
   run sc2_chat 280 28820000 nvis-d:8,nvis-d:14,mpg:8,mpg:14,mpp:8,mpd:8,awgn:8 --short ;;
b) run sc2_regret 500 28840000 "$CELLS" ;;
esac
