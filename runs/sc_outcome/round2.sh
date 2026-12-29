#!/bin/bash
# Outcome-model rows (#609), round 2: steered by the round 1 student (r1s.npz), held at cells. round2.sh <part>
#   a: where round 1 lost to the stand-in or the installed model (judge seeds 30000-30011; chat.sh for the chat cells)
#   b: CELLS, retrain_regret's highest
#   c: round 3, steered by round 2's student (MODEL=r2s): both sides of the edge where sc24-4-r1/6 stops working on
#      fading, which it put 2 dB low (judge: mpp:-8 -26%, mpg:-8 -32%; 55 rows under -8 dB so far), and lowlat-d:10
set -euo pipefail
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/sc_outcome; J=${J:-14}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5 DATA2G_SINGLE_CARRIER=1
#   d: round 4's: 5-8 Hz, where round 3 lost to no single carrier (f6:4 -31%, f6:12 -16%) on 6 to 83 rows a mode
export DATA2G_OUTCOME_MODEL=$PWD/$O/${MODEL:-r1s}.npz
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
c) run sc3_edge 420 28860000 mpg:-8,mpg:-9,mpg:-10,mpp:-8,mpp:-9,mpp:-10,mpd:-9,awgn:-10,lowlat-d:10 ;;
d) C=; for f in 5 6 8; do for d in 0 4 8 12 16; do C=$C,f$f:$d; done; done
   run sc4_doppler 420 28880000 ${C#,} ;;
esac
