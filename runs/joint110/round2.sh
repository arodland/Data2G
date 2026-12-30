#!/bin/bash
# Round 2: rows from the merged receiver (ACE, nets, DAR, single carrier together), held at the cells round 1 lost on fresh
# seeds (judge 34000, 35000, 35100), steered by j1s, each station's estimator drawn.
set -euo pipefail
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/joint110; J=${J:-15}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5
export DATA2G_OUTCOME_MODEL=$PWD/$O/j1s.npz
run() {  # name, sessions, first seed, single carrier, cells
  DATA2G_SINGLE_CARRIER=$4 $PY tools/with_native.py scripts/session_data.py --agc --estimators --cells "$5" --sessions $2 --first $3 --jobs $J \
    --out $O/session_data_$1.csv > $O/session_data_$1.log 2>&1
  echo "$1: $(($(wc -l < $O/session_data_$1.csv) - 1)) rows"
}
run j2_sc 540 31000000 1 mpp:-9,mpp:-8,mpp:-7,mpp:-6,mpg:-8,hilat-m:15,hilat-m:20,hilat-m:22
run j2_off 240 31010000 0 awgn:9,awgn:10,awgn:11,hilat-m:20
