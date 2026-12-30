#!/bin/bash
# Outcome-model rows with the 2400 Hz single-carrier modes (#609), round 1: session_data's kinds, half steered by the
# stand-in as shipped (native shifter; spread limit 4 Hz), half with no spread limit (Python shifter), PEP 5, AGC.
# From the worktree's root. Restartable: session_data skips the seeds its file has.
set -euo pipefail
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/sc_outcome; J=${J:-14}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5 DATA2G_SINGLE_CARRIER=1
git rev-parse HEAD | tee -a $O/round1.commit
run() {  # name, sessions, first seed, limit (4: as shipped), kind's flags
  local name=$1 n=$2 f=$3 lim=$4; shift 4
  local skip="" extra=""
  [ "$lim" = 4 ] || { skip="--skip gear"; extra="--single-spread $lim"; }
  local t=$SECONDS
  $PY tools/with_native.py $skip scripts/session_data.py --agc "$@" $extra --sessions $n --first $f --jobs $J \
    --out $O/session_data_$name.csv > $O/session_data_$name.log 2>&1
  echo "$name: $n sessions, $(($(wc -l < $O/session_data_$name.csv) - 1)) rows, $((SECONDS - t)) s"
}
run sc1_open_sev      800 28000000 99 --severe
run sc1_open          700 28100000 99
run sc1              700 28200000 4
run sc1_open_fastlow  250 28300000 99 --fastlow
run sc1_fastlow       250 28350000 4  --fastlow
run sc1_open_high     250 28400000 99 --high
run sc1_high          250 28450000 4  --high
run sc1_awgnhigh      200 28500000 4  --high --kinds awgn
run sc1_slow          300 28550000 4  --slow
run sc1_short         300 28600000 4  --short
run sc1_floor         200 28650000 4  --floor
run sc1_sev           200 28700000 4  --severe
echo "round 1 done"
