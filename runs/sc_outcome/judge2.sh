#!/bin/bash
# judge.sh <seed0> <arm>=<switch>:<model or ->... : loss_study over the judge's cells, 12 x 600 s, PEP 5, one arm after
# another; "-" the installed model (native shifter), else DATA2G_OUTCOME_MODEL (Python shifter). CELLS overrides the cells.
set -euo pipefail
S=$1; shift
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/sc_outcome; J=${J:-14}
STUDY=${STUDY:-scripts/loss_study.py} TAG=${TAG:-}  # runs/sc_outcome/doppler_loss.py and _f: its paths
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5
if [ -z "${CELLS:-}" ]; then
  for c in nvis-d lowlat-d hilat-m hilat-d; do for s in 0 10 20; do CELLS="${CELLS:-}$c:$s,"; done; done
  CELLS="${CELLS}mpd:0,mpd:5,mpd:10,mpd:20,mpp:-6,mpp:0,mpp:10,mpp:20,mpg:-4,mpg:0,mpg:10,mpg:20,awgn:0,awgn:4,awgn:10,awgn:20"
  CELLS="${CELLS},awgn:-18,awgn:-14,awgn:-8,mpp:-14,mpp:-12,mpp:-8,mpd:-13,mpg:-8"
fi
for a in "$@"; do
  name=${a%%=*}; v=${a#*=}; sw=${v%%:*}; m=${v#*:}
  env=(DATA2G_SINGLE_CARRIER=$sw); [ "$m" = - ] || env+=(DATA2G_OUTCOME_MODEL=$m)
  [ -s $O/judge_${name}${TAG}_s$S.csv ] || env "${env[@]}" $PY tools/with_native.py --dd-budget inf $STUDY --seeds 12 \
    --seed0 $S --horizon 600 --jobs $J --policy shift+cpm --cells "$CELLS" --out $O/judge_${name}${TAG}_s$S.part > $O/judge_${name}${TAG}_s$S.log 2>&1
  [ -s $O/judge_${name}${TAG}_s$S.csv ] || mv $O/judge_${name}${TAG}_s$S.part $O/judge_${name}${TAG}_s$S.csv  # (a killed run leaves no csv)
done
