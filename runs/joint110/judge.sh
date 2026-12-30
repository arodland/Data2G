#!/bin/bash
# judge.sh <seed0> <arm>=<single>:<estimator>:<model or -> ... : loss_study, 12 x 600 s, PEP 5, one arm after another; "-"
# the installed model (native shifter), else DATA2G_OUTCOME_MODEL (Python shifter). CELLS overrides the cells: #609's 36 and
# two with carriers at 25 dB. A killed run leaves no csv.
set -euo pipefail
S=$1; shift
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/joint110; J=${J:-15} TAG=${TAG:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5
if [ -z "${CELLS:-}" ]; then
  for c in nvis-d lowlat-d hilat-m hilat-d; do for s in 0 10 20; do CELLS="${CELLS:-}$c:$s,"; done; done
  CELLS="${CELLS}mpd:0,mpd:5,mpd:10,mpd:20,mpp:-6,mpp:0,mpp:10,mpp:20,mpg:-4,mpg:0,mpg:10,mpg:20,awgn:0,awgn:4,awgn:10,awgn:20"
  CELLS="${CELLS},awgn:-18,awgn:-14,awgn:-8,mpp:-14,mpp:-12,mpp:-8,mpd:-13,mpg:-8,awgn:15,awgn:10:carriers,mpp:10:carriers"
fi
for a in "$@"; do
  name=${a%%=*}; IFS=: read -r sw est m <<< "${a#*=}"; f=$O/judge_${name}${TAG}_s$S
  env=(DATA2G_SINGLE_CARRIER=$sw DATA2G_CHANNEL_ESTIMATOR=$est); [ "$m" = - ] || env+=(DATA2G_OUTCOME_MODEL=$m)
  t=$SECONDS
  [ -s $f.csv ] || { env "${env[@]}" $PY tools/with_native.py --dd-budget inf scripts/loss_study.py --seeds 12 --seed0 $S \
    --horizon 600 --jobs $J --cap ${CAP:-2} --policy shift+cpm --cells "$CELLS" --out $f.part > $f.log 2>&1; mv $f.part $f.csv; }
  echo "$name s$S $((SECONDS - t)) s"
done
