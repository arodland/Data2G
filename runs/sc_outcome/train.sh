#!/bin/bash
# Members and student of a round (#609): train.sh <round> <members' prefix> <student's init> <round's csvs, comma-separated>
# Round 1 continues r4l1..12 (the installed model's teachers, #533), extended with the single-carrier modes; later rounds
# continue the last round's. The mix: r4's (docs/outcome-training-data.md) and the rounds' own rows. LCB 0.5.
# GAP: cnp_outcome --gap-weight, 5 from round 4 (one member, held-out sessions: 5, 15 and 40 alike, old modes level).
set -euo pipefail
R=$1 FROM=$2 INIT=$3 NEW=$4
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/sc_outcome; A=/home/andrew/code/Data2G/runs
export DATA2G_SINGLE_CARRIER=1 PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=$NEW,$A/retrain533/session_data_r4_train.csv
for s in pilot ctl r2; do D=$D,$A/pilot487/session_data_${s}_train.csv; done
for s in "" _slow _high _awgnhigh _fastlow _floor _sev _short; do D=$D,$A/r427/session_data_r427$s.csv; done
D=$D,$A/r427/outcome_data_general_r427.csv,$A/r427/outcome_data_n10top_r427.csv
for k in $(seq 12); do
  [ -s $O/${R}l$k.npz ] || OMP_NUM_THREADS=4 $PY -m scripts.cnp_outcome $D --labels --init $FROM$k.npz --seed $k --lr 2e-4 ${GAP:+--gap-weight $GAP} \
    --epochs 15 --out $O/${R}l$k.npz > $O/${R}l$k.log 2>&1 &
  (( k % 3 == 0 )) && wait
done
wait
$PY -m scripts.train_outcome x --ensemble $(printf "$O/${R}l%d.npz," $(seq 11))$O/${R}l12.npz --out $O/${R}le12.npz
OMP_NUM_THREADS=12 DATA2G_OUTCOME_LCB=0.5 $PY -m scripts.cnp_outcome $D --teacher $O/${R}le12.npz --init $INIT --lr 2e-4 \
  --epochs 20 --out $O/${R}s.npz > $O/${R}s.log 2>&1
tail -n 3 $O/${R}l*.log; cat $O/${R}s.log
