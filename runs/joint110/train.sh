#!/bin/bash
# The outcome model for 1.1.0: baseband ACE (#565), the neural channel estimator (#543) and single carrier (#609) in one.
# r4l1..12 of #609 (they know the sc24 modes) continued on every stack's rows; one student from r4s at LCB 0.5. No new
# sessions: the rows are archived in the main checkout's runs/outcome-data. From the worktree's root; restartable.
#   train.sh <round> [<members' prefix> <student's init> <more rows>]   GAP: cnp_outcome --gap-weight (rows the last members predict badly: here ACE's and the nets')
set -euo pipefail
R=$1 GAP=${GAP:-5}
A=/home/andrew/code/Data2G/runs; PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/joint110; S=$A/outcome-data
FROM=${2:-$A/sc609/r4l} INIT=${3:-$A/sc609/r4s.npz}
export DATA2G_SINGLE_CARRIER=1 PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
below() { [ -s "$O/$3.csv" ] || awk -F, -v c="$2" "NR==1 || (\$1 < c ${4:-})" "$S/$1.csv" > "$O/$3.csv"; D=$D,$O/$3.csv; }
D=$(ls $S/session_data_sc[1234]*.csv | paste -sd,)${4:+,$4}
below session_data_ace565 27401000 ace565_train
# (the nn sets' last sixth held out; nn1's stations with the old lite dropped, the last column)
i=0; for k in _fast _tone "" _sev; do n=(1600 800 1200 600); c=$((n[i] * 5 / 6))
  below session_data_nn2$k $((28400000 + i * 100000 + c)) nn2${k}_train
  below session_data_nn1$k $((28000000 + i * 100000 + c)) nn1${k}_train '&& $NF != "lite"'
  i=$((i + 1)); done
D=$D,$A/retrain533/session_data_r4_train.csv
for s in pilot ctl r2; do D=$D,$A/pilot487/session_data_${s}_train.csv; done
for s in "" _slow _high _awgnhigh _fastlow _floor _sev _short; do D=$D,$A/r427/session_data_r427$s.csv; done
D=$D,$A/r427/outcome_data_general_r427.csv,$A/r427/outcome_data_n10top_r427.csv
wc -l $O/*_train.csv
member() {  # again after a failure: the GPU is shared, and another program can fill it
  for try in $(seq 20); do
    [ -s $O/${R}l$1.npz ] && return
    OMP_NUM_THREADS=4 $PY -m scripts.cnp_outcome $D --labels --init $FROM$1.npz --seed $1 --lr 2e-4 \
      --gap-weight $GAP --epochs 15 --out $O/${R}l$1.npz > $O/${R}l$1.log 2>&1 || sleep 60
  done
}
for k in $(seq 12); do member $k & (( k % 3 == 0 )) && wait; done
wait
[ -s $O/${R}le12.npz ] || $PY -m scripts.train_outcome x --ensemble $(printf "$O/${R}l%d.npz," $(seq 11))$O/${R}l12.npz --out $O/${R}le12.npz
[ -s $O/${R}s.npz ] || OMP_NUM_THREADS=12 DATA2G_OUTCOME_LCB=0.5 $PY -m scripts.cnp_outcome $D --teacher $O/${R}le12.npz --init $INIT \
  --lr 2e-4 --epochs 20 --out $O/${R}s.npz > $O/${R}s.log 2>&1
for f in $O/${R}l1.log $O/${R}l12.log $O/${R}s.log; do echo "== $f"; tail -n 8 $f; done
