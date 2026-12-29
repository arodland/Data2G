#!/bin/bash
# Round 3 (#609), all of it: data, then training beside the baselines of the second seed set, then judging r3s.
set -euo pipefail
O=runs/sc_outcome; M=$PWD/$O
J=14 MODEL=r2s $O/round2.sh c
J=10 $O/judge2.sh 31000 off=0:- standin=1:- & base=$!
$O/train.sh r3 $O/r2l $O/r2s.npz $(ls $O/session_data_sc[123]*.csv | paste -sd,)
wait $base
export J=14
$O/judge2.sh 30000 r3on=1:$M/r3s.npz r3off=0:$M/r3s.npz
$O/judge2.sh 31000 r3on=1:$M/r3s.npz r3off=0:$M/r3s.npz
STUDY=$O/doppler_loss.py TAG=_f CELLS=f3:4,f3:12,f4:4,f4:12,f6:4,f6:12 $O/judge2.sh 31000 r3on=1:$M/r3s.npz
$O/chat.sh r3=1:$M/r3s.npz
echo round 3 done
