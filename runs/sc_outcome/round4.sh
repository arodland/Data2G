#!/bin/bash
# Round 4 (#609): the 5-8 Hz rows (round2.sh d) and --gap-weight 5; then judging r4s. Restartable.
set -euo pipefail
O=runs/sc_outcome; M=$PWD/$O; export J=14
[ "$(tail -n+2 $O/session_data_sc4_doppler.csv | cut -d, -f1 | sort -u | wc -l)" -ge 410 ] || { echo "no 5-8 Hz rows"; exit 1; }
[ -s $O/r4s.npz ] || GAP=5 $O/train.sh r4 $O/r3l $O/r3s.npz $(ls $O/session_data_sc[1234]*.csv | paste -sd,)
STUDY=$O/doppler_loss.py TAG=_f CELLS=f3:4,f3:12,f4:4,f4:12,f6:4,f6:12 $O/judge2.sh 31000 r4on=1:$M/r4s.npz
$O/chat.sh r4=1:$M/r4s.npz
$O/judge2.sh 30000 r4on=1:$M/r4s.npz r4off=0:$M/r4s.npz
$O/judge2.sh 31000 r4on=1:$M/r4s.npz r4off=0:$M/r4s.npz
echo round 4 done
