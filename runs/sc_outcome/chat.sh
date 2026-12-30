#!/bin/bash
# chat.sh <arm>=<switch>:<model or -> ... : chat messages of 2-60 B (CHAT ON), latency per message, PEP 5, seeds 0-11, an arm
# after another. The cells: around the SNR of the first single-carrier QSO (2026-12-28: 3 km on 80 m, 15-19 dB average).
set -euo pipefail
PY=/home/andrew/code/Data2G/.venv/bin/python; O=runs/sc_outcome
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATA2G_THREADS=1 DATA2G_PEP_REF_DB=5
export CHAT_PROBE_SIZES=2,60 CHAT_PROBE_WORKERS=${J:-14} CHAT_PROBE_HORIZON=600
CELLS=${CELLS:-awgn:8 awgn:14 mpg:8 mpg:14 mpp:8 mpp:14 mpd:8 mpd:14 nvis-d:8 nvis-d:14}
for a in "$@"; do
  name=${a%%=*}; v=${a#*=}; m=${v#*:}
  env=(DATA2G_SINGLE_CARRIER=${v%%:*} CHAT_PROBE_OUT=$O/chat_$name.json); [ "$m" = - ] || env+=(DATA2G_OUTCOME_MODEL=$m)
  [ -s $O/chat_$name.json ] || env "${env[@]}" $PY tools/with_native.py --dd-budget inf scripts/chat_probe.py 12 $CELLS > $O/chat_$name.log 2>&1
  echo "== $name"; grep latency $O/chat_$name.log
done
