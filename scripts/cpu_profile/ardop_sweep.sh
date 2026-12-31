#!/bin/bash
# ardoptrials.py at the IONOS SIM paper's VARA points (paper_points.txt: same
# channels, SNRs and message sizes), JOBS points at once (default 4, ~0.25 of
# a core each; real time). The 2300 points run at ARDOP2's 2400MAX.
#   TNC=<.../bin/ardop2-tnc> scripts/cpu_profile/ardop_sweep.sh [regex on "bw channel snr bytes rate"] [out dir]
# WINS: "3 5" (default): every point to 3 completed transfers, then on to 5;
# a finished seed is not repeated. A transfer over 3x the paper's VARA time
# (at least 15 min) fails, as vara_sweep.sh. Reports: <out>/<bw>_<channel>_<snr>dB.txt.
# NOISE_PEAK is the peak ARDOP2 2.0.0-field-test.626 sends at full drive, measured
# (each burst's, by 0.1 s): 0.87-0.94 at 2400MAX, 0.86-0.87 at 500MAX. At 2400MAX its
# envelope, an SSB transmitter's PEP, is 1.3-3.5 dB over that (ours 0.4). Our speed
# test's bursts peak at full scale, 1.0: both are then PEP over noise.
set -u
export W=$(cd "$(dirname "$0")" && pwd) TNC OUT=$(realpath -m "${2:-runs/ardoptrials}")
export PY=${PY:-$W/../../.venv/bin/python}
mkdir -p "$OUT"
point() {  # wins bw chan snr bytes rate
  local wins=$1 bw=$2 chan=$3 snr=$4 bytes=$5 rate=$6 peak=0.86
  [ "$bw" = 2300 ] && bw=2400 peak=0.90
  sleep $(( RANDOM % 20 ))  # not every audio server at the same moment
  local report="$OUT/${bw}_${chan}_${snr}dB.txt" limit=$(( bytes * 60 * 3 / rate ))
  [ $limit -lt 900 ] && limit=900
  NOISE_PEAK=$peak "$PY" "$W/ardoptrials.py" "$chan" "$snr" --tnc "$TNC" --bytes "$bytes" --bw "$bw" --wins "$wins" --timeout "$limit" --out "$OUT" \
    < /dev/null > "$report.partial" 2>&1
  local status=$?
  mv "$report.partial" "$report"
  echo "$(date +%T) $bw $chan $snr dB: $(tail -1 "$report")"
  [ "$status" = 2 ] && return 255  # the harness failed: xargs launches no more
  return 0
}
export -f point
for wins in ${WINS:-3 5}; do
  grep -v '^#' "$W/paper_points.txt" | grep -E "${1:-.}" | sed "s/^/$wins /" | xargs -P "${JOBS:-4}" -L 1 bash -c 'point "$@"' _ || exit 1
  echo "== all points to $wins"
done
