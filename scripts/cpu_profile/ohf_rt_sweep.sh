#!/bin/bash
# ohf_realtime.py at paper_points.txt's 2300 points, for comparing with ohf_trials.py's (ohf_rt_compare.py). Real time: JOBS sessions
# at once (default 12), seeds of a point side by side, one start every 8 s. Finished seeds are not repeated.
#   DAEMON=<.../release/ohf-modemd> scripts/cpu_profile/ohf_rt_sweep.sh [first|rest|regex on "channel snr"] [out dir]
# BW=500: its 500 Hz sessions (--narrow-only) at the 500 points instead.
# POINTS: another list than paper_points.txt. first: the points that test the simulation: AWGN 40 25 10 5 0, MPG and MPP 30 15 5. rest: the other 19.
set -u
export W=$(cd "$(dirname "$0")" && pwd) DAEMON OUT=$(realpath -m "${2:-runs/ohf-rt/sweep}")
export PY=${PY:-$W/../../.venv/bin/python} BW=${BW:-2300}
FIRST='^(awgn (40|25|10|5|0)|mp[gp] (30|15|5))$'
mkdir -p "$OUT"
one() {  # seed or "all", chan, snr, bytes
  local arg=(--one --seed "$1"); [ "$1" = all ] && arg=()
  [ "$BW" = 500 ] && arg+=(--narrow)
  [ "$1" = all ] || ( flock 9; sleep 8 ) 9> "$OUT/.start"
  "$PY" "$W/ohf_realtime.py" "$2" "$3" --daemon "$DAEMON" --bytes "$4" "${arg[@]}" --out "$OUT" < /dev/null > "$OUT/$2_$3dB_$1.txt" 2>&1
  local s=$?
  echo "$(date +%T) $2 $3 seed $1: exit $s"
  [ $s = 2 ] && return 255
  return 0
}
export -f one
points() { awk -v bw="$BW" '$1 == bw {print $2, $3, $4}' "${POINTS:-$W/paper_points.txt}" | while read -r c s b; do
    case "${1:-first}" in
      first) echo "$c $s" | grep -Eq "$FIRST" && echo "$c $s $b";;
      rest) echo "$c $s" | grep -Eq "$FIRST" || echo "$c $s $b";;
      *) echo "$c $s" | grep -Eq "$1" && echo "$c $s $b";;
    esac; done | sort -s -k2,2n; }  # slowest first
points "${1:-first}" | while read -r p; do for k in 0 1 2 3 4; do echo "$k $p"; done; done | xargs -P "${JOBS:-12}" -L 1 bash -c 'one "$@"' _ || exit 1
points "${1:-first}" | sed 's/^/all /' | xargs -P "${JOBS:-12}" -L 1 bash -c 'one "$@"' _ || exit 1  # trials.py's rule: more seeds where some failed
grep -h "succeeded\|^mean" "$OUT"/*_all.txt
