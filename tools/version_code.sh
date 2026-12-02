#!/usr/bin/env bash
# Print a release version's integer code, which orders versions the way
# releases are made: 1.0.0-alpha1 < 1.0.0-beta1 < 1.0.0-rc1 < 1.0.0.
# Exits 1 on a version the release tools do not accept.
#
#   tools/version_code.sh <x.y.z[-(alpha|beta|rc)N]>
#
# Also takes the PEP 440 spelling (1.0.0b1) that pyproject.toml and uv.lock
# hold. The code is the Android versionCode (android-build.yml), which Play
# requires to increase, and bump_version.sh's older/newer check:
#
#   (X*1000000 + Y*1000 + Z)*100 + S
#
# S is alphaN -> N, betaN -> 30+N, rcN -> 60+N, release -> 99, so N runs
# 1..29. Play's ceiling (2100000000) caps X at 20, Y and Z at 999.
# Codes before 1.0.0-beta1 were X*1000000 + Y*1000 + Z; every new code is
# larger than any of those.

set -euo pipefail

re='^([0-9]+)\.([0-9]+)\.([0-9]+)(-?(alpha|a|beta|b|rc)([0-9]+))?$'
[[ "${1:-}" =~ $re ]] || { echo "not x.y.z[-(alpha|beta|rc)N]: '${1:-}'" >&2; exit 1; }
x=$((10#${BASH_REMATCH[1]})) y=$((10#${BASH_REMATCH[2]})) z=$((10#${BASH_REMATCH[3]}))
kind="${BASH_REMATCH[5]}" n="${BASH_REMATCH[6]}"
{ [ "$x" -le 20 ] && [ "$y" -le 999 ] && [ "$z" -le 999 ]; } \
    || { echo "'$1' is out of range (X <= 20, Y and Z <= 999)" >&2; exit 1; }
case "$kind" in
    "")       s=99 ;;
    alpha|a)  s=0 ;;
    beta|b)   s=30 ;;
    rc)       s=60 ;;
esac
if [ -n "$kind" ]; then
    n=$((10#$n))
    { [ "$n" -ge 1 ] && [ "$n" -le 29 ]; } || { echo "'$1': pre-release number must be 1..29" >&2; exit 1; }
    s=$((s + n))
fi
echo $(( (x * 1000000 + y * 1000 + z) * 100 + s ))
