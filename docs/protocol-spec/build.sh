#!/bin/sh
# Build the Data2G 1.0 Wire Protocol Specification PDF:
#   docs/protocol-spec/build.sh [out.pdf]
#
# If --regenerate is passed (or data/manifest.json is missing), regenerates
# docs/protocol-spec/data/* and docs/protocol-spec/figures/* from data2g/
# using .venv/bin/python (or $PYTHON). Compiles main.tex offline via pdflatex.
set -eu

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
regen=0
if [ "${1:-}" = "--regenerate" ]; then
    regen=1
    shift
fi
out="$(realpath -m "${1:-$here/data2g-1.0-protocol-spec.pdf}")"

if [ "$regen" -eq 1 ] || [ ! -f "$here/data/manifest.json" ] || [ ! -f "$here/figures/fig_band_spectrum.pdf" ]; then
    py="${PYTHON:-$root/.venv/bin/python}"
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-data2g-spec}" "$py" "$here/export_spec_data.py"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

for pass in 1 2 3; do
    (cd "$here" && TEXMFVAR="$tmp/texmf-var" pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" main.tex >/dev/null) || {
        tail -n 60 "$tmp/main.log" >&2
        exit 1
    }
done

mkdir -p "$(dirname "$out")"
cp "$tmp/main.pdf" "$out"
echo "wrote $out"
