#!/usr/bin/env bash
# Configure and build native/, including the pybind11 module, for the
# project's virtualenv. Without pybind11 the module is skipped; --test needs it.
# The ctests are only built with --test.
#
#   tools/build_native.sh              # build (no ctests)
#   tools/build_native.sh --test       # build with ctests, then ctest and pytest --native
#   tools/build_native.sh --sanitize   # ASan + UBSan
#   DATA2G_PROFILE=fm tools/build_native.sh   # the FM profile, in native/build-fm
#
# The module must be built for the Python that runs pytest, or the import
# fails and --native refuses to run. PYTHON overrides the choice.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The radio service (data2g/config.py PROFILE): native/build for HF, native/build-<profile>
# for another, so both can be built side by side; pytest picks by DATA2G_PROFILE too.
profile="${DATA2G_PROFILE:-hf}"
build="$root/native/build$([[ $profile == hf ]] || echo "-$profile")"

# A worktree has no .venv of its own: use the main checkout's.
main="$(cd "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
for py in "${PYTHON:-}" "$root/.venv/bin/python" "$main/.venv/bin/python" "$(command -v python3)"; do
    [[ -n "$py" && -x "$py" ]] && break
done
echo "python: $py" >&2

cmake_args=(-S "$root/native" -B "$build" -G Ninja "-DPython3_EXECUTABLE=$py" "-DDATA2G_PROFILE=$profile")

# pybind11 is usually a system package while the interpreter is the venv's
# (never `uv add` it: a sync replaces the venv's ROCm torch).
if pybind11_dir="$("$py" -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null)" ||
   pybind11_dir="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null)"; then
    cmake_args+=("-Dpybind11_DIR=$pybind11_dir" -DDATA2G_BUILD_PYMODULE=ON)
else
    # Without it, skip the module; the core and apps still build.
    echo "pybind11 not found: not building the data2g_native module" >&2
    cmake_args+=(-DDATA2G_BUILD_PYMODULE=OFF)
fi

run_tests=0
extra_args=()
for arg in "$@"; do
    case "$arg" in
        --sanitize) extra_args+=(-DDATA2G_SANITIZE=ON) ;;
        --test)     run_tests=1 ;;
        *)          extra_args+=("$arg") ;;
    esac
done

# Set every run: the build directory's cache would otherwise keep the last one.
# Before the pass-through arguments, so an explicit -D still wins.
cmake_args+=("-DDATA2G_BUILD_TESTS=$( (( run_tests )) && echo ON || echo OFF )" ${extra_args[@]+"${extra_args[@]}"})

if (( run_tests )) && [[ -z "$pybind11_dir" ]]; then
    echo "--test runs pytest --native, which needs pybind11" >&2
    exit 1
fi

"$py" "$root/tools/gen_native_tables.py" --check
"$py" "$root/tools/check_layering.py"
cmake "${cmake_args[@]}"
cmake --build "$build" --parallel "${JOBS:-8}"  # shared machine: cap it

if (( run_tests )); then
    ctest --test-dir "$build" --output-on-failure --parallel "${JOBS:-8}"
    (cd "$root" && "$py" -m pytest tests --native -q)
fi
