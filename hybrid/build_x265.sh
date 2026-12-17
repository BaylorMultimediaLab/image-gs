#!/bin/bash
# Builds x265 4.2 with hybrid/x265-lossless-idr.patch (option --lossless-idr: lossless I-frames, the other frames at their QP) and installs its
# command-line encoder as bin/x265 of the active venv, where hybrid/encode.py expects it. Needs git, CMake, a C++ compiler, and nasm (without
# nasm, x265 builds without its SIMD code and encodes many times slower).
set -eo pipefail

patch=$(realpath "$(dirname "$0")/x265-lossless-idr.patch")
for tool in git cmake nasm; do
    command -v "${tool}" > /dev/null || { echo "Missing ${tool}" >&2; exit 1; }
done
build=$(mktemp -d)
trap 'rm -rf "${build}"' EXIT
git -c advice.detachedHead=false clone --quiet --depth 1 --branch 4.2 https://bitbucket.org/multicoreware/x265_git.git "${build}/x265"
git -C "${build}/x265" apply "${patch}"
cmake -S "${build}/x265/source" -B "${build}/out" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=OFF -DENABLE_CLI=ON \
    -DENABLE_LIBNUMA=OFF > /dev/null  # With libnuma, its threads leave the CPUs that taskset gives it
make -C "${build}/out" -j "${MAX_JOBS:-$(nproc)}" cli > "${build}/log" 2>&1 || { tail -n 50 "${build}/log" >&2; exit 1; }
install "${build}/out/x265" "${VIRTUAL_ENV:?Activate the venv first}/bin/x265"
"${VIRTUAL_ENV}/bin/x265" --version
