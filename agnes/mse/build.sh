#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=6
ulimit -v 2900000
echo "3dcc64f46f5cf6202c33145a231a78b72054e181076d8e936b141632f600442d  ../quant/rtn.cpp" | sha256sum -c -
flags=(-std=c++17 -O3 -mavx2 -fopenmp -ffp-contract=off -Wall -Wextra -fPIC -shared)
g++ "${flags[@]}" "mse.cpp" -o "mse.so.new"
mv -f "mse.so.new" "mse.so"
if [[ ${1:-} == --test ]]; then
    g++ "${flags[@]}" "audit.cpp" -o "audit.so.new"
    mv -f "audit.so.new" "audit.so"
fi
