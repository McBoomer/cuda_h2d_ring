#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

{
    nvidia-smi
    nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
    lscpu
} > results/system.txt

command -v cmake >/dev/null || { apt-get update && apt-get install -y cmake; }

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/bench_ring "${1:-20000000}" | tee results/ring_h100.log