#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

{
    nvidia-smi
    nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
    lscpu
} > results/system.txt

command -v cmake >/dev/null || { apt-get update && apt-get install -y cmake; }

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

echo "== benchmark: all batch sizes, 5 runs each =="
./build/bench_ring "${1:-20000000}" | tee results/bench.log
mv results/ring_h100.csv results/bench_h100.csv

echo "== nsys timeline: batch 8, 1 run =="
if command -v nsys >/dev/null; then
    nsys profile --trace=cuda,osrt --force-overwrite=true -o results/timeline_b8 ./build/bench_ring 200000 8 1
    nsys stats --report cuda_api_sum,cuda_gpu_kern_sum --format csv -o results/timeline_b8 results/timeline_b8.nsys-rep || true
else
    echo "nsys not installed, skipping the timeline"
fi