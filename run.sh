#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
count=${1:-300}
size=${2:-128}
device=${3:-0}
mkdir -p artifacts
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
make 2>&1 | tee artifacts/build.log
python3 generate.py --count "$count" --size "$size" --output "$work/inputs" | tee artifacts/generation.log
./batch_image "$work/inputs" "$work/outputs" "$device" | tee artifacts/run.log
python3 evidence.py "$work/inputs" "$work/outputs" artifacts "$count"
