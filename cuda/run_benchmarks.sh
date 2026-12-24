#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/cuda/bin:/usr/local/cuda/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="$SCRIPT_DIR/mining_cuda"
RESULTS_DIR="$ROOT_DIR/results"
CSV="$RESULTS_DIR/cuda_benchmark.csv"
HW_INFO="$RESULTS_DIR/cuda_hardware_info.txt"

RUNS="${RUNS:-10}"
NVCC_FLAGS="${NVCC_FLAGS:--O3}"

mkdir -p "$RESULTS_DIR/graphs"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH (/opt/cuda/bin or /usr/local/cuda/bin)." >&2
    exit 1
fi

echo "==> Compiling $SCRIPT_DIR/mining_cuda.cu with: nvcc $NVCC_FLAGS"
nvcc $NVCC_FLAGS "$SCRIPT_DIR/mining_cuda.cu" -o "$BIN"

{
    echo "=== NVCC Version ==="
    nvcc --version
    echo ""
    echo "=== Compile Flags ==="
    echo "nvcc $NVCC_FLAGS cuda/mining_cuda.cu -o cuda/mining_cuda"
    echo ""
    echo "=== Host Compiler ==="
    g++ --version | head -n 1
    echo ""
    echo "=== GPU & Kernel Occupancy Info ==="
    "$BIN" --info
} | tee "$HW_INFO"

echo ""
echo "==> Running GPU self-test"
"$BIN" --self-test

echo ""
echo "==> Running full single-process CUDA sweep ($RUNS runs per config) -> $CSV"
"$BIN" --sweep --runs "$RUNS" --csv-header > "$CSV"

echo ""
echo "==> Done. Saved $(($(wc -l < "$CSV") - 1)) rows to $CSV"
