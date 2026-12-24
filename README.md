# PDC-Assignment: Parallel Proof-of-Work Nonce Discovery (Sequential, OpenMP, CUDA)

Implements SHA-256 Proof-of-Work nonce discovery across three platforms using identical input specifications:

- **Header**: `PDC2026-PARALLEL-MINING` (23 ASCII bytes)
- **Hash**: SHA-256 (standard big-endian byte order)
- **Nonce**: `uint32_t` in `[0, 4,294,967,295]`, encoded as 8 lowercase hex ASCII characters (`%08x`)
- **Message**: `Header || NonceHex` (no delimiter, newline, or null byte; e.g. `PDC2026-PARALLEL-MINING0000002a`)
- **Difficulties**: `16`, `18`, `20`, `22` leading zero bits
- **Fixed-workload benchmarks**: `FW-18` (`2^18`), `FW-20` (`2^20`), `FW-22` (`2^22`), `FW-24` (`2^24`)

## Verified Smallest Valid Nonces

| Difficulty | Smallest Nonce (dec) | Nonce (hex) | SHA-256 Digest |
|---:|---:|---|---|
| 16 bits | `186992` | `0002da70` | `00004181c6195375b2a17946c7119706d15c28d7a3bd193fd4e5e18aa1030ca2` |
| 18 bits | `658946` | `000a0e02` | `0000353c4711087cf1c2416c6e6aa6b3a210016d81915853859f30e875e1e69a` |
| 20 bits | `1099277` | `0010c60d` | `0000044871c179010703fcbc7d1cae3bbc3367a0bfc98da3bdc4bca08b1b031b` |
| 22 bits | `5493501` | `0053d2fd` | `000000e25fe2a455add47d45c1cd0849b47cb06a1ebb5544d2fd772d12f53ab6` |

## Compilation

```bash
# Sequential CPU (OpenSSL)
g++ -O3 sequential/mining_cpu.cpp -lcrypto -o sequential/mining_cpu

# OpenMP CPU (OpenSSL)
g++ -O3 -fopenmp openmp/mining_openmp.cpp -lcrypto -o openmp/mining_openmp

# CUDA GPU (self-contained GPU SHA-256 + independent CPU verifier)
nvcc -O3 cuda/mining_cuda.cu -o cuda/mining_cuda
```

## Execution

### Sequential CPU
```bash
./sequential/mining_cpu mine <difficulty>
./sequential/mining_cpu fixed <difficulty> <exponent>
```

### OpenMP CPU
```bash
./openmp/mining_openmp mine <difficulty> <threads> <static|dynamic>
./openmp/mining_openmp fixed <difficulty> <exponent> <threads> <static|dynamic>
```

### CUDA GPU
```bash
# Positional syntax (matches Sequential / OpenMP)
./cuda/mining_cuda mine <difficulty> [block_size]
./cuda/mining_cuda fixed <difficulty> <exponent> [block_size]

# Full flag syntax (multi-run stats, CSV output, self-test, GPU/occupancy info)
./cuda/mining_cuda --self-test
./cuda/mining_cuda --info
./cuda/mining_cuda --mode mine --difficulty 22 --block 256 --runs 5
./cuda/mining_cuda --mode fixed --difficulty 16 --count 16777216 --block 256 --runs 5

# Run complete CUDA benchmark sweep (64/128/256/512 x D=16..22 & FW-18..24, 5 runs each)
./cuda/run_benchmarks.sh
python3 cuda/analyze_cuda.py
```

## Benchmarks & Graphs

- CPU/OpenMP results: `results/benchmark.csv`, `results/benchmark_summary.csv` (`benchmark.py`, `generate_graphs.py`, `generate_scheduling.py`, `generate_throughput.py`)
- CUDA results: `results/cuda_benchmark.csv`, `results/cuda_summary.md`, `results/cuda_hardware_info.txt` (`cuda/run_benchmarks.sh`, `cuda/analyze_cuda.py`)
- Graphs: `results/graphs/`
