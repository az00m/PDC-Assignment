# Parallel Proof-of-Work Nonce Discovery (Sequential CPU, OpenMP & NVIDIA CUDA)

**Course:** Parallel and Distributed Computing — International Islamic University Malaysia (IIUM)  
**Team Members:**
- **Moinudheen Azim** (`2417033`) — Sequential CPU (`sequential/mining_cpu.cpp`) & OpenMP (`openmp/mining_openmp.cpp`)
- **Abdul Wahid** (`2416027`) — NVIDIA CUDA (`cuda/mining_cuda.cu`) & GPU Benchmarking

## Common Input Specification

- **Header:** `PDC2026-PARALLEL-MINING` (23 ASCII bytes)
- **Hash Algorithm:** SHA-256 (standard big-endian byte order)
- **Nonce:** `uint32_t` in `[0, 4,294,967,295]`, encoded as 8 lowercase hex ASCII characters (`%08x`)
- **Message:** `Header || NonceHex` (31 ASCII bytes, no delimiter, newline, or null terminator; e.g. `PDC2026-PARALLEL-MINING0000002a`)
- **Difficulties:** `16`, `18`, `20`, and `22` leading zero bits
- **Fixed-Workload Benchmarks (Experiment F):** `FW-18` (`2^18`), `FW-20` (`2^20`), `FW-22` (`2^22`), `FW-24` (`2^24`)

### Verified Smallest Valid Nonces (Identical Across All 3 Implementations & `openssl`)

| Difficulty | Smallest Nonce (dec) | Nonce (hex) | SHA-256 Digest |
|---:|---:|---|---|
| 16 bits | `186992` | `0002da70` | `00004181c6195375b2a17946c7119706d15c28d7a3bd193fd4e5e18aa1030ca2` |
| 18 bits | `658946` | `000a0e02` | `0000353c4711087cf1c2416c6e6aa6b3a210016d81915853859f30e875e1e69a` |
| 20 bits | `1099277` | `0010c60d` | `0000044871c179010703fcbc7d1cae3bbc3367a0bfc98da3bdc4bca08b1b031b` |
| 22 bits | `5493501` | `0053d2fd` | `000000e25fe2a455add47d45c1cd0849b47cb06a1ebb5544d2fd772d12f53ab6` |

## Unified Benchmark Hardware

- **CPU:** AMD Ryzen 7 4800H (8 physical cores / 16 logical threads, up to 4.30 GHz, AVX2 + SHA-NI), 30 GiB RAM
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (Ampere GA107M, Compute Capability 8.6, 16 SMs, 4,096 MiB GDDR6)
- **Toolchain:** Arch Linux (`7.3.10-5-omarchy`), `g++` 16.2.1 (`-O3`, `-fopenmp`), OpenSSL 4.1.1 (`-lcrypto`), CUDA 13.5 (`nvcc` V13.5.37 `-O3`, Driver 620.85.02)

## Compilation

```bash
# Sequential CPU (OpenSSL)
g++ -O3 sequential/mining_cpu.cpp -lcrypto -o sequential/mining_cpu

# OpenMP Multicore CPU (OpenSSL)
g++ -O3 -fopenmp openmp/mining_openmp.cpp -lcrypto -o openmp/mining_openmp

# NVIDIA CUDA GPU (in-kernel SHA-256 + independent CPU verifier)
nvcc -O3 cuda/mining_cuda.cu -o cuda/mining_cuda
```

## Execution

### Sequential CPU
```bash
# Mining mode: difficulty in {16, 18, 20, 22}
./sequential/mining_cpu mine 20

# Fixed-workload mode: difficulty=16, exponent in {18, 20, 22, 24}
./sequential/mining_cpu fixed 16 24
```

### OpenMP Multicore CPU
```bash
# Mining mode: <difficulty> <threads: 1|2|4|8|16> <static|dynamic>
./openmp/mining_openmp mine 22 8 dynamic

# Fixed-workload mode: <difficulty> <exponent> <threads> <static|dynamic>
./openmp/mining_openmp fixed 16 24 8 static
```

### NVIDIA CUDA GPU
```bash
# Positional mode (matches Sequential / OpenMP): [block_size: 64|128|256|512]
./cuda/mining_cuda mine 22 256
./cuda/mining_cuda fixed 16 24 256

# Verification, hardware occupancy info, and multi-run statistics
./cuda/mining_cuda --self-test
./cuda/mining_cuda --info
./cuda/mining_cuda --mode mine --difficulty 22 --block 256 --runs 10
./cuda/mining_cuda --mode fixed --difficulty 16 --count 16777216 --block 256 --runs 10
```

## Reproducing All Benchmarks & Graphs

```bash
# 1. Run GPU benchmarks (320 validated runs -> results/cuda_benchmark.csv)
./cuda/run_benchmarks.sh

# 2. Run CPU & OpenMP benchmarks and merge all 3 platforms (620 rows -> results/benchmark.csv)
python3 benchmark.py

# 3. Generate all Experiment A-F figures (results/graphs/01..07*.png)
python3 generate_graphs.py
```

## Repository Contents

- `sequential/mining_cpu.cpp` — Sequential CPU baseline miner
- `openmp/mining_openmp.cpp` — OpenMP multicore miner (static & dynamic scheduling, `reduction(min)`)
- `cuda/mining_cuda.cu` — CUDA GPU miner (in-kernel FIPS 180-4 SHA-256, grid-stride loop, `atomicMin`, independent CPU verifier)
- `benchmark.py`, `cuda/run_benchmarks.sh`, `generate_graphs.py` — Reproducible benchmarking and plotting scripts
- `results/benchmark.csv`, `results/benchmark_summary.csv`, `results/cuda_benchmark.csv`, `results/cuda_hardware_info.txt` — Raw and summarized experimental data
- `results/graphs/` — All 7 publication-ready Experiment A–F charts
- `report.pdf` — Final 8-page technical report
- `AI_reference.md` — AI usage disclosure per Section 10 of the assignment brief
