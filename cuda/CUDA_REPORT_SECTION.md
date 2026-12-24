# CUDA Parallel Implementation & Evaluation (Report Section)

> Ready to merge into the group `report.pdf`. All numbers below are derived from `results/cuda_benchmark.csv` (10 repetitions per configuration; 320 validated runs) and `results/cuda_hardware_info.txt`.

---

## 1. Execution Hardware & Software Environment

| Parameter | Specification |
|---|---|
| GPU Model | NVIDIA GeForce RTX 3050 Laptop GPU (Ampere, GA107M) |
| Compute Capability | 8.6 (`sm_86`) |
| Streaming Multiprocessors (SMs) | 16 (max 1,536 threads/SM, max 16 resident blocks/SM) |
| Global Device Memory | 4,096 MiB (3.70 GiB usable) |
| Host CPU (CUDA host machine) | AMD Ryzen 7 4800H (8 physical cores / 16 logical threads) |
| Operating System | Arch Linux (kernel `7.3.6-arch1-2`) |
| NVIDIA Driver / CUDA Runtime | Driver `620.85.02` / CUDA `13.5` |
| CUDA Compiler & Flags | `nvcc` V13.5.37 (`-O3`), host compiler `g++` 16.2.1 |
| SHA-256 Implementation | Self-contained in-kernel FIPS 180-4 SHA-256 (no CPU hashing delegation); independent byte-oriented CPU SHA-256 verifier |
| Benchmark Protocol | Single-process sweep with GPU boost-clock warm-up prior to timed trials; 10 timed repetitions per configuration (exceeding the 5-run minimum); compilation excluded from timing |

---

## 2. CUDA Algorithm & Kernel Design (`cuda/mining_cuda.cu`)

### 2.1 In-Kernel SHA-256 Implementation
Every candidate message has the form `PDC2026-PARALLEL-MINING` (23 ASCII bytes) concatenated with an 8-character lowercase hexadecimal `uint32_t` nonce, totaling 31 ASCII bytes. Because 31 bytes plus the `0x80` terminator and 8-byte bit-length field require 40 bytes ($\le 64$ bytes), every hash fits into a single 512-bit SHA-256 compression block.

To eliminate global and local memory bottlenecks inside `sha256_mine_kernel`:
1. **Constant memory (`__constant__`)**: The 64 FIPS 180-4 round constants `c_K[64]` and a host-prepared 16-word message block template `c_base_w[16]` (containing the ASCII header, zeroed 8-byte nonce slot, `0x80` padding byte, and 64-bit big-endian bit length `248`) reside in constant memory, enabling single-cycle warp-wide broadcast from the constant cache.
2. **Register-resident message assembly & rolling schedule**: Each GPU thread converts its 32-bit `nonce` into eight lowercase ASCII hex characters via branchless nibble arithmetic and ORs them into a compile-time unrolled `uint32_t w[16]` array, then executes all 64 compression rounds using a rolling 16-word circular schedule (`#pragma unroll`). Because every array index is a compile-time constant, `nvcc -O3` keeps the entire SHA-256 state in hardware registers: `cudaFuncGetAttributes` confirms **40 registers/thread**, **0 B local memory spill**, and **0 B shared memory**.
3. **Bit-exact difficulty check**: Leading zero bits are evaluated in standard big-endian SHA-256 word order via word/bit shifting (`h[full_words] >> (32 - rem_bits) == 0`), matching the specification for any difficulty $D \in [0, 256]$.

### 2.2 Grid-Stride Workload Distribution
Candidate nonces in `[start_nonce, start_nonce + count)` are distributed across the GPU grid using a standard 64-bit grid-stride loop:

```cpp
uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
uint64_t stride = (uint64_t)gridDim.x  * blockDim.x;
for (uint64_t idx = tid; idx < count; idx += stride) {
    uint32_t nonce = (uint32_t)(start_nonce + idx);
    ...
}
```

Using 64-bit loop indices prevents 32-bit wraparound at the upper domain boundary (`4,294,967,295`). Because `tid` uniquely covers `[0, stride)` and advances by `stride`, the loop partitions `[start_nonce, start_nonce + count)` into disjoint residue classes with **no skipped or duplicated candidates**.

To compare block sizes fairly across `CUDA-64`, `CUDA-128`, `CUDA-256`, and `CUDA-512`, total launched threads are capped uniformly at `16,384 × SM_count = 262,144` threads (`gridDim = ceil(min(count, 262144) / blockDim)`):

| Configuration | Block Size | Grid Dimensions | Total Threads | Active Blocks / SM | Active Threads / SM | Theoretical Occupancy |
|---|---:|---:|---:|---:|---:|---:|
| `CUDA-64` | 64 | `4,096` | 262,144 | 16 (block-capped) | 1,024 / 1,536 | **66.7%** |
| `CUDA-128` | 128 | `2,048` | 262,144 | 12 | 1,536 / 1,536 | **100.0%** |
| `CUDA-256` | 256 | `1,024` | 262,144 | 6 | 1,536 / 1,536 | **100.0%** |
| `CUDA-512` | 512 | `512` | 262,144 | 3 | 1,536 / 1,536 | **100.0%** |

At `40 registers/thread`, 1,536 threads require $40 \times 1536 = 61,440 \le 65,536$ registers per SM, so `CUDA-128`, `CUDA-256`, and `CUDA-512` all reach **100% theoretical occupancy**. `CUDA-64` is limited to **66.7% occupancy** by Ampere's hardware cap of 16 resident blocks per SM ($16 \times 64 = 1,024$ threads/SM).

### 2.3 Race-Free Smallest-Nonce Guarantee & Verification
- **Atomic tracking**: A device variable `unsigned long long *d_min_nonce` is initialized to `NOT_FOUND = 0x100000000ULL` ($2^{32}$, strictly larger than `UINT32_MAX` so nonce `0xFFFFFFFF` never collides with the sentinel). Only threads whose digest satisfies difficulty $D$ invoke `atomicMin(d_min_nonce, (unsigned long long)nonce)`. Because valid hashes are rare ($\approx 2^{-D}$), global atomic contention is negligible.
- **Mining mode**: The host sweeps `[0, 2^32)` in ascending non-overlapping batches of `262,144` ($2^{18}$) candidates, synchronizing and reading back `d_min_nonce` after each batch. Once a batch yields `h_min_nonce != NOT_FOUND`, the search stops. Because all prior batches had no valid nonce and `atomicMin` examines every candidate in the winning batch, the returned nonce is provably the **globally smallest valid nonce**.
- **Fixed-workload mode (Experiment F)**: A single kernel launch evaluates all $N \in \{2^{18}, 2^{20}, 2^{22}, 2^{24}\}$ candidates starting at nonce `0` with no early termination, while still recording the smallest valid nonce via `atomicMin` for correctness validation.
- **Independent CPU verification**: After copying `h_min_nonce` back to the host, a separate byte-oriented CPU SHA-256 implementation independently recomputes `SHA256(Header || NonceHex)` and verifies the leading-zero-bit requirement. Built-in `--self-test` additionally verifies the brief's test vector (`nonce=42` $\rightarrow$ `1a103438655b91251ed84e8ae2bd32b104d6db12b6c6415cb9e59b6c1033eba3`) and all four header byte alignments.

### 2.4 Timing Methodology
- **Kernel-only time**: Measured exclusively on the GPU via `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime` bracketing kernel execution (accumulated across batches in mining mode).
- **End-to-end time**: Measured on the host via `std::chrono::steady_clock`, including `cudaMemcpyToSymbol`, `cudaMalloc`, `cudaEventCreate`, host-to-device initialization, all kernel launches and synchronization, device-to-host result copy, `cudaFree`, and independent CPU verification. One-time CUDA context/module initialization and GPU boost-clock warm-up occur once per process before the 10 timed repetitions.

---

## 3. Correctness Verification

All 320 CUDA runs passed independent CPU verification and produced the exact same smallest valid nonces and SHA-256 digests as Sequential CPU, OpenMP, and `openssl dgst -sha256`:

| Difficulty | Smallest Valid Nonce | Nonce (Hex) | SHA-256 Digest | CUDA Batches (Hashes) |
|---:|---:|---|---|---:|
| 16 bits | `186,992` | `0002da70` | `00004181c6195375b2a17946c7119706d15c28d7a3bd193fd4e5e18aa1030ca2` | 1 (`262,144`) |
| 18 bits | `658,946` | `000a0e02` | `0000353c4711087cf1c2416c6e6aa6b3a210016d81915853859f30e875e1e69a` | 3 (`786,432`) |
| 20 bits | `1,099,277` | `0010c60d` | `0000044871c179010703fcbc7d1cae3bbc3367a0bfc98da3bdc4bca08b1b031b` | 5 (`1,310,720`) |
| 22 bits | `5,493,501` | `0053d2fd` | `000000e25fe2a455add47d45c1cd0849b47cb06a1ebb5544d2fd772d12f53ab6` | 21 (`5,505,024`) |

---

## 4. Experiment D: CUDA Block Size Evaluation (`64, 128, 256, 512`)

### 4.1 Mining Mode Results (Mean $\pm$ Std Dev, 10 Runs)

| Difficulty | Config | Grid $\times$ Block | Attempted Hashes | Kernel-Only (ms) | End-to-End (ms) | Kernel (MH/s) | End-to-End (MH/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 bits | `CUDA-64` | `4096 × 64` | 262,144 | 0.212 ± 0.003 | 0.357 ± 0.034 | 1238.91 ± 17.59 | 739.47 ± 65.87 |
| 16 bits | `CUDA-128` | `2048 × 128` | 262,144 | 0.210 ± 0.001 | **0.334 ± 0.003** | 1249.87 ± 3.19 | **785.83 ± 7.04** |
| 16 bits | `CUDA-256` | `1024 × 256` | 262,144 | **0.209 ± 0.002** | 0.495 ± 0.396* | **1255.74 ± 13.38** | 683.35 ± 226.00 |
| 16 bits | `CUDA-512` | `512 × 512` | 262,144 | 0.209 ± 0.002 | 0.362 ± 0.041 | 1255.33 ± 11.84 | 732.31 ± 75.44 |
| 18 bits | `CUDA-64` | `4096 × 64` | 786,432 | 0.623 ± 0.002 | 0.779 ± 0.024 | 1262.45 ± 3.50 | 1010.32 ± 28.84 |
| 18 bits | `CUDA-128` | `2048 × 128` | 786,432 | 0.618 ± 0.008 | 0.790 ± 0.031 | 1271.86 ± 15.73 | 997.11 ± 38.03 |
| 18 bits | `CUDA-256` | `1024 × 256` | 786,432 | 0.609 ± 0.004 | 0.780 ± 0.035 | 1291.89 ± 7.40 | 1009.76 ± 42.66 |
| 18 bits | `CUDA-512` | `512 × 512` | 786,432 | **0.606 ± 0.002** | **0.779 ± 0.033** | **1296.72 ± 5.24** | **1011.09 ± 40.66** |
| 20 bits | `CUDA-64` | `4096 × 64` | 1,310,720 | 1.013 ± 0.002 | 1.230 ± 0.060 | 1293.74 ± 2.83 | 1067.70 ± 49.18 |
| 20 bits | `CUDA-128` | `2048 × 128` | 1,310,720 | 1.013 ± 0.004 | **1.204 ± 0.024** | 1294.50 ± 4.51 | **1088.71 ± 21.50** |
| 20 bits | `CUDA-256` | `1024 × 256` | 1,310,720 | 1.011 ± 0.005 | 1.248 ± 0.053 | 1297.00 ± 6.20 | 1051.66 ± 42.71 |
| 20 bits | `CUDA-512` | `512 × 512` | 1,310,720 | **1.005 ± 0.002** | 1.219 ± 0.028 | **1304.63 ± 3.23** | 1076.18 ± 24.55 |
| 22 bits | `CUDA-64` | `4096 × 64` | 5,505,024 | **4.272 ± 0.032** | **4.732 ± 0.061** | **1288.63 ± 9.47** | **1163.51 ± 15.01** |
| 22 bits | `CUDA-128` | `2048 × 128` | 5,505,024 | 4.331 ± 0.007 | 4.794 ± 0.037 | 1271.14 ± 2.12 | 1148.35 ± 8.81 |
| 22 bits | `CUDA-256` | `1024 × 256` | 5,505,024 | 4.307 ± 0.008 | 4.763 ± 0.036 | 1278.05 ± 2.44 | 1155.92 ± 8.63 |
| 22 bits | `CUDA-512` | `512 × 512` | 5,505,024 | 4.277 ± 0.008 | 4.759 ± 0.046 | 1287.14 ± 2.42 | 1156.75 ± 11.16 |

*\*Single OS host-scheduling spike on one of the 10 sub-millisecond runs; kernel-only time remained tightly clustered at `0.209 ± 0.002 ms`.*

*(See `results/graphs/07_cuda_mining_block_sizes.png`.)*

### 4.2 Architectural Interpretation (Occupancy, Registers, Memory, Launch Overhead)
1. **Occupancy & register demand**: Because our SHA-256 kernel uses only 40 registers/thread and zero local/shared memory, `CUDA-128`, `CUDA-256`, and `CUDA-512` all reach 100% SM occupancy, whereas `CUDA-64` is capped at 66.7% by Ampere's 16-block/SM hardware limit. On shorter runs (`D=16`, `D=18`, `FW-18`, `FW-20`), `CUDA-256` and `CUDA-512` consistently beat `CUDA-64` in kernel-only throughput by ~1.3%–2.7% (e.g., `1,319.8 MH/s` vs `1,297.0 MH/s` on `FW-20`, and `1,296.7 MH/s` vs `1,262.5 MH/s` on `D=18`).
2. **Why differences remain small (~1–2%)**: SHA-256 hashing is overwhelmingly **integer ALU-bound** with near-zero global memory traffic (constant-cache broadcasts plus one rare `atomicMin` per valid hit). Even at 66.7% occupancy (`CUDA-64`), each of the four warp schedulers per Ampere SM has 8 active warps available—already sufficient to hide 4-cycle integer pipeline latency. Thus, moving from 66.7% to 100% occupancy delivers only modest incremental gains rather than a linear jump.
3. **Block-dispatch & tail effects**: Launching `512`–`1,024` blocks (`CUDA-512` / `CUDA-256`) reduces block-scheduler dispatch overhead relative to `4,096` blocks (`CUDA-64`), while `CUDA-256` (`1,024 × 256`) provides the best overall balance of 100% occupancy, fine SM wave granularity, and low variance across both mining and fixed-workload regimes. On the longest sustained workload (`FW-24`, ~13 ms), slight laptop GPU thermal/power-boost settling narrows the spread across all four block sizes to within ~1.3%.

---

## 5. Experiments E & F: CUDA Hashing Throughput & Fixed-Workload Benchmark

### 5.1 Fixed-Workload Results (`FW-18` to `FW-24`, Mean $\pm$ Std Dev, 10 Runs)

| Benchmark | Candidates | Config | Grid $\times$ Block | Kernel-Only (ms) | End-to-End (ms) | Kernel (MH/s) | End-to-End (MH/s) |
|---|---:|---|---:|---:|---:|---:|---:|
| `FW-18` | 262,144 | `CUDA-64` | `4096 × 64` | 0.210 ± 0.003 | 0.355 ± 0.034 | 1250.98 ± 18.00 | 743.44 ± 66.36 |
| `FW-18` | 262,144 | `CUDA-128` | `2048 × 128` | 0.209 ± 0.001 | 0.350 ± 0.020 | 1256.65 ± 6.83 | 750.52 ± 40.06 |
| `FW-18` | 262,144 | `CUDA-256` | `1024 × 256` | **0.207 ± 0.000** | **0.342 ± 0.009** | **1266.84 ± 1.78** | **767.00 ± 20.84** |
| `FW-18` | 262,144 | `CUDA-512` | `512 × 512` | 0.207 ± 0.003 | 0.349 ± 0.033 | 1264.87 ± 16.71 | 756.40 ± 63.86 |
| `FW-20` | 1,048,576 | `CUDA-64` | `4096 × 64` | 0.808 ± 0.003 | 1.111 ± 0.394 | 1297.03 ± 5.46 | 1006.16 ± 196.22 |
| `FW-20` | 1,048,576 | `CUDA-128` | `2048 × 128` | 0.799 ± 0.001 | 0.937 ± 0.016 | 1311.90 ± 1.19 | 1119.21 ± 18.86 |
| `FW-20` | 1,048,576 | `CUDA-256` | `1024 × 256` | **0.795 ± 0.001** | **0.928 ± 0.013** | **1319.79 ± 2.41** | **1130.09 ± 15.13** |
| `FW-20` | 1,048,576 | `CUDA-512` | `512 × 512` | 0.795 ± 0.003 | 0.949 ± 0.030 | 1319.67 ± 4.32 | 1106.07 ± 35.04 |
| `FW-22` | 4,194,304 | `CUDA-64` | `4096 × 64` | 3.213 ± 0.019 | 3.409 ± 0.031 | 1305.38 ± 7.88 | 1230.59 ± 11.10 |
| `FW-22` | 4,194,304 | `CUDA-128` | `2048 × 128` | 3.243 ± 0.006 | 3.451 ± 0.056 | 1293.31 ± 2.31 | 1215.71 ± 19.50 |
| `FW-22` | 4,194,304 | `CUDA-256` | `1024 × 256` | 3.221 ± 0.004 | 3.421 ± 0.033 | 1302.02 ± 1.65 | 1226.02 ± 11.77 |
| `FW-22` | 4,194,304 | `CUDA-512` | `512 × 512` | **3.210 ± 0.006** | **3.406 ± 0.027** | **1306.52 ± 2.61** | **1231.39 ± 9.79** |
| `FW-24` | 16,777,216 | `CUDA-64` | `4096 × 64` | **13.029 ± 0.034** | **13.325 ± 0.070** | **1287.69 ± 3.40** | **1259.11 ± 6.59** |
| `FW-24` | 16,777,216 | `CUDA-128` | `2048 × 128` | 13.046 ± 0.008 | 13.362 ± 0.085 | 1286.01 ± 0.79 | 1255.67 ± 7.88 |
| `FW-24` | 16,777,216 | `CUDA-256` | `1024 × 256` | 13.100 ± 0.169 | 13.369 ± 0.179 | 1280.92 ± 16.41 | 1255.12 ± 16.73 |
| `FW-24` | 16,777,216 | `CUDA-512` | `512 × 512` | 13.198 ± 0.069 | 13.498 ± 0.089 | 1271.25 ± 6.71 | 1242.99 ± 8.19 |

*(See `results/graphs/08_cuda_fixed_throughput.png` and `results/graphs/09_cuda_overhead_breakdown.png`.)*

### 5.2 Kernel-Only vs. End-to-End Overhead Amortization
On `CUDA-256`, non-kernel overhead (`cudaMemcpyToSymbol`, `cudaMalloc`/`cudaFree`, H2D/D2H copy, launch/sync, CPU verification) stays roughly constant at **~0.13–0.27 ms** per invocation regardless of workload size:
- **`FW-18` (262K hashes)**: `0.135 ms` overhead = **39.5%** of total `0.342 ms` end-to-end runtime (effective throughput `767.0 MH/s` vs `1,266.8 MH/s` kernel-only).
- **`FW-20` (1.05M hashes)**: `0.133 ms` overhead = **14.4%** of `0.928 ms` (`1,130.1 MH/s` vs `1,319.8 MH/s`).
- **`FW-22` (4.19M hashes)**: `0.200 ms` overhead = **5.8%** of `3.421 ms` (`1,226.0 MH/s` vs `1,302.0 MH/s`).
- **`FW-24` (16.78M hashes)**: `0.269 ms` overhead = **2.0%** of `13.369 ms` (`1,255.1 MH/s` vs `1,280.9 MH/s`).

In mining mode at `D=22`, running 21 sequential batches (`5,505,024` hashes total) incurs 21 small D2H checks (`~0.46 ms` total non-kernel overhead, ~9.7% of `4.73 ms` end-to-end), demonstrating the classic tradeoff between smaller batch sizes (less work overshoot past the winning nonce) and larger batch sizes (fewer host–device synchronizations).

---

## 6. Cross-Platform Comparison Preview (for Joint Experiments A, B, E, F)

Comparing our CUDA measurements against the recorded Sequential CPU and OpenMP baselines in `results/benchmark_summary.csv` (using **end-to-end CUDA time** for primary speedup claims, with kernel-only reported separately):

| Workload | Sequential CPU (ms) | Best OpenMP (ms) | Best CUDA E2E (ms) | CUDA Kernel-Only (ms) | $S_{\text{CUDA}}$ (E2E) | CUDA E2E Throughput |
|---|---:|---:|---:|---:|---:|---:|
| Mining `D=16` | 64.414 | 56.317 (`OMP-2-static`) | **0.334** (`CUDA-128`) | 0.210 | **193.1×** | 785.8 MH/s |
| Mining `D=18` | 226.492 | 190.592 (`OMP-2-static`) | **0.779** (`CUDA-512`) | 0.606 | **290.8×** | 1,011.1 MH/s |
| Mining `D=20` | 373.922 | 275.066 (`OMP-2-dynamic`) | **1.204** (`CUDA-128`) | 1.013 | **310.5×** | 1,088.7 MH/s |
| Mining `D=22` | 1,860.020 | 1,479.965 (`OMP-2-dynamic`) | **4.732** (`CUDA-64`) | 4.272 | **393.1×** | 1,163.5 MH/s |
| Fixed `FW-18` | 92.576 | 86.102 (`OMP-4-static`) | **0.342** (`CUDA-256`) | 0.207 | **270.7×** | 766.5 MH/s |
| Fixed `FW-20` | 360.440 | 329.189 (`OMP-4-static`) | **0.928** (`CUDA-256`) | 0.795 | **388.4×** | 1,129.9 MH/s |
| Fixed `FW-22` | 1,434.775 | 1,312.377 (`OMP-4-static`) | **3.406** (`CUDA-512`) | 3.210 | **421.2×** | 1,231.3 MH/s |
| Fixed `FW-24` | 5,721.484 | 5,624.239 (`OMP-4-static`) | **13.325** (`CUDA-64`) | 13.029 | **429.4×** | 1,259.1 MH/s |

> **Fairness & implementation note**: (1) CPU/OpenMP baselines use OpenSSL `SHA256()` with per-nonce `std::string` construction on the CPU test host, whereas CUDA runs a register-resident single-block SHA-256 kernel on an RTX 3050 Laptop GPU. (2) For maximum fairness in the final combined report, we should also disclose both test machines (or re-run Sequential/OpenMP on the Ryzen 7 4800H host so CPU and GPU share one physical system).

---

## 7. Key Points for Section 7 (Critical Analysis — CUDA Perspective)

- **Q2 (Memory & execution model)**: OpenMP runs a few dozen heavyweight OS threads over shared coherent caches (MIMD), whereas CUDA schedules tens of thousands of lightweight SIMT threads in 32-thread warps across 16 SMs with explicit host/device address spaces, constant cache, and register files—ideal when every thread executes identical branch-free SHA-256 arithmetic on independent nonces.
- **Q5 (When OpenMP can beat CUDA)**: On very small candidate spaces (e.g., difficulty $\le 10$ bits or $< 10^4$ hashes), CUDA's fixed host–device launch, memory allocation, PCIe synchronization (~0.13–0.35 ms warm, or ~100–250 ms cold context startup) exceeds the total CPU runtime; OpenMP avoids PCIe transfers and context initialization entirely.
- **Q6 (Concurrent discoveries)**: Without synchronization, simultaneous valid hits race on the result slot and can overwrite a smaller nonce with a larger one (violating the smallest-nonce requirement). CUDA solves this cleanly with `atomicMin` over a 64-bit device sentinel (`0x100000000ULL`) combined with ascending non-overlapping batches.
- **Q7 (Mining vs. fixed-workload winner)**: CUDA dominates both modes (**193×–393×** end-to-end speedup in mining mode; **271×–429×** in fixed-workload mode), reaching **1,319.8 MH/s** kernel-only and **1,259.1 MH/s** end-to-end on `FW-24`. Fixed-workload throughput is higher than mining-mode end-to-end throughput because fixed mode executes a single kernel launch with zero intermediate batch synchronizations or overshoot past the winning nonce.
