# AI Reference

This file documents AI assistance used during development of this assignment, as required by Section 10 of the assignment brief.

## AI Tool Used

- **Assistant:** Pi coding agent (model: `gemini-4-neon`)

## Prompts & Scope of Assistance

1. **Specification review & CUDA architecture planning**:
   - Prompt summary: Provided the common assignment specifications (`PDC2026-PARALLEL-MINING`, SHA-256, `uint32_t` 8-character lowercase hex nonce, difficulties 16/18/20/22, Experiment F fixed workloads), `project.pdf`, and the shared GitHub repository (`az00m/PDC-Assignment`), and asked to plan and implement the CUDA portion.
2. **CUDA implementation & GPU benchmarking**:
   - Assisted with writing `cuda/mining_cuda.cu` (self-contained in-kernel FIPS 180-4 SHA-256 using `__constant__` memory and a register-resident rolling 16-word message schedule, 64-bit grid-stride distribution, ascending-batch `atomicMin` with `0x100000000ULL` sentinel, independent byte-oriented CPU SHA-256 verification, CUDA-event kernel timing + host `steady_clock` end-to-end timing, and CLI compatibility with `mining_cpu` / `mining_openmp`).
   - Assisted with `cuda/run_benchmarks.sh` to run 320 validated GPU benchmark trials across block sizes `64, 128, 256, 512`, difficulties `16–22`, and fixed workloads `FW-18` to `FW-24` with single-process boost-clock stabilization.
3. **Unified single-machine benchmarking, graphing & final report**:
   - Prompt summary: Agreed to re-run the unmodified Sequential CPU (`sequential/mining_cpu.cpp`) and OpenMP (`openmp/mining_openmp.cpp`) programs alongside CUDA on the same AMD Ryzen 7 4800H + NVIDIA RTX 3050 laptop for fair single-machine comparison, then finalize the combined report and submission archive.
   - Assisted with updating `benchmark.py` and `generate_graphs.py` to produce the unified 620-row `results/benchmark.csv`, `results/benchmark_summary.csv`, and 7 Experiment A–F charts (`results/graphs/01`–`07`).
   - Assisted with generating and visually verifying the final 8-page technical report (`report.pdf`), updating `README.md`, and packaging the final ZIP submission archive.
