# AI Reference

This file documents AI assistance used during development of the CUDA implementation, benchmarking scripts, and CUDA report section, as required by Section 10 of the assignment brief.

## AI Tool Used

- **Assistant**: Pi coding agent (model: `gemini-4-neon`)

## Prompts & Scope of Assistance

1. **Project setup & specification alignment**:
   - Prompt summary: Supplied the common assignment specifications (`PDC2026-PARALLEL-MINING`, SHA-256, `uint32_t` 8-char lowercase hex nonce, difficulties 16/18/20/22, group work split), `project.pdf`, and the shared GitHub repository (`az00m/PDC-Assignment`), and requested planning and implementation of the CUDA portion.
2. **CUDA kernel & benchmark implementation**:
   - Assisted with implementing `cuda/mining_cuda.cu` (GPU-side FIPS 180-4 SHA-256 in constant memory + register-only 16-word rolling schedule, 64-bit grid-stride loop, ascending-batch `atomicMin` with `0x100000000ULL` sentinel, independent byte-oriented CPU SHA-256 verifier, CUDA-event kernel timing + `steady_clock` end-to-end timing, positional & flag CLI compatibility with `sequential/mining_cpu` and `openmp/mining_openmp`, and single-process `--sweep` mode for P-state consistency).
   - Assisted with `cuda/run_benchmarks.sh` and `cuda/analyze_cuda.py` to execute 320 validated GPU benchmark runs (10 repetitions across `D=16..22` and `FW-18..24` × block sizes `64, 128, 256, 512`), generate summary tables (`results/cuda_summary.md`), and render charts (`results/graphs/07_cuda_mining_block_sizes.png`, `08_cuda_fixed_throughput.png`, `09_cuda_overhead_breakdown.png`).
3. **Verification & report drafting**:
   - Verified GPU and CPU SHA-256 against the `nonce=42` specification test vector, `openssl dgst -sha256`, and the groupmate's Sequential/OpenMP benchmark nonces (`186992`, `658946`, `1099277`, `5493501`).
   - Drafted the CUDA report section (`cuda/CUDA_REPORT_SECTION.md`) and updated `README.md` with compile/run instructions for all three implementations.
