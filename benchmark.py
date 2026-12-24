#!/usr/bin/env python3
"""Unified benchmark runner for Sequential CPU, OpenMP, and CUDA (single-machine parity)."""

import csv
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPEATS = 5
OMP_MAX = os.cpu_count() or 16
OMP_THREADS = sorted({t for t in [1, 2, 4, 8, OMP_MAX] if t <= OMP_MAX})

SEQ_SRC = BASE / "sequential" / "mining_cpu.cpp"
SEQ_BIN = BASE / "sequential" / "mining_cpu"
OMP_SRC = BASE / "openmp" / "mining_openmp.cpp"
OMP_BIN = BASE / "openmp" / "mining_openmp"
CUDA_CSV = BASE / "results" / "cuda_benchmark.csv"

EXPECTED_NONCES = {16: 186992, 18: 658946, 20: 1099277, 22: 5493501}
FW_NAMES = {262144: "FW-18", 1048576: "FW-20", 4194304: "FW-22", 16777216: "FW-24"}


def compile_cpu_targets():
    print("Compiling Sequential and OpenMP targets (excluded from timing)...", flush=True)
    subprocess.run(
        ["g++", "-O3", str(SEQ_SRC), "-lcrypto", "-o", str(SEQ_BIN)],
        check=True,
    )
    subprocess.run(
        ["g++", "-O3", "-fopenmp", str(OMP_SRC), "-lcrypto", "-o", str(OMP_BIN)],
        check=True,
    )


def run_cpu_program(command, implementation, mode, difficulty, workload, threads, schedule, repeat):
    start = time.perf_counter()
    proc = subprocess.run(command, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {command}\n{proc.stderr}\n{proc.stdout}")

    out = proc.stdout
    attempts_m = re.search(r"Attempts:\s*(\d+)", out)
    nonce_m = re.search(r"Smallest valid nonce:\s*(\d+)", out)
    time_m = re.search(r"Elapsed time:\s*([\d.]+)", out)
    if not attempts_m or not time_m:
        raise RuntimeError(f"Could not parse output:\n{out}")

    attempts = int(attempts_m.group(1))
    nonce = int(nonce_m.group(1)) if nonce_m else None
    if difficulty in EXPECTED_NONCES and nonce != EXPECTED_NONCES[difficulty]:
        raise RuntimeError(f"Nonce mismatch for D={difficulty}: got {nonce}, expected {EXPECTED_NONCES[difficulty]}")

    elapsed_s = float(time_m.group(1))
    return {
        "implementation": implementation,
        "mode": mode,
        "config": "SEQ" if implementation == "Sequential" else f"OMP-{threads}-{schedule}",
        "difficulty": difficulty,
        "workload": workload,
        "threads_or_block": threads,
        "schedule": schedule,
        "grid_dim": 1,
        "repeat": repeat,
        "attempts": attempts,
        "nonce": nonce if nonce is not None else "",
        "kernel_seconds": "",
        "time_seconds": elapsed_s,
        "wall_time_seconds": wall,
        "kernel_hashes_per_second": "",
        "hashes_per_second": attempts / elapsed_s,
    }


def load_cuda_rows():
    if not CUDA_CSV.exists():
        sys.exit(f"ERROR: {CUDA_CSV} missing. Run ./cuda/run_benchmarks.sh first.")
    rows = []
    with open(CUDA_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["verified"] != "1":
                sys.exit(f"ERROR: unverified CUDA row: {r}")
            mode = "mining" if r["mode"] == "mine" else "fixed"
            diff = int(r["difficulty"])
            fc = int(r["fixed_count"])
            nonce = int(r["nonce"])
            if diff in EXPECTED_NONCES and nonce != EXPECTED_NONCES[diff]:
                sys.exit(f"ERROR: CUDA nonce mismatch for D={diff}: {nonce}")
            k_s = float(r["kernel_ms"]) / 1000.0
            e_s = float(r["end_to_end_ms"]) / 1000.0
            attempts = int(r["hashes_computed"])
            rows.append({
                "implementation": "CUDA",
                "mode": mode,
                "config": r["config"],
                "difficulty": diff,
                "workload": FW_NAMES.get(fc, "") if mode == "fixed" else "",
                "threads_or_block": int(r["threads_or_block"]),
                "schedule": "grid-stride",
                "grid_dim": int(r["grid_dim"]),
                "repeat": int(r["run"]),
                "attempts": attempts,
                "nonce": nonce,
                "kernel_seconds": f"{k_s:.6f}",
                "time_seconds": f"{e_s:.6f}",
                "wall_time_seconds": f"{e_s:.6f}",
                "kernel_hashes_per_second": f"{attempts / k_s:.2f}",
                "hashes_per_second": f"{attempts / e_s:.2f}",
            })
    return rows


def main():
    compile_cpu_targets()
    results = []

    print(f"\nSTARTING UNIFIED BENCHMARKS (CPU logical threads={OMP_MAX}, repeats={REPEATS})", flush=True)

    # 1. Sequential mining
    for diff in [16, 18, 20, 22]:
        for rep in range(1, REPEATS + 1):
            row = run_cpu_program([str(SEQ_BIN), "mine", str(diff)],
                                  "Sequential", "mining", diff, "", 1, "none", rep)
            results.append(row)
        mean_ms = statistics.mean(r["time_seconds"] for r in results[-REPEATS:]) * 1000
        print(f"  [Sequential] mine D={diff}: mean={mean_ms:.3f} ms", flush=True)

    # 2. OpenMP mining: threads (1, 2, 4, 8, 16) x (static, dynamic)
    for diff in [16, 18, 20, 22]:
        for threads in OMP_THREADS:
            for sched in ["static", "dynamic"]:
                for rep in range(1, REPEATS + 1):
                    row = run_cpu_program(
                        [str(OMP_BIN), "mine", str(diff), str(threads), sched],
                        "OpenMP", "mining", diff, "", threads, sched, rep,
                    )
                    results.append(row)
                mean_ms = statistics.mean(r["time_seconds"] for r in results[-REPEATS:]) * 1000
                print(f"  [OpenMP] mine D={diff} T={threads:2d} {sched:7s}: mean={mean_ms:.3f} ms", flush=True)

    # 3. Sequential fixed-workload (FW-18..24)
    for exp in [18, 20, 22, 24]:
        for rep in range(1, REPEATS + 1):
            row = run_cpu_program([str(SEQ_BIN), "fixed", "16", str(exp)],
                                  "Sequential", "fixed", 16, f"FW-{exp}", 1, "none", rep)
            results.append(row)
        mean_ms = statistics.mean(r["time_seconds"] for r in results[-REPEATS:]) * 1000
        print(f"  [Sequential] fixed FW-{exp}: mean={mean_ms:.3f} ms", flush=True)

    # 4. OpenMP fixed-workload (FW-18..24) across 4, 8, and 16 threads (static)
    for exp in [18, 20, 22, 24]:
        for threads in [4, 8, OMP_MAX]:
            for rep in range(1, REPEATS + 1):
                row = run_cpu_program(
                    [str(OMP_BIN), "fixed", "16", str(exp), str(threads), "static"],
                    "OpenMP", "fixed", 16, f"FW-{exp}", threads, "static", rep,
                )
                results.append(row)
            mean_ms = statistics.mean(r["time_seconds"] for r in results[-REPEATS:]) * 1000
            print(f"  [OpenMP] fixed FW-{exp} T={threads:2d} static: mean={mean_ms:.3f} ms", flush=True)

    # Format CPU numeric fields cleanly and append CUDA rows from same laptop
    formatted_cpu = []
    for r in results:
        formatted_cpu.append({
            **r,
            "time_seconds": f"{r['time_seconds']:.6f}",
            "wall_time_seconds": f"{r['wall_time_seconds']:.6f}",
            "hashes_per_second": f"{r['hashes_per_second']:.2f}",
        })

    cuda_rows = load_cuda_rows()
    all_rows = formatted_cpu + cuda_rows

    results_dir = BASE / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "benchmark.csv"
    summary_path = results_dir / "benchmark_summary.csv"

    fieldnames = [
        "implementation", "mode", "config", "difficulty", "workload",
        "threads_or_block", "schedule", "grid_dim", "repeat", "attempts", "nonce",
        "kernel_seconds", "time_seconds", "wall_time_seconds",
        "kernel_hashes_per_second", "hashes_per_second",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Build summary (mean & stddev for time, kernel time, and throughput)
    groups = {}
    for r in all_rows:
        key = (
            r["implementation"], r["mode"], r["config"], r["difficulty"],
            r["workload"], r["threads_or_block"], r["schedule"], r["grid_dim"],
        )
        groups.setdefault(key, []).append(r)

    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "implementation", "mode", "config", "difficulty", "workload",
            "threads_or_block", "schedule", "grid_dim", "runs", "attempts", "nonce",
            "kernel_mean_ms", "kernel_stddev_ms",
            "mean_ms", "stddev_ms",
            "kernel_mean_mhs", "mean_mhs", "stddev_mhs",
        ])
        for key, grp in groups.items():
            times_ms = [float(x["time_seconds"]) * 1000.0 for x in grp]
            mhs = [float(x["hashes_per_second"]) / 1e6 for x in grp]
            km, ks, kmhs = "", "", ""
            if grp[0]["kernel_seconds"] != "":
                kt_ms = [float(x["kernel_seconds"]) * 1000.0 for x in grp]
                km = f"{statistics.mean(kt_ms):.4f}"
                ks = f"{statistics.stdev(kt_ms):.4f}" if len(kt_ms) > 1 else "0.0000"
                kmhs = f"{statistics.mean(float(x['kernel_hashes_per_second']) / 1e6 for x in grp):.2f}"
            w.writerow([
                *key,
                len(grp),
                grp[0]["attempts"],
                grp[0]["nonce"],
                km, ks,
                f"{statistics.mean(times_ms):.4f}",
                f"{statistics.stdev(times_ms):.4f}" if len(times_ms) > 1 else "0.0000",
                kmhs,
                f"{statistics.mean(mhs):.2f}",
                f"{statistics.stdev(mhs):.2f}" if len(mhs) > 1 else "0.00",
            ])

    print(f"\n===== UNIFIED BENCHMARKS COMPLETE =====")
    print(f"Total rows: {len(all_rows)} ({len(formatted_cpu)} CPU/OpenMP + {len(cuda_rows)} CUDA)")
    print(f"Raw CSV    : {csv_path}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
