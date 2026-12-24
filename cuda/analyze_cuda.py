#!/usr/bin/env python3
"""Validate results/cuda_benchmark.csv, generate summary tables, and plot CUDA graphs."""

import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT_DIR, "results", "cuda_benchmark.csv")
SUMMARY_PATH = os.path.join(ROOT_DIR, "results", "cuda_summary.md")
GRAPHS_DIR = os.path.join(ROOT_DIR, "results", "graphs")

EXPECTED_MINING = {
    16: ("186992", "0002da70", "00004181c6195375b2a17946c7119706d15c28d7a3bd193fd4e5e18aa1030ca2"),
    18: ("658946", "000a0e02", "0000353c4711087cf1c2416c6e6aa6b3a210016d81915853859f30e875e1e69a"),
    20: ("1099277", "0010c60d", "0000044871c179010703fcbc7d1cae3bbc3367a0bfc98da3bdc4bca08b1b031b"),
    22: ("5493501", "0053d2fd", "000000e25fe2a455add47d45c1cd0849b47cb06a1ebb5544d2fd772d12f53ab6"),
}

FW_LABELS = {
    262144: "FW-18 (2^18)",
    1048576: "FW-20 (2^20)",
    4194304: "FW-22 (2^22)",
    16777216: "FW-24 (2^24)",
}

BLOCK_SIZES = [64, 128, 256, 512]
DIFFICULTIES = [16, 18, 20, 22]
FW_COUNTS = [262144, 1048576, 4194304, 16777216]


def stats(vals):
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    return mean, math.sqrt(var)


def load_and_verify(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found. Run cuda/run_benchmarks.sh first.")

    rows = []
    with open(path, newline="") as f:
        for idx, row in enumerate(csv.DictReader(f), start=2):
            if row["verified"] != "1":
                sys.exit(f"ERROR: row {idx} failed CPU verification!")
            diff = int(row["difficulty"])
            if diff in EXPECTED_MINING:
                exp_n, exp_hex, exp_dig = EXPECTED_MINING[diff]
                if row["found"] != "1" or row["nonce"] != exp_n or row["nonce_hex"] != exp_hex or row["digest"] != exp_dig:
                    sys.exit(f"ERROR: row {idx} mismatch for D={diff}: got nonce={row['nonce']} digest={row['digest']}")
            rows.append(row)
    return rows


def main():
    rows = load_and_verify(CSV_PATH)
    os.makedirs(GRAPHS_DIR, exist_ok=True)

    # Group by (mode, key, block_size)
    mine_groups = defaultdict(list)
    fixed_groups = defaultdict(list)
    for r in rows:
        bs = int(r["threads_or_block"])
        if r["mode"] == "mine":
            mine_groups[(int(r["difficulty"]), bs)].append(r)
        elif r["mode"] == "fixed":
            fixed_groups[(int(r["fixed_count"]), bs)].append(r)

    lines = ["# CUDA Benchmark Summary (Mean +/- Std Dev)\n"]
    lines.append(f"Validated **{len(rows)}** benchmark rows; all passed independent CPU verification and match reference nonces.\n")

    # Mining table
    lines.append("## Mining Mode (Difficulties 16, 18, 20, 22)\n")
    lines.append("| Difficulty | Config | Grid x Block | Hashes | Kernel-Only (ms) | End-to-End (ms) | Kernel (MH/s) | End-to-End (MH/s) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    best_mine = {}
    for d in DIFFICULTIES:
        best_e2e = float("inf")
        for bs in BLOCK_SIZES:
            grp = mine_groups[(d, bs)]
            km, ks = stats([float(r["kernel_ms"]) for r in grp])
            em, es = stats([float(r["end_to_end_ms"]) for r in grp])
            krm, krs = stats([float(r["kernel_mhs"]) for r in grp])
            erm, ers = stats([float(r["end_to_end_mhs"]) for r in grp])
            grid = grp[0]["grid_dim"]
            hashes = int(grp[0]["hashes_computed"])
            lines.append(
                f"| {d} bits | CUDA-{bs} | {grid} x {bs} | {hashes:,} | "
                f"{km:.3f} +/- {ks:.3f} | {em:.3f} +/- {es:.3f} | "
                f"{krm:.2f} +/- {krs:.2f} | {erm:.2f} +/- {ers:.2f} |"
            )
            if em < best_e2e:
                best_e2e = em
                best_mine[d] = (bs, km, ks, em, es, krm, erm)

    lines.append("\n### Best CUDA Mining Configuration per Difficulty (by End-to-End Time)\n")
    lines.append("| Difficulty | Best Config | Smallest Nonce | Kernel-Only (ms) | End-to-End (ms) | Kernel (MH/s) | End-to-End (MH/s) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for d in DIFFICULTIES:
        bs, km, ks, em, es, krm, erm = best_mine[d]
        exp_n, exp_hex, _ = EXPECTED_MINING[d]
        lines.append(
            f"| {d} bits | CUDA-{bs} | {exp_n} (`{exp_hex}`) | "
            f"{km:.3f} +/- {ks:.3f} | {em:.3f} +/- {es:.3f} | {krm:.2f} | {erm:.2f} |"
        )

    # Fixed-workload table (Experiment F)
    lines.append("\n## Experiment F: Fixed-Workload Throughput (FW-18 to FW-24)\n")
    lines.append("| Benchmark | Config | Grid x Block | Kernel-Only (ms) | End-to-End (ms) | Kernel (MH/s) | End-to-End (MH/s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for c in FW_COUNTS:
        for bs in BLOCK_SIZES:
            grp = fixed_groups[(c, bs)]
            km, ks = stats([float(r["kernel_ms"]) for r in grp])
            em, es = stats([float(r["end_to_end_ms"]) for r in grp])
            krm, krs = stats([float(r["kernel_mhs"]) for r in grp])
            erm, ers = stats([float(r["end_to_end_mhs"]) for r in grp])
            grid = grp[0]["grid_dim"]
            lines.append(
                f"| {FW_LABELS[c]} | CUDA-{bs} | {grid} x {bs} | "
                f"{km:.3f} +/- {ks:.3f} | {em:.3f} +/- {es:.3f} | "
                f"{krm:.2f} +/- {krs:.2f} | {erm:.2f} +/- {ers:.2f} |"
            )

    summary_text = "\n".join(lines) + "\n"
    with open(SUMMARY_PATH, "w") as f:
        f.write(summary_text)
    print(summary_text)

    # Plot 1: Experiment D - Mining End-to-End & Kernel Time vs Block Size
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = {64: "#2563eb", 128: "#059669", 256: "#d97706", 512: "#dc2626"}
    for idx, (metric, title) in enumerate([("kernel_ms", "Kernel-Only Time (ms)"), ("end_to_end_ms", "End-to-End Time (ms)")]):
        ax = axes[idx]
        x = list(range(len(DIFFICULTIES)))
        width = 0.19
        for bi, bs in enumerate(BLOCK_SIZES):
            means, errs = [], []
            for d in DIFFICULTIES:
                m, s = stats([float(r[metric]) for r in mine_groups[(d, bs)]])
                means.append(m)
                errs.append(s)
            offsets = [xi + (bi - 1.5) * width for xi in x]
            ax.bar(offsets, means, width=width, yerr=errs, capsize=3, label=f"CUDA-{bs}", color=colors[bs], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"D={d}" for d in DIFFICULTIES])
        ax.set_ylabel("Time (ms)")
        ax.set_title(f"CUDA Mining: {title}")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "07_cuda_mining_block_sizes.png"), dpi=300)
    plt.close(fig)

    # Plot 2: Experiment E & F - Fixed-Workload Throughput (MH/s) across block sizes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for idx, (metric, title) in enumerate([("kernel_mhs", "Kernel-Only Throughput (MH/s)"), ("end_to_end_mhs", "End-to-End Throughput (MH/s)")]):
        ax = axes[idx]
        x = list(range(len(FW_COUNTS)))
        for bs in BLOCK_SIZES:
            means, errs = [], []
            for c in FW_COUNTS:
                m, s = stats([float(r[metric]) for r in fixed_groups[(c, bs)]])
                means.append(m)
                errs.append(s)
            ax.errorbar(x, means, yerr=errs, marker="o", capsize=3, linewidth=2, label=f"CUDA-{bs}", color=colors[bs])
        ax.set_xticks(x)
        ax.set_xticklabels(["FW-18\n(2^18)", "FW-20\n(2^20)", "FW-22\n(2^22)", "FW-24\n(2^24)"])
        ax.set_ylabel("Throughput (MH/s)")
        ax.set_title(f"Fixed Workload: {title}")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "08_cuda_fixed_throughput.png"), dpi=300)
    plt.close(fig)

    # Plot 3: Kernel-Only vs Host/Transfer Overhead on CUDA-256 across FW-18..FW-24
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = list(range(len(FW_COUNTS)))
    labels = ["FW-18\n(262K)", "FW-20\n(1.05M)", "FW-22\n(4.19M)", "FW-24\n(16.78M)"]
    k_means, ov_means, ov_pcts = [], [], []
    for c in FW_COUNTS:
        km, _ = stats([float(r["kernel_ms"]) for r in fixed_groups[(c, 256)]])
        em, _ = stats([float(r["end_to_end_ms"]) for r in fixed_groups[(c, 256)]])
        ov = max(0.0, em - km)
        k_means.append(km)
        ov_means.append(ov)
        ov_pcts.append(100.0 * ov / em if em > 0 else 0.0)

    ax = axes[0]
    ax.bar(x, k_means, label="Kernel Execution (CUDA Events)", color="#2563eb", width=0.55)
    ax.bar(x, ov_means, bottom=k_means, label="Host / Transfer / Verify Overhead", color="#f59e0b", width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time (ms)")
    ax.set_title("CUDA-256: Absolute Time Breakdown")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    ax = axes[1]
    bars = ax.bar(x, ov_pcts, color="#f59e0b", width=0.55)
    for bar, pct in zip(bars, ov_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.8,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Non-Kernel Overhead (% of End-to-End)")
    ax.set_ylim(0, max(ov_pcts) * 1.18 + 2.0)
    ax.set_title("CUDA-256: Overhead Amortization vs Workload")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "09_cuda_overhead_breakdown.png"), dpi=300)
    plt.close(fig)

    print(f"Saved summary to {SUMMARY_PATH} and 3 plots to {GRAPHS_DIR}/")


if __name__ == "__main__":
    main()
