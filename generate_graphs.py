#!/usr/bin/env python3
"""Generate all unified Experiment A-F graphs from results/benchmark_summary.csv."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
SUMMARY_CSV = BASE / "results" / "benchmark_summary.csv"
GRAPHS = BASE / "results" / "graphs"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

C_SEQ = "#475569"
C_OMP = "#059669"
C_OMP_DYN = "#0ea5e9"
C_CUDA = "#2563eb"
C_CUDA_K = "#7c3aed"
C_WARN = "#f59e0b"
BLOCK_COLORS = {64: "#2563eb", 128: "#059669", 256: "#d97706", 512: "#dc2626"}


def load_summary():
    rows = []
    with open(SUMMARY_CSV, newline="") as f:
        for r in csv.DictReader(f):
            r["difficulty"] = int(r["difficulty"])
            r["threads_or_block"] = int(r["threads_or_block"])
            r["grid_dim"] = int(r["grid_dim"])
            r["attempts"] = int(r["attempts"])
            r["mean_ms"] = float(r["mean_ms"])
            r["stddev_ms"] = float(r["stddev_ms"])
            r["mean_mhs"] = float(r["mean_mhs"])
            r["stddev_mhs"] = float(r["stddev_mhs"])
            r["kernel_mean_ms"] = float(r["kernel_mean_ms"]) if r["kernel_mean_ms"] else None
            r["kernel_stddev_ms"] = float(r["kernel_stddev_ms"]) if r["kernel_stddev_ms"] else None
            r["kernel_mean_mhs"] = float(r["kernel_mean_mhs"]) if r["kernel_mean_mhs"] else None
            rows.append(r)
    return rows


def best_row(rows, **filters):
    cand = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    return min(cand, key=lambda r: r["mean_ms"])


def main():
    rows = load_summary()
    GRAPHS.mkdir(parents=True, exist_ok=True)
    for old in GRAPHS.glob("*.png"):
        old.unlink()

    diffs = [16, 18, 20, 22]
    fws = ["FW-18", "FW-20", "FW-22", "FW-24"]
    fw_labels = ["FW-18\n(2^18)", "FW-20\n(2^20)", "FW-22\n(2^22)", "FW-24\n(2^24)"]

    seq_m = {d: best_row(rows, implementation="Sequential", mode="mining", difficulty=d) for d in diffs}
    omp_m = {d: best_row(rows, implementation="OpenMP", mode="mining", difficulty=d) for d in diffs}
    cuda_m = {d: best_row(rows, implementation="CUDA", mode="mining", difficulty=d) for d in diffs}

    # 1. Experiment A: Mining Execution Time (Linear & Log Scale)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(diffs))
    w = 0.26
    for idx, log_scale in enumerate([False, True]):
        ax = axes[idx]
        s_vals = [seq_m[d]["mean_ms"] for d in diffs]
        o_vals = [omp_m[d]["mean_ms"] for d in diffs]
        c_vals = [cuda_m[d]["mean_ms"] for d in diffs]

        b1 = ax.bar(x - w, s_vals, w, label="Sequential CPU", color=C_SEQ)
        b2 = ax.bar(x, o_vals, w, label="Best OpenMP (CPU)", color=C_OMP)
        b3 = ax.bar(x + w, c_vals, w, label="Best CUDA (End-to-End)", color=C_CUDA)

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(0.15, 5500)
            for bars in (b1, b2, b3):
                for bar in bars:
                    h = bar.get_height()
                    txt = f"{h:.2f}" if h < 10 else f"{h:.0f}"
                    ax.text(bar.get_x() + bar.get_width() / 2, h * 1.15, txt,
                            ha="center", va="bottom", fontsize=7.5, rotation=0)
            ax.set_title("Exp A: Mining Time (Log Scale)")
        else:
            ax.set_title("Exp A: Mining Time (Linear Scale)")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{d} bits" for d in diffs])
        ax.set_ylabel("Mean Execution Time (ms)")
        ax.grid(axis="y")
        ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(GRAPHS / "01_mining_time_all.png", dpi=300)
    plt.close(fig)

    # 2. Experiment B: Speedup vs Difficulty (OpenMP & CUDA)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    omp_sp = [seq_m[d]["mean_ms"] / omp_m[d]["mean_ms"] for d in diffs]
    cuda_sp_e2e = [seq_m[d]["mean_ms"] / cuda_m[d]["mean_ms"] for d in diffs]
    cuda_sp_kern = [seq_m[d]["mean_ms"] / cuda_m[d]["kernel_mean_ms"] for d in diffs]

    ax = axes[0]
    ax.plot(diffs, omp_sp, marker="o", linewidth=2.2, color=C_OMP, label="Best OpenMP (vs Sequential)")
    for d, v in zip(diffs, omp_sp):
        ax.annotate(f"{v:.2f}x", (d, v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, fontweight="bold", color=C_OMP)
    ax.set_xticks(diffs)
    ax.set_xticklabels([f"{d} bits" for d in diffs])
    ax.set_ylim(0, max(omp_sp) * 1.25)
    ax.set_xlabel("Difficulty (Leading Zero Bits)")
    ax.set_ylabel("Speedup (x)")
    ax.set_title("Exp B: OpenMP Speedup vs Difficulty")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    ax.plot(diffs, cuda_sp_e2e, marker="o", linewidth=2.2, color=C_CUDA, label="CUDA End-to-End (Primary)")
    ax.plot(diffs, cuda_sp_kern, marker="s", linewidth=2.0, linestyle="--", color=C_CUDA_K, label="CUDA Kernel-Only")
    for d, ve, vk in zip(diffs, cuda_sp_e2e, cuda_sp_kern):
        ax.annotate(f"{ve:.0f}x", (d, ve), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8.5, fontweight="bold", color=C_CUDA)
        ax.annotate(f"{vk:.0f}x", (d, vk), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8.5, color=C_CUDA_K)
    ax.set_xticks(diffs)
    ax.set_xticklabels([f"{d} bits" for d in diffs])
    ax.set_ylim(100, max(cuda_sp_kern) * 1.15)
    ax.set_xlabel("Difficulty (Leading Zero Bits)")
    ax.set_ylabel("Speedup over Sequential CPU (x)")
    ax.set_title("Exp B: CUDA Speedup vs Difficulty")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(GRAPHS / "02_speedup_all.png", dpi=300)
    plt.close(fig)

    # 3. Experiment C: OpenMP Scalability (Speedup & Parallel Efficiency across threads at D=22 & D=20)
    threads = [1, 2, 4, 8, 16]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for sched, color, marker in [("static", C_OMP, "o"), ("dynamic", C_OMP_DYN, "s")]:
        sp_22, eff_22 = [], []
        for t in threads:
            r = best_row(rows, implementation="OpenMP", mode="mining", difficulty=22,
                         threads_or_block=t, schedule=sched)
            s = seq_m[22]["mean_ms"] / r["mean_ms"]
            sp_22.append(s)
            eff_22.append(100.0 * s / t)
        axes[0].plot(threads, sp_22, marker=marker, linewidth=2.1, color=color, label=f"D=22 ({sched})")
        axes[1].plot(threads, eff_22, marker=marker, linewidth=2.1, color=color, label=f"D=22 ({sched})")

    # Also add D=20 dynamic for multi-difficulty context
    sp_20, eff_20 = [], []
    for t in threads:
        r = best_row(rows, implementation="OpenMP", mode="mining", difficulty=20,
                     threads_or_block=t, schedule="dynamic")
        s = seq_m[20]["mean_ms"] / r["mean_ms"]
        sp_20.append(s)
        eff_20.append(100.0 * s / t)
    axes[0].plot(threads, sp_20, marker="^", linewidth=1.7, linestyle=":", color="#d97706", label="D=20 (dynamic)")
    axes[1].plot(threads, eff_20, marker="^", linewidth=1.7, linestyle=":", color="#d97706", label="D=20 (dynamic)")

    axes[0].plot([1, 2, 4, 8], [1, 2, 4, 8], linestyle="--", color="#94a3b8", linewidth=1.3, label="Ideal Linear (1-8 cores)")
    axes[0].axvline(8, color="#cbd5e1", linestyle="-.", linewidth=1.2)
    axes[0].text(8.2, 1.2, "8 physical\ncores", fontsize=8, color="#64748b")
    axes[0].set_xticks(threads)
    axes[0].set_xlabel("OpenMP Threads (P)")
    axes[0].set_ylabel("Speedup (x)")
    axes[0].set_title("Exp C: OpenMP Speedup vs Thread Count")
    axes[0].grid(True)
    axes[0].legend(fontsize=8)

    axes[1].axhline(100, linestyle="--", color="#94a3b8", linewidth=1.2, label="100% Ideal Efficiency")
    axes[1].axvline(8, color="#cbd5e1", linestyle="-.", linewidth=1.2)
    axes[1].set_xticks(threads)
    axes[1].set_ylim(0, 120)
    axes[1].set_xlabel("OpenMP Threads (P)")
    axes[1].set_ylabel("Parallel Efficiency (%)")
    axes[1].set_title("Exp C: OpenMP Parallel Efficiency")
    axes[1].grid(True)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAPHS / "03_openmp_scalability.png", dpi=300)
    plt.close(fig)

    # 4. Experiment C: Static vs Dynamic Scheduling (D=16 and D=22)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for idx, d in enumerate([16, 22]):
        ax = axes[idx]
        x = np.arange(len(threads))
        bw = 0.36
        st_m = [best_row(rows, implementation="OpenMP", mode="mining", difficulty=d,
                         threads_or_block=t, schedule="static")["mean_ms"] for t in threads]
        st_s = [best_row(rows, implementation="OpenMP", mode="mining", difficulty=d,
                         threads_or_block=t, schedule="static")["stddev_ms"] for t in threads]
        dy_m = [best_row(rows, implementation="OpenMP", mode="mining", difficulty=d,
                         threads_or_block=t, schedule="dynamic")["mean_ms"] for t in threads]
        dy_s = [best_row(rows, implementation="OpenMP", mode="mining", difficulty=d,
                         threads_or_block=t, schedule="dynamic")["stddev_ms"] for t in threads]
        ax.bar(x - bw / 2, st_m, bw, yerr=st_s, capsize=3, label="schedule(static, 256)", color=C_OMP, alpha=0.9)
        ax.bar(x + bw / 2, dy_m, bw, yerr=dy_s, capsize=3, label="schedule(dynamic, 256)", color=C_OMP_DYN, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t}T" for t in threads])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("OpenMP Thread Count")
        ax.set_ylabel("Mean Execution Time (ms)")
        ax.set_title(f"Exp C: Static vs Dynamic (Difficulty {d} bits)")
        ax.grid(axis="y")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(GRAPHS / "04_openmp_scheduling.png", dpi=300)
    plt.close(fig)

    # 5. Experiment D: CUDA Block Size Comparison (64, 128, 256, 512)
    blocks = [64, 128, 256, 512]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(diffs))
    bw = 0.19
    ax = axes[0]
    for bi, bs in enumerate(blocks):
        vals = [best_row(rows, implementation="CUDA", mode="mining", difficulty=d,
                         threads_or_block=bs)["mean_ms"] for d in diffs]
        errs = [best_row(rows, implementation="CUDA", mode="mining", difficulty=d,
                         threads_or_block=bs)["stddev_ms"] for d in diffs]
        ax.bar(x + (bi - 1.5) * bw, vals, bw, yerr=errs, capsize=2.5,
               label=f"CUDA-{bs}", color=BLOCK_COLORS[bs], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D={d}" for d in diffs])
    ax.set_ylabel("End-to-End Mining Time (ms)")
    ax.set_title("Exp D: CUDA Mining Time by Block Size")
    ax.grid(axis="y")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    xf = np.arange(len(fws))
    for bs in blocks:
        vals = [best_row(rows, implementation="CUDA", mode="fixed", workload=fw,
                         threads_or_block=bs)["kernel_mean_mhs"] for fw in fws]
        ax.plot(xf, vals, marker="o", linewidth=2.0, label=f"CUDA-{bs}", color=BLOCK_COLORS[bs])
    ax.set_xticks(xf)
    ax.set_xticklabels(fw_labels)
    ax.set_ylabel("Kernel-Only Throughput (MH/s)")
    ax.set_ylim(1240, 1335)
    ax.set_title("Exp D: CUDA Kernel Throughput by Block Size")
    ax.grid(True)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(GRAPHS / "05_cuda_block_sizes.png", dpi=300)
    plt.close(fig)

    # 6. Experiments E & F: Fixed-Workload Time & Throughput (All 3 Platforms)
    seq_fw = {fw: best_row(rows, implementation="Sequential", mode="fixed", workload=fw) for fw in fws}
    omp_fw = {fw: best_row(rows, implementation="OpenMP", mode="fixed", workload=fw) for fw in fws}
    cuda_fw = {fw: best_row(rows, implementation="CUDA", mode="fixed", workload=fw) for fw in fws}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    xf = np.arange(len(fws))

    ax = axes[0]
    ax.plot(xf, [seq_fw[fw]["mean_ms"] for fw in fws], marker="o", linewidth=2.2, color=C_SEQ, label="Sequential CPU")
    ax.plot(xf, [omp_fw[fw]["mean_ms"] for fw in fws], marker="s", linewidth=2.2, color=C_OMP, label="Best OpenMP (8T/16T)")
    ax.plot(xf, [cuda_fw[fw]["mean_ms"] for fw in fws], marker="^", linewidth=2.2, color=C_CUDA, label="Best CUDA (End-to-End)")
    ax.set_yscale("log")
    ax.set_xticks(xf)
    ax.set_xticklabels(fw_labels)
    ax.set_ylabel("Mean Execution Time (ms, log scale)")
    ax.set_title("Exp F: Fixed-Workload Execution Time")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(xf, [seq_fw[fw]["mean_mhs"] for fw in fws], marker="o", linewidth=2.2, color=C_SEQ, label="Sequential CPU")
    ax.plot(xf, [omp_fw[fw]["mean_mhs"] for fw in fws], marker="s", linewidth=2.2, color=C_OMP, label="Best OpenMP")
    ax.plot(xf, [cuda_fw[fw]["mean_mhs"] for fw in fws], marker="^", linewidth=2.2, color=C_CUDA, label="CUDA End-to-End")
    ax.plot(xf, [cuda_fw[fw]["kernel_mean_mhs"] for fw in fws], marker="D", linewidth=1.8, linestyle="--",
            color=C_CUDA_K, label="CUDA Kernel-Only")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 3500)
    for xi, fw in enumerate(fws):
        ax.annotate(f"{seq_fw[fw]['mean_mhs']:.1f}", (xi, seq_fw[fw]["mean_mhs"]),
                    textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5, color=C_SEQ)
        ax.annotate(f"{omp_fw[fw]['mean_mhs']:.1f}", (xi, omp_fw[fw]["mean_mhs"]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=C_OMP)
        ax.annotate(f"{cuda_fw[fw]['mean_mhs']:.0f}", (xi, cuda_fw[fw]["mean_mhs"]),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.5, color=C_CUDA)
    ax.set_xticks(xf)
    ax.set_xticklabels(fw_labels)
    ax.set_ylabel("Hash Rate (MH/s, log scale)")
    ax.set_title("Exp E & F: Fixed-Workload Hash Throughput")
    ax.grid(True)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(GRAPHS / "06_fixed_workload_throughput.png", dpi=300)
    plt.close(fig)

    # 7. CUDA-256 Overhead Amortization (Kernel vs Non-Kernel)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    k_ms, ov_ms, ov_pct = [], [], []
    for fw in fws:
        r = best_row(rows, implementation="CUDA", mode="fixed", workload=fw, threads_or_block=256)
        km = r["kernel_mean_ms"]
        em = r["mean_ms"]
        ov = max(0.0, em - km)
        k_ms.append(km)
        ov_ms.append(ov)
        ov_pct.append(100.0 * ov / em)

    ax = axes[0]
    ax.bar(xf, k_ms, width=0.52, color=C_CUDA, label="Kernel Execution (CUDA Events)")
    ax.bar(xf, ov_ms, width=0.52, bottom=k_ms, color=C_WARN, label="Host / Transfer / Verify Overhead")
    ax.set_xticks(xf)
    ax.set_xticklabels(fw_labels)
    ax.set_ylabel("Time (ms)")
    ax.set_title("CUDA-256: Kernel vs Host/Transfer Overhead")
    ax.grid(axis="y")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    bars = ax.bar(xf, ov_pct, width=0.52, color=C_WARN)
    for bar, p in zip(bars, ov_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9,
                f"{p:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels(fw_labels)
    ax.set_ylim(0, max(ov_pct) * 1.2 + 2)
    ax.set_ylabel("Non-Kernel Overhead (% of End-to-End)")
    ax.set_title("CUDA-256: Overhead Amortization vs Workload")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(GRAPHS / "07_cuda_overhead_breakdown.png", dpi=300)
    plt.close(fig)

    print("Generated 7 unified graphs in", GRAPHS)
    for p in sorted(GRAPHS.glob("*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
