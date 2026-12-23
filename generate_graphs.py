
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path.home() / "PDC_Assignment"
RESULTS = BASE / "results"
GRAPHS = RESULTS / "graphs"

GRAPHS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "benchmark_summary.csv")

# 1. Sequential vs OpenMP execution time by difficulty
seq = df[
    (df["implementation"] == "Sequential") &
    (df["mode"] == "mining")
].sort_values("difficulty")

omp = df[
    (df["implementation"] == "OpenMP") &
    (df["mode"] == "mining") &
    (df["threads"] == 4) &
    (df["schedule"] == "static")
].sort_values("difficulty")

plt.figure()
plt.plot(seq["difficulty"], seq["mean_seconds"],
         marker="o", label="Sequential CPU")
plt.plot(omp["difficulty"], omp["mean_seconds"],
         marker="o", label="OpenMP (4 threads, static)")
plt.xlabel("Difficulty (leading zero bits)")
plt.ylabel("Mean execution time (seconds)")
plt.title("Sequential vs OpenMP Mining Time")
plt.xticks([16, 18, 20, 22])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPHS / "01_mining_time.png", dpi=300)
plt.close()

# 2. OpenMP speedup vs thread count
selected = df[
    (df["implementation"] == "OpenMP") &
    (df["mode"] == "mining") &
    (df["difficulty"] == 16) &
    (df["schedule"] == "static")
].sort_values("threads")

seq_time = float(seq.loc[seq["difficulty"] == 16,
                         "mean_seconds"].iloc[0])

selected = selected.copy()
selected["speedup"] = seq_time / selected["mean_seconds"]

plt.figure()
plt.plot(selected["threads"], selected["speedup"], marker="o")
plt.xlabel("Number of OpenMP threads")
plt.ylabel("Speedup")
plt.title("OpenMP Speedup at 16-bit Difficulty")
plt.xticks([1, 2, 4, 8, 20])
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPHS / "02_openmp_speedup.png", dpi=300)
plt.close()

# 3. OpenMP parallel efficiency
selected["efficiency"] = (
    selected["speedup"] / selected["threads"] * 100
)

plt.figure()
plt.plot(selected["threads"], selected["efficiency"], marker="o")
plt.xlabel("Number of OpenMP threads")
plt.ylabel("Parallel efficiency (%)")
plt.title("OpenMP Parallel Efficiency")
plt.xticks([1, 2, 4, 8, 20])
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPHS / "03_openmp_efficiency.png", dpi=300)
plt.close()

# 4. Fixed-workload throughput comparison
fixed = df[
    (df["mode"] == "fixed") &
    (df["difficulty"] == 16)
].copy()

plt.figure()

for implementation in ["Sequential", "OpenMP"]:
    subset = fixed[
        fixed["implementation"] == implementation
    ].sort_values("workload")

    plt.plot(
        subset["workload"],
        subset["mean_seconds"],
        marker="o",
        label=implementation
    )

plt.xlabel("Fixed workload")
plt.ylabel("Mean execution time (seconds)")
plt.title("Fixed-Workload Execution Time")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPHS / "04_fixed_workload_time.png", dpi=300)
plt.close()

print("===== GRAPHS GENERATED =====")
for path in sorted(GRAPHS.glob("*.png")):
    print(path)
