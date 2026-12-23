
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path.home() / "PDC_Assignment"
RESULTS = BASE / "results"
GRAPHS = RESULTS / "graphs"

df = pd.read_csv(RESULTS / "benchmark_summary.csv")

# Compare static and dynamic scheduling at 16-bit difficulty
data = df[
    (df["implementation"] == "OpenMP") &
    (df["mode"] == "mining") &
    (df["difficulty"] == 16)
].copy()

plt.figure()

for schedule in ["static", "dynamic"]:
    subset = data[
        data["schedule"] == schedule
    ].sort_values("threads")

    plt.plot(
        subset["threads"],
        subset["mean_seconds"],
        marker="o",
        label=schedule.capitalize()
    )

plt.xlabel("Number of OpenMP threads")
plt.ylabel("Mean execution time (seconds)")
plt.title("Static vs Dynamic Scheduling at 16-bit Difficulty")
plt.xticks([1, 2, 4, 8, 20])
plt.legend()
plt.grid(True)
plt.tight_layout()

output = GRAPHS / "06_scheduling_comparison.png"
plt.savefig(output, dpi=300)
plt.close()

print("Scheduling comparison graph generated:")
print(output)
