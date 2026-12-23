
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path.home() / "PDC_Assignment"
RESULTS = BASE / "results"
GRAPHS = RESULTS / "graphs"

df = pd.read_csv(RESULTS / "benchmark_summary.csv")

fixed = df[
    (df["mode"] == "fixed") &
    (df["difficulty"] == 16)
].copy()

fixed["candidates"] = fixed["workload"].str.replace(
    "FW-", "", regex=False
).astype(int).map(lambda x: 2 ** x)

fixed["throughput"] = (
    fixed["candidates"] / fixed["mean_seconds"]
)

plt.figure()

for implementation in ["Sequential", "OpenMP"]:
    subset = fixed[
        fixed["implementation"] == implementation
    ].sort_values("candidates")

    plt.plot(
        subset["workload"],
        subset["throughput"] / 1_000_000,
        marker="o",
        label=implementation
    )

plt.xlabel("Fixed workload")
plt.ylabel("Throughput (million hashes/second)")
plt.title("Sequential vs OpenMP Hash Throughput")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPHS / "05_fixed_workload_throughput.png", dpi=300)
plt.close()

print("Throughput graph generated successfully.")
print(GRAPHS / "05_fixed_workload_throughput.png")
