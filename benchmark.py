
import subprocess
import csv
import re
import statistics
import time
from pathlib import Path

BASE = Path.home() / "PDC_Assignment"
REPEATS = 5

SEQUENTIAL = BASE / "sequential" / "mining_cpu"
OPENMP = BASE / "openmp" / "mining_openmp"

results = []

def run_program(command, implementation, mode, difficulty,
                workload, threads, schedule, repeat):

    start = time.perf_counter()

    process = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    elapsed = time.perf_counter() - start

    if process.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(map(str, command))}\n"
            f"{process.stderr}\n{process.stdout}"
        )

    output = process.stdout

    attempts_match = re.search(r"Attempts:\s*(\d+)", output)
    nonce_match = re.search(r"Smallest valid nonce:\s*(\d+)", output)
    time_match = re.search(r"Elapsed time:\s*([\d.]+)", output)

    if not attempts_match or not time_match:
        raise RuntimeError(f"Could not parse output:\n{output}")

    attempts = int(attempts_match.group(1))
    nonce = int(nonce_match.group(1)) if nonce_match else ""

    program_time = float(time_match.group(1))
    hash_rate = attempts / program_time

    return {
        "implementation": implementation,
        "mode": mode,
        "difficulty": difficulty,
        "workload": workload,
        "threads": threads,
        "schedule": schedule,
        "repeat": repeat,
        "attempts": attempts,
        "nonce": nonce,
        "time_seconds": program_time,
        "wall_time_seconds": elapsed,
        "hashes_per_second": hash_rate
    }


def add_result(command, *args):
    result = run_program(command, *args)
    results.append(result)
    print(
        f"{result['implementation']} | "
        f"{result['mode']} | "
        f"{result['workload']} | "
        f"threads={result['threads']} | "
        f"{result['schedule']} | "
        f"run={result['repeat']} | "
        f"{result['time_seconds']:.6f}s",
        flush=True
    )


print("STARTING CPU BENCHMARKS")
print(f"Repetitions per configuration: {REPEATS}")

# 1. Sequential mining: four difficulty levels
for difficulty in [16, 18, 20, 22]:
    for repeat in range(1, REPEATS + 1):
        add_result(
            [str(SEQUENTIAL), "mine", str(difficulty)],
            "Sequential", "mining", difficulty,
            "", 1, "none", repeat
        )

# 2. OpenMP mining: all thread and scheduling configurations
for difficulty in [16, 18, 20, 22]:
    for threads in [1, 2, 4, 8, 20]:
        for schedule in ["static", "dynamic"]:
            for repeat in range(1, REPEATS + 1):
                add_result(
                    [
                        str(OPENMP), "mine", str(difficulty),
                        str(threads), schedule
                    ],
                    "OpenMP", "mining", difficulty,
                    "", threads, schedule, repeat
                )

# 3. Sequential fixed-workload benchmarks
for exponent in [18, 20, 22, 24]:
    for repeat in range(1, REPEATS + 1):
        add_result(
            [
                str(SEQUENTIAL), "fixed", "16", str(exponent)
            ],
            "Sequential", "fixed", 16,
            f"FW-{exponent}", 1, "none", repeat
        )

# 4. OpenMP fixed-workload benchmarks
for exponent in [18, 20, 22, 24]:
    for repeat in range(1, REPEATS + 1):
        add_result(
            [
                str(OPENMP), "fixed", "16", str(exponent),
                "4", "static"
            ],
            "OpenMP", "fixed", 16,
            f"FW-{exponent}", 4, "static", repeat
        )

# Save raw measurements
results_dir = BASE / "results"
results_dir.mkdir(parents=True, exist_ok=True)

csv_path = results_dir / "benchmark.csv"

fieldnames = [
    "implementation", "mode", "difficulty", "workload",
    "threads", "schedule", "repeat", "attempts", "nonce",
    "time_seconds", "wall_time_seconds", "hashes_per_second"
]

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

# Save summary with mean and standard deviation
summary_path = results_dir / "benchmark_summary.csv"

groups = {}

for result in results:
    key = (
        result["implementation"],
        result["mode"],
        result["difficulty"],
        result["workload"],
        result["threads"],
        result["schedule"]
    )
    groups.setdefault(key, []).append(result["time_seconds"])

with open(summary_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "implementation", "mode", "difficulty", "workload",
        "threads", "schedule", "mean_seconds", "stddev_seconds"
    ])

    for key, times in groups.items():
        mean = statistics.mean(times)
        stddev = statistics.stdev(times) if len(times) > 1 else 0

        writer.writerow([
            *key,
            f"{mean:.6f}",
            f"{stddev:.6f}"
        ])

print("\n===== BENCHMARKS COMPLETED =====")
print(f"Total runs: {len(results)}")
print(f"Raw results: {csv_path}")
print(f"Summary results: {summary_path}")
