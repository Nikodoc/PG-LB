"""Summarize the figure data and paired PG-LB effects by burst and path."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics

OUT = Path(__file__).resolve().parent
KEYS = ("mean_latency_ms", "throughput_work_per_ms", "critical_failure", "oscillation",
        "migration_fraction", "table_updates_per_cycle")
LABELS = {"Local": "Local-CPU", "P2C": "P2C-CPU", "Greedy": "Greedy-CPU", "UCF-MAS": "PG-LB"}
DPU_METHODS = ("P2C-DPU", "Greedy-DPU")


def summarize(rows):
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["case"], row["policy"]][int(row["seed"])] = row
    details = {}
    for (case, method), run_by_seed in sorted(pairs.items()):
        trials = tuple(run_by_seed.values())
        detail = dict(case=case, method=LABELS.get(method, method), path=trials[0]["path"],
                      repetitions=len(trials))
        for name in KEYS:
            values = [float(trial[name]) for trial in trials]
            factor = 100 if name in ("critical_failure", "migration_fraction") else 1
            detail[f"{name}_mean"] = statistics.mean(values) * factor
            detail[f"{name}_sample_sd"] = statistics.stdev(values) * factor
        detail["control_timeouts_per_node_cycle_pct"] = (
            statistics.mean(float(trial["control_timeouts_per_cycle"]) for trial in trials) / 8 * 100
        )
        details[(case, method)] = detail
    return details


def main():
    with (OUT / "burst_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    details = summarize(rows)
    with (OUT / "method_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(details.values()))))
        writer.writeheader()
        writer.writerows(details.values())
    cases = sorted({case for case, _ in details})
    for case in cases:
        print(case)
        for method in ("UCF-MAS", *DPU_METHODS, "P2C", "Greedy", "Local"):
            row = details[(case, method)]
            print(row["method"], *(f"{row[f'{key}_mean']:.4f}" for key in KEYS),
                  f'{row["control_timeouts_per_node_cycle_pct"]:.4f}%')
        pg = details[case, "UCF-MAS"]
        for method in DPU_METHODS:
            base = details[case, method]
            print(method, "PG-LB latency %", 100 * (pg["mean_latency_ms_mean"]/base["mean_latency_ms_mean"] - 1),
                  "throughput %", 100 * (pg["throughput_work_per_ms_mean"]/base["throughput_work_per_ms_mean"] - 1),
                  "critical failure pp", pg["critical_failure_mean"]-base["critical_failure_mean"])


if __name__ == "__main__":
    main()
