"""Pair closed-loop effects by random seed and expose endpoint ambiguity."""
from collections import defaultdict
import csv
from math import sqrt
from pathlib import Path
import statistics

OUT = Path(__file__).resolve().parent
METRICS = {
    "critical_failure": 100.0,
    "critical_rejection_rate": 100.0,
    "critical_tardy_rate": 100.0,
    "throughput_work_per_ms": 1.0,
    "table_updates_per_cycle": 1.0,
    "oscillation": 1.0,
    "control_timeouts_per_cycle": 12.5,
}
# Equal-tailed critical value for six paired runs.
T5 = 2.570581835636314


def main():
    arms = defaultdict(dict)
    with (OUT / "seed_metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            arms[int(row["delay_ms"]), row["policy"]][int(row["seed"])] = row
    records = []
    for delay in (20, 140):
        full = arms[delay, "UCF-MAS"]
        for method in ("No-uncertainty", "CF-mean"):
            ablated = arms[delay, method]
            assert full.keys() == ablated.keys() and len(full) == 6
            for metric, factor in METRICS.items():
                differences = []
                for seed, reference in sorted(full.items()):
                    alternative = ablated[seed]
                    assert reference["tape_sha256"] == alternative["tape_sha256"]
                    differences.append(factor * (float(reference[metric]) - float(alternative[metric])))
                delta = statistics.mean(differences)
                halfwidth = T5 * statistics.stdev(differences) / sqrt(len(differences))
                records.append(dict(
                    delay_ms=delay,
                    compared_method=method,
                    metric=metric,
                    full_minus_compared=delta,
                    paired_t95_low=delta-halfwidth,
                    paired_t95_high=delta+halfwidth,
                    seeds_positive=sum(v > 0 for v in differences),
                    seeds_equal=sum(v == 0 for v in differences),
                    seeds_negative=sum(v < 0 for v in differences),
                ))
    with (OUT / "paired_effects.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
