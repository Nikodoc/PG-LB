"""Audit and summarize the predeclared external-baseline study."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

LABELS = ("PG-LB", "Morpheus-adapted", "QEdgeProxy-adapted")
METRICS = ("mean_latency_ms", "throughput_work_per_ms", "critical_failure",
           "table_updates_per_cycle", "oscillation", "rejected")


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    design = read(out / "design.json")
    assert tuple(design["labels"]) == LABELS
    assert len(design["cases"]) == 8
    assert tuple(design["test_seeds"]) == tuple(range(30000, 30006))
    rows = []
    rng = np.random.default_rng(20261126)
    checks = []
    control_rows_checked = 0
    for case, config in design["cases"]:
        for seed in design["test_seeds"]:
            folders = {label: out / "runs" / case / label / str(seed) for label in LABELS}
            run = {label: read(folder / "row.json") for label, folder in folders.items()}
            provenance = {label: read(folder / "provenance.json") for label, folder in folders.items()}
            configs = {label: read(folder / "config.json") for label, folder in folders.items()}
            assert all(configs[label] == config for label in LABELS)
            assert len({provenance[label]["tape_sha256"] for label in LABELS}) == 1
            assert all(run[label]["path"] == "DPU" and run[label]["seed"] == seed for label in LABELS)
            assert all(run[label]["capacity_violations"] == 0 and run[label]["unresolved"] == 0
                       and run[label]["max_hops"] <= 1 for label in LABELS)
            for label in LABELS[1:]:
                with (folders[label] / "control_timing.csv").open() as file:
                    timing = {(int(r["epoch"]), int(r["source"])): r for r in csv.DictReader(file)}
                with (folders[label] / "table_update_timing.csv").open() as file:
                    for record in csv.DictReader(file):
                        key = (int(record["epoch"]), int(record["source"]))
                        if key not in timing:
                            continue  # common Greedy warmup has no external timing row
                        changed = timing[key]["changed"] == "True"
                        expected = float(timing[key]["virtual_ms"]) - (.2 if changed else 0.)
                        assert abs(float(record["decision_ms"]) - expected) < 1e-9
                        proposed = int(record["proposed_updates"])
                        total = expected + (.2 if proposed else 0.) + .36 * proposed
                        assert abs(float(record["control_ms"]) - total) < 1e-9
                        assert (record["timeout"] == "True") == (total > 1. + 1e-12)
                        control_rows_checked += 1
            checks.append((case, seed, provenance["PG-LB"]["tape_sha256"]))
        for label in LABELS[1:]:
            by_label = {name: [read(out / "runs" / case / name / str(seed) / "row.json")
                               for seed in design["test_seeds"]] for name in ("PG-LB", label)}
            row = dict(case=case, comparison=f"{label} minus PG-LB", n=6)
            for metric in METRICS:
                delta = np.array([a[metric] - b[metric] for a, b in zip(by_label[label], by_label["PG-LB"])])
                sampled = delta[rng.integers(0, 6, size=(20000, 6))].mean(axis=1)
                row[metric + "_difference"] = float(delta.mean())
                row[metric + "_ci95_low"] = float(np.quantile(sampled, .025))
                row[metric + "_ci95_high"] = float(np.quantile(sampled, .975))
            rows.append(row)
    with (out / "paired_differences.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = dict(checked_runs=len(checks) * len(LABELS), paired_groups=len(rows),
                  same_config_and_tape=True, all_dpu=True, no_capacity_violations=True,
                  no_unresolved_critical=True, max_hops=1,
                  external_control_rows_checked=control_rows_checked,
                  analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "comparison_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
