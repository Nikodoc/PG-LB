"""Recompute modeled activation demand on the archived figure 4 proposals."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
EXPERIMENT = OUTPUT.parents[2]
SOURCE = (
    EXPERIMENT
    / "release_bundle/UCF-MAS_完整方案仿真_五组实验/results"
    / "final_experiment1_control_aware/01_scheduling/load_88"
)
POLICIES = ("UCF-MAS", "P2C-DPU", "Greedy-DPU")
PROGRAMMING_MS = (0.0, 0.16, 0.32, 0.48)
EXCHANGE_MS = 0.20
TRANSFER_MS = 96 / 2400
BUDGET_MS = 1.0


def quantile(values, level):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * level) - 1]


def main():
    summaries = []
    for policy in POLICIES:
        sources = sorted((SOURCE / policy).glob("*/table_update_timing.csv"))
        assert [int(source.parent.name) for source in sources] == list(range(30000, 30006))
        rows = []
        for source in sources:
            with source.open(newline="") as handle:
                rows.extend((source.parent.name, row) for row in csv.DictReader(handle))
        assert len(rows) == 6 * 24 * 8
        for programming_ms in PROGRAMMING_MS:
            by_cycle = defaultdict(list)
            all_nodes = []
            changed_nodes = []
            for seed, row in rows:
                changed = int(row["proposed_updates"])
                ms = float(row["decision_ms"]) + bool(changed) * EXCHANGE_MS + changed * (programming_ms + TRANSFER_MS)
                if programming_ms == 0.32:
                    assert math.isclose(ms, float(row["control_ms"]), abs_tol=1e-12)
                    assert (ms > BUDGET_MS + 1e-12) == (row["timeout"] == "True")
                all_nodes.append(ms)
                if changed:
                    changed_nodes.append(ms)
                by_cycle[seed, row["epoch"]].append(ms)
            assert len(by_cycle) == 6 * 24 and all(len(values) == 8 for values in by_cycle.values())
            samples = (
                ("all_node_cycles", all_nodes),
                ("proposing_node_cycles", changed_nodes),
                ("slowest_node_per_cycle", [max(values) for values in by_cycle.values()]),
            )
            for scope, values in samples:
                timeouts = sum(ms > BUDGET_MS + 1e-12 for ms in values)
                summaries.append(
                    dict(
                        policy=policy,
                        programming_ms=programming_ms,
                        scope=scope,
                        n=len(values),
                        mean_ms=statistics.mean(values),
                        p95_ms=quantile(values, 0.95),
                        p99_ms=quantile(values, 0.99),
                        max_ms=max(values),
                        above_budget_n=timeouts,
                        above_budget_pct=100 * timeouts / len(values),
                    )
                )
    with (OUTPUT / "programming_static_replay.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
