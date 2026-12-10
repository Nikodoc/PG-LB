"""Publish the centralized-versus-distributed PG-LB architecture experiment."""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
})


COLORS = {
    "Local": "#858585",
    "Distributed-PG-LB": "#4C86B8",
    "Central-Fresh": "#3A9D6F",
    "Central-Budgeted": "#D65F59",
}
MARKERS = {
    "Local": "s",
    "Distributed-PG-LB": "o",
    "Central-Fresh": "^",
    "Central-Budgeted": "D",
}
LABELS = {
    "Local": "Local",
    "Distributed-PG-LB": "Distributed PG-LB",
    "Central-Fresh": "Central PG-LB (fresh state)",
    "Central-Budgeted": "Central PG-LB (1-ms budget)",
}
POLICY_ORDER = list(LABELS)
PLOT_POLICY_ORDER = ["Distributed-PG-LB", "Central-Fresh", "Central-Budgeted"]


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def case_value(case):
    return int(case.rsplit("_", 1)[1])


def values(rows, case, policy, key, multiplier=1.):
    return np.array([
        number(row[key]) * multiplier
        for row in rows if row["case"] == case and row["policy"] == policy
    ], dtype=float)


def summary(data):
    if not np.isfinite(data).any():
        return "--"
    return f"{np.nanmean(data):.3f} +/- {np.nanstd(data, ddof=1):.3f}"


def line_plot(rows, cases, output, key, ylabel, suffix, multiplier=1.):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    x = np.array([case_value(case) for case in cases])
    for policy in PLOT_POLICY_ORDER:
        means = [np.nanmean(values(rows, case, policy, key, multiplier)) for case in cases]
        ax.plot(
            x, means, color=COLORS[policy], marker=MARKERS[policy],
            linewidth=1.9, markersize=6.2, markeredgewidth=.7,
            label=LABELS[policy], zorder=4,
        )
    ax.set_xlabel("Number of nodes")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", linewidth=.65, color="#C8C8C8", alpha=.8)
    ax.legend(loc="best", frameon=True, framealpha=.96, edgecolor="#C8C8C8")
    fig.tight_layout(pad=.8)
    fig.savefig(output / f"06_architecture_{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def relative_performance_plot(rows, cases, output):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    x = np.array([case_value(case) for case in cases])
    definitions = [
        ("Latency attainment", "#4C86B8", "o"),
        ("Throughput attainment", "#3A9D6F", "^"),
        ("Reliability attainment", "#D65F59", "D"),
    ]
    plotted = {name: [] for name, _, _ in definitions}
    relative_rows = []
    for case in cases:
        by_seed = {}
        for row in rows:
            if row["case"] == case:
                by_seed.setdefault(int(row["seed"]), {})[row["policy"]] = row
        seed_values = {name: [] for name in plotted}
        for seed, group in by_seed.items():
            if not all(name in group for name in ("Distributed-PG-LB", "Central-Fresh")):
                continue
            distributed = group["Distributed-PG-LB"]
            central = group["Central-Fresh"]
            latency = 100 * number(central["mean_latency_ms"]) / number(distributed["mean_latency_ms"])
            throughput = 100 * number(distributed["throughput_work_per_ms"]) / number(central["throughput_work_per_ms"])
            reliability = 100 * (1 - number(distributed["critical_failure"])) / (1 - number(central["critical_failure"]))
            for name, value in (
                ("Latency attainment", latency),
                ("Throughput attainment", throughput),
                ("Reliability attainment", reliability),
            ):
                seed_values[name].append(value)
            relative_rows.append([
                case, seed, latency, throughput, reliability,
            ])
        for name in plotted:
            plotted[name].append(float(np.mean(seed_values[name])))

    for name, color, marker in definitions:
        ax.plot(
            x, plotted[name], color=color, marker=marker,
            linewidth=1.9, markersize=6.2, markeredgewidth=.7,
            label=name, zorder=4,
        )
    ax.axhline(100, color="#555555", linestyle=":", linewidth=1.2,
               label="Fresh-central reference")
    ax.set_xlabel("Number of nodes")
    ax.set_ylabel("Distributed / fresh-central performance (%)")
    ax.set_xticks(x)
    ax.grid(True, linestyle="--", linewidth=.65, color="#C8C8C8", alpha=.8)
    ax.legend(loc="best", frameon=True, framealpha=.96, edgecolor="#C8C8C8")
    fig.tight_layout(pad=.8)
    fig.savefig(output / "06_architecture_relative_performance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (output / "06_architecture_relative_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "Scenario", "Seed", "Latency attainment (%)",
            "Throughput attainment (%)", "Reliability attainment (%)",
        ])
        writer.writerows(relative_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_root")
    parser.add_argument("publication_dir")
    args = parser.parse_args()
    root = Path(args.result_root)
    output = Path(args.publication_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((root / "06_architecture" / "summary.csv").open()))
    cases = sorted({row["case"] for row in rows}, key=case_value)

    metrics = [
        ("mean_latency_ms", "Mean E2E latency (ms)", "mean_latency", 1.),
        ("throughput_work_per_ms", "Throughput (work/ms)", "throughput", 1.),
        ("critical_failure", "Critical failure rate (%)", "critical_failure", 100.),
        ("control_latency_ms", "Control latency (ms)", "control_latency", 1.),
        ("max_control_messages_per_node", "Max messages handled by one endpoint / cycle",
         "control_messages", 1.),
    ]
    for key, ylabel, suffix, multiplier in metrics:
        line_plot(rows, cases, output, key, ylabel, suffix, multiplier)
    relative_performance_plot(rows, cases, output)

    headers = [
        "Scenario", "Method", "Mean E2E (ms)", "T work/ms",
        "Critical failure (%)", "Objective cost", "Control latency (ms)",
        "Max messages/endpoint/cycle", "Timeouts",
    ]
    table = []
    for case in cases:
        for policy in POLICY_ORDER:
            table.append([
                case, LABELS[policy],
                summary(values(rows, case, policy, "mean_latency_ms")),
                summary(values(rows, case, policy, "throughput_work_per_ms")),
                summary(values(rows, case, policy, "critical_failure", 100.)),
                summary(values(rows, case, policy, "cost")),
                summary(values(rows, case, policy, "control_latency_ms")),
                summary(values(rows, case, policy, "max_control_messages_per_node")),
                summary(values(rows, case, policy, "control_timeouts")),
            ])
    with (output / "06_architecture_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(table)
    print("publication: 2 architecture CSV tables and 6 standalone PNG figures", flush=True)


if __name__ == "__main__":
    main()
