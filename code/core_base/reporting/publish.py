"""Publish five CSV tables and standalone English PNG plots.

Each chart contains one metric on one set of axes. Curves show seed means
without error bars; the CSV retains mean and sample SD for three-line tables.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/final_delivery")
OUT = ROOT / "publication"
OUT.mkdir(exist_ok=True, parents=True)
for old in OUT.iterdir():
    if old.is_file():
        old.unlink()

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.labelpad": 6,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "legend.fontsize": 10.5,
    "figure.figsize": (6.5, 4.6),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

GROUPS = [
    ("01_scheduling", "Scheduling Performance"),
    ("02_cpu_dpu", "Matched CPU/DPU Execution"),
    ("03_scale", "Cluster-Size Robustness"),
    ("04_burst", "Burst-Load Robustness"),
    ("05_uncertainty", "Uncertainty Gating"),
]
COLORS = {
    "Local": "#858585", "P2C": "#D65F59", "Greedy": "#E69F00",
    "UCF-MAS": "#4C86B8", "CPU": "#C66A27", "DPU": "#3A9D6F",
    "full": "#4C86B8", "no_uncertainty": "#E69F00", "no_gate": "#D65F59",
}
MARKERS = {
    "Local": "s", "P2C": "^", "Greedy": "*", "UCF-MAS": "o",
    "full": "o", "no_uncertainty": "^", "no_gate": "s",
}


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def values(rows, key):
    return np.array([num(row.get(key, "")) for row in rows], dtype=float)


def formatted(rows, key, multiplier=1.0):
    data = values(rows, key) * multiplier
    if np.isinf(data).any():
        return "Inf"
    if not np.isfinite(data).any():
        return "--"
    return f"{np.nanmean(data):.3f} +/- {np.nanstd(data, ddof=1):.3f}"


def case_value(case):
    return float(case.rsplit("_", 1)[1])


def display_name(group, method, sample):
    if group in ("01_scheduling", "03_scale", "04_burst"):
        return f"{method} ({sample['path']})"
    return {
        "full": "Full gate",
        "no_uncertainty": "No uncertainty",
        "no_gate": "No gate",
    }.get(method, method)


def publish_plot(group, title, rows, cases, policies, metric):
    key, ylabel, multiplier, suffix = metric
    fig, ax = plt.subplots()
    x = np.array([case_value(case) for case in cases])
    grouped_bars = len(policies) == 2
    width = (float(np.min(np.diff(x))) * .34) if grouped_bars and len(x) > 1 else .34
    for index, method in enumerate(policies):
        sample = next(row for row in rows if row["policy"] == method)
        means = []
        for case in cases:
            subset = [row for row in rows if row["case"] == case and row["policy"] == method]
            means.append(float(np.nanmean(values(subset, key) * multiplier)))
        label = display_name(group, method, sample)
        if grouped_bars:
            offset = (index - (len(policies) - 1) / 2) * width
            ax.bar(
                x + offset, means, width=width, color=COLORS.get(method),
                edgecolor="none", alpha=0.95, label=label, zorder=3,
            )
        else:
            ax.plot(
                x, means, marker=MARKERS.get(method, "D"), linewidth=1.9,
                markersize=6.2, markeredgewidth=0.7,
                markeredgecolor=COLORS.get(method), markerfacecolor=COLORS.get(method),
                color=COLORS.get(method), label=label, zorder=4,
            )
    ax.set_xlabel({
        "01_scheduling": "Offered load (%)",
        "02_cpu_dpu": "Offered load (%)",
        "03_scale": "Number of nodes",
        "04_burst": "Burst multiplier",
        "05_uncertainty": "Neighbor-summary delay (ms)",
    }[group])
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    if grouped_bars:
        ax.grid(False)
    else:
        ax.grid(
            True, which="major", axis="both", linestyle="--", linewidth=0.65,
            color="#C8C8C8", alpha=0.8,
        )
    ax.legend(
        loc="best", frameon=True, fancybox=True, framealpha=0.96,
        facecolor="white", edgecolor="#C8C8C8", borderpad=0.45,
        labelspacing=0.35, handlelength=2.2,
    )
    ax.margins(x=0.035)
    fig.tight_layout(pad=0.8)
    fig.savefig(OUT / f"{group}_{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


effects = []
for group, title in GROUPS:
    rows = list(csv.DictReader((ROOT / group / "summary.csv").open()))
    cases = sorted({row["case"] for row in rows}, key=case_value)
    policies = list(dict.fromkeys(row["policy"] for row in rows))
    if group == "05_uncertainty":
        metrics = [
            ("harmful_rate_all", "Harmful candidates (%)", 100.0, "harmful_candidates"),
            ("eligible", "Eligible alternatives", 1.0, "eligible_alternatives"),
            ("net_gain", "Sum of audited gains", 1.0, "audited_gain"),
        ]
        headers = ["Scenario", "Method", "Eligible", "Harmful / all (%)", "Missed beneficial", "Net gain"]
    else:
        metrics = [
            ("mean_latency_ms", "Mean E2E latency (ms)", 1.0, "mean_latency"),
            ("throughput_work_per_ms", "Throughput (work/ms)", 1.0, "throughput"),
            ("critical_failure", "Critical failure rate (%)", 100.0, "critical_failure"),
        ]
        headers = ["Scenario", "Method", "Mean E2E (ms)", "T work/ms", "Critical failure (%)", "L P99 (ms)"]

    table = []
    for case in cases:
        for method in policies:
            subset = [row for row in rows if row["case"] == case and row["policy"] == method]
            if not subset:
                continue
            label = display_name(group, method, subset[0])
            if group == "05_uncertainty":
                data = [
                    formatted(subset, "eligible"),
                    formatted(subset, "harmful_rate_all", 100.0),
                    formatted(subset, "missed_beneficial"),
                    formatted(subset, "net_gain"),
                ]
            else:
                data = [
                    formatted(subset, "mean_latency_ms"),
                    formatted(subset, "throughput_work_per_ms"),
                    formatted(subset, "critical_failure", 100.0),
                    formatted(subset, "critical_p99_ms"),
                ]
            table.append([case, label, *data])
    with (OUT / f"{group}_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(table)

    for metric in metrics:
        publish_plot(group, title, rows, cases, policies, metric)

    if group in ("01_scheduling", "03_scale", "04_burst"):
        for case in cases:
            for baseline in policies:
                if baseline == "UCF-MAS":
                    continue
                for metric, sign in (("mean_latency_ms", 1), ("throughput_work_per_ms", -1), ("critical_failure", 1)):
                    base = {row["seed"]: num(row[metric]) for row in rows if row["case"] == case and row["policy"] == baseline}
                    target = {row["seed"]: num(row[metric]) for row in rows if row["case"] == case and row["policy"] == "UCF-MAS"}
                    seeds = sorted(set(base) & set(target))
                    paired = np.array([(base[seed] - target[seed]) * sign for seed in seeds])
                    rng = np.random.default_rng(29000)
                    bootstrap = paired[rng.integers(0, len(paired), (4000, len(paired)))].mean(1)
                    effects.append({
                        "group": group, "case": case, "baseline": baseline, "metric": metric,
                        "improvement": float(paired.mean()), "ci_low": float(np.quantile(bootstrap, .025)),
                        "ci_high": float(np.quantile(bootstrap, .975)), "n": len(seeds),
                    })

(ROOT / "paired_effects.json").write_text(json.dumps(effects, indent=2))
print("publication: 5 CSV tables and 15 standalone PNG figures", flush=True)
