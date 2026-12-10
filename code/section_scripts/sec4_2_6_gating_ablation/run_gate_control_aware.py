"""Paired gate ablation under the frozen Fig. 4/6 release control model."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[2]
RELEASE = EXPERIMENT / "release_bundle/UCF-MAS_完整方案仿真_五组实验"
FIG4 = RELEASE / "results/final_experiment1_control_aware"
FIG6 = OUT.parent / "burst_control_aware/runs/01_scheduling/burst_1.75/UCF-MAS"
MODEL = RELEASE / "artifacts/model_release"
CALIBRATION = RELEASE / "artifacts/calibration_alpha30_control"
METHODS = ("UCF-MAS", "No-uncertainty", "CF-mean")
SEEDS = tuple(range(30000, 30006))
DELAYS = (20, 140)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(RELEASE))

from experiments.burst import CASES
from experiments.common import standard_job
from ucf.config import Config
from ucf.export import write_csv, write_json
from ucf.workload import generate, tape_hash

METRICS = (
    "mean_latency_ms", "throughput_work_per_ms", "critical_failure",
    "critical_rejection_rate", "critical_tardy_rate", "critical_rejected",
    "critical_tardy", "critical_requests", "requests", "rejected", "oscillation",
    "migration_fraction", "table_updates_per_cycle", "proposed_updates",
    "control_timeouts_per_cycle", "mean_control_ms", "max_control_ms",
)


def frozen_inputs():
    data = json.loads((FIG4 / "frozen_inputs.json").read_text())
    for name, original_digest in data.items():
        if hashlib.sha256((RELEASE / name).read_bytes()).hexdigest() != original_digest:
            raise RuntimeError(f"Fig. 4 frozen input differs: {name}")
    return data


def run(job):
    delay, name, seed, overrides, expected_hash = job
    case = f"delay_{delay}"
    anchor = delay == 20 and name == "UCF-MAS"
    if anchor:
        folder = FIG6 / str(seed)
        row = json.loads((folder / "row.json").read_text())
    else:
        label = name if name == "UCF-MAS" else f"{name}-DPU"
        result = standard_job(("01_scheduling", case, overrides, label, seed, MODEL, CALIBRATION, OUT / "runs"))
        folder = OUT / "runs/01_scheduling" / case / label / str(seed)
        assert result["policy"] == label
        row = dict(result, policy=name)
    config = json.loads((folder / "config.json").read_text())
    assert config == replace(Config(), **overrides).dict(), folder
    assert row["path"] == "DPU" and row["policy"] == name and row["seed"] == seed, folder
    assert not row["capacity_violations"] and not row["unresolved"] and row["max_hops"] <= 1, folder
    digest = json.loads((folder / "provenance.json").read_text())["tape_sha256"]
    assert digest == expected_hash, folder
    arrivals = failures = rejected = early = 0
    with (folder / "requests.csv").open(newline="") as stream:
        for request in csv.DictReader(stream):
            if request["bucket"] != "0":
                continue
            arrivals += 1
            failed = request["failed"] == "True"
            denied = request["rejected"] == "True"
            failures += failed
            rejected += denied
            early += denied and not failed
    assert not early and arrivals == row["critical_requests"], folder
    assert failures / arrivals == row["critical_failure"], folder
    tardy = failures - rejected
    row = dict(row, case=case, critical_rejected=rejected, critical_tardy=tardy,
               critical_rejection_rate=rejected / arrivals, critical_tardy_rate=tardy / arrivals)
    return dict(delay_ms=delay, policy=name, seed=seed, path=row["path"], tape_sha256=digest,
                reused_figure6=anchor, **{m: row[m] for m in METRICS})


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["delay_ms"], row["policy"]].append(row)
    summaries = []
    for (delay, method), observations in sorted(grouped.items()):
        assert len(observations) == len(SEEDS)
        record = dict(delay_ms=delay, policy=method, repetitions=len(SEEDS))
        for metric in METRICS:
            samples = [r[metric] for r in observations]
            record[metric] = statistics.mean(samples)
            record[metric + "_sd"] = statistics.stdev(samples)
        summaries.append(record)
    return summaries


def main():
    frozen = frozen_inputs()
    t0 = time.monotonic()
    latest = CASES[-1][1]
    hashes = {seed: tape_hash(generate(replace(Config(), **latest), seed)) for seed in SEEDS}
    anchor = [run((20, "UCF-MAS", seed, dict(latest, summary_delay=20), hashes[seed])) for seed in SEEDS]
    rows = anchor.copy()
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {
            executor.submit(run, (delay, method, seed, dict(latest, summary_delay=delay), hashes[seed])): delay
            for delay in DELAYS for method in METHODS for seed in SEEDS if not (delay == 20 and method == "UCF-MAS")
        }
        for n, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if n % 6 == 0:
                print(f"Finished {n}/{len(futures)} new runs ({time.monotonic() - t0:.1f} s)", flush=True)
            rows20 = [row for row in rows if row["delay_ms"] == 20]
            if len(rows20) == 18 and not (OUT/"summary_delay20.csv").exists():
                write_csv(OUT/"summary_delay20.csv", summarize(rows20))
                print("20 ms complete", flush=True)
    assert len(rows) == len(METHODS) * len(SEEDS) * len(DELAYS)
    rows.sort(key=lambda row: (row["delay_ms"], row["policy"], row["seed"]))
    write_csv(OUT/"seed_metrics.csv", rows)
    write_csv(OUT/"summary.csv", summarize(rows))
    write_json(OUT/"provenance.json", dict(
        verified_figure4_frozen_inputs=frozen,
        figure6_full_anchor_runs=len(anchor), new_runs=len(rows)-len(anchor),
        common_request_hashes_by_seed=hashes, delay_ms=DELAYS, seed_ids=SEEDS,
        model_code_modes={"UCF-MAS":"full","No-uncertainty":"no_uncertainty","CF-mean":"mean (gate maps to no_gate)"},
        base_configuration=replace(Config(), **latest).dict(),
        elapsed_seconds=time.monotonic()-t0,
    ))


if __name__ == "__main__":
    main()
