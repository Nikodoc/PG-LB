"""Reproduce the original Fig. 6 setup with two additional DPU baselines."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

OUTPUT = Path(__file__).resolve().parent
EXPERIMENT = OUTPUT.parents[2]
ORIGINAL = EXPERIMENT / "results/final_delivery"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(EXPERIMENT))

from experiments import burst
from experiments.common import CommonWarmup, policy, save_run
from ucf.config import Config
from ucf.engine import Simulator
from ucf.export import write_csv, write_json
from ucf.workload import generate, tape_hash


def verify_frozen_inputs():
    frozen = json.loads((ORIGINAL / "frozen_inputs.json").read_text())
    verified = {}
    for name in sorted(frozen):
        if name.startswith(("ucf/", "artifacts/model_release/", "artifacts/calibration_narrow/")) or name in (
            "experiments/common.py", "experiments/burst.py",
        ):
            digest = hashlib.sha256((EXPERIMENT / name).read_bytes()).hexdigest()
            if digest != frozen[name]:
                raise ValueError(f"Frozen input changed: {name}")
            verified[name] = digest
    return verified


def run(job):
    case, overrides, baseline, seed = job
    config = replace(Config(), **overrides)
    tape = generate(config, seed)
    digest = tape_hash(tape)
    for original_policy in burst.POLICIES:
        folder = ORIGINAL / "04_burst" / case / original_policy / str(seed)
        provenance = json.loads((folder / "provenance.json").read_text())
        original_config = json.loads((folder / "config.json").read_text())
        if provenance["tape_sha256"] != digest or original_config != config.dict():
            raise ValueError(f"Original experiment differs: {folder}")
    label = f"{baseline}-DPU"
    folder = OUTPUT / "runs" / case / label / str(seed)
    scheduler = CommonWarmup(
        policy(baseline, EXPERIMENT / "artifacts/model_release", EXPERIMENT / "artifacts/calibration_narrow")
    )
    simulation = Simulator(config, tape, seed, path="DPU").run(scheduler)
    row = save_run(simulation, scheduler, folder, dict(group="04_burst", case=case, policy=label))
    if row["path"] != "DPU" or row["capacity_violations"] or row["max_hops"] > 1 or row["unresolved"]:
        raise ValueError(f"Failed run checks: {folder}")
    write_json(folder / "row.json", row)
    return row


def main():
    verified = verify_frozen_inputs()
    seeds = range(28000, 28006)
    jobs = [
        (case, overrides, name, seed)
        for case, overrides in burst.CASES
        for name in ("P2C", "Greedy")
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(run, jobs))
    write_csv(OUTPUT / "dpu_baselines_summary.csv", rows)
    with (ORIGINAL / "04_burst" / "summary.csv").open(newline="") as stream:
        original_rows = list(csv.DictReader(stream))
    combined = sorted(original_rows + rows, key=lambda row: (row["case"], row["policy"], int(row["seed"])))
    write_csv(OUTPUT / "burst_summary.csv", combined)
    write_json(
        OUTPUT / "provenance.json",
        dict(
            added_runs=len(rows),
            original_runs=len(original_rows),
            seeds=list(seeds),
            original_frozen_inputs_verified=verified,
            tape_and_settings_verified_for_all_runs=True,
            budget_model="The original fixed 1 ms boundary offset applies to all six methods. This burst experiment has no per-entry programming model or per-method installation timeout.",
        ),
    )
    print(f"Verified and wrote {len(rows)} additional runs and {len(combined)} combined rows.", flush=True)


if __name__ == "__main__":
    main()
