"""Use Fig. 4 control accounting, calibration, paths and seed batch for Fig. 6."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[2]
RELEASE = EXPERIMENT / "release_bundle/UCF-MAS_完整方案仿真_五组实验"
FIG4 = RELEASE / "results/final_experiment1_control_aware"
MODEL = RELEASE / "artifacts/model_release"
CALIBRATION = RELEASE / "artifacts/calibration_alpha30_control"
SEEDS = tuple(range(30000, 30006))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(RELEASE))

from experiments.burst import CASES
from experiments.common import standard_job
from experiments.scheduling import POLICIES
from ucf.config import Config
from ucf.export import write_csv, write_json
from ucf.workload import generate, tape_hash


def baseline_settings():
    with (FIG4 / "01_scheduling/summary.csv").open(newline="") as stream:
        rows = {(row["policy"], int(row["seed"])): row for row in csv.DictReader(stream) if row["case"] == "load_84"}
    assert len(rows) == 36
    controls, anchor_rows = {}, []
    for policy in POLICIES:
        for seed in SEEDS:
            folder = FIG4 / "01_scheduling/load_84" / policy / str(seed)
            config = json.loads((folder / "config.json").read_text())
            assert config == replace(Config(), **CASES[0][1]).dict()
            original = json.loads((folder / "row.json").read_text())
            summary = rows[(policy, seed)]
            assert original["policy"] == policy and original["seed"] == seed
            assert original["path"] == ("DPU" if policy.endswith("-DPU") or policy == "UCF-MAS" else "CPU")
            for metric in ("mean_latency_ms", "throughput_work_per_ms", "critical_failure", "rejected",
                           "table_updates_per_cycle", "control_timeouts", "oscillation"):
                assert float(summary[metric]) == float(original[metric])
            digest = tape_hash(generate(replace(Config(), **CASES[0][1]), seed))
            assert digest == json.loads((folder / "provenance.json").read_text())["tape_sha256"]
            assert seed not in controls or controls[seed] == digest
            controls[seed] = digest
            anchor_rows.append(dict(original, case=CASES[0][0], group="04_burst", tape_sha256=digest,
                                    archived_figure4=True))
    return anchor_rows


def verify_frozen():
    data = json.loads((FIG4 / "frozen_inputs.json").read_text())
    for name, original_digest in data.items():
        if hashlib.sha256((RELEASE / name).read_bytes()).hexdigest() != original_digest:
            raise RuntimeError(f"Fig. 4 frozen input differs: {name}")
    return data


def run(job):
    case, settings, policy, seed = job
    # Fig. 4 selects its activation accounting and DPU baselines using the group.
    result = standard_job(("01_scheduling", case, settings, policy, seed, MODEL, CALIBRATION, OUT/"runs"))
    folder = OUT/"runs/01_scheduling"/case/policy/str(seed)
    provenance = json.loads((folder / "provenance.json").read_text())
    configuration = json.loads((folder / "config.json").read_text())
    assert configuration == replace(Config(), **settings).dict()
    assert result["path"] == ("DPU" if policy.endswith("-DPU") or policy == "UCF-MAS" else "CPU")
    assert not result["capacity_violations"] and not result["unresolved"] and result["max_hops"] <= 1
    assert result["path"] == "DPU" or result["control_timeouts"] == 0
    return dict(result, group="04_burst", tape_sha256=provenance["tape_sha256"], archived_figure4=False)


def main():
    previous = verify_frozen()
    start = time.monotonic()
    rows = baseline_settings()
    print(f"Verified {len(rows)} original Fig. 4 rows and regenerated their matching request hashes.", flush=True)
    jobs = [(case, settings, policy, seed) for case, settings in CASES[1:] for policy in POLICIES for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(run, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if done % 12 == 0:
                print(f"Completed {done}/{len(jobs)} new runs ({time.monotonic() - start:.1f} s).", flush=True)
    cohorts = {}
    for row in rows:
        key = (row["case"], row["seed"])
        pair = row["tape_sha256"], row["requests"], row["critical_requests"]
        assert key not in cohorts or cohorts[key] == pair
        cohorts[key] = pair
    assert len(rows) == 216 and len(cohorts) == 36
    rows.sort(key=lambda row: (row["case"], row["policy"], row["seed"]))
    write_csv(OUT / "burst_summary.csv", rows)
    write_json(OUT / "provenance.json", {
        "figure4_verified_frozen_inputs": previous,
        "figure4_anchor": "01_scheduling/load_84",
        "seed_ids": SEEDS,
        "same_tape_for_all_methods_within_case_seed": True,
        "archived_figure4_rows_verified": 36,
        "new_simulations": len(jobs),
        "total_rows": len(rows),
        "runtime_seconds": time.monotonic() - start,
    })


if __name__ == "__main__":
    main()
