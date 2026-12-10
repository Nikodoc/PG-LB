"""Check ±20% perturbations around the Figure 5 nominal path times."""
import hashlib
import json
import os
import platform
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

OUTPUT = Path(__file__).resolve().parent
EXPERIMENT = OUTPUT.parents[2]
sys.path.insert(0, str(EXPERIMENT))

import numpy as np

from experiments.dpu import matched_job
from ucf.export import write_csv, write_json

SEEDS = tuple(range(28000, 28006))
CASES = {
    "reference": {"load": 0.88},
    "path_80pct": {
        "load": 0.88,
        "cpu_front": 0.256,
        "cpu_delivery": 0.064,
        "dpu_front": 0.012,
        "dpu_delivery": 0.0144,
    },
    "path_120pct": {
        "load": 0.88,
        "cpu_front": 0.384,
        "cpu_delivery": 0.096,
        "dpu_front": 0.018,
        "dpu_delivery": 0.0216,
    },
}
KEYS = (
    "mean_latency_ms",
    "critical_failure",
    "throughput_work_per_ms",
    "mean_front_ms",
    "host_front_work",
)


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    model = EXPERIMENT / "artifacts/model_release"
    calibration = EXPERIMENT / "artifacts/calibration_narrow"
    inputs = sorted(
        list((EXPERIMENT / "ucf").glob("*.py"))
        + list((EXPERIMENT / "experiments").glob("*.py"))
        + [path for path in model.iterdir() if path.suffix in (".json", ".npz")]
        + [path for path in calibration.iterdir() if path.suffix == ".json"]
    )
    frozen = {str(path.relative_to(EXPERIMENT)): source_hash(path) for path in inputs}
    frozen[Path(__file__).name] = source_hash(Path(__file__))
    manifest = OUTPUT / "path_sensitivity_manifest.json"
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        assert prior["hashes"] == frozen and prior["cases"] == CASES and prior["seeds"] == list(SEEDS)
    write_json(
        manifest,
        dict(
            cases=CASES,
            seeds=SEEDS,
            hashes=frozen,
            duration_ms=1600,
            warmup_ms=320,
            environment=dict(
                machine=platform.machine(),
                platform=platform.platform(),
                python=platform.python_version(),
                numpy=np.__version__,
            ),
        ),
    )
    jobs = [
        (name, overrides, seed, str(model), str(calibration), str(OUTPUT))
        for name, overrides in CASES.items()
        for seed in SEEDS
    ]
    raw = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(matched_job, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            rows = future.result()
            raw.extend(rows)
            print(f"{index}/{len(jobs)} {rows[0]['case']} {rows[0]['seed']}", flush=True)

    for seed in SEEDS:
        original = EXPERIMENT / "results/final_delivery/02_cpu_dpu/load_88" / str(seed)
        expected_tape = json.loads((original / "DPU/provenance.json").read_text())["tape_sha256"]
        for name in CASES:
            direction = OUTPUT / "02_cpu_dpu" / name / str(seed)
            for path in ("CPU", "DPU"):
                record = json.loads((direction / path / "provenance.json").read_text())
                assert record["tape_sha256"] == expected_tape
                if name == "reference":
                    observed = json.loads((direction / path / "metrics.json").read_text())
                    expected = json.loads((original / path / "metrics.json").read_text())
                    for key in KEYS + ("critical_requests", "rejected", "cohort_completed"):
                        assert observed[key] == expected[key], (seed, path, key, observed[key], expected[key])

    assert len(raw) == len(jobs) * 2
    assert all(row["capacity_violations"] == 0 and row["max_hops"] <= 1 and row["unresolved"] == 0 for row in raw)
    write_csv(OUTPUT / "path_sensitivity_per_seed.csv", sorted(raw, key=lambda r: (r["case"], r["path"], r["seed"])))
    summary = []
    for name in CASES:
        per_case = [row for row in raw if row["case"] == name]
        group = {}
        for path in ("CPU", "DPU"):
            group[path] = {row["seed"]: row for row in per_case if row["path"] == path}
        for path in ("CPU", "DPU", "CPU minus DPU"):
            metrics = {}
            for key in KEYS:
                values = (
                    [group[path][seed][key] for seed in SEEDS]
                    if path in group
                    else [group["CPU"][seed][key] - group["DPU"][seed][key] for seed in SEEDS]
                )
                metrics[f"{key}_mean"] = statistics.mean(values)
                metrics[f"{key}_sd"] = statistics.stdev(values)
            summary.append(dict(case=name, path=path, n=len(SEEDS), **metrics))
    write_csv(OUTPUT / "path_sensitivity_summary.csv", summary)
    print("Verified exact reference reproduction, identical exogenous request hashes, and run invariants.", flush=True)


if __name__ == "__main__":
    main()
