"""Fill the Fig. 6 and Table 7 gaps and export section-aligned paper data."""

import csv
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from external_baselines import (
    CAL_ALPHA30, FROZEN, MODEL, ROOT, SEEDS, Config, generate, np, read_json,
    run_job, tape_hash, write_csv, write_json,
)
from experiments.burst import CASES as BURST_CASES
from experiments.scheduling import CASES as LOAD_CASES

RESULTS = ROOT / "results"
OUT = RESULTS / "revision_external_sections_20261126"
PREVIOUS = RESULTS / "revision_external_control_fixed_20261126"
FIG4 = FROZEN / "01_scheduling"
FIG6 = RESULTS / "revision_reviewer1_20261117/burst_control_aware/runs/01_scheduling"
TABLE7 = RESULTS / "revision_reviewer1_20261117/parameter_selection/runs/01_scheduling"
MECHANISM = RESULTS / "revision_reviewer3_20261118/mechanism/metrics_by_seed.csv"
FRONT_PATH = RESULTS / "revision_reviewer1_20261117/timing_near_default/path_sensitivity_summary.csv"
EXTERNAL = ("Morpheus-adapted", "QEdgeProxy-adapted")
DPU = ("UCF-MAS", "P2C-DPU", "Greedy-DPU")
ORIGINAL = (*DPU, "Local", "P2C", "Greedy")
INTERNAL = ("Greedy-hysteresis-DPU", "CF-one-step-DPU", "CF-mean-DPU")
PROGRAM = {0.28: "program_028ms", 0.32: "load_88", 0.36: "program_036ms"}
METRICS = (
    "mean_latency_ms", "throughput_work_per_ms", "critical_failure_pct",
    "table_updates_per_cycle", "migration_pct", "oscillation", "mean_control_ms",
    "control_p95_ms", "control_p99_ms", "timeout_pct", "proposed_updates_per_cycle",
    "critical_rejected_pct", "critical_late_pct",
)


def stock_folder(section, case, label, seed):
    if section in ("4.2.1", "4.2.2"):
        return FIG4 / case / label / str(seed)
    if section == "4.2.5":
        if case == "burst_1.00":
            return FIG4 / "load_84" / label / str(seed)
        return FIG6 / case / label / str(seed)
    base = FIG4 if case == "load_88" else TABLE7
    return base / case / label / str(seed)


def external_folder(case, label, seed):
    aliases = {"burst_1.00": "load_84"}
    old = PREVIOUS / "runs" / aliases.get(case, case) / label / str(seed)
    if case.startswith("load_") or case in ("burst_1.00", "burst_1.75"):
        return old
    return OUT / "runs" / case / label / str(seed)


def tables():
    loads = {name: replace(Config(), **knobs) for name, knobs in LOAD_CASES}
    bursts = {name: replace(Config(), **knobs) for name, knobs in BURST_CASES}
    program = {name: replace(loads["load_88"], table_entry_program_ms=ms)
               for ms, name in PROGRAM.items()}
    return (
        ("4.2.1", "4.2.1_图4_整体性能", loads, (*ORIGINAL, *EXTERNAL)),
        ("4.2.2", "4.2.2_表2_预测与门控", loads, (*DPU, *INTERNAL, *EXTERNAL)),
        ("4.2.5", "4.2.5_图6_突发负载", bursts, (*ORIGINAL, *EXTERNAL)),
        ("4.2.7", "4.2.7_表7_编程时延", program, (*DPU, *EXTERNAL)),
    )


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def normalize(label):
    return {"UCF-MAS": "PG-LB", "Local": "Local-CPU", "P2C": "P2C-CPU",
            "Greedy": "Greedy-CPU"}.get(label, label)


def get_row(section, case, cfg, label, seed, expected_hash, internal):
    if label in INTERNAL:
        archived = internal[case, label, seed]
        assert archived["tape_sha256"] == expected_hash
        return dict(
            mean_latency_ms=float(archived["mean_latency_ms"]),
            throughput_work_per_ms=float(archived["throughput_work_per_ms"]),
            critical_failure_pct=100 * float(archived["critical_failure"]),
            table_updates_per_cycle=float(archived["table_updates_per_cycle"]),
            migration_pct=100 * float(archived["migration_fraction"]),
            oscillation=float(archived["oscillation"]),
            mean_control_ms=float(archived["mean_control_ms"]),
            timeout_pct=100 * float(archived["control_timeouts_per_cycle"]) / cfg.nodes,
            path="DPU", origin=str(MECHANISM.relative_to(ROOT)),
        ), 0

    folder = (external_folder(case, label, seed) if label in EXTERNAL
              else stock_folder(section, case, label, seed))
    assert read_json(folder / "config.json") == cfg.dict(), folder
    provenance = read_json(folder / "provenance.json")
    assert provenance["tape_sha256"] == expected_hash and provenance["seed"] == seed, folder
    row = read_json(folder / "row.json")
    assert row["policy"] == label and row["seed"] == seed
    assert row["path"] == ("CPU" if label in ("Local", "P2C", "Greedy") else "DPU")
    assert row["capacity_violations"] == row["unresolved"] == 0 and row["max_hops"] <= 1
    controls = records(folder / "table_update_timing.csv")
    cycles = len({int(r["epoch"]) for r in controls})
    assert len(controls) == cycles * cfg.nodes and cycles > 0, folder
    assert sum(int(r["installed_updates"]) for r in controls) == row["table_updates"]
    assert sum(int(r["proposed_updates"]) for r in controls) == row["proposed_updates"]
    assert sum(r["timeout"] == "True" for r in controls) == row["control_timeouts"]
    times = [float(r["control_ms"]) for r in controls]
    assert math.isclose(mean(times), row["mean_control_ms"], abs_tol=1e-12)
    if label in EXTERNAL:
        timings = {(r["epoch"], r["source"]): r for r in records(folder / "control_timing.csv")}
        assert len(timings) == len(controls)
        entry_cost = cfg.table_entry_program_ms + cfg.table_entry_bytes / cfg.control_bandwidth_bytes_per_ms
        for r in controls:
            t = timings[r["epoch"], r["source"]]
            count = int(r["proposed_updates"])
            message = cfg.control_message_ms if count else 0.
            assert (t["changed"] == "True") == bool(count)
            decision = float(t["virtual_ms"]) - message
            total = decision + message + entry_cost * count
            assert math.isclose(float(r["decision_ms"]), decision, abs_tol=1e-9)
            assert math.isclose(float(r["control_ms"]), total, abs_tol=1e-9)
            timeout = total > cfg.activation_delay + 1e-12
            assert (r["timeout"] == "True") == timeout
            assert int(r["installed_updates"]) == (0 if timeout else count)

    critical = [r for r in records(folder / "requests.csv")
                if r["bucket"] == "0" and cfg.warmup <= float(r["arrival_ms"]) < cfg.duration]
    assert len(critical) == row["critical_requests"]
    rejected = sum(r["rejected"] == "True" for r in critical)
    late = sum(r["failed"] == "True" and r["rejected"] == "False" for r in critical)
    assert math.isclose((rejected + late) / len(critical), row["critical_failure"], abs_tol=1e-12)
    return dict(
        mean_latency_ms=row["mean_latency_ms"],
        throughput_work_per_ms=row["throughput_work_per_ms"],
        critical_failure_pct=100 * row["critical_failure"],
        table_updates_per_cycle=row["table_updates_per_cycle"],
        migration_pct=100 * row["migration_fraction"],
        oscillation=row["oscillation"],
        mean_control_ms=row["mean_control_ms"],
        control_p95_ms=float(np.quantile(times, .95)),
        control_p99_ms=float(np.quantile(times, .99)),
        timeout_pct=100 * row["control_timeouts"] / len(controls),
        proposed_updates_per_cycle=row["proposed_updates"] / cycles,
        critical_rejected_pct=100 * rejected / len(critical),
        critical_late_pct=100 * late / len(critical),
        path=row["path"], origin=str(folder.relative_to(ROOT)),
    ), len(controls) if label in EXTERNAL else 0


def summaries(rows):
    summary = []
    for case, method in dict.fromkeys((r["case"], r["method"]) for r in rows):
        group = [r for r in rows if (r["case"], r["method"]) == (case, method)]
        assert [r["seed"] for r in group] == list(SEEDS)
        item = dict(case=case, method=method, path=group[0]["path"], n=len(group),
                    load=group[0]["load"], burst=group[0]["burst"],
                    programming_ms=group[0]["programming_ms"])
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            item[metric + "_mean"] = mean(values) if values else None
            item[metric + "_sd"] = stdev(values) if values else None
        summary.append(item)
    return summary


def paired(rows):
    out = []
    for case in dict.fromkeys(r["case"] for r in rows):
        groups = {label: [r for r in rows if r["case"] == case and r["method"] == label]
                  for label in ("PG-LB", *EXTERNAL)}
        indices = np.random.default_rng(20261126).integers(0, len(SEEDS), size=(20000, len(SEEDS)))
        for label in EXTERNAL:
            for metric in METRICS:
                diffs = np.array([a[metric] - b[metric] for a, b in zip(groups[label], groups["PG-LB"])])
                lo, hi = np.quantile(diffs[indices].mean(axis=1), (.025, .975))
                out.append(dict(case=case, method=label, reference="PG-LB", metric=metric,
                                n=len(diffs), mean_difference=float(diffs.mean()),
                                ci95_low=float(lo), ci95_high=float(hi)))
    return out


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = read_json(FROZEN / "frozen_inputs.json")
    assert all(digest(FROZEN.parents[1] / name) == value for name, value in frozen.items())
    model = read_json(PREVIOUS / "morpheus_ridge.json")
    previous_design = read_json(PREVIOUS / "design.json")
    assert previous_design["training"] == model and previous_design["test_seeds"] == list(SEEDS)
    assert not set(model["train_seeds"]) & set(SEEDS)
    designs = tables()
    jobs = [(case, cfg.dict(), label, seed, str(OUT), model)
            for section, _, cases, _ in designs if section in ("4.2.5", "4.2.7")
            for case, cfg in cases.items()
            if case not in ("burst_1.00", "burst_1.75", "load_88")
            for label in EXTERNAL for seed in SEEDS]
    assert len(jobs) == 72
    inputs = {str(path.relative_to(ROOT)): digest(path) for path in
              (Path(__file__).resolve(), Path(__file__).with_name("external_baselines.py").resolve(),
               PREVIOUS / "morpheus_ridge.json", PREVIOUS / "design.json",
               CAL_ALPHA30 / "calibration.json", MECHANISM, FRONT_PATH,
               *sorted(MODEL.glob("*")) ) if path.is_file()}
    manifest = OUT / "input_hashes.json"
    if manifest.exists():
        assert read_json(manifest) == inputs, "Frozen inputs changed"
    write_json(manifest, inputs)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(run_job, jobs), 1):
            if i % 12 == 0:
                print(f"{i}/{len(jobs)} supplement runs available", flush=True)
    internal = {(r["case"], r["policy"], int(r["seed"])): r for r in records(MECHANISM)}
    audit = []
    for section, stem, cases, labels in designs:
        out_rows = []
        timing_rows = 0
        for case, cfg in cases.items():
            hashes = {seed: tape_hash(generate(cfg, seed)) for seed in SEEDS}
            for label in labels:
                for seed, expected_hash in hashes.items():
                    values, checked = get_row(section, case, cfg, label, seed, expected_hash, internal)
                    timing_rows += checked
                    out_rows.append(dict(case=case, method=normalize(label), seed=seed,
                        load=cfg.load, burst=cfg.burst, programming_ms=cfg.table_entry_program_ms,
                        tape_sha256=expected_hash, **{m:values.get(m) for m in METRICS},
                        path=values["path"], origin=values["origin"]))
        assert len(out_rows) == len(cases) * len(labels) * len(SEEDS)
        write_csv(OUT / (stem + "_逐种子.csv"), out_rows)
        write_csv(OUT / (stem + "_汇总.csv"), summaries(out_rows))
        write_csv(OUT / (stem + "_配对差值.csv"), paired(out_rows))
        if section == "4.2.2":
            table2 = [r for r in summaries(out_rows) if r["case"] == "load_88"]
            write_csv(OUT / "4.2.2_表2_正文档0.88.csv", table2)
        audit.append(dict(section=section, scenarios=list(cases), methods=len(labels),
                          runs=len(out_rows), external_control_rows_checked=timing_rows))
    front = [r for r in records(FRONT_PATH) if r["path"] in ("CPU", "DPU")]
    assert len(front) == 6 and all(int(r["n"]) == 6 for r in front)
    write_csv(OUT / "4.2.7_表7_前端交付_原配对实验.csv", front)
    write_json(OUT / "audit.json", dict(sections=audit, new_run_rows=len(jobs),
        same_generated_trace_checked=True, external_activation_formula_checked=True,
        frozen_release_inputs_verified=len(frozen),
        internal_controls_source=str(MECHANISM.relative_to(ROOT))))


if __name__ == "__main__":
    main()
