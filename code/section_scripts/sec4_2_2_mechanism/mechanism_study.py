"""Paired same-path comparisons on the frozen six-load Fig. 4 experiment."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import statistics
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True

RELEASE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(RELEASE))
from experiments.common import CommonWarmup, policy, save_run
from experiments.scheduling import CASES
from ucf.engine import Action, Simulator
from ucf.config import Config
from ucf.predictor import Predictor, dispersion
from ucf.policies import base_actions
from ucf.workload import generate, tape_hash
from ucf.export import write_csv, write_json

FROZEN = RELEASE / "results/final_experiment1_control_aware"
MODEL = RELEASE / "artifacts/model_release"
CALIB = RELEASE / "artifacts/calibration_alpha30_control"
SEEDS = tuple(range(30000, 30006))
ORDINARY = ("UCF-MAS", "P2C-DPU", "Greedy-DPU")
ADDED = ("CF-mean-DPU", "CF-one-step-DPU", "Greedy-hysteresis-DPU")
HYSTERESIS = 0.10
METRICS = (
    "mean_latency_ms", "throughput_work_per_ms", "critical_failure",
    "table_updates_per_cycle", "migration_fraction", "oscillation",
    "mean_control_ms", "control_timeouts_per_cycle",
)

class OneStepPredictor(Predictor):
    """Score the first 40-ms step with the same stage and terminal costs."""

    def compare(self, obs, cfg, seed, key, reference, candidate):
        # Keep first-step randomness paired with the four-step predictor by
        # using the same frozen sampler and truncating only the rollout.
        bank = self.bank(obs, cfg, seed, key)
        reduced = SimpleNamespace(**dict(cfg.dict(), horizon=1))
        jr, pr = self.rollout(obs, reduced, reference, bank)
        jc, pc = self.rollout(obs, reduced, candidate, bank)
        mean, u = dispersion(jr - jc)
        ref_risk, ref_u = dispersion(pr)
        risk, risk_u = dispersion(pc)
        return dict(
            mean=mean, u=u, ref_risk=ref_risk, ref_u=ref_u,
            risk=risk, risk_u=risk_u,
            support=max(self.support_distance(obs, reference, cfg),
                        self.support_distance(obs, candidate, cfg)),
            age=float(max(obs["age"])),
            active=bool(obs["queue"][:, 0].sum() + obs["arrivals"][:, 0].sum() > 0),
        )


class GreedyHysteresis:
    """Greedy with a fixed minimum 10% improvement over the legal incumbent."""
    name = "Greedy-hysteresis"

    @staticmethod
    def score(sim, source, bucket, obs, action):
        target = action.target
        q = obs["queue"][obs["ids"].index(target)]
        localq = obs["queue"][0]
        demand = sim.demand[source, bucket]
        moved = min(action.quota, demand) if target != source else 0
        speeds = sim.speeds
        remote = (q[0] / speeds[target][0] + q[1] / speeds[target][1]
                  + moved / speeds[target][bucket]) / 2 + sim.c.propagation
        local = (localq[0] / speeds[source][0] + localq[1] / speeds[source][1]
                 + (demand - moved) / speeds[source][bucket]) / 2
        return (moved * remote + (demand - moved) * local) / max(demand, 1e-6)

    def actions(self, sim):
        old = base_actions(sim)
        result = old.copy()
        for source in range(sim.c.nodes):
            obs = sim.observation(source)
            for bucket in range(2):
                best_score = float("inf")
                best = old[source, bucket]
                for target in obs["ids"]:
                    action = sim.legalize(source, bucket, Action(target, sim.c.max_quota))
                    if target != source and action.target == source:
                        continue
                    value = self.score(sim, source, bucket, obs, action)
                    if value < best_score:
                        best_score, best = value, action
                old_score = self.score(sim, source, bucket, obs, old[source, bucket])
                if old_score - best_score > HYSTERESIS * old_score:
                    result[source, bucket] = best
        return result


def read(path):
    return json.loads(path.read_text())


def run(case, label, seed, output):
    fig = FROZEN / "01_scheduling" / case / "UCF-MAS" / str(seed)
    cfg_data = read(fig / "config.json")
    config = Config(**cfg_data)
    expected = read(fig / "provenance.json")["tape_sha256"]
    if label in ORDINARY:
        folder = FROZEN / "01_scheduling" / case / label / str(seed)
        assert read(folder / "config.json") == cfg_data
        row = read(folder / "row.json")
    else:
        folder = output / "runs" / case / label / str(seed)
        start = time.monotonic()
        if label == "Greedy-hysteresis-DPU":
            measured = GreedyHysteresis()
        else:
            measured = policy("CF-mean-DPU", MODEL, CALIB)
            if label == "CF-one-step-DPU":
                measured.model = OneStepPredictor(MODEL)
        wrapper = CommonWarmup(measured, label, control_aware=True)
        tape = generate(config, seed)
        assert tape_hash(tape) == expected
        sim = Simulator(config, tape, seed, path="DPU").run(wrapper)
        row = save_run(sim, wrapper, folder, dict(group="01_scheduling", case=case, policy=label))
        row["wall_seconds"] = time.monotonic() - start
        write_json(folder / "row.json", row)
    assert read(folder / "provenance.json")["tape_sha256"] == expected
    assert row["path"] == "DPU" and row["policy"] == label and row["seed"] == seed
    assert not row["capacity_violations"] and row["max_hops"] <= 1 and not row["unresolved"]
    return dict(case=case, seed=seed, policy=label, tape_sha256=expected, **{m: row[m] for m in METRICS})


def summary(rows):
    results = []
    for case, _ in CASES:
        for policy_label in (*ORDINARY, *ADDED):
            group = [r for r in rows if r["case"] == case and r["policy"] == policy_label]
            if len(group) != len(SEEDS):
                continue
            result = dict(case=case, policy=policy_label, n=len(group))
            for metric in METRICS:
                values = [record[metric] for record in group]
                result[metric] = statistics.mean(values)
                result[metric + "_sd"] = statistics.stdev(values)
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    frozen = read(FROZEN / "frozen_inputs.json")
    assert all(sha256((RELEASE / name).read_bytes()).hexdigest() == digest for name, digest in frozen.items())
    cases = sorted((name for name, _ in CASES if not args.case or name in args.case), reverse=True)
    assert cases
    out.mkdir(parents=True, exist_ok=True)
    rows = [run(case, label, seed, out) for case in cases for label in ORDINARY for seed in SEEDS]
    checkpoint = len(rows)
    pending = [(case, label, seed) for case in cases for label in ADDED for seed in SEEDS]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, *spec, out) for spec in pending]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"{i}/{len(futures)} {row['case']} {row['policy']} {row['seed']} "
                  f"({time.monotonic() - start:.1f} s)", flush=True)
            if len([r for r in rows[checkpoint:] if r["case"] == row["case"]]) == len(ADDED)*len(SEEDS):
                partial = summary(rows)
                write_csv(out / "summary_partial.csv", partial)
    assert len(rows) == len(cases) * (len(ORDINARY) + len(ADDED)) * len(SEEDS)
    rows.sort(key=lambda r: (r["case"], r["policy"], r["seed"]))
    write_csv(out / "metrics_by_seed.csv", rows)
    write_csv(out / "summary.csv", summary(rows))
    write_json(out / "provenance.json", dict(
        seed_ids=SEEDS, loads=cases, added_methods=ADDED, original_methods=ORDINARY,
        greedy_relative_improvement=HYSTERESIS, verified_frozen_inputs=frozen,
        elapsed_seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
