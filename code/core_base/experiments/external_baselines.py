"""Same-path adapted external request-routing baselines for the revision study.

Run from the experiment directory. This is an adaptation to a single DPU table
action per (source, business bucket, 40 ms), not a reproduction of the papers'
original hardware or request-by-request data plane.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release_bundle/UCF-MAS_完整方案仿真_五组实验"
sys.path.insert(0, str(RELEASE))

from experiments.common import CommonWarmup, policy, save_run
from ucf.config import Config
from ucf.engine import Action, Simulator
from ucf.policies import RandomQuota, base_actions
from ucf.workload import generate, tape_hash
from ucf.export import write_csv, write_json

FROZEN = RELEASE / "results/final_experiment1_control_aware"
MODEL = RELEASE / "artifacts/model_release"
CAL_ALPHA30 = RELEASE / "artifacts/calibration_alpha30_control"
CAL_ALPHA20 = RELEASE / "artifacts/calibration_narrow"
SEEDS = tuple(range(30000, 30006))
TRAIN_SEEDS = tuple(range(24020, 24026))
LOADS = (.60, .66, .72, .78, .84, .88)
METRICS = ("mean_latency_ms", "throughput_work_per_ms", "critical_failure",
           "table_updates_per_cycle", "migration_fraction", "oscillation",
           "mean_control_ms", "control_timeouts_per_cycle", "rejected")


def features(sim, source, bucket, target, work=None, observation=None):
    """Only locally visible data; target queue is the delayed neighbor summary."""
    o = observation if observation is not None else sim.observation(source)
    k = o["ids"].index(target)
    q = o["queue"][k]
    local = o["queue"][0]
    arrival = o["arrivals"][k]
    w = (.60 if bucket == 0 else 1.30) if work is None else work
    return np.array([1., float(bucket), float(target != source), w,
                     math.log1p(max(0., q[0])), math.log1p(max(0., q[1])),
                     math.log1p(max(0., local[0])), math.log1p(max(0., local[1])),
                     math.log1p(max(0., arrival[bucket])),
                     1. / sim.speeds[target][bucket],
                     min(float(o["age"][k]), 181.) / 180.,
                     float(o["missing"][k]),
                     sim.c.propagation if target != source else 0.], dtype=float)


class FeatureSimulator(Simulator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.examples = {}

    def route(self, request):
        o = self.observation(request.source)
        super().route(request)
        target = self.routes.get(request.id)
        if target is not None:
            self.examples[request.id] = features(self, request.source,
                                                  request.bucket, target,
                                                  request.work, o)


def train_job(spec):
    load, seed = spec
    c = Config(load=load, duration=1200., warmup=240.)
    sim = FeatureSimulator(c, generate(c, seed), seed, path="DPU").run(RandomQuota())
    rows = [(sim.examples[r.id], math.log1p(sim.done[r.id] - r.arrival))
            for r in sim.tape if r.id in sim.examples and r.id in sim.done
            and c.warmup <= r.arrival < c.duration]
    return np.array([x for x, _ in rows]), np.array([y for _, y in rows]), len(sim.tape)


def fit_morpheus(workers):
    specs = [(load, seed) for load in (.60, .72, .88) for seed in TRAIN_SEEDS]
    chunks = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, item in enumerate(pool.map(train_job, specs), 1):
            chunks.append(item)
            print(f"training {i}/{len(specs)}", flush=True)
    x = np.concatenate([item[0] for item in chunks]); y = np.concatenate([item[1] for item in chunks])
    mean = x[:, 1:].mean(axis=0); scale = x[:, 1:].std(axis=0)
    scale = np.where(scale < 1e-8, 1., scale)
    z = np.column_stack([np.ones(len(x)), (x[:, 1:] - mean) / scale])
    penalty = np.eye(z.shape[1]) * 20.; penalty[0, 0] = 0.
    coef = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                rows=len(x), train_seeds=TRAIN_SEEDS, train_loads=[.60, .72, .88],
                training_policy="RandomQuota on separate DPU traces", ridge_alpha=20.)


def validate_morpheus(model):
    mean = np.array(model["mean"]); scale = np.array(model["scale"])
    coef = np.array(model["coef"])
    rows = []
    for load in (.60, .72, .88):
        for seed in (24030, 24031):
            x, y, _ = train_job((load, seed))
            z = np.column_stack([np.ones(len(x)), (x[:, 1:] - mean) / scale])
            predicted = z @ coef
            rows.append(dict(load=load, seed=seed, n=len(x),
                rmse=float(np.sqrt(np.mean((predicted-y)**2))),
                constant_rmse=float(np.sqrt(np.mean((y-y.mean())**2)))))
    return dict(metric="log1p RTT RMSE", validation_policy="RandomQuota",
                validation_seeds=[24030, 24031], rows=rows)


class MorpheusAdapted:
    name = "Morpheus-adapted"

    def __init__(self, model):
        self.mean = np.array(model["mean"]); self.scale = np.array(model["scale"])
        self.coef = np.array(model["coef"])
        self.timing = []; self.logs = []; self.plans = []

    def actions(self, sim):
        old = base_actions(sim); out = old.copy()
        for source in range(sim.c.nodes):
            o = sim.observation(source); evaluated = 0
            for bucket in range(2):
                choices = []
                for target in o["ids"]:
                    action = sim.legalize(source, bucket, Action(target, sim.c.max_quota))
                    if target != source and action.target == source:
                        continue
                    x = features(sim, source, bucket, target, observation=o)
                    z = np.r_[1., (x[1:] - self.mean) / self.scale]
                    predicted = float(np.expm1(np.clip(z @ self.coef, 0., 12.)))
                    choices.append((predicted, target, action)); evaluated += 1
                predicted, target, chosen = min(choices)
                out[source, bucket] = chosen
                self.plans.append(dict(epoch=sim.epoch, source=source, bucket=bucket,
                                       target=chosen.target, quota=chosen.quota))
                self.logs.append(dict(epoch=sim.epoch, source=source, bucket=bucket,
                                      target=target, predicted_rtt_ms=predicted))
            changed = any(out[source, b] != old[source, b] for b in range(2))
            # CommonWarmup expects virtual_ms to include the plan message;
            # it removes that term before adding the shared write/activation
            # cost. Omitting it undercounts two-entry updates by 0.20 ms.
            virtual_ms = evaluated * sim.c.control_comparison_ms
            if changed:
                virtual_ms += sim.c.control_message_ms
            self.timing.append(dict(epoch=sim.epoch, source=source,
                                    virtual_ms=virtual_ms, changed=changed))
        return out


def kde_success(values, deadline):
    if not values:
        return .5
    a = np.array(values, dtype=float)
    finite = a[np.isfinite(a)]
    if len(finite) == 0:
        return 0.
    width = max(1., 1.06 * (float(np.std(finite)) if len(finite) > 1 else 1.)
                * max(1, len(finite)) ** (-.2))
    return float(np.mean([.5 * (1 + math.erf((deadline - v) / (width * math.sqrt(2))))
                          if math.isfinite(v) else 0. for v in a]))


class QEdgeProxyAdapted:
    name = "QEdgeProxy-adapted"

    def __init__(self):
        self.seen = set(); self.feedback = defaultdict(list)
        self.epsilon = defaultdict(lambda: .1)
        self.smooth = defaultdict(float); self.previous_qos = defaultdict(lambda: 1.)
        self.timing = []; self.logs = []; self.plans = []

    def _refresh(self, sim):
        for rid, failed in sim.outcomes.items():
            if rid in self.seen:
                continue
            self.seen.add(rid)
            r = sim.requests[rid]; target = sim.routes.get(rid, r.source)
            latency = sim.done[rid] - r.arrival if rid in sim.done else float("inf")
            self.feedback[r.source, r.bucket, target].append((r.arrival, latency))

    def actions(self, sim):
        self._refresh(sim)
        old = base_actions(sim); out = old.copy(); rho = .9; eta = .01
        for source in range(sim.c.nodes):
            o = sim.observation(source); evaluated = 0
            for bucket in range(2):
                key = (source, bucket)
                choices = []
                for target in o["ids"]:
                    action = sim.legalize(source, bucket, Action(target, sim.c.max_quota))
                    if target != source and action.target == source:
                        continue
                    vals = [v for t, v in self.feedback[source, bucket, target]
                            if t >= sim.time - 240.]
                    mu = kde_success(vals, sim.c.deadline_l if bucket == 0 else sim.c.deadline_t)
                    choices.append((target, action, mu)); evaluated += 1
                exploit = [(j, a, mu) for j, a, mu in choices if mu >= rho]
                explore = [(j, a, mu) for j, a, mu in choices if mu < rho]
                eps = self.epsilon[key]
                weights = {}
                for pool, budget in ((exploit, 1. - eps), (explore, eps)):
                    if not pool:
                        continue
                    if not exploit or not explore:
                        budget = 1.
                    scores = {j: (mu - rho + eta if pool is exploit else mu + eta)
                              for j, _, mu in pool}
                    total = sum(scores.values())
                    weights.update({j: budget * scores[j] / total for j in scores})
                for j in weights:
                    self.smooth[source, bucket, j] += weights[j]
                target = max(weights, key=lambda j: (self.smooth[source, bucket, j], -j))
                self.smooth[source, bucket, target] -= sum(weights.values())
                action = next(a for j, a, _ in choices if j == target)
                out[key] = action
                self.plans.append(dict(epoch=sim.epoch, source=source, bucket=bucket,
                                       target=action.target, quota=action.quota))
                recent = [v for j, _, mu in choices for t, v in self.feedback[source, bucket, j]
                          if t >= sim.time - 240.]
                qos = sum(v <= (sim.c.deadline_l if bucket == 0 else sim.c.deadline_t)
                          for v in recent) / len(recent) if recent else 1.
                self.epsilon[key] = .1 if qos < self.previous_qos[key] else max(.005, eps * .9)
                self.previous_qos[key] = qos
                self.logs.append(dict(epoch=sim.epoch, source=source, bucket=bucket,
                                      target=target, qos=qos, epsilon=eps,
                                      score=next(mu for j, _, mu in choices if j == target)))
            changed = any(out[source, b] != old[source, b] for b in range(2))
            virtual_ms = evaluated * sim.c.control_comparison_ms
            if changed:
                virtual_ms += sim.c.control_message_ms
            self.timing.append(dict(epoch=sim.epoch, source=source,
                                    virtual_ms=virtual_ms, changed=changed))
        return out


def read_json(path):
    return json.loads(Path(path).read_text())


def run_job(spec):
    case, cfg_data, label, seed, output, model = spec
    folder = Path(output) / "runs" / case / label / str(seed)
    rowfile = folder / "row.json"
    if rowfile.exists():
        return read_json(rowfile)
    cfg = Config(**cfg_data)
    tape = generate(cfg, seed)
    if label == "PG-LB":
        measured = policy("UCF-MAS", MODEL, CAL_ALPHA20 if case == "burst_2.00" else CAL_ALPHA30)
    elif label == "Morpheus-adapted":
        measured = MorpheusAdapted(model)
    elif label == "QEdgeProxy-adapted":
        measured = QEdgeProxyAdapted()
    else:
        raise ValueError(label)
    wrapper = CommonWarmup(measured, label, control_aware=True)
    started = time.monotonic()
    sim = Simulator(cfg, tape, seed, path="DPU").run(wrapper)
    row = save_run(sim, wrapper, folder, dict(group="external_baselines", case=case, policy=label))
    row["wall_seconds"] = time.monotonic() - started
    write_json(rowfile, row)
    assert row["capacity_violations"] == 0 and row["max_hops"] <= 1 and row["unresolved"] == 0
    return row


def aggregate(rows):
    result = []
    for case in sorted({r["case"] for r in rows}):
        for label in ("PG-LB", "Morpheus-adapted", "QEdgeProxy-adapted"):
            group = [r for r in rows if r["case"] == case and r["policy"] == label]
            if len(group) != len(SEEDS):
                continue
            item = dict(case=case, policy=label, n=len(group))
            for metric in METRICS:
                x = [r[metric] for r in group]
                item[metric] = statistics.mean(x)
                item[metric + "_sd"] = statistics.stdev(x)
            result.append(item)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "results/revision_external_20261126"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    frozen = read_json(FROZEN / "frozen_inputs.json")
    assert all(hashlib.sha256((RELEASE / name).read_bytes()).hexdigest() == digest
               for name, digest in frozen.items()), "published PG-LB inputs changed"
    model_file = output / "morpheus_ridge.json"
    if not model_file.exists():
        write_json(model_file, fit_morpheus(args.workers))
    model = read_json(model_file)
    validation_file = output / "morpheus_validation.json"
    if not validation_file.exists():
        write_json(validation_file, validate_morpheus(model))
    labels = ("PG-LB", "Morpheus-adapted", "QEdgeProxy-adapted")
    cases = [(f"load_{int(x*100)}", Config(load=x, duration=1200., warmup=240.).dict()) for x in LOADS]
    cases += [("burst_1.75", Config(load=.84, burst=1.75, duration=1200., warmup=240.).dict()),
              ("burst_2.00", Config(load=.84, burst=2., duration=1200., warmup=240.).dict())]
    if args.pilot:
        cases = [cases[-3]]
        labels = labels[1:]
    write_json(output / "design.json", dict(labels=labels, cases=cases, test_seeds=SEEDS,
        training=model, same_path="DPU", common_warmup="Greedy through 240 ms",
        same_budget_ms=1., paired_by_seed=True,
        source_papers=["10.1016/j.future.2026.108452", "10.1109/TSC.2026.3733532"],
        adaptation="one target/quota per source and bucket each 40 ms; original methods route per request",
        metrics=METRICS))
    specs = [(case, cfg, label, seed, str(output), model) for case, cfg in cases
             for label in labels for seed in SEEDS]
    rows = []; start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, spec): spec for spec in specs}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result(); rows.append(row)
            print(f"{i}/{len(specs)} {row['case']} {row['policy']} {row['seed']} elapsed={time.monotonic()-start:.1f}s", flush=True)
            write_csv(output / "metrics_by_seed_partial.csv", sorted(rows, key=lambda r:(r["case"],r["policy"],r["seed"])))
    write_csv(output / "metrics_by_seed.csv", sorted(rows, key=lambda r:(r["case"],r["policy"],r["seed"])))
    write_csv(output / "summary.csv", aggregate(rows))
    write_json(output / "integrity.json", dict(runs=len(rows), capacity_violations=sum(r["capacity_violations"] for r in rows),
        unresolved=sum(r["unresolved"] for r in rows), max_hops=max(r["max_hops"] for r in rows),
        elapsed_s=time.monotonic()-start))

if __name__ == "__main__":
    main()
