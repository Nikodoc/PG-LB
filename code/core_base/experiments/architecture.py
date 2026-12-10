"""Centralized-versus-distributed PG-LB architecture experiment.

All policies use the same DPU execution path, request tape, action space,
resource-credit ledger, predictive ensemble, calibration, and gate.  The
centralized controller differs only in that it receives fresh node summaries,
serializes node-level candidate selection, and bears a centralized control
latency.  The budgeted variant falls back to the valid reference table when
that latency exceeds the configured activation budget.
"""
import json
import time
from dataclasses import replace
from pathlib import Path

from ucf.calibration import Calibration, gate
from ucf.config import Config, neighbors
from ucf.controller import Predictive
from ucf.engine import Action, Simulator
from ucf.features import observe
from ucf.metrics import summarize
from ucf.policies import Greedy, Local, base_actions, candidates
from ucf.predictor import Predictor
from ucf.workload import generate, tape_hash
from ucf.export import write_csv, write_json


CASES = [
    (f"nodes_{nodes}", dict(nodes=nodes, load=.88, duration=1200., warmup=240.))
    for nodes in (8, 16, 24)
]
POLICIES = ["Local", "Distributed-PG-LB", "Central-Fresh", "Central-Budgeted"]


def _fresh_neighbor_summaries(sim):
    """Expose the current boundary snapshot to a centralized coordinator."""
    if not sim.snapshot_history:
        return
    _, snapshot = sim.snapshot_history[-1]
    for source in range(sim.c.nodes):
        for target in neighbors(source, sim.c.nodes, sim.c.degree):
            payload = {key: value[target].copy() for key, value in snapshot.items()}
            sim.visible[source, target] = (sim.time, payload)


class CentralPredictive:
    """Fresh-state centralized coordination with the frozen PG-LB predictor."""

    def __init__(self, model, calibration, enforce_budget=False):
        self.model = model
        self.calibration = calibration
        self.enforce_budget = enforce_budget
        self.name = "Central-Budgeted" if enforce_budget else "Central-Fresh"
        self.logs = []
        self.timing = []
        self.plans = []

    def actions(self, sim):
        start = time.perf_counter()
        _fresh_neighbor_summaries(sim)
        initial = base_actions(sim)
        plan = initial.copy()
        comparisons = 0
        accepted_rows = []

        # Rotate the source order to avoid a permanent first-mover advantage.
        order = list(range(sim.c.nodes))
        shift = sim.epoch % sim.c.nodes
        order = order[shift:] + order[:shift]

        for source in order:
            observation = observe(sim, source)
            source_rows = []
            for bucket in range(2):
                best = None
                for action in candidates(sim, source, bucket):
                    if action == plan[source, bucket]:
                        continue
                    candidate = plan.copy()
                    candidate[source, bucket] = action
                    prediction = self.model.compare(
                        observation, sim.c, sim.seed,
                        (sim.epoch, source, comparisons), plan, candidate,
                    )
                    comparisons += 1
                    ok, reason, lower = gate(
                        prediction, sim.c, self.calibration, "full",
                        self.model.support_threshold,
                    )
                    row = dict(
                        epoch=sim.epoch, source=source, bucket=bucket,
                        stage="central_candidate", target=action.target,
                        quota=action.quota, eligible=ok, accepted=False,
                        reason=reason, lower=lower, **prediction,
                    )
                    source_rows.append(row)
                    if ok and (best is None or lower > best[0]):
                        best = (lower, candidate, row)
                if best is not None:
                    plan = best[1]
                    best[2]["accepted"] = True
                    accepted_rows.append(best[2])
            self.logs.extend(source_rows)

        # Recheck each source's complete two-bucket change in the coordinated
        # joint plan.  Reverting one source never changes another source's
        # compiled target/quota, and all credits remain source-exclusive.
        final = plan.copy()
        for source in order:
            if all(final[source, b] == initial[source, b] for b in range(2)):
                continue
            observation = observe(sim, source)
            reference = final.copy()
            for bucket in range(2):
                reference[source, bucket] = initial[source, bucket]
            prediction = self.model.compare(
                observation, sim.c, sim.seed,
                (sim.epoch, source, "central_final"), reference, final,
            )
            comparisons += 1
            ok, reason, lower = gate(
                prediction, sim.c, self.calibration, "full",
                self.model.support_threshold,
            )
            self.logs.append(dict(
                epoch=sim.epoch, source=source, bucket=-1,
                stage="central_final", target=-1, quota=0., eligible=ok,
                accepted=ok, reason=reason, lower=lower, **prediction,
            ))
            if not ok:
                for bucket in range(2):
                    final[source, bucket] = initial[source, bucket]

        # Existing distributed control uses a 0.2-ms bounded plan exchange.
        # Central control needs both collection and dissemination; prediction
        # comparisons are serialized at the declared per-comparison cost.
        virtual_ms = .4 + comparisons * sim.c.control_comparison_ms
        timed_out = self.enforce_budget and virtual_ms > sim.c.activation_delay
        if timed_out:
            final = initial
            for row in accepted_rows:
                row["accepted"] = False

        self.timing.append(dict(
            epoch=sim.epoch, source=-1,
            wall_ms=(time.perf_counter() - start) * 1000,
            virtual_ms=virtual_ms, candidates=comparisons,
            changed=final != initial, timed_out=timed_out,
        ))
        self.plans.extend(
            dict(
                epoch=sim.epoch, source=source, bucket=bucket,
                target=action.target, quota=action.quota,
                version=sim.epoch, activation=sim.time,
                expiry=sim.time + sim.c.period,
            )
            for (source, bucket), action in final.items()
        )
        return final


class CommonWarmup:
    """Use the same Greedy incumbent before the measured interval."""

    def __init__(self, measured):
        self.measured = measured
        self.warmup = Greedy()
        self.name = measured.name

    def actions(self, sim):
        return (self.warmup if sim.time < sim.c.warmup else self.measured).actions(sim)

    def __getattr__(self, name):
        return getattr(self.measured, name)


def _measured_timing(policy, config):
    timing = getattr(policy, "timing", [])
    measured = [row for row in timing if row["epoch"] * config.period >= config.warmup]
    if not measured:
        return dict(
            control_latency_ms=0., control_latency_max_ms=0.,
            control_timeouts=0, max_control_messages_per_node=0,
        )
    if policy.name == "Distributed-PG-LB":
        by_epoch = {}
        for row in measured:
            by_epoch.setdefault(row["epoch"], []).append(row["virtual_ms"])
        latency = [max(values) for values in by_epoch.values()]
        max_messages = 2 * config.degree
    else:
        latency = [row["virtual_ms"] for row in measured]
        max_messages = 2 * config.nodes
    return dict(
        control_latency_ms=sum(latency) / len(latency),
        control_latency_max_ms=max(latency),
        control_timeouts=sum(bool(row.get("timed_out", False)) for row in measured),
        max_control_messages_per_node=max_messages,
    )


def _save_run(sim, policy, folder, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    metrics = summarize(sim)
    metrics.update(_measured_timing(policy, sim.c))
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "config.json", sim.c.dict())
    if hasattr(policy, "logs"):
        write_csv(folder / "decisions.csv", policy.logs)
        write_csv(folder / "control_timing.csv", policy.timing)
        write_csv(folder / "compiled_tables.csv", policy.plans)
    write_json(folder / "provenance.json", dict(
        **metadata, seed=sim.seed, tape_sha256=tape_hash(sim.tape),
        architecture_controls=dict(
            central_collection_and_dissemination_ms=.4,
            distributed_plan_exchange_ms=.2,
            comparison_ms=sim.c.control_comparison_ms,
            activation_budget_ms=sim.c.activation_delay,
        ),
    ))
    return dict(**metadata, seed=sim.seed, path=sim.path, **metrics)


def architecture_job(job):
    case, overrides, name, seed, modeldir, caldir, root = job
    folder = Path(root) / "06_architecture" / case / name / str(seed)
    if (folder / "row.json").exists():
        return json.loads((folder / "row.json").read_text())

    config = replace(Config(), **overrides)
    if name == "Local":
        measured = Local()
    elif name == "Distributed-PG-LB":
        measured = Predictive(
            Predictor(modeldir),
            Calibration.load(Path(caldir) / "calibration.json"),
            "full",
        )
        measured.name = name
    else:
        measured = CentralPredictive(
            Predictor(modeldir),
            Calibration.load(Path(caldir) / "calibration.json"),
            enforce_budget=name == "Central-Budgeted",
        )

    policy = CommonWarmup(measured)
    start = time.monotonic()
    sim = Simulator(config, generate(config, seed), seed, path="DPU").run(policy)
    row = _save_run(
        sim, policy, folder,
        dict(group="06_architecture", case=case, policy=name),
    )
    row["wall_seconds"] = time.monotonic() - start
    write_json(folder / "row.json", row)
    return row
