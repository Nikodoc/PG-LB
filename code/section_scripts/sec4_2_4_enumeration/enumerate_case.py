"""Finite joint-action check against the frozen PG-LB DES and GRU assets.

This is a fixed, constrained verification instance, not the main experiment.
The exact action minimum is for the listed finite actions and the empirical
DES expectation over the same predeclared tapes. All controls after the first
action use the same frozen rollout-policy implementation.
"""
from dataclasses import replace
from itertools import product
from pathlib import Path
import csv
import heapq
import json
import sys

import numpy as np

workspace = Path(sys.argv[1]).resolve()
release = workspace / 'experiment/release_bundle/UCF-MAS_完整方案仿真_五组实验'
sys.path.insert(0, str(release))

from ucf.calibration import Calibration, gate
from ucf.config import Config
from ucf.engine import Action, Simulator
from ucf.features import observe
from ucf.policies import Greedy, RolloutPolicy, base_actions
from ucf.predictor import Predictor
from ucf.workload import generate

config = replace(Config(), nodes=4, degree=3, load=.72, duration=1000., warmup=240.)
seed = 28000
epoch = 6
future_seeds = tuple(range(91000, 91012))
slots = ((0,1), (1,1))
quota = config.quota_unit
predictor = Predictor(release / 'artifacts/model_release')
calibration = Calibration.load(release / 'artifacts/calibration_alpha30_control/calibration.json')
state = Simulator(config, generate(config, seed), seed, path='DPU')
warmup = Greedy()
for e in range(epoch+1):
    state.run_until(e*config.period + config.activation_delay)
    state.boundary(e)
    for i in range(config.nodes):
        observe(state, i)  # retain the same four-step measured history
    if e < epoch:
        state.install(warmup.actions(state))

incumbent = base_actions(state)

def branch_tape(state, future_seed):
    """Resample future requests, retaining already-arrived requests and events."""
    branch = state.clone()
    past = [r for r in state.tape if r.arrival <= state.time]
    new_requests = [r for r in generate(config, future_seed)
                    if state.time < r.arrival <= state.time + config.horizon*config.period]
    next_id = max((r.id for r in past), default=-1)+1
    future = [replace(r, id=next_id+k) for k,r in enumerate(new_requests)]
    branch.tape = tuple(past+future)
    branch.requests = {r.id:r for r in branch.tape}
    branch.events = [row for row in state.events
                     if row[-2] not in ('arrival','deadline') or row[-1]<next_id]
    heapq.heapify(branch.events)
    for req in future:
        branch.push(req.arrival, 'arrival', req.id)
        if req.bucket==0:
            branch.push(req.arrival+req.deadline, 'deadline', req.id)
    return branch

def options(slot):
    i,b = slot
    acts = [incumbent[slot], Action(i)]
    for j in range(config.nodes):
        if j!=i:
            acts.append(state.legalize(i,b,Action(j,quota)))
    return tuple(dict.fromkeys(acts))

actions = list(product(*(options(slot) for slot in slots)))
plans = [dict(incumbent) for _ in actions]
for key,plan in zip(actions,plans):
    plan.update(zip(slots,key))
    assert all(state.legalize(*slot,act)==act for slot,act in plan.items())
reference_id = actions.index(tuple(incumbent[key] for key in slots))
replay = [branch_tape(state, k) for k in future_seeds]
rollout_policy = RolloutPolicy(predictor)
cost_samples = [[] for _ in plans]
risks = [[] for _ in plans]
for oracle in replay:
    cohort = None
    for i, plan in enumerate(plans):
        paired = oracle.paired(incumbent, plan, rollout=rollout_policy)
        assert paired['reference']['cohort'] == paired['candidate']['cohort']
        if cohort is None:
            cohort = paired['candidate']['cohort']
        assert cohort and cohort == paired['candidate']['cohort']
        cost_samples[i].append(paired['candidate']['cost'])
        risks[i].append(paired['candidate']['risk'])
costs = np.mean(cost_samples, axis=1)
risk_means = np.mean(risks, axis=1)
central = {i for i in range(len(plans)) if risk_means[i] <= config.epsilon}
assert reference_id in central, (risks[reference_id], risk_means[reference_id])

# Both predictors see the same four vertices once. Identical sampled disturbance
# bank isolates the information-age effect from sampling and prediction noise.
stale = observe(state,0)
fresh_state = state.clone()
snap = fresh_state.snapshot_history[-1][1]
for j in range(1,config.nodes):
    fresh_state.visible[0,j]=(state.time,{k:v[j].copy() for k,v in snap.items()})
fresh_state.model_history[0].pop()
fresh = observe(fresh_state,0)
bank = predictor.bank(stale,config,seed,(epoch,0,'enumeration'))
pred = np.array([predictor.rollout(stale,config,plan,bank)[0].mean() for plan in plans])
predictor.cache.clear()
pred_fresh = np.array([predictor.rollout(fresh,config,plan,bank)[0].mean() for plan in plans])

# The finite distributed candidate set permits only self or an adjacent ring
# target for each enumerated slot. No relaxation of the physical/legal grants.
def passes_ring(key):
    return all((a.target-slot[0])%config.nodes!=2
               or a==incumbent[slot] for slot,a in zip(slots,key))

# Screen nonreference full actions with the same deployed gate, using the
# affected sources' own delayed views and the frozen calibration. QoS tested
# above is an independent empirical constraint for this verification instance.
def gate_reasons(id):
    why=[]
    for slot, action in zip(slots,actions[id]):
        if incumbent[slot]==action:
            continue
        source=slot[0]
        o=observe(state,source)
        prediction=predictor.compare(o,config,seed,(epoch,source,'enumeration_gate'),
                                     incumbent,plans[id])
        ok,reason,_=gate(prediction,config,calibration,'full',predictor.support_threshold)
        why.append((ok,reason))
    return why

reasons = [gate_reasons(id) if passes_ring(a) and id in central else []
           for id,a in enumerate(actions)]
distributed = {id for id,a in enumerate(actions)
               if id in central and passes_ring(a) and all(ok for ok,_ in reasons[id])}
assert reference_id in distributed and distributed <= central

# Limited search updates a single bucket at a time and locks it once updated.
# This uses the same bucket-wise construction pattern as the controller, with
# empirical-feasibility screening and global estimated cost for this instance.
selected = reference_id
locked = set()
while len(locked)<len(slots):
    candidates = []
    for i in distributed:
        different = [k for k,(a,b) in enumerate(zip(actions[i],actions[selected])) if a!=b]
        if len(different)==1 and different[0] not in locked:
            candidates.append((i,different[0]))
    if not candidates:
        break
    new,k = min(candidates, key=lambda ik: (pred[ik[0]],ik[0]))
    if pred[new]>=pred[selected]-1e-12:
        break
    selected=new
    locked.add(k)
actual_c = min(central,key=lambda i: (costs[i],i))
actual_d = min(distributed,key=lambda i: (costs[i],i))
pred_d = min(distributed,key=lambda i: (pred[i],i))
subset = sorted(distributed)
ep = float(max(abs(pred_fresh[i]-costs[i]) for i in subset))
staleness = float(max(abs(pred[i]-pred_fresh[i]) for i in subset))
eps_direct = float(max(abs(pred[i]-costs[i]) for i in subset))
eta = float(pred[selected]-pred[pred_d])
delta = float(costs[actual_d]-costs[actual_c])
gap = float(costs[selected]-costs[actual_c])
bound = 2*(ep+staleness)+eta+delta
assert eps_direct <= ep+staleness+1e-12
assert 0 <= gap+1e-12 and gap <= bound+1e-12
assert all(np.isfinite(costs)) and all(np.isfinite(pred))
summary=dict(nodes=config.nodes,epoch=epoch,activation_ms=state.time,load=config.load,
    seeds=[seed,*future_seeds],samples=len(future_seeds),summary_ages_ms=stale['age'].tolist(),
    enumerated=len(actions),central=len(central),distributed=len(distributed),reference_id=reference_id,
    selected_id=selected,central_min_id=actual_c,distributed_min_id=actual_d,model_min_id=pred_d,
    cost_selected=float(costs[selected]),cost_c=float(costs[actual_c]),cost_d=float(costs[actual_d]),
    ep=ep,staleness=staleness,eps_direct=eps_direct,eta=eta,delta=delta,gap=gap,bound=bound)
outdir=Path(__file__).parent
(outdir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (outdir/'actions.csv').open('w',newline='') as out:
    writer=csv.writer(out)
    writer.writerow(('id','target_0T','quota_0T','target_1T','quota_1T','replay_cost','replay_risk',
                     'predicted_delayed','predicted_fresh','central','distributed','gate'))
    for i,key in enumerate(actions):
        writer.writerow((i,key[0].target,key[0].quota,key[1].target,key[1].quota,costs[i],
                         risk_means[i],pred[i],pred_fresh[i],i in central,i in distributed,reasons[i]))
with (outdir/'per_tape.csv').open('w',newline='') as out:
    writer=csv.writer(out)
    writer.writerow(('action_id','future_seed','replay_cost','replay_risk'))
    for i in range(len(plans)):
        for future_seed,cost,risk in zip(future_seeds,cost_samples[i],risks[i]):
            writer.writerow((i,future_seed,cost,risk))
print(json.dumps(summary,indent=2))
