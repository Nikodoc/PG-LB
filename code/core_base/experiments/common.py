import time,hashlib,json
from pathlib import Path
from dataclasses import replace
from ucf.config import Config
from ucf.engine import Simulator
from ucf.workload import generate,tape_hash
from ucf.metrics import summarize
from ucf.predictor import Predictor
from ucf.controller import Predictive
from ucf.calibration import Calibration
from ucf.policies import Local,Greedy,PowerTwo
from ucf.export import write_json,write_csv

def policy(name,modeldir,caldir):
    if name=='Local':return Local()
    if name=='Greedy':return Greedy()
    if name=='P2C':return PowerTwo()
    mode={'UCF-MAS':'full','CF-mean':'mean','No-uncertainty':'no_uncertainty','No-QoS':'no_qos','No-distillation':'no_rollout'}[name]
    return Predictive(Predictor(modeldir),Calibration.load(Path(caldir)/'calibration.json'),mode)


class CommonWarmup:
    """Use the same incumbent EST policy before the measured interval.

    Section 4.1 defines the reference as the valid old table.  Starting every
    measured policy from this common table avoids measuring empty-table startup.
    """
    def __init__(self, measured):
        self.measured = measured
        self.warmup = Greedy()
        self.name = measured.name

    def actions(self, sim):
        return (self.warmup if sim.time < sim.c.warmup else self.measured).actions(sim)

    def __getattr__(self, name):
        return getattr(self.measured, name)

def save_run(s,p,folder,metadata):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);m=summarize(s)
    write_json(folder/'metrics.json',m);write_json(folder/'config.json',s.c.dict())
    requests=[]
    for r in s.tape:
        if r.arrival<s.c.warmup:continue
        done=s.done.get(r.id,float('inf'))
        requests.append(dict(id=r.id,arrival_ms=r.arrival,bucket=r.bucket,work=r.work,source=r.source,target=s.routes.get(r.id,-1),deadline_ms=r.deadline,
            done_ms=done,latency_ms=done-r.arrival,rejected=r.id in s.rejected,failed=s.outcomes.get(r.id,True),hops=s.hops.get(r.id,0)))
    write_csv(folder/'requests.csv',requests);write_csv(folder/'timeseries.csv',s.history)
    if hasattr(p,'logs'):
        write_csv(folder/'decisions.csv',p.logs);write_csv(folder/'control_timing.csv',p.timing);write_csv(folder/'compiled_tables.csv',p.plans)
    write_json(folder/'provenance.json',dict(**metadata,seed=s.seed,tape_sha256=tape_hash(s.tape)))
    return dict(**metadata,seed=s.seed,path=s.path,**m)

def standard_job(job):
    group,case,overrides,name,seed,modeldir,caldir,root=job;folder=Path(root)/group/case/name/str(seed)
    if (folder/'row.json').exists():return json.loads((folder/'row.json').read_text())
    c=replace(Config(),**overrides);p=CommonWarmup(policy(name,modeldir,caldir));start=time.monotonic()
    # Scheduling/scale are end-to-end system comparisons: software baselines
    # execute on the host CPU, while the complete UCF table executes on DPU.
    # Group 02 separately isolates the execution-path contribution.
    path='CPU' if group in ('01_scheduling','03_scale','04_burst') and name!='UCF-MAS' else 'DPU'
    s=Simulator(c,generate(c,seed),seed,path=path).run(p)
    row=save_run(s,p,folder,dict(group=group,case=case,policy=name));row['wall_seconds']=time.monotonic()-start
    write_json(folder/'row.json',row);return row
