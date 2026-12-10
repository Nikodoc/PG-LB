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
from ucf.policies import Local,Greedy,PowerTwo,base_actions
from ucf.export import write_json,write_csv

def policy(name,modeldir,caldir):
    if name.endswith('-DPU'):
        name=name[:-4]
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
    def __init__(self, measured, label=None, control_aware=False):
        self.measured = measured
        self.warmup = Greedy()
        self.name = measured.name
        self.label = label or measured.name
        self.control_aware = control_aware
        self.control_records = []

    def _decision_ms(self, sim, timing_start):
        c=sim.c
        if hasattr(self.measured,'timing'):
            rows=self.measured.timing[timing_start:]
            by_source={int(row['source']):max(0.,float(row['virtual_ms'])-(c.control_message_ms if row['changed'] else 0.)) for row in rows}
            return {i:by_source.get(i,0.) for i in range(c.nodes)}
        if self.label.startswith('P2C'):
            value=4*c.control_comparison_ms
        elif self.label.startswith('Greedy'):
            value=2*(c.degree+1)*c.control_comparison_ms
        elif self.label.startswith('Local'):
            value=c.control_comparison_ms
        else:
            value=c.control_message_ms
        return {i:value for i in range(c.nodes)}

    def actions(self, sim):
        if sim.time < sim.c.warmup:
            return self.warmup.actions(sim)
        timing_start=len(getattr(self.measured,'timing',[]))
        proposed=self.measured.actions(sim)
        old=base_actions(sim)
        decision=self._decision_ms(sim,timing_start)
        final=proposed.copy();c=sim.c
        entry_ms=c.table_entry_program_ms+c.table_entry_bytes/c.control_bandwidth_bytes_per_ms
        for i in range(c.nodes):
            changed=[b for b in range(2) if proposed[i,b]!=old[i,b]]
            control_ms=decision[i]+(c.control_message_ms if changed else 0.)+len(changed)*entry_ms
            timeout=bool(self.control_aware and sim.path=='DPU' and control_ms>c.activation_delay+1e-12)
            if timeout:
                for b in range(2):final[i,b]=old[i,b]
            installed=sum(final[i,b]!=old[i,b] for b in range(2))
            self.control_records.append(dict(
                epoch=sim.epoch,time=sim.time,source=i,path=sim.path,
                decision_ms=decision[i],proposed_updates=len(changed),
                installed_updates=installed,entry_ms=entry_ms,
                control_ms=control_ms,timeout=timeout))
        return final

    def __getattr__(self, name):
        return getattr(self.measured, name)

def save_run(s,p,folder,metadata):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);m=summarize(s)
    records=[row for row in getattr(p,'control_records',[]) if s.c.warmup<=row['time']<s.c.duration]
    cycles=max(1,len({row['epoch'] for row in records}))
    m.update(
        table_updates=sum(row['installed_updates'] for row in records),
        table_updates_per_cycle=sum(row['installed_updates'] for row in records)/cycles,
        proposed_updates=sum(row['proposed_updates'] for row in records),
        control_timeouts=sum(bool(row['timeout']) for row in records),
        control_timeouts_per_cycle=sum(bool(row['timeout']) for row in records)/cycles,
        mean_control_ms=(sum(row['control_ms'] for row in records)/len(records) if records else 0.),
        max_control_ms=max((row['control_ms'] for row in records),default=0.))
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
    write_csv(folder/'table_update_timing.csv',getattr(p,'control_records',[]))
    write_json(folder/'provenance.json',dict(**metadata,seed=s.seed,tape_sha256=tape_hash(s.tape)))
    return dict(**metadata,seed=s.seed,path=s.path,**m)

def standard_job(job):
    group,case,overrides,name,seed,modeldir,caldir,root=job;folder=Path(root)/group/case/name/str(seed)
    if (folder/'row.json').exists():return json.loads((folder/'row.json').read_text())
    c=replace(Config(),**overrides);p=CommonWarmup(policy(name,modeldir,caldir),name,group=='01_scheduling');start=time.monotonic()
    # Scheduling keeps the original software/CPU baselines and can additionally
    # run explicitly suffixed, path-matched DPU baselines.  Other groups retain
    # their original execution-path assignment.
    if group=='01_scheduling' and name.endswith('-DPU'):
        path='DPU'
    else:
        path='CPU' if group in ('01_scheduling','03_scale','04_burst') and name!='UCF-MAS' else 'DPU'
    s=Simulator(c,generate(c,seed),seed,path=path).run(p)
    row=save_run(s,p,folder,dict(group=group,case=case,policy=name));row['wall_seconds']=time.monotonic()-start
    write_json(folder/'row.json',row);return row
