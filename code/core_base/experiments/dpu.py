"""Same bucket targets, quotas, credit vectors, versions and service rates."""
from dataclasses import replace
from pathlib import Path
import json,numpy as np
from ucf.config import Config
from ucf.engine import Simulator
from ucf.workload import generate
from ucf.export import write_csv,write_json
from .common import policy,save_run
CASES=[(f'load_{int(x*100)}',dict(load=x)) for x in (.60,.66,.72,.78,.84,.88)]

def matched_job(job):
    case,overrides,seed,modeldir,caldir,root=job;folder=Path(root)/'02_cpu_dpu'/case/str(seed)
    if (folder/'rows.json').exists():return json.loads((folder/'rows.json').read_text())
    c=replace(Config(),duration=1600,warmup=320,**overrides);tape=generate(c,seed)
    sims=[Simulator(c,tape,seed,'CPU'),Simulator(c,tape,seed,'DPU')];p=policy('UCF-MAS',modeldir,caldir);tables=[]
    for e in range(int(c.duration/c.period)):
        for s in sims:s.run_until(e*c.period+c.activation_delay);s.boundary(e)
        common={key:np.minimum(sims[0].grants[key],sims[1].grants[key]) for key in sims[0].grants}
        for s in sims:s.grants={k:v.copy() for k,v in common.items()}
        driver=sims[seed%2];actions=p.actions(driver)
        for s in sims:s.install(actions)
        assert [(k,v.action,v.epoch,v.expiry) for k,v in sims[0].tables.items()]==[(k,v.action,v.epoch,v.expiry) for k,v in sims[1].tables.items()]
        for (i,b),a in actions.items():
            tables.append(dict(epoch=e,source=i,bucket=b,target=a.target,quota=a.quota,credit=common.get((i,a.target,b),np.zeros(5)).tolist(),version=e,activation=driver.time,expiry=driver.time+c.period))
    rows=[]
    for s in sims:
        s.run_until(c.duration+c.activation_delay);s.boundary(int(c.duration/c.period));s.install({})
        while s.events:s.run_until(s.events[0][0])
        rows.append(save_run(s,p,folder/s.path,dict(group='02_cpu_dpu',case=case,policy=s.path,driver=['CPU','DPU'][seed%2])))
    write_csv(folder/'matched_tables.csv',tables);write_json(folder/'rows.json',rows);return rows
