"""Development seeds only. All probes retained; never used in final test means."""
from dataclasses import replace
from pathlib import Path
import time,json
from ucf.config import Config
from ucf.engine import Simulator
from ucf.workload import generate
from ucf.metrics import summarize
from ucf.policies import Local,Greedy,PowerTwo
from ucf.predictor import Predictor
from ucf.calibration import Calibration
from ucf.controller import Predictive
from ucf.export import write_json,write_csv

def main():
    out=Path('results/development');out.mkdir(exist_ok=True,parents=True);model=Predictor('artifacts/model');cal=Calibration.load('artifacts/model/provisional_gate.json');rows=[]
    for case,load,hot in [('moderate',.65,3),('high',.85,4)]:
        c=replace(Config(),load=load,hotspot=hot,duration=1200,warmup=240)
        for policy in [Local(),Greedy(),PowerTwo(),Predictive(model,cal,'mean'),Predictive(model,cal,'full')]:
            start=time.monotonic();s=Simulator(c,generate(c,90010),90010).run(policy);m=summarize(s)
            rows.append(dict(case=case,policy=policy.name,elapsed=time.monotonic()-start,**m))
            write_csv(out/f'{case}_{policy.name}_decisions.csv',getattr(policy,'logs',[]));write_json(out/'probe.json',rows)
            print(case,policy.name,'failure',round(m['critical_failure'],4),'T',round(m['throughput_work_per_ms'],3),'lat',round(m['mean_latency_ms'],2),'elapsed',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
