"""Five isolated experiments. Resume only under byte-identical frozen inputs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,time,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from experiments import scheduling,scale,burst,dpu,architecture
from experiments.common import standard_job
from experiments.dpu import matched_job
from experiments.uncertainty import uncertainty_job
from experiments.architecture import architecture_job
from ucf.export import write_json,write_csv
from ucf.config import Config

def hashes(paths):
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for path in paths for p in sorted(Path(path).rglob('*')) if p.is_file() and p.suffix in ('.py','.npz','.json')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='artifacts/model_crossed');ap.add_argument('--calibration',default='artifacts/calibration_crossed');ap.add_argument('--output',default='results/final');ap.add_argument('--seeds',type=int,default=12);ap.add_argument('--seed-start',type=int,default=28000);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--groups',nargs='*',default=['scheduling','dpu','scale','burst','uncertainty']);args=ap.parse_args()
    root=Path(args.output);root.mkdir(exist_ok=True,parents=True);signature=hashes(['ucf','experiments',args.model,args.calibration]);freeze=root/'frozen_inputs.json'
    if freeze.exists():assert json.loads(freeze.read_text())==signature,'Frozen inputs changed; choose a new output directory.'
    else:write_json(freeze,signature)
    seed_start=args.seed_start
    seeds=list(range(seed_start,seed_start+args.seeds));tasks=[]
    for group,mod,key in [('01_scheduling',scheduling,'scheduling'),('03_scale',scale,'scale'),('04_burst',burst,'burst')]:
        if key not in args.groups:continue
        for case,overrides in mod.CASES:
            for name in mod.POLICIES:
                for seed in seeds:tasks.append((standard_job,(group,case,overrides,name,seed,args.model,args.calibration,str(root))))
    if 'dpu' in args.groups:
        tasks.extend((matched_job,(case,overrides,seed,args.model,args.calibration,str(root))) for case,overrides in dpu.CASES for seed in seeds)
    if 'uncertainty' in args.groups:tasks.extend((uncertainty_job,(seed,delay,args.model,args.calibration,str(root),2.0)) for delay in (20,60,100,140) for seed in seeds)
    if 'architecture' in args.groups:
        tasks.extend(
            (architecture_job,(case,overrides,name,seed,args.model,args.calibration,str(root)))
            for case,overrides in architecture.CASES
            for name in architecture.POLICIES
            for seed in seeds
        )
    start=time.monotonic();rows=[];done=0;write_json(root/'run_status.json',dict(status='RUNNING',jobs=len(tasks),seeds=seeds,config=Config().dict()))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(fn,job) for fn,job in tasks}
        while pending:
            ready,pending=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for f in ready:
                result=f.result();rows.extend(result if isinstance(result,list) else [result]);done+=1
            if ready:
                for group in sorted(set(x['group'] for x in rows)):write_csv(root/group/'summary.csv',sorted([x for x in rows if x['group']==group],key=lambda x:(x['case'],x['policy'],x['seed'])))
            print(f'completed={done}/{len(tasks)} rows={len(rows)} elapsed={time.monotonic()-start:.0f}s',flush=True)
            write_json(root/'run_status.json',dict(status='RUNNING' if pending else 'COMPLETED',jobs=len(tasks),completed=done,rows=len(rows),seeds=seeds,elapsed_s=time.monotonic()-start))
    # Every file was produced by a real run; candidate audits are counted separately.
    sims=[r for r in rows if 'capacity_violations' in r]
    assert all(r['capacity_violations']==0 and r['max_hops']<=1 and r['unresolved']==0 for r in sims)
    write_json(root/'integrity.json',dict(simulation_runs=len(sims),audit_seed_groups=len(rows)-len(sims),capacity_violations=0,max_hops=max((x['max_hops'] for x in sims),default=0),unresolved_critical=0))
if __name__=='__main__':main()
