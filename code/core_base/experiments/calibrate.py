"""Independent state-level maxima, all sequential alternatives + final rechecks."""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
from ucf.config import Config
from ucf.engine import Simulator
from ucf.workload import generate,tape_hash
from ucf.features import observe
from ucf.policies import Local,Greedy,base_actions,candidates,RolloutPolicy
from ucf.predictor import Predictor
from ucf.calibration import Calibration,gate
from ucf.export import write_json,write_csv

def audit_job(job):
    directory,seed,delay,full,*extra=job
    burst=extra[0] if extra else 1.
    model=Predictor(directory);c=replace(Config(),duration=1280,warmup=240,summary_delay=delay,load=[.6,.72,.85][seed%3],hotspot=3.,burst=burst)
    s=Simulator(c,generate(c,seed),seed);rows=[]
    policy=Local() if seed%2==0 else Greedy()
    for e in range(32):
        s.run_until(e*c.period+c.activation_delay);s.boundary(e)
        if 5<=e<=26 and e%3==0:
            i=(e//c.hotspot_cycles)%c.nodes if (e//3)%2==0 else (e//3)%c.nodes
            o=observe(s,i);base=base_actions(s);state=f'{seed}:{delay}:{e}';rollout=RolloutPolicy(model)
            plans=[base];seen=set()
            def compare(ref,cand,stage):
                key=(tuple((k,a.target,a.quota) for k,a in sorted(ref.items())),tuple((k,a.target,a.quota) for k,a in sorted(cand.items())))
                if key in seen or ref==cand:return
                seen.add(key);pred=model.compare(o,c,seed,(s.epoch,i),ref,cand)
                truth=s.paired(ref,cand,source=i,rollout=rollout)
                assert truth['reference']['cohort']==truth['candidate']['cohort']
                rows.append(dict(state=state,seed=seed,delay=delay,epoch=e,source=i,horizon=c.horizon,stage=stage,**pred,true_delta=truth['delta'],true_risk=truth['candidate']['risk'] or 0.,true_ref_risk=truth['reference']['risk'] or 0.,cohort_n=len(truth['reference']['cohort'])))
            for a in candidates(s,i,0):
                cand=base.copy();cand[i,0]=a;compare(base,cand,'bucket_L')
                if cand!=base:plans.append(cand)
            for ref in plans if full else plans[:1]:
                for a in candidates(s,i,1):
                    cand=ref.copy();cand[i,1]=a;compare(ref,cand,'bucket_T');compare(base,cand,'final')
            # Final verification also observes feasible current neighbor plans.
            new=Greedy().actions(s)
            ref=base.copy()
            for j in o['ids'][1:]:
                for b in range(2):ref[j,b]=new[j,b]
            cand=ref.copy()
            for b in range(2):cand[i,b]=new[i,b]
            compare(ref,cand,'exchanged_final')
        s.install(policy.actions(s))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='artifacts/model');ap.add_argument('--output',default='artifacts/calibration');ap.add_argument('--seeds',type=int,default=6);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--development',action='store_true');args=ap.parse_args()
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True);rows=[];start=time.monotonic();offset=23500 if args.development else 25000
    jobs=[(args.model,offset+k,d,not args.development) for k in range(args.seeds) for d in ([0,60] if args.development else [0,60,140])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(audit_job,j):j for j in jobs}
        for f in as_completed(futures):
            r=f.result();rows+=r;write_csv(out/'candidates.csv',rows);print('audit',futures[f][1:3],'rows',len(rows),'elapsed',round(time.monotonic()-start,1),flush=True)
    c=Config();cal=Calibration.fit(rows,c);cal.save(out/'calibration.json')
    write_json(out/'manifest.json',dict(config=c.dict(),states=len(set(x['state'] for x in rows)),candidates=len(rows),groups=cal.groups,development=args.development,elapsed_s=time.monotonic()-start))
    print(cal.groups,flush=True)
if __name__=='__main__':main()
