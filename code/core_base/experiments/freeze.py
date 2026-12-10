"""Train-internal provisional gate -> CE rollout distillation -> support freeze.
The final calibration is performed AFTER this stage in a separate module.
"""
import json,argparse,time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from ucf.predictor import Predictor
from ucf.config import Config
from ucf.engine import Simulator
from ucf.workload import generate
from ucf.features import observe
from ucf.policies import Local,Greedy,base_actions,candidates,RolloutPolicy
from ucf.calibration import Calibration,gate

def visits(c,seed,all_nodes=False):
    s=Simulator(c,generate(c,seed),seed)
    for e in range(int(c.duration/c.period)):
        s.run_until(e*c.period+c.activation_delay);s.boundary(e)
        if e>=4 and e%3==0 and s.time+c.horizon*c.period<c.duration:
            for i in (range(c.nodes) if all_nodes else [(e//3)%c.nodes]):yield s,i
        s.install((Local() if seed%2==0 else Greedy()).actions(s))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='artifacts/model');ap.add_argument('--data',default='artifacts/data');args=ap.parse_args();out=Path(args.model);model=Predictor(out);c=Config();start=time.monotonic()
    # No already-distilled policy can enter its own teaching data.
    model.student=None;temp=[]
    for seed in range(23000,23002):
        for s,i in visits(replace(c,duration=1200,warmup=200,summary_delay=0),seed):
            o=observe(s,i);ref=base_actions(s)
            for b in range(2):
                for a in candidates(s,i,b):
                    if a==ref[i,b]:continue
                    cand=ref.copy();cand[i,b]=a;p=model.compare(o,s.c,seed,(s.epoch,i),ref,cand);truth=s.paired(ref,cand,source=i,rollout=RolloutPolicy(model))
                    temp.append(dict(**p,state=f'{seed}:{s.epoch}',horizon=c.horizon,true_delta=truth['delta'],true_risk=truth['candidate']['risk'] or 0,true_ref_risk=truth['reference']['risk'] or 0))
    (out/'provisional_candidates.json').write_text(json.dumps(temp,indent=2))
    provisional=Calibration.fit(temp,c)
    # Internal coefficients reused by age only within this teaching stage.
    first=next(iter(provisional.groups.values()))
    for age in ('fresh','stale','old'):provisional.groups[f'{c.horizon}:{age}']=first
    (out/'provisional_gate.json').write_text(json.dumps(provisional.groups,indent=2));print('provisional',provisional.groups,flush=True)
    features=[];labels=[];accepted=0
    for seed in range(23002,23006):
        cfg=replace(c,duration=1600,warmup=320,summary_delay=[0,40,120,40][seed-23002],burst=1.4)
        for s,i in visits(cfg,seed,all_nodes=True):
            o=observe(s,i);ref=base_actions(s);q=np.expm1(o['x'][-1,:,:2]);arr=np.expm1(o['x'][-1,:,2:4])
            for b in range(2):
                chosen=ref[i,b];best=0.
                for a in candidates(s,i,b):
                    if a==ref[i,b]:continue
                    cand=ref.copy();cand[i,b]=a;p=model.compare(o,cfg,seed,(s.epoch,i),ref,cand)
                    ok,_,lower=gate(p,cfg,provisional,'full')
                    if ok and lower>best:chosen=a;best=lower
                accepted+=best>0
                target=o['ids'].index(chosen.target);level=0 if chosen.quota==0 else (1 if chosen.quota<=c.max_quota/2 else 2)
                features.append(model.student_features(q,arr,o['speeds'],0,b,c));labels.append(target*3+level)
        print('distill',seed,'samples',len(labels),'accepted',accepted,flush=True)
    torch.set_num_threads(1);torch.manual_seed(24050)
    net=torch.nn.Sequential(torch.nn.Linear(8,24),torch.nn.Tanh(),torch.nn.Linear(24,3));opt=torch.optim.Adam(net.parameters(),lr=.01)
    x=torch.tensor(np.array(features),dtype=torch.float32);y=torch.tensor(labels);curve=[]
    for ep in range(160):
        opt.zero_grad();logits=net(x).flatten(1);loss=torch.nn.functional.cross_entropy(logits,y);loss.backward();opt.step();curve.append(float(loss.detach()))
    np.savez_compressed(out/'rollout_policy.npz',w1=net[0].weight.detach().numpy().T,b1=net[0].bias.detach().numpy(),w2=net[2].weight.detach().numpy().T,b2=net[2].bias.detach().numpy())
    support=[];validation=[]
    for split,dest in [('train',support),('validation',validation)]:
        for f in sorted(Path(args.data).glob(split+'_*.npz')):
            with np.load(f) as z:
                ix=np.arange(0,len(z['x']),4);h=model.models[0].encode(z['x'][ix])[:,0];a=z['a'][ix,0,0]
                dest.extend(np.c_[h,a[:,2:6],a[:,:2]])
    support=np.array(support);center=support.mean(0);scale=np.maximum(support.std(0),.1);reference=(support-center)/scale
    distances=[]
    for v in (np.array(validation)-center)/scale:distances.append(np.sqrt(((reference-v)**2).sum(1)).min())
    # Support validation covers legal candidate actions, not only behavior actions.
    from scipy.spatial import cKDTree
    tree=cKDTree(reference);candidate_embeddings=[]
    for seed in range(22000,22006):
        cfg=replace(c,duration=1200,warmup=200,summary_delay=[0,40,120][seed%3])
        for sim,i in visits(cfg,seed,all_nodes=True):
            o=observe(sim,i);base=base_actions(sim);h=model.models[0].encode(o['x'][None])[0,0]
            from ucf.features import action_features
            for b in range(2):
                for a in candidates(sim,i,b):
                    cand=base.copy();cand[i,b]=a;af=action_features(o,cand,cfg)[0]
                    candidate_embeddings.append(np.r_[h,af[2:6],af[:2]])
    candidate_distances=tree.query((np.array(candidate_embeddings)-center)/scale)[0]
    distances.extend(candidate_distances.tolist())
    threshold=np.quantile(distances,.995)
    np.savez_compressed(out/'support.npz',reference=reference,center=center,scale=scale,threshold=threshold)
    (out/'distillation.json').write_text(json.dumps(dict(samples=len(labels),accepted_teaching_changes=int(accepted),loss=curve,support_threshold=float(threshold),support_validation_samples=len(distances),elapsed_s=time.monotonic()-start),indent=2))
    print('frozen',len(labels),threshold,'elapsed',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
