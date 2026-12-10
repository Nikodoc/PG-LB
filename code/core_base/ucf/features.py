"""Only delivered summaries and local state enter model inputs."""
import numpy as np
from .config import capacities
from .engine import Action
F=20; A=14; HISTORY=4
WORK=np.array([.6,1.3])

def raw_features(s,j,payload,age,missing):
    prev=[s.previous.get((j,b),Action(j)) for b in range(2)]
    return np.r_[np.log1p(payload['queue']),np.log1p(payload['arrivals']),
        np.log1p(payload['counts']),np.log1p(payload['completed']),payload['pressure'],
        np.log1p(payload['deadlines']),s.speeds[j],age/s.c.period,float(missing),
        [a.quota/s.c.period for a in prev],[s.speeds[a.target][b] for b,a in enumerate(prev)]].astype('float32')

def observe(s,i):
    o=s.observation(i); snap=s.snapshot(); vectors=[]
    # Snapshot's arrivals have been reset at boundary: use the completed window.
    if s.snapshot_history: local=s.snapshot_history[-1][1]
    else: local=snap
    for j in o['ids']:
        if j==i:
            p={k:v[j] for k,v in local.items()}; p['queue']=s.queue_work(j); age=0; miss=False
        elif (i,j) in s.visible:
            stamp,p=s.visible[i,j]; age=s.time-stamp; miss=False
        else:
            p={k:np.zeros_like(v[j]) for k,v in snap.items()}; age=s.c.max_summary_age+1; miss=True
        vectors.append(raw_features(s,j,p,age,miss))
    if not hasattr(s,'model_history'):s.model_history={}
    old=s.model_history.get(i,[])
    if not old or old[-1][0]!=s.epoch:old=(old+[(s.epoch,np.array(vectors))])[-HISTORY:]
    s.model_history[i]=old
    x=[v for _,v in old]; x=[x[0]]*(HISTORY-len(x))+x
    return dict(**o,x=np.stack(x),speeds=np.array(s.speeds)[o['ids']],period=s.c.period,
                pressure=np.array([v[8] for v in vectors]))

def action_features(o,actions,c,grants=None):
    ids=o['ids']; idx={j:k for k,j in enumerate(ids)}; n=len(ids)
    out=np.zeros((n,A),dtype='float32'); arr=np.expm1(o['x'][-1,:,2:4]); q=np.expm1(o['x'][-1,:,:2]); caps=np.array(capacities(c))
    for k,j in enumerate(ids):
        for b in range(2):
            a=actions.get((j,b),Action(j)); t=idx.get(a.target)
            out[k,b]=a.quota/c.period
            out[k,2+2*b:4+2*b]=caps[a.target]
            out[k,6+b]=0. # State information stays in the recursively predicted history.
            out[k,10+b]=float(a.target!=j)
            out[k,12+b]=(a.quota if grants is None else min(a.quota,float(np.min(grants.get((j,a.target,b),np.zeros(5))/[1,1,1,1,2]))))/c.period
            if t is not None and t!=k: out[t,8+b]+=min(a.quota,arr[k,b])/c.period
    return out

def next_history(x,q,arrivals,completed,flow,pressure):
    row=x[:,-1].copy() if x.ndim==4 else x[-1].copy()
    row[...,:2]=np.log1p(np.maximum(0,q)); row[...,2:4]=np.log1p(arrivals*WORK)
    row[...,4:6]=np.log1p(arrivals); row[...,6:8]=np.log1p(completed); row[...,8]=pressure
    row[...,9:12]=0; row[...,14:16]=0
    return np.concatenate([x[:,1:],row[:,None]],axis=1) if x.ndim==4 else np.concatenate([x[1:],row[None]],axis=0)
