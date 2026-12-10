"""Baselines share visibility, candidate credits, data plane and service discipline."""
import numpy as np
from .engine import Action
from .config import neighbors
from .randomness import rng_for
class Local:
    name='Local'
    def actions(self,s): return {(i,b):Action(i) for i in range(s.c.nodes) for b in range(2)}
class Greedy:
    name='Greedy'
    def actions(self,s):
        out={}
        for i in range(s.c.nodes):
            o=s.observation(i)
            for b in range(2):
                # Evaluate queue plus own demand, network and feasible quota.
                best=(float('inf'),Action(i))
                for k,j in enumerate(o['ids']):
                    a=s.legalize(i,b,Action(j,s.c.max_quota))
                    if j!=i and a.target==i: continue
                    q=o['queue'][k]; localq=o['queue'][0]
                    moved=min(a.quota,s.demand[i,b]) if j!=i else 0
                    remote=(q[0]/s.speeds[j][0]+q[1]/s.speeds[j][1]+moved/s.speeds[j][b])/2+s.c.propagation
                    local=(localq[0]/s.speeds[i][0]+localq[1]/s.speeds[i][1]+(s.demand[i,b]-moved)/s.speeds[i][b])/2
                    score=(moved*remote+(s.demand[i,b]-moved)*local)/max(s.demand[i,b],1e-6)
                    if score<best[0]: best=(score,a)
                out[i,b]=best[1]
        return out
class PowerTwo:
    name='P2C'
    def actions(self,s):
        out={}
        for i in range(s.c.nodes):
            o=s.observation(i); r=rng_for(s.seed,'p2c',s.epoch,i)
            for b in range(2):
                ks=r.choice(len(o['ids']),2,replace=False)
                k=min(ks,key=lambda k:o['queue'][k].sum()/s.speeds[o['ids'][k]][b])
                out[i,b]=s.legalize(i,b,Action(o['ids'][k],s.c.max_quota))
        return out
class RandomQuota:
    name='Explore'
    def actions(self,s):
        out={}
        for i in range(s.c.nodes):
            r=rng_for(s.seed,'explore',s.epoch,i)
            for b in range(2):
                j=int(r.choice([i]+neighbors(i,s.c.nodes,s.c.degree)))
                out[i,b]=s.legalize(i,b,Action(j,float(r.choice([8,20,40]))))
        return out

def base_actions(s):
    return {(i,b):s.legalize(i,b,s.previous.get((i,b),Action(i))) for i in range(s.c.nodes) for b in range(2)}

def candidates(s,i,b):
    o=s.observation(i)
    order=sorted(range(len(o['ids'])),key=lambda k:(o['queue'][k].sum()+o['arrivals'][k,b])/s.speeds[o['ids'][k]][b])
    out=[Action(i)]
    for k in order:
        j=o['ids'][k]
        if j==i: continue
        # One state-supported, resource-feasible EST target per bucket.  The
        # model and gate decide whether this candidate replaces the old table.
        a=s.legalize(i,b,Action(j,s.c.max_quota))
        if a not in out:
            out.append(a)
            break
    return out

class RolloutPolicy:
    """Execute the identical frozen rollout rule in real paired branches."""
    def __init__(self,model):self.model=model
    def actions(self,s):
        from .features import observe
        result={}
        for i in range(s.c.nodes):
            o=observe(s,i);plan=self.model.future_actions(o,s.c,base_actions(s))
            for b in range(2):result[i,b]=s.legalize(i,b,plan[i,b])
        return result
