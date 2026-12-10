"""Seed-level paired effects; no request-level pseudo-replication."""
import itertools
import numpy as np
from .randomness import rng_for

def paired_effect(baseline,treatment,seed=7100,lower_better=True):
    b=np.array(baseline,dtype=float); t=np.array(treatment,dtype=float)
    if len(b)!=len(t) or len(b)<2: return dict(status='insufficient_seeds',n=len(b))
    if not np.isfinite(b).all() or not np.isfinite(t).all():
        return dict(status='nonfinite_endpoint_preserved',n=len(b),baseline_mean=float(b.mean()),treatment_mean=float(t.mean()))
    d=(b-t)*(1 if lower_better else -1)
    r=rng_for(seed,'paired-bootstrap'); boot=d[r.integers(0,len(d),(5000,len(d)))].mean(1)
    # Exact sign-flip randomization. Symmetry/exchangeability of paired effects
    # is an assumption, not an automatic causal guarantee about real systems.
    signs=np.array(list(itertools.product([-1,1],repeat=len(d))))
    p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12))
    return dict(status='ok',n=len(d),baseline_mean=float(b.mean()),treatment_mean=float(t.mean()),
        improvement=float(d.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
        relative_improvement=float(d.mean()/abs(b.mean())) if b.mean()!=0 else None,p=p)

def holm(rows):
    valid=sorted([x for x in rows if x.get('p') is not None],key=lambda x:x['p'])
    last=0
    for k,row in enumerate(valid):
        last=max(last,min(1,row['p']*(len(valid)-k))); row['p_holm']=last
