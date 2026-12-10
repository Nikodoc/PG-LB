import json, math
from pathlib import Path
import numpy as np

def age_group(age,period):
    return 'fresh' if age<=period else ('stale' if age<=3*period else 'old')

def finite_quantile(scores,alpha):
    k=math.ceil((len(scores)+1)*(1-alpha))
    return float(sorted(scores)[k-1]) if 1<=k<=len(scores) else None

class Calibration:
    def __init__(self,groups=None): self.groups=groups or {}

    @classmethod
    def fit(cls,rows,c):
        # State maximum protects sequential candidates and final rechecks.
        states={}
        for row in rows:
            key=(row['horizon'],age_group(row['age'],c.period),row['state'])
            delta=max(0,row['mean']-row['true_delta'])/max(row['u'],c.uncertainty_floor)
            risks=[max(0,row['true_risk']-row['risk'])/max(row['risk_u'],c.risk_floor),
                   max(0,row['true_ref_risk']-row['ref_risk'])/max(row['ref_u'],c.risk_floor)]
            old=states.get(key,(0.,0.)); states[key]=(max(old[0],delta),max(old[1],*risks))
        groups={}
        for (h,g,state),scores in states.items(): groups.setdefault(f'{h}:{g}',[]).append(scores)
        return cls({key:dict(n=len(scores),delta=finite_quantile([x[0] for x in scores],c.alpha),
                            risk=finite_quantile([x[1] for x in scores],c.alpha)) for key,scores in groups.items()})

    def coefficients(self,age,c):
        group=self.groups.get(f'{c.horizon}:{age_group(age,c.period)}')
        if not group or group['delta'] is None or group['risk'] is None: return None
        return group['delta'],group['risk']

    def save(self,path): Path(path).write_text(json.dumps(self.groups,indent=2))
    @classmethod
    def load(cls,path): return cls(json.loads(Path(path).read_text()))


def gate(pred,c,calibration,mode='full',support_threshold=float('inf')):
    coeff=calibration.coefficients(pred['age'],c)
    if pred['age']>c.max_summary_age: return False,'stale',float('-inf')
    if pred['support']>support_threshold: return False,'support',float('-inf')
    if coeff is None: return False,'uncalibrated',float('-inf')
    kd,kp=coeff
    if mode=='no_uncertainty': kd=0.
    if mode=='no_gate': kd=kp=0.
    lower=pred['mean']-kd*max(pred['u'],c.uncertainty_floor)
    if lower<=c.theta: return False,'improvement',lower
    if mode not in ('no_gate','no_qos') and pred['active']:
        pr=min(1,pred['ref_risk']+kp*max(pred['ref_u'],c.risk_floor))
        pc=min(1,pred['risk']+kp*max(pred['risk_u'],c.risk_floor))
        if pr<=c.epsilon:
            ok=pc<=c.epsilon
        else: ok=max(0,pc-c.epsilon)<=max(0,pr-c.epsilon)-c.eta_q
        if not ok: return False,'qos',lower
    return True,'accepted',lower
