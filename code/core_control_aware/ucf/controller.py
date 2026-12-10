"""Sequential bucket construction, neighbor-plan exchange, final recheck.
Control work consumes a declared virtual operation budget; measured NumPy wall
latency is exported independently and is not evidence of hardware real-time fit.
"""
import time
from .features import observe
from .policies import base_actions,candidates
from .calibration import gate

class Predictive:
    def __init__(self,model,calibration,mode='full'):
        self.model=model;self.calibration=calibration;self.mode=mode
        self.name={'full':'UCF-MAS','mean':'CF-mean','no_uncertainty':'No-uncertainty','no_qos':'No-QoS','no_rollout':'No-distillation'}[mode]
        self.logs=[];self.timing=[];self.plans=[]
        if mode=='no_rollout':self.model.student=None
    def actions(self,s):
        initial=base_actions(s);proposals=initial.copy();contexts={};c=s.c
        for i in range(c.nodes):
            start=time.perf_counter();o=observe(s,i);plan=initial.copy();count=0;pending=[]
            for b in range(2):
                best=None
                for a in candidates(s,i,b):
                    if a==plan[i,b] or count>=c.candidate_budget:continue
                    cand=plan.copy();cand[i,b]=a;count+=1
                    pred=self.model.compare(o,c,s.seed,(s.epoch,i),plan,cand)
                    ok,reason,lower=gate(pred,c,self.calibration,'no_gate' if self.mode=='mean' else ('full' if self.mode=='no_rollout' else self.mode),self.model.support_threshold)
                    row=dict(epoch=s.epoch,source=i,bucket=b,stage='candidate',target=a.target,quota=a.quota,eligible=ok,accepted=False,reason=reason,lower=lower,**pred)
                    pending.append(row)
                    if ok and (best is None or lower>best[0]):best=(lower,cand,row)
                if best:plan=best[1];best[2]['accepted']=True
            for b in range(2):proposals[i,b]=plan[i,b]
            contexts[i]=(o,count,pending,(time.perf_counter()-start)*1000,plan!=initial)
        final=initial.copy()
        for i,(o,count,pending,elapsed,changed) in contexts.items():
            start=time.perf_counter()
            if changed:
                # Confirmed current plans received over a separate bounded control
                # message channel (0.2 ms); delayed load summaries remain delayed.
                ref=initial.copy();candidate=initial.copy()
                for j in o['ids']:
                    if j!=i:
                        for b in range(2):ref[j,b]=candidate[j,b]=proposals[j,b]
                for b in range(2):candidate[i,b]=proposals[i,b]
                pred=self.model.compare(o,c,s.seed,(s.epoch,i),ref,candidate)
                ok,reason,lower=gate(pred,c,self.calibration,'no_gate' if self.mode=='mean' else ('full' if self.mode=='no_rollout' else self.mode),self.model.support_threshold)
                virtual=(count+1)*c.control_comparison_ms+.2
                if virtual>c.activation_delay:ok=False;reason='control_timeout'
                if ok:
                    for b in range(2):final[i,b]=candidate[i,b]
                else:
                    for row in pending:row['accepted']=False
                self.logs.append(dict(epoch=s.epoch,source=i,bucket=-1,stage='final',accepted=ok,eligible=ok,reason=reason,lower=lower,visible_current_plans=len(o['ids'])-1,**pred))
            else:virtual=count*c.control_comparison_ms
            self.logs.extend(pending)
            self.timing.append(dict(epoch=s.epoch,source=i,wall_ms=elapsed+(time.perf_counter()-start)*1000,virtual_ms=virtual,candidates=count,changed=any(final[i,b]!=initial[i,b] for b in range(2))))
        self.plans.extend(dict(epoch=s.epoch,source=i,bucket=b,target=a.target,quota=a.quota,version=s.epoch,activation=s.time,expiry=s.time+c.period) for (i,b),a in final.items())
        return final
