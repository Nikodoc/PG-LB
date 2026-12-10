"""Action-conditioned GRU ensemble rollouts with common external random numbers.
Neural Gaussian state/result predictions are projected onto feasible service,
nonnegative queue and one-hop flow. No test tape or future DES state is read.
"""
from pathlib import Path
import numpy as np
from .network import NumpyDynamics
from .features import action_features,next_history,WORK
from .engine import Action
from .config import neighbors
from .randomness import rng_for
from .metrics import oscillation

def dispersion(x):
    x=np.asarray(x);return float(x.mean()),float(np.sqrt(np.var(x.mean(1),ddof=1)+np.var(x,axis=1,ddof=1).mean()))

class Predictor:
    def __init__(self,directory):
        self.directory=Path(directory);self.models=[NumpyDynamics(self.directory/f'gru_{m}.npz') for m in range(3)]
        self.support_threshold=float('inf');self.support_ref=None;self.student=None
        if (self.directory/'support.npz').exists():
            z=np.load(self.directory/'support.npz');self.support_ref=z['reference'];self.support_center=z['center'];self.support_scale=z['scale'];self.support_threshold=float(z['threshold'])
        if (self.directory/'rollout_policy.npz').exists():self.student=dict(np.load(self.directory/'rollout_policy.npz'))
        self.cache={}
    def embedding(self,o,actions,c):
        h=self.models[0].encode(o['x'][None])[0,0];a=action_features(o,actions,c)[0]
        return np.r_[h,a[2:6],a[:2]]
    def support_distance(self,o,actions,c):
        if self.support_ref is None:return 0.
        z=(self.embedding(o,actions,c)-self.support_center)/self.support_scale
        return float(np.sqrt(((self.support_ref-z)**2).sum(1)).min())
    def bank(self,o,c,seed,key):
        k=(seed,key,o['x'].tobytes())
        if getattr(self,'bank_key',None)==k:return self.sample_bank
        countbank=[];noisebank=[]
        for m,model in enumerate(self.models):
            x=o['x'][None].copy();counts=[]
            r=rng_for(seed,'neural_exogenous',*key,m)
            for h in range(c.horizon):
                out=model.forward(x,np.zeros((1,len(o['ids']),14),dtype='float32'))
                mu=out['count'][0];rnb=out['disp'][0]
                # Draw once then reuse, NOT a separate call with candidate state.
                z=r.negative_binomial(rnb,rnb/(rnb+mu),size=(c.particles,*mu.shape))
                counts.append(z)
                row=x[0,-1].copy();row[:,2:4]=np.log1p(mu*WORK);row[:,4:6]=np.log1p(mu)
                x=np.concatenate([x[:,1:],row[None,None]],1)
            countbank.append(np.stack(counts,1));noisebank.append(r.normal(size=(c.particles,c.horizon,len(o['ids']),7)))
        self.bank_key=k;self.sample_bank=(countbank,noisebank);self.cache={}
        return self.sample_bank
    def future_actions(self,o,c,previous):
        # Shared initialization teacher; replaced by the frozen CE student.
        ids=o['ids'];q=np.expm1(o['x'][-1,:,:2]);arr=np.expm1(o['x'][-1,:,2:4]);out={}
        for k,j in enumerate(ids):
            for b in range(2):
                if self.student is None:
                    score=(q.sum(1)+arr[:,b])/o['speeds'][:,b];score[[t for t,jj in enumerate(ids) if jj!=j and jj not in neighbors(j,c.nodes,c.degree)]]=np.inf;dest=int(np.argmin(score));quota=c.max_quota
                else:
                    feats=self.student_features(q,arr,o['speeds'],k,b,c)
                    logits=np.tanh(feats@self.student['w1']+self.student['b1'])@self.student['w2']+self.student['b2']
                    scores=logits.reshape(len(ids),3);scores[[t for t,jj in enumerate(ids) if jj!=j and jj not in neighbors(j,c.nodes,c.degree)],:]=-1e9;dest,level=np.unravel_index(int(np.argmax(scores)),scores.shape);quota=[0,c.max_quota/2,c.max_quota][level]
                # Recreate only predicted credit, not access the true future ledger.
                capacity=c.period*np.mean(o['speeds'][dest])*c.cpu_window_factor*(1-c.safety)*(1-c.protection)
                share=arr[k,b]/max(1.,arr.sum()-arr[dest].sum())
                quota=np.floor(min(quota,capacity*share,c.max_quota)/c.quota_unit)*c.quota_unit
                out[j,b]=Action(ids[dest],quota) if dest!=k and quota>0 else Action(j)
        return out
    @staticmethod
    def student_features(q,arr,speeds,k,b,c):
        return np.c_[np.full(len(q),q[k].sum()/c.period),q.sum(1)/c.period,np.full(len(q),arr[k,b]/c.period),arr.sum(1)/c.period,
                     np.full(len(q),speeds[k,b]),speeds[:,b],np.arange(len(q))==k,np.full(len(q),b)]
    def rollout(self,o,c,actions,bank):
        key=tuple(sorted((i,b,a.target,a.quota) for (i,b),a in actions.items()))
        if key in self.cache:return self.cache[key]
        allj=[];allp=[];ids=o['ids'];idx={j:k for k,j in enumerate(ids)};n=len(ids)
        for m,model in enumerate(self.models):
            countbank,noisebank=bank[0][m],bank[1][m];x=np.repeat(o['x'][None],c.particles,0);q=np.expm1(x[:,-1,:,:2]);total=np.zeros(c.particles);ds=[];old=np.zeros((c.particles,n,n,2));initial=None
            member=np.maximum(0,q[:,:,0]/WORK[0])+countbank[:,0,:,0]
            for h in range(c.horizon):
                af=[];plans=[]
                for p in range(c.particles):
                    view=dict(o,x=x[p]);plan=actions if h==0 else self.future_actions(view,c,actions)
                    plans.append(plan);af.append(action_features(view,plan,c))
                af=np.stack(af);pred=model.forward(x,af);ds.append(pred['d'])
                if initial is None:initial=pred['h']
                counts=countbank[:,h];arr=counts*WORK;flow=np.zeros_like(old);outflow=np.zeros_like(arr)
                for p,plan in enumerate(plans):
                    for (j,b),a in plan.items():
                        if j not in idx or j==a.target:continue
                        k=idx[j];moved=min(a.quota,arr[p,k,b]);outflow[p,k,b]+=moved
                        if a.target in idx:flow[p,k,idx[a.target],b]+=moved
                incoming=arr-outflow+flow.sum(1)
                # Local admission uses the same protected share of window credits.
                local=arr-outflow;cap=c.period*o['speeds'].mean(1)*c.cpu_window_factor*(1-c.safety)*c.protection
                fraction=np.minimum(1,cap/np.maximum(1e-8,local.sum(2)));rejected=local*(1-fraction[:,:,None]);incoming-=rejected
                available=q+incoming
                # Sample Gaussian transformed state/results, then reconcile the
                # two learned estimates of completions with actual available work.
                required=available/o['speeds'][None]
                allocated=np.minimum(required,np.array([.65,.35])*c.period)
                spare=np.maximum(0,c.period-allocated.sum(-1,keepdims=True));need=np.maximum(0,required-allocated)
                allocated+=np.minimum(need,spare*need/np.maximum(need.sum(-1,keepdims=True),1e-8))
                physical_done=np.minimum(available,allocated*o['speeds'][None])
                physical_q=np.maximum(0,available-physical_done)
                # Condition continuous outputs on the SAME sampled arrivals and
                # actual quota-limited flows. The network learns residuals around
                # this execution prior; never subtract a mean-arrival queue from
                # a sampled-arrival queue (which adds spurious variance).
                prior_sample=np.concatenate([np.log1p(physical_q),np.log1p(physical_done),np.log1p(outflow),physical_q.sum(-1,keepdims=True)/c.memory],-1)
                sample=prior_sample+(pred['mu']-pred['prior'])+pred['sd']*noisebank[:,h]
                predicted_q=np.maximum(0,np.expm1(np.clip(sample[...,:2],0,7)))
                predicted_done=np.maximum(0,np.expm1(np.clip(sample[...,2:4],0,7)))
                desired=np.clip(.5*(predicted_done+available-predicted_q),np.minimum(q,physical_done),physical_done)
                service_time=desired/o['speeds'][None]
                desired*=np.minimum(1,c.period/np.maximum(1e-6,service_time.sum(-1)))[...,None]
                # Backlog cannot be migrated; only new source work is in flow.
                q=np.maximum(0,available-desired)
                pressure=np.minimum(1,(q.sum(2)+(1-c.protection)*c.memory)/c.memory)
                balance=np.var(pressure,axis=1)
                net=flow-flow.transpose(0,2,1,3);prev=old-old.transpose(0,2,1,3)
                rev=np.where(net*prev<0,np.minimum(abs(net),abs(prev)),0).sum((1,2,3))/2/c.scale
                tv=abs(flow-old).sum((1,2,3))/c.scale
                risk_step=model.sigmoid(pred['step'])
                v=(risk_step*counts[:,:,0]+rejected[:,:,0]/WORK[0]).sum(1)/np.maximum(1,counts[:,:,0].sum(1))
                cost=c.weight_balance*balance+c.weight_migration*flow.sum((1,2,3))/c.scale+c.weight_oscillation*(rev+c.omega_tv*tv)+v-c.weight_throughput*desired[:,:,1].sum(1)/c.scale
                total+=c.gamma**h*cost;old=flow
                x=next_history(x,q,counts,desired,outflow,pressure)
            total+=c.gamma**c.horizon*c.weight_terminal*q.sum((1,2))/c.scale
            risk=model.risk(initial,ds);risk=(risk*member).sum(1)/np.maximum(1,member.sum(1))
            allj.append(total);allp.append(risk)
        result=(np.array(allj),np.array(allp));self.cache[key]=result;return result
    def compare(self,o,c,seed,key,reference,candidate):
        bank=self.bank(o,c,seed,key);jr,pr=self.rollout(o,c,reference,bank);jc,pc=self.rollout(o,c,candidate,bank)
        mean,u=dispersion(jr-jc);rp,ru=dispersion(pr);cp,cu=dispersion(pc)
        return dict(mean=mean,u=u,ref_risk=rp,ref_u=ru,risk=cp,risk_u=cu,
            support=max(self.support_distance(o,reference,c),self.support_distance(o,candidate,c)),age=float(max(o['age'])),active=bool(o['queue'][:,0].sum()+o['arrivals'][:,0].sum()>0))
