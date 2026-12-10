"""Bootstrap whole trajectories; Gaussian NLL + NB NLL + multi-step MSE + risk BCE."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ucf.network import Dynamics,NumpyDynamics

def load(files):
    rows=[]
    for f in files:
        with np.load(f,allow_pickle=False) as z:rows.append({k:z[k] for k in z.files})
    return {k:torch.tensor(np.concatenate([r[k] for r in rows]),dtype=torch.float32) for k in rows[0]}

def loss(model,b):
    x=b['x'];terms=[];ds=[];initial=None;metrics=[]
    for h in range(b['a'].shape[1]):
        action=b['a'][:,h].clone();action[...,6:8]=0
        p=model(x,action);ds.append(p['d'])
        if initial is None:initial=p['h']
        z=b['y'][:,h];gauss=(torch.log(p['sd'])+.5*((z-p['mu'])/p['sd'])**2).mean()
        y=b['counts'][:,h];r=p['disp'];mu=p['count'];logp=torch.lgamma(y+r)-torch.lgamma(r)-torch.lgamma(y+1)+r*(torch.log(r)-torch.log(r+mu))+y*(torch.log(mu)-torch.log(r+mu))
        risk=torch.nn.functional.binary_cross_entropy_with_logits(p['step'],b['stepF'][:,h]/b['stepE'][:,h].clamp(min=1),reduction='none')
        risk=(risk*b['stepE'][:,h]).sum()/b['stepE'][:,h].sum().clamp(min=1)
        mse=((p['mu'][...,:2]-z[...,:2])**2).mean()
        terms.append(gauss-.15*logp.mean()+.5*(h>0)*mse+3*risk)
        row=x[:,-1].clone();row[...,:2]=p['mu'][...,:2].clamp(min=0,max=8)
        row[...,2:4]=torch.log1p(p['count']*torch.tensor([.6,1.3]));row[...,4:6]=torch.log1p(p['count'])
        row[...,6:8]=p['mu'][...,2:4].clamp(min=0);row[...,8]=p['mu'][...,6].clamp(min=0,max=1);row[...,14:16]=0
        x=torch.cat([x[:,1:],row[:,None]],1)
        metrics.append(mse.detach())
    wr=model.risk(initial,ds);bce=torch.nn.functional.binary_cross_entropy_with_logits(wr,b['F']/b['E'].clamp(min=1),reduction='none')
    bce=(bce*b['E']).sum()/b['E'].sum().clamp(min=1)
    return torch.stack(terms).mean()+4*bce,torch.stack(metrics).mean(),bce

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='artifacts/data');ap.add_argument('--output',default='artifacts/model');ap.add_argument('--epochs',type=int,default=40);args=ap.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data=Path(args.data);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    trainfiles=sorted(data.glob('train_*.npz'));train=load(trainfiles);val=load(sorted(data.glob('validation_*.npz')))
    center=train['x'].mean((0,1,2)).numpy();scale=train['x'].std((0,1,2)).clamp(min=.1).numpy()
    log=[];start=time.monotonic();proof=[]
    for m in range(3):
        torch.manual_seed(24000+m);rng=np.random.default_rng(24000+m)
        bootstrap=rng.integers(0,len(trainfiles),len(trainfiles));boot=load([trainfiles[k] for k in bootstrap])
        model=Dynamics(center,scale);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=1e-4);best=float('inf');beststate=None
        for epoch in range(args.epochs):
            model.train();order=rng.permutation(len(boot['x']));total=0
            for ix in np.array_split(order,max(1,int(np.ceil(len(order)/192)))):
                batch={k:v[ix] for k,v in boot.items()};opt.zero_grad();l,_,_=loss(model,batch);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();total+=l.item()*len(ix)
            model.eval();vl=0;vm=0;vr=0
            with torch.no_grad():
                for ix in np.array_split(np.arange(len(val['x'])),max(1,int(np.ceil(len(val['x'])/256)))):
                    l,ms,rk=loss(model,{k:v[ix] for k,v in val.items()});vl+=l.item()*len(ix);vm+=ms.item()*len(ix);vr+=rk.item()*len(ix)
            vl/=len(val['x']);vm/=len(val['x']);vr/=len(val['x'])
            if vl<best:best=vl;beststate={k:v.clone() for k,v in model.state_dict().items()};bestepoch=epoch
            row=dict(model=m,epoch=epoch,train_loss=total/len(order),validation_loss=vl,validation_multistep_mse=vm,validation_risk_bce=vr)
            log.append(row)
            print(f'model={m} epoch={epoch+1} train={row["train_loss"]:.4f} val={vl:.4f} elapsed={time.monotonic()-start:.0f}s',flush=True)
        model.load_state_dict(beststate);path=out/f'gru_{m}.npz';model.save_npz(path)
        x=val['x'][:5];a=val['a'][:5,0].clone();a[...,6:8]=0
        with torch.no_grad():pt=model(x,a)
        pn=NumpyDynamics(path).forward(x.numpy(),a.numpy())
        errors={k:float(np.max(np.abs(pt[k].numpy()-pn[k]))) for k in pt}
        assert max(errors.values())<.003,errors
        proof.append(dict(model=m,best_epoch=bestepoch,bootstrap_trajectories=[str(trainfiles[k]) for k in bootstrap],numpy_max_error=errors))
        (out/'training_history.json').write_text(json.dumps(log,indent=2))
        (out/'training_manifest.json').write_text(json.dumps(dict(models=proof,train_samples=len(train['x']),validation_samples=len(val['x']),epochs=args.epochs,seed=24000,elapsed_s=time.monotonic()-start),indent=2))
if __name__=='__main__':main()
