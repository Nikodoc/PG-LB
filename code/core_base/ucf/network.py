"""Train with autograd; export every GRU/head/scaler parameter to plain NPZ.
Numpy inference mirrors PyTorch GRU gate order (r,z,n), including both biases.
"""
import numpy as np
import torch
from torch import nn
from .features import F,A

class Dynamics(nn.Module):
    def __init__(self,center,scale,hidden=32):
        super().__init__(); self.hidden=hidden
        self.register_buffer('center',torch.tensor(center,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(scale,dtype=torch.float32))
        self.neighbor=nn.Linear(F,12); self.gru=nn.GRU(F+12,hidden,batch_first=True)
        self.decoder=nn.Sequential(nn.Linear(hidden+A,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh())
        self.cont=nn.Linear(32,14); self.nb=nn.Linear(hidden,4)
        self.step_risk=nn.Linear(32,1); self.window_risk=nn.Linear(hidden+32,1)
        nn.init.constant_(self.step_risk.bias,-5.);nn.init.constant_(self.window_risk.bias,-5.)
    def encode(self,x):
        # x: B,L,N,F; neighbor mean preserves permutation equivariance.
        z=(x-self.center)/self.scale; e=torch.tanh(self.neighbor(z))
        neigh=(e.sum(2,keepdim=True)-e)/max(1,x.shape[2]-1)
        inp=torch.cat([z,neigh],-1).transpose(1,2)
        b,n,l,f=inp.shape; _,h=self.gru(inp.reshape(b*n,l,f))
        return h[0].reshape(b,n,-1)
    def forward(self,x,a):
        h=self.encode(x); d=self.decoder(torch.cat([h,a],-1)); out=self.cont(d)
        nb=self.nb(h); count=torch.exp(torch.clamp(nb[...,:2]+x[:,-1,:,4:6],-4,7))
        disp=torch.nn.functional.softplus(nb[...,2:])+1.
        prior=physical_prior(x[:,-1],a,count)
        mu=prior+.5*torch.tanh(out[...,:7]); sd=torch.nn.functional.softplus(out[...,7:])+0.03
        return {'prior':prior,'mu':mu,'sd':sd,'count':count,'disp':disp,'step':self.step_risk(d).squeeze(-1),'h':h,'d':d}
    def risk(self,h,ds):return self.window_risk(torch.cat([h,torch.stack(ds).mean(0)],-1)).squeeze(-1)
    def save_npz(self,path):np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in self.state_dict().items()})

def physical_prior(row,a,count):
    q=torch.expm1(row[...,:2]).clamp(min=0); arr=count*torch.tensor([.6,1.3],device=row.device)
    sent=torch.minimum(arr,a[...,:2]*40)*a[...,10:12]
    available=q+arr-sent+a[...,8:10]*40
    caps=row[...,12:14]; req=available/caps
    allocated=torch.minimum(req,torch.tensor([.65,.35],device=row.device)*40)
    spare=(40-allocated.sum(-1,keepdim=True)).clamp(min=0); need=(req-allocated).clamp(min=0)
    allocated=allocated+torch.minimum(need,spare*need/need.sum(-1,keepdim=True).clamp(min=1e-6))
    served=torch.minimum(available,allocated*caps)
    return torch.cat([torch.log1p((available-served).clamp(min=0)),torch.log1p(served),torch.log1p(sent),((available-served).sum(-1,keepdim=True)/384)],-1)

class NumpyDynamics:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:self.w={k:f[k] for k in f.files}
    def linear(self,x,key):return x@self.w[key+'.weight'].T+self.w[key+'.bias']
    @staticmethod
    def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
    def encode(self,x):
        z=(x-self.w['center'])/self.w['scale']; e=np.tanh(self.linear(z,'neighbor'))
        neigh=(e.sum(2,keepdims=True)-e)/max(1,x.shape[2]-1); inp=np.concatenate([z,neigh],-1)
        h=np.zeros((*x.shape[::2][:2],32),dtype='float32') # B,N,H
        for t in range(x.shape[1]):
            gi=inp[:,t]@self.w['gru.weight_ih_l0'].T+self.w['gru.bias_ih_l0']
            gh=h@self.w['gru.weight_hh_l0'].T+self.w['gru.bias_hh_l0']
            ir,iz,inn=np.split(gi,3,-1);hr,hz,hn=np.split(gh,3,-1)
            r=self.sigmoid(ir+hr);zgate=self.sigmoid(iz+hz);n=np.tanh(inn+r*hn)
            h=(1-zgate)*n+zgate*h
        return h
    def forward(self,x,a):
        h=self.encode(x);d=np.tanh(self.linear(np.concatenate([h,a],-1),'decoder.0'));d=np.tanh(self.linear(d,'decoder.2'))
        out=self.linear(d,'cont');nb=self.linear(h,'nb')
        count=np.exp(np.clip(nb[...,:2]+x[:,-1,:,4:6],-4,7));disp=np.logaddexp(0,nb[...,2:])+1
        row=x[:,-1];q=np.maximum(0,np.expm1(row[...,:2]));arr=count*np.array([.6,1.3])
        sent=np.minimum(arr,a[...,:2]*40)*a[...,10:12];available=q+arr-sent+a[...,8:10]*40
        caps=row[...,12:14];req=available/caps;allocated=np.minimum(req,np.array([.65,.35])*40)
        spare=np.maximum(0,40-allocated.sum(-1,keepdims=True));need=np.maximum(0,req-allocated)
        allocated+=np.minimum(need,spare*need/np.maximum(need.sum(-1,keepdims=True),1e-6));served=np.minimum(available,allocated*caps)
        prior=np.concatenate([np.log1p(np.maximum(0,available-served)),np.log1p(served),np.log1p(sent),np.maximum(0,available-served).sum(-1,keepdims=True)/384],-1)
        return dict(prior=prior,mu=prior+.5*np.tanh(out[...,:7]),sd=np.logaddexp(0,out[...,7:])+0.03,count=count,disp=disp,step=self.linear(d,'step_risk')[...,0],h=h,d=d)
    def risk(self,h,ds):return self.sigmoid(self.linear(np.concatenate([h,np.mean(ds,axis=0)],-1),'window_risk')[...,0])
