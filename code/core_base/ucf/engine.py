"""Heap-based, non-preemptive DES; same engine runs factual and paired branches."""
from dataclasses import dataclass, field
import copy, heapq
import numpy as np
from .config import capacities, neighbors
from .metrics import oscillation
from .randomness import rng_for

@dataclass
class Node:
    queues: list = field(default_factory=lambda:[[],[],[]]) # front, L, T
    busy: bool = False
    task: object = None
    until: float = 0.0
    share_debt: float = 0.0
    resident: np.ndarray = field(default_factory=lambda:np.zeros(3))
    used: np.ndarray = field(default_factory=lambda:np.zeros(2))

@dataclass(frozen=True)
class Action:
    target: int
    quota: float = 0.0

@dataclass
class Entry:
    action: Action
    remaining: float
    credit: np.ndarray
    epoch: int
    activation: float
    expiry: float

class Simulator:
    def __init__(self, c, tape, seed, path='DPU', record=True, replay_routes=None):
        self.c,self.tape,self.seed,self.path=c,tape,seed,path
        self.requests={r.id:r for r in tape}
        self.nodes=[Node() for _ in range(c.nodes)]
        self.speeds=capacities(c)
        self.events=[]; self.seq=0; self.time=0.; self.epoch=-1
        self.done={}; self.outcomes={}; self.rejected=set(); self.enqueued={}
        self.routes={}; self.hops={}; self.front_work={}; self.records=[]
        self.record=record; self.replay_routes=replay_routes
        self.tables={}; self.grants={}; self.previous={}
        self.flow=np.zeros((c.nodes,c.nodes,2)); self.old_flow=self.flow.copy()
        self.history=[]; self.interval_details=[]; self.snapshot_history=[]; self.visible={}
        self.dpu_until=np.zeros(c.nodes); self.link_until={}
        self.host_busy=0.; self.dpu_busy=0.; self.fallback=0; self.credit_checks=0
        self.capacity_violations=0; self.new_outcomes=[]; self.new_twork=0.; self.resolution_ids=[]; self.completed_t_nodes=np.zeros(c.nodes)
        self.arrival_count=np.zeros((c.nodes,2)); self.complete_work=np.zeros((c.nodes,2))
        self.arrival_work=np.zeros((c.nodes,2)); self.last_arrivals=self.arrival_work.copy(); self.demand=np.ones((c.nodes,2))
        for r in tape:
            self.push(r.arrival,'arrival',r.id)
            if r.bucket==0:
                self.push(r.arrival+r.deadline,'deadline',r.id)

    def clone(self):
        # Share immutable external tape; all mutable state is deep-copied.
        memo={id(self.tape):self.tape, id(self.requests):self.requests, id(self.c):self.c}
        return copy.deepcopy(self,memo)

    def push(self,t,kind,data):
        self.seq+=1
        # Completions at exactly the deadline precede deadline resolution.
        priority=1 if kind=='deadline' else 0
        heapq.heappush(self.events,(t,priority,self.seq,kind,data))

    def run_until(self,end):
        while self.events and self.events[0][0] <= end+1e-10:
            t,_,_,kind,data=heapq.heappop(self.events)
            self.time=t
            if kind=='arrival': self.arrive(self.requests[data])
            elif kind=='front_done': self.route(self.requests[data])
            elif kind=='delivery': self.queue_cpu(data[0],'delivery',data[1])
            elif kind=='cpu_done': self.finish_cpu(data)
            elif kind=='deadline': self.resolve(data,True)
            elif kind=='summary':
                source,target,stamp,payload=data
                old=self.visible.get((target,source))
                if old is None or stamp>=old[0]: self.visible[(target,source)]=(stamp,payload)
        self.time=end

    def resolve(self,rid,failed):
        if rid not in self.outcomes:
            self.outcomes[rid]=bool(failed)
            if self.requests[rid].bucket==0:
                self.new_outcomes.append(bool(failed)); self.resolution_ids.append((rid,bool(failed)))

    def arrive(self,r):
        self.arrival_work[r.source,r.bucket]+=r.work
        self.arrival_count[r.source,r.bucket]+=1
        if self.path=='CPU':
            if self.c.cpu_front==0: self.route(r)
            else: self.queue_cpu(r.source,'front',r.id)
        else:
            start=max(self.time,self.dpu_until[r.source])
            self.dpu_until[r.source]=start+self.c.dpu_front
            self.dpu_busy+=self.c.dpu_front
            self.push(self.dpu_until[r.source],'front_done',r.id)

    def queue_cpu(self,node,stage,rid):
        r=self.requests[rid]
        q=0 if stage!='service' else r.bucket+1
        key=r.arrival+r.deadline if q==1 else self.time
        heapq.heappush(self.nodes[node].queues[q],(key,rid,stage))
        if stage=='service': self.enqueued[rid]=self.time
        self.start_cpu(node)

    def start_cpu(self,node):
        nd=self.nodes[node]
        if nd.busy: return
        qs=nd.queues
        if qs[0]: q=0
        elif qs[1] and qs[2]: q=1 if nd.share_debt<=0 else 2
        elif qs[1]: q=1; nd.share_debt=0.
        elif qs[2]: q=2; nd.share_debt=0.
        else: return
        _,rid,stage=heapq.heappop(qs[q]); r=self.requests[rid]
        if stage=='front': duration=self.c.cpu_front
        elif stage=='delivery': duration=self.c.cpu_delivery if self.path=='CPU' else self.c.dpu_delivery
        else:
            duration=r.work*r.service_noise/self.speeds[node][r.bucket]
            nd.share_debt+=duration*(.35 if q==1 else -.65)
        if stage!='service': self.front_work[rid]=self.front_work.get(rid,0.)+duration
        nd.busy=True; nd.task=(rid,stage); nd.until=self.time+duration
        self.host_busy+=duration
        self.push(nd.until,'cpu_done',node)

    def finish_cpu(self,node):
        nd=self.nodes[node]; rid,stage=nd.task; r=self.requests[rid]
        nd.busy=False; nd.task=None
        if stage=='front': self.route(r)
        elif stage=='delivery': self.queue_cpu(node,'service',rid)
        else:
            self.done[rid]=self.time
            self.complete_work[node,r.bucket]+=r.work
            self.resolve(rid,self.time-r.arrival>r.deadline+1e-9)
            nd.resident-=r.resources[:3]
            if r.bucket==1:
                self.new_twork+=r.work; self.completed_t_nodes[node]+=r.work
        self.start_cpu(node)

    def capacity(self,j):
        c=self.c
        return np.array([c.memory,c.slots,c.connections,
                         c.period*float(np.mean(self.speeds[j]))*c.cpu_window_factor,
                         c.period*c.link_rate])*(1-c.safety)

    def reserved(self,j):
        return sum((v for (src,dst,b),v in self.grants.items() if dst==j),np.zeros(5))

    def admit_local(self,r):
        nd=self.nodes[r.source]
        avail=self.capacity(r.source)-np.r_[nd.resident,nd.used]-self.reserved(r.source)
        if np.any(r.resources>avail+1e-8): return False
        nd.resident+=r.resources[:3]; nd.used+=r.resources[3:]
        return True

    def route(self,r):
        c=self.c; src=r.source; dst=src
        entry=self.tables.get((src,r.bucket)); valid=False
        if entry is not None:
            a=entry.action; key=(src,a.target,r.bucket)
            valid=(a.target!=src and entry.epoch==self.epoch and
                   entry.activation<=self.time<entry.expiry and
                   entry.remaining+1e-9>=r.work and key in self.grants and
                   np.all(self.grants[key]+1e-9>=r.resources) and self.hops.get(r.id,0)==0)
        if self.replay_routes is not None:
            # Controlled path-only experiment: fixed per-request routes; resource
            # admission still checked. No planner/credit effect can change a route.
            dst=self.replay_routes[r.id]
            nd=self.nodes[dst]
            if np.any(np.r_[nd.resident,nd.used]+r.resources>self.capacity(dst)+1e-8):
                self.rejected.add(r.id); self.resolve(r.id,True); return
            nd.resident+=r.resources[:3]; nd.used+=r.resources[3:]
        elif valid:
            dst=entry.action.target; key=(src,dst,r.bucket)
            entry.remaining-=r.work; self.grants[key]-=r.resources
            entry.credit=self.grants[key].copy()
            nd=self.nodes[dst]; nd.resident+=r.resources[:3]; nd.used+=r.resources[3:]
            self.credit_checks+=1
        else:
            if entry and entry.action.target!=src: self.fallback+=1
            if not self.admit_local(r):
                self.rejected.add(r.id); self.resolve(r.id,True); return
        self.routes[r.id]=dst; self.hops[r.id]=int(dst!=src)
        self.audit_capacity(dst)
        if dst!=src:
            self.flow[src,dst,r.bucket]+=r.work
            edge=(src,dst); start=max(self.time,self.link_until.get(edge,0.))
            self.link_until[edge]=start+r.size/c.link_rate
            self.push(self.link_until[edge]+c.propagation,'delivery',(dst,r.id))
        else: self.queue_cpu(dst,'delivery',r.id)

    def audit_capacity(self,j):
        nd=self.nodes[j]
        if np.any(np.r_[nd.resident,nd.used]+self.reserved(j)>self.capacity(j)+1e-7):
            self.capacity_violations+=1
            raise AssertionError('resource overcommit')

    def queue_work(self,j):
        result=np.zeros(2); nd=self.nodes[j]
        for q in (1,2):
            result[q-1]=sum(self.requests[rid].work for _,rid,_ in nd.queues[q])
        if nd.task and nd.task[1]=='service':
            r=self.requests[nd.task[0]]
            result[r.bucket]+=max(0,nd.until-self.time)*self.speeds[j][r.bucket]
        return result

    def deadline_hist(self):
        hist=np.zeros((self.c.nodes,3))
        for j,nd in enumerate(self.nodes):
            ids=[rid for _,rid,_ in nd.queues[1]]
            if nd.task and nd.task[1]=='service' and self.requests[nd.task[0]].bucket==0: ids.append(nd.task[0])
            for rid in ids:
                r=self.requests[rid]; slack=r.arrival+r.deadline-self.time
                hist[j,0 if slack<self.c.period else (1 if slack<2*self.c.period else 2)]+=1
        return hist

    def snapshot(self):
        return {'queue':np.array([self.queue_work(j) for j in range(self.c.nodes)]),
                'arrivals':self.arrival_work.copy(),
                'counts':self.arrival_count.copy(), 'completed':self.complete_work.copy(),
                'deadlines':self.deadline_hist(),
                'pressure':np.array([max((np.r_[n.resident,n.used]+self.reserved(j))/self.capacity(j))
                                     for j,n in enumerate(self.nodes)])}

    def boundary(self,epoch):
        """Expire unused credit, retain resident/in-flight occupancy, renew window.

        CPU/network credits are cumulative within activation-aligned windows;
        completion only releases the three resident resource dimensions.
        """
        c=self.c
        if self.epoch>=0:
            snap=self.snapshot()
            o,rev,tv=oscillation(self.flow,self.old_flow,c)
            balance=float(np.var(snap['pressure']))
            fail=float(np.mean(self.new_outcomes)) if self.new_outcomes else 0.
            migration=self.flow.sum()/c.scale
            cost=(c.weight_balance*balance+c.weight_migration*migration+c.weight_oscillation*o
                  +fail-c.weight_throughput*self.new_twork/c.scale)
            self.history.append(dict(time=self.time-c.period,balance=balance,oscillation=o,
                reversal=rev,tv=tv,cost=cost,failures=sum(self.new_outcomes),
                resolved=len(self.new_outcomes),throughput=self.new_twork,migration=migration))
            self.interval_details.append(dict(pressure=snap['pressure'].copy(),flow=self.flow.copy(),
                old_flow=self.old_flow.copy(),resolved=self.resolution_ids.copy(),completed=self.completed_t_nodes.copy()))
            self.resolution_ids=[]; self.completed_t_nodes.fill(0)
            self.old_flow=self.flow.copy(); self.flow.fill(0)
            self.new_outcomes=[]; self.new_twork=0.
            self.demand=.5*self.demand+.5*np.maximum(self.arrival_work,1.)
        snap=self.snapshot()
        if self.record: self.snapshot_history.append((self.time,snap))
        for j in range(c.nodes):
            for i in neighbors(j,c.nodes,c.degree):
                rng=rng_for(self.seed,'summary',epoch,j,i)
                if rng.random()>=c.summary_loss:
                    payload={k:v[j].copy() for k,v in snap.items()}
                    self.push(self.time+c.summary_delay,'summary',(j,i,self.time,payload))
        self.last_arrivals=snap['arrivals'].copy()
        self.arrival_work.fill(0); self.arrival_count.fill(0); self.complete_work.fill(0); self.epoch=epoch
        self.grants={}
        for nd in self.nodes: nd.used.fill(0)
        # Credits are confirmed by targets; consumers see only their own grants.
        for j in range(c.nodes):
            nd=self.nodes[j]
            available=np.maximum(0,self.capacity(j)*(1-c.protection)-np.r_[nd.resident,nd.used])
            sources=neighbors(j,c.nodes,c.degree)
            total=sum(self.demand[i,b] for i in sources for b in range(2))
            for i in sources:
                for b in range(2):
                    self.grants[i,j,b]=available*(self.demand[i,b]/total)
        if self.replay_routes is not None: self.grants={}
        self.run_until(self.time) # Deliver zero-delay summaries.

    def legalize(self,i,b,a):
        if a.target==i or a.target not in neighbors(i,self.c.nodes,self.c.degree): return Action(i)
        grant=self.grants.get((i,a.target,b),np.zeros(5))
        # Resource requirements per unit work are exactly (1,1,1,1,2).
        q=min(a.quota,self.c.max_quota,float(np.min(grant/np.array([1,1,1,1,2]))))
        q=np.floor((q+1e-9)/self.c.quota_unit)*self.c.quota_unit
        return Action(a.target,float(q)) if q>0 else Action(i)

    def install(self,actions):
        # Validate full table before atomic replacement; never silently trim.
        new={}
        for i in range(self.c.nodes):
            for b in range(2):
                a=actions.get((i,b),Action(i))
                if self.legalize(i,b,a)!=a: raise ValueError('compiled action differs from evaluated action')
                new[i,b]=Entry(a,a.quota,self.grants.get((i,a.target,b),np.zeros(5)).copy(),
                    self.epoch,self.time,self.time+self.c.period)
        self.tables=new; self.previous={k:v.action for k,v in new.items()}

    def observation(self,i):
        ids=[i]+neighbors(i,self.c.nodes,self.c.degree)
        q=[]; arrivals=[]; ages=[]; missing=[]
        for j in ids:
            if j==i:
                q.append(self.queue_work(j)); arrivals.append(self.last_arrivals[j]); ages.append(0.); missing.append(False)
            elif (i,j) in self.visible:
                stamp,payload=self.visible[i,j]
                q.append(payload['queue']); arrivals.append(payload['arrivals']); ages.append(self.time-stamp); missing.append(False)
            else:
                q.append(np.zeros(2)); arrivals.append(np.zeros(2)); ages.append(self.c.max_summary_age+1); missing.append(True)
        return dict(ids=ids,queue=np.array(q),arrivals=np.array(arrivals),age=np.array(ages),missing=np.array(missing))

    def run(self,policy,observer=None):
        epoch=0
        while epoch*self.c.period+self.c.activation_delay < self.c.duration:
            self.run_until(epoch*self.c.period+self.c.activation_delay)
            self.boundary(epoch)
            if observer: observer(self)
            actions=policy.actions(self)
            self.install(actions)
            epoch+=1
        self.run_until(epoch*self.c.period+self.c.activation_delay)
        self.boundary(epoch)
        self.install({})
        # Continue all arrivals' results and completion times: no right censoring.
        while self.events:
            self.run_until(self.events[0][0])
        return self

    def paired(self,reference,candidate,horizon=None,source=None,rollout=None):
        """Same complete state, immutable tape, service variates, and rollout rule.

        This oracle is ONLY for calibration/audit, never called by online policy.
        """
        from .policies import Greedy
        h=horizon or self.c.horizon
        if h*self.c.period<self.c.period+self.c.deadline_l: raise ValueError('short cohort horizon')
        region=list(range(self.c.nodes)) if source is None else [source]+neighbors(source,self.c.nodes,self.c.degree)
        ids={r.id for r in self.tape if r.arrival<=self.time and r.id not in self.outcomes and r.bucket==0 and self.routes.get(r.id,r.source) in region}
        ids.update(r.id for r in self.tape if r.bucket==0 and r.source in region and self.time<r.arrival<=self.time+self.c.period)
        results=[]
        for action in (reference,candidate):
            branch=self.clone(); branch.record=False
            start=len(branch.history); start_t=branch.time
            branch.install(action)
            for step in range(h):
                branch.run_until(start_t+(step+1)*self.c.period)
                branch.boundary(self.epoch+step+1)
                if step<h-1: branch.install((rollout or Greedy()).actions(branch))
            costs=[]
            for detail in branch.interval_details[start:]:
                flow=detail['flow'][region][:,region,:]; old=detail['old_flow'][region][:,region,:]
                o,_,_=oscillation(flow,old,self.c)
                resolved=[failed for rid,failed in detail['resolved'] if branch.requests[rid].source in region]
                fail=float(np.mean(resolved)) if resolved else 0.
                cost=self.c.weight_balance*float(np.var(detail['pressure'][region]))
                cost+=self.c.weight_migration*flow.sum()/self.c.scale+self.c.weight_oscillation*o+fail
                cost-=self.c.weight_throughput*detail['completed'][region].sum()/self.c.scale
                costs.append(cost)
            cost=sum(self.c.gamma**k*x for k,x in enumerate(costs))
            cost+=self.c.gamma**h*self.c.weight_terminal*sum(branch.queue_work(j).sum() for j in region)/self.c.scale
            # Existing critical requests before routing are included as well.
            risk=sum(branch.outcomes.get(rid,True) for rid in ids)/len(ids) if ids else None
            results.append(dict(cost=cost,risk=risk,cohort=sorted(ids)))
        return dict(delta=results[0]['cost']-results[1]['cost'],reference=results[0],candidate=results[1])
