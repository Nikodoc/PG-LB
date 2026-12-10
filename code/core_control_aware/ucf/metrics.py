import numpy as np

def oscillation(flow, prev, c):
    net, old = flow-flow.transpose(1,0,2), prev-prev.transpose(1,0,2)
    mask = np.triu(np.ones(net.shape[:2],bool),1)[:,:,None]
    reversal = np.where((net*old < 0)&mask, np.minimum(abs(net),abs(old)),0).sum()/c.scale
    tv = abs(flow-prev).sum()/c.scale
    return float(reversal+c.omega_tv*tv), float(reversal), float(tv)

def quantile(values, p):
    # Empirical inverse CDF, preserves +inf for failed requests.
    if not values:
        return None
    x = sorted(values)
    return float(x[max(0,int(np.ceil(p*len(x)))-1)])

def summarize(sim):
    c=sim.c
    cohort=[r for r in sim.tape if c.warmup <= r.arrival < c.duration]
    critical=[r for r in cohort if r.bucket==0]
    latency=[sim.done.get(r.id,float('inf'))-r.arrival for r in critical]
    completed=[r for r in cohort if r.id in sim.done]
    fail=sum(sim.outcomes.get(r.id,True) for r in critical)
    window=[x for x in sim.history if c.warmup <= x['time'] < c.duration]
    twork=sum(r.work for r in sim.tape if r.bucket==1 and c.warmup <= sim.done.get(r.id,-1) < c.duration)
    n=len(cohort)
    return dict(requests=n, critical_requests=len(critical),
        critical_failure=fail/max(1,len(critical)),
        critical_p99_ms=quantile(latency,.99),critical_p95_ms=quantile(latency,.95),
        completed_critical_p99_ms=quantile([sim.done[r.id]-r.arrival for r in critical if r.id in sim.done],.99),
        critical_p99_normalized=quantile([x/c.deadline_l for x in latency],.99),
        mean_latency_ms=float(np.mean([sim.done[r.id]-r.arrival for r in completed])) if completed else None,
        rejected=sum(r.id in sim.rejected for r in cohort),
        throughput_work_per_ms=twork/(c.duration-c.warmup),
        cohort_completed=len(completed),unresolved=sum(r.id not in sim.outcomes for r in critical),
        migration_fraction=sum(sim.routes.get(r.id,r.source)!=r.source for r in cohort)/max(1,n),
        mean_front_ms=float(np.mean([sim.enqueued[r.id]-r.arrival for r in completed])) if completed else None,
        host_front_work=sum(sim.front_work.get(r.id,0) for r in cohort),
        host_busy_ms=sim.host_busy, dpu_busy_ms=sim.dpu_busy,
        balance=float(np.mean([x['balance'] for x in window])) if window else 0,
        oscillation=float(np.mean([x['oscillation'] for x in window])) if window else 0,
        reversal=float(np.mean([x['reversal'] for x in window])) if window else 0,
        flow_tv=float(np.mean([x['tv'] for x in window])) if window else 0,
        cost=float(np.mean([x['cost'] for x in window])) if window else 0,
        fallback=sim.fallback, credit_checks=sim.credit_checks,
        max_hops=max(sim.hops.values(),default=0), capacity_violations=sim.capacity_violations)
