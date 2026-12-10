"""Synthetic units: ms, normalized CPU work, KiB. Identical for all schedulers."""
from dataclasses import dataclass,asdict
import numpy as np
@dataclass(frozen=True)
class Config:
    nodes:int=8
    duration:float=2400.
    warmup:float=400.
    period:float=40.
    activation_delay:float=1.
    horizon:int=4
    degree:int=4
    load:float=.72
    burst:float=1.
    hotspot:float=3.0
    hotspot_cycles:int=10
    summary_delay:float=20.
    summary_loss:float=0.
    deadline_l:float=80.
    deadline_t:float=500.
    critical_fraction:float=.45
    cpu_front:float=.32
    dpu_front:float=.015
    cpu_delivery:float=.08
    dpu_delivery:float=.018
    propagation:float=.12
    link_rate:float=30.
    memory:float=384.
    slots:float=384.
    connections:float=384.
    cpu_window_factor:float=6.
    protection:float=.65
    safety:float=.05
    quota_unit:float=4.
    max_quota:float=40.
    max_summary_age:float=180.
    models:int=3
    particles:int=3
    epsilon:float=.01
    # Chosen on development/calibration trajectories before the release test.
    # This is the empirical tail fraction in Sec. 4.2, not a significance level.
    alpha:float=.3
    uncertainty_floor:float=.2
    risk_floor:float=.003
    theta:float=.001
    eta_q:float=.0005
    scale:float=40.
    weight_balance:float=.3
    weight_migration:float=.01
    weight_oscillation:float=.03
    weight_throughput:float=.5
    weight_terminal:float=.8
    omega_tv:float=.2
    gamma:float=.95
    candidate_budget:int=4
    control_comparison_ms:float=.025
    # Deployment-aware DPU table programming model used by Experiment 1.
    # All DPU policies share these values.  A changed semantic entry carries
    # target/quota/credit/version metadata and is programmed atomically.
    control_message_ms:float=.2
    table_entry_program_ms:float=.32
    table_entry_bytes:float=96.
    control_bandwidth_bytes_per_ms:float=2400.
    def dict(self): return asdict(self)
    def __post_init__(self):
        assert self.nodes>=4 and self.models>=2 and self.particles>=2
        assert self.horizon*self.period>=self.period+self.deadline_l
        assert self.warmup<self.duration and 0<self.activation_delay<self.period
        assert self.table_entry_program_ms>=0 and self.table_entry_bytes>=0
        assert self.control_bandwidth_bytes_per_ms>0

def neighbors(i,n,degree):
    return sorted({(i+d)%n for d in range(-degree//2,degree//2+1)}-{i})
def capacities(c):
    return [(0.65+.23*(i%4),1.35-.19*(i%4)) for i in range(c.nodes)]
