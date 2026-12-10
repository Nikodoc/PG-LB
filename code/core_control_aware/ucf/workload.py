from dataclasses import dataclass, asdict
import hashlib, json
import numpy as np
from .config import capacities
from .randomness import rng_for

@dataclass(frozen=True)
class Request:
    id: int
    arrival: float
    source: int
    bucket: int
    work: float
    deadline: float
    service_noise: float
    size: float

    @property
    def resources(self):
        return np.array([self.work, self.work, self.work, self.work, self.size])


def generate(c, seed):
    """Piecewise Poisson arrivals; alternating hotspots; lognormal service noise.

    Generation is independent of all scheduling decisions. Per-request service
    noise is a base external variate, multiplied by the chosen node's speed.
    """
    r = rng_for(seed, 'arrivals')
    speed = np.mean(capacities(c))
    out = []
    for epoch in range(int(np.ceil(c.duration/c.period))):
        # Hotspot lasts 4 control cycles, then moves to the next heterogeneous node.
        hot = (epoch//c.hotspot_cycles) % c.nodes
        weights = np.ones(c.nodes)
        weights[hot] = c.hotspot
        weights /= weights.mean()
        factor = c.burst if epoch % 10 in (4, 5) else 1.0
        for source in range(c.nodes):
            rate = c.load*speed*weights[source]*factor/(.6*c.critical_fraction+1.3*(1-c.critical_fraction))
            count = r.poisson(rate*c.period)
            for _ in range(count):
                a = epoch*c.period + r.uniform(0, c.period)
                if a >= c.duration:
                    continue
                b = int(r.random() >= c.critical_fraction)
                work = float(r.uniform(.35, .85) if b == 0 else r.uniform(.8, 1.8))
                out.append((a, source, b, work, float(r.lognormal(-.5*.3**2,.3))))
    out.sort()
    return tuple(Request(k,a,s,b,w,c.deadline_l if b==0 else c.deadline_t,z,2*w)
                 for k,(a,s,b,w,z) in enumerate(out))

def tape_hash(tape):
    return hashlib.sha256(json.dumps([asdict(r) for r in tape], sort_keys=True).encode()).hexdigest()
