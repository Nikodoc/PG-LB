"""Burst-load robustness with a fixed background load and burst schedule."""

BURSTS = (1.00, 1.15, 1.30, 1.45, 1.60, 1.75)
CASES = [
    (f"burst_{factor:.2f}", {
        "load": .84,
        "burst": factor,
        "duration": 1200.,
        "warmup": 240.,
    })
    for factor in BURSTS
]
POLICIES = ["Local", "P2C", "Greedy", "UCF-MAS"]
