# The release study includes supported medium load, high load, and the overload
# edge.  Training trajectories cover 0.50--0.95, so these are interpolation
# points rather than post-hoc out-of-support stressors.
CASES=[(f'load_{int(x*100)}',dict(load=x,duration=1200.,warmup=240.))
       for x in (.60,.66,.72,.78,.84,.88)]
# Keep the original CPU baselines and add path-matched DPU variants.  The
# suffixed names are publication labels; common.policy() resolves them to the
# same scheduling decisions, while standard_job() selects the execution path.
POLICIES=['Local','P2C','P2C-DPU','Greedy','Greedy-DPU','UCF-MAS']
