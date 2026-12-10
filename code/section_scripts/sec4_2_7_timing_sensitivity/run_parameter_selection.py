"""Check sensitivity around the Fig. 4 load-0.88 reference configuration."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from statistics import mean
import hashlib
import json
import sys

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[2]
RELEASE = EXPERIMENT / 'release_bundle/UCF-MAS_完整方案仿真_五组实验'
FIG4 = RELEASE / 'results/final_experiment1_control_aware'
MODEL = RELEASE / 'artifacts/model_release'
CALIBRATION = RELEASE / 'artifacts/calibration_alpha30_control'
sys.path.insert(0, str(RELEASE))

from experiments.common import standard_job
from ucf.config import Config
from ucf.export import write_csv, write_json
from ucf.workload import generate, tape_hash

METHODS = ('UCF-MAS', 'P2C-DPU', 'Greedy-DPU')
SEEDS = tuple(range(30000, 30006))
SETTINGS = dict(load=.88, burst=1., duration=1200., warmup=240.)
SCENARIOS = {
    'reference': {},
    'dpu_path_75pct': {'dpu_front': .01125, 'dpu_delivery': .0135},
    'dpu_path_125pct': {'dpu_front': .01875, 'dpu_delivery': .0225},
    'program_028ms': {'table_entry_program_ms': .28},
    'program_036ms': {'table_entry_program_ms': .36},
}
METRICS = ('mean_latency_ms', 'throughput_work_per_ms', 'critical_failure',
           'control_timeouts_per_cycle', 'table_updates_per_cycle')


def config(scenario):
    return replace(Config(), **(SETTINGS | SCENARIOS[scenario]))


def execute(job):
    scenario, method, seed = job
    source = FIG4 / '01_scheduling' / 'load_88' / method / str(seed)
    baseline_config = json.loads((source / 'config.json').read_text())
    assert baseline_config == config('reference').dict()
    reference_hash = json.loads((source / 'provenance.json').read_text())['tape_sha256']
    if scenario == 'reference':
        result = json.loads((source / 'row.json').read_text())
        assert tape_hash(generate(config(scenario), seed)) == reference_hash
    else:
        result = standard_job(('01_scheduling', scenario, SETTINGS | SCENARIOS[scenario],
                               method, seed, MODEL, CALIBRATION, OUT/'runs'))
        folder = OUT/'runs/01_scheduling'/scenario/method/str(seed)
        assert json.loads((folder/'config.json').read_text()) == config(scenario).dict()
        assert json.loads((folder/'provenance.json').read_text())['tape_sha256'] == reference_hash
    assert result['path'] == 'DPU' and not result['capacity_violations'] and not result['unresolved']
    assert result['max_hops'] <= 1
    controls = config(scenario)
    return dict(scenario=scenario, policy=method, seed=seed, tape_sha256=reference_hash,
                dpu_front_ms=controls.dpu_front, dpu_delivery_ms=controls.dpu_delivery,
                programming_ms=controls.table_entry_program_ms, **{m:result[m] for m in METRICS})


def main():
    frozen = json.loads((FIG4/'frozen_inputs.json').read_text())
    for name, expected in frozen.items():
        assert hashlib.sha256((RELEASE/name).read_bytes()).hexdigest() == expected, name
    jobs = [(case,method,seed) for case in SCENARIOS for method in METHODS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(execute, job) for job in jobs]
        for count, task in enumerate(as_completed(tasks), 1):
            rows.append(task.result())
            if count % 18 == 0:
                print(f'Checked {count}/{len(jobs)} runs', flush=True)
    assert len({(row['scenario'],row['policy'],row['seed']) for row in rows}) == len(jobs)
    rows.sort(key=lambda r:(r['scenario'],r['policy'],r['seed']))
    write_csv(OUT/'runs_summary.csv', rows)
    summary = []
    for case in SCENARIOS:
        for method in METHODS:
            group = [r for r in rows if r['scenario']==case and r['policy']==method]
            measured = {m:mean(r[m] for r in group) for m in METRICS}
            summary.append(dict(scenario=case,policy=method,n=len(group),**measured))
    write_csv(OUT/'parameter_summary.csv', summary)
    write_json(OUT/'provenance.json', {
        'base': 'Fig. 4 load_88, DPU strategies',
        'scenarios': SCENARIOS, 'seeds': SEEDS,
        'original_fig4_reference_rows':18, 'new_runs':72,
        'params_and_exogenous_trace_verified_per_run':True,
    })
    for row in summary:
        print(row['scenario'],row['policy'],*[round(row[m],6) for m in METRICS],flush=True)


if __name__ == '__main__':
    main()
