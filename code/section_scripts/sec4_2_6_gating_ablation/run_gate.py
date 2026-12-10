"""Paired closed-loop gate ablation for reviewer 1, comment 4.

Run from experiment/ with PYTHONPATH=. and the project virtual environment.
"""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.common import standard_job
from ucf.export import write_csv, write_json

OUTPUT = Path('results/revision_reviewer1_20261117/gate')
MODEL = 'artifacts/model_release'
CALIBRATION = 'artifacts/calibration_narrow'
GROUP = '07_gate_closed_loop'
MODES = {'full': 'UCF-MAS', 'no_uncertainty': 'No-uncertainty', 'no_gate': 'CF-mean'}
DELAYS = (20, 140)
SEEDS = tuple(range(28000, 28006))
LOADS = (0.60, 0.72, 0.85)


def run_one(delay, mode, seed):
    case = f'delay_{delay}'
    policy = MODES[mode]
    knobs = dict(duration=1280.0, warmup=240.0, summary_delay=delay,
                 load=LOADS[seed % 3], hotspot=3.0, burst=2.0)
    row = standard_job((GROUP, case, knobs, policy, seed, MODEL, CALIBRATION, str(OUTPUT)))
    folder = OUTPUT / GROUP / case / policy / str(seed)
    with (folder / 'compiled_tables.csv').open() as file:
        plans = {}
        for line in csv.DictReader(file):
            epoch = int(line['epoch'])
            plan = plans.setdefault(epoch, {})
            plan[line['source'], line['bucket']] = (line['target'], line['quota'])
    epochs = sorted(plans)
    updates = [
        sum(plan[key] != prior[key] for key in plan)
        for a, b in zip(epochs, epochs[1:])
        for prior, plan in [(plans[a], plans[b])]
    ]
    with (folder / 'control_timing.csv').open() as file:
        timing = {}
        comparisons = {}
        for line in csv.DictReader(file):
            epoch = int(line['epoch'])
            timing[epoch] = max(timing.get(epoch, 0), float(line['virtual_ms']))
            comparisons[epoch] = comparisons.get(epoch, 0) + int(line['candidates'])
    return dict(row, mode=mode, delay_ms=delay, load=knobs['load'], burst=knobs['burst'],
                transitions=len(updates), table_updates_per_cycle=sum(updates) / len(updates),
                modeled_planning_ms=sum(timing.values()) / len(timing),
                proposal_comparisons_per_cycle=sum(comparisons.values()) / len(comparisons),
                tape_sha256=json.loads((folder / 'provenance.json').read_text())['tape_sha256'])


def main():
    used = [*Path('ucf').glob('*.py'), Path('experiments/common.py'),
            *Path(MODEL).glob('*'), Path(CALIBRATION) / 'calibration.json']
    frozen = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in used if p.is_file()}
    stamp = OUTPUT / 'frozen_inputs.json'
    if stamp.exists() and json.loads(stamp.read_text()) != frozen:
        raise RuntimeError('Existing experiment was run with different input files')
    write_json(stamp, frozen)
    tasks = [(delay, mode, seed) for delay in DELAYS for seed in SEEDS for mode in MODES]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(run_one, *job): job for job in tasks}
        for completed in as_completed(pending):
            row = completed.result()
            assert row['path'] == 'DPU' and row['unresolved'] == 0
            assert row['capacity_violations'] == 0 and row['max_hops'] <= 1
            rows.append(row)
            write_csv(OUTPUT / 'seed_results.csv',
                      sorted(rows, key=lambda x: (x['delay_ms'], x['mode'], x['seed'])))
            print(f"{len(rows)}/{len(tasks)} {pending[completed]} finished", flush=True)
    for delay in DELAYS:
        for seed in SEEDS:
            paired = [r for r in rows if r['delay_ms'] == delay and r['seed'] == seed]
            assert len(paired) == len(MODES)
            assert len({r['tape_sha256'] for r in paired}) == 1
    write_json(OUTPUT / 'integrity.json',
               dict(simulation_runs=len(rows), paired_groups=len(DELAYS) * len(SEEDS),
                    same_tape=True, path='DPU', unresolved_critical=0, capacity_violations=0))


if __name__ == '__main__':
    main()
