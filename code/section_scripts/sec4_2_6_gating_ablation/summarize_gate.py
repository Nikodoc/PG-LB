"""Summarize audited candidate counts and the paired closed-loop gate comparison."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import mean, stdev

from ucf.export import write_csv

OUTPUT = Path('results/revision_reviewer1_20261117/gate')
AUDIT = Path('results/final_delivery/05_uncertainty')
MODES = ('full', 'no_uncertainty', 'no_gate')


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def summarize_audit():
    rows = []
    for delay in (20, 60, 100, 140):
        data = [
            row
            for path in sorted((AUDIT / f'delay_{delay}').glob('*/paired_candidates.csv'))
            for row in read_csv(path)
        ]
        assert len({row['seed'] for row in data}) == 12
        for mode in MODES:
            accepted = [float(row['true_delta']) for row in data if row[f'{mode}_eligible'] == 'True']
            harms = [delta for delta in accepted if delta < 0]
            rows.append(dict(
                delay_ms=delay, gate=mode, candidates=len(data), accepted=len(accepted),
                harmful_accepted=len(harms), accepted_pct=100 * len(accepted) / len(data),
                harmful_pct_of_accepted=100 * len(harms) / len(accepted),
                harmful_pct_of_all=100 * len(harms) / len(data),
                mean_delta_if_accepted=mean(accepted),
                mean_negative_magnitude_if_harmful=-mean(harms),
                total_delta=sum(accepted),
            ))
    write_csv(OUTPUT / 'table3_supplement.csv', rows)


def close_loop():
    if not (OUTPUT / 'integrity.json').exists():
        return
    data = read_csv(OUTPUT / 'seed_results.csv')
    metrics = (
        'critical_failure', 'critical_p95_ms', 'critical_p99_ms',
        'completed_critical_p99_ms', 'throughput_work_per_ms',
        'mean_latency_ms', 'table_updates_per_cycle', 'oscillation',
        'modeled_planning_ms', 'proposal_comparisons_per_cycle',
    )
    rows = []
    for delay in (20, 140):
        for mode in MODES:
            subset = [row for row in data if int(row['delay_ms']) == delay and row['mode'] == mode]
            assert len(subset) == 6
            row = dict(delay_ms=delay, gate=mode, independent_seeds=len(subset))
            for metric in metrics:
                values = [float(x[metric]) for x in subset]
                if metric == 'critical_failure':
                    values = [100 * v for v in values]
                row[f'{metric}_mean'] = mean(values)
                row[f'{metric}_sd'] = stdev(values) if all(map(math.isfinite, values)) else None
                if not all(map(math.isfinite, values)):
                    row[f'{metric}_infinite_seed_count'] = sum(math.isinf(v) for v in values)
            row['all_class_rejection_pct'] = 100 * sum(int(x['rejected']) for x in subset) / sum(int(x['requests']) for x in subset)
            rows.append(row)
    write_csv(OUTPUT / 'closed_loop_summary.csv', rows)
    paired = []
    for delay in (20, 140):
        by_seed = defaultdict(dict)
        for row in data:
            if int(row['delay_ms']) == delay:
                by_seed[row['seed']][row['mode']] = row
        for mode in ('no_uncertainty', 'no_gate'):
            row = dict(delay_ms=delay, difference=f'full minus {mode}')
            for metric in metrics:
                vals = [
                    (float(x['full'][metric]), float(x[mode][metric]))
                    for x in by_seed.values()
                ]
                diff = [a - b for a, b in vals if math.isfinite(a) and math.isfinite(b)]
                if metric == 'critical_failure':
                    diff = [100 * x for x in diff]
                row[f'{metric}_mean_diff'] = mean(diff) if diff else None
                row[f'{metric}_paired_n'] = len(diff)
                row[f'{metric}_n_full_lower'] = sum(a < b for a, b in vals)
            paired.append(row)
    write_csv(OUTPUT / 'closed_loop_paired.csv', paired)


if __name__ == '__main__':
    summarize_audit()
    close_loop()
