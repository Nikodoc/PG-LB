from pathlib import Path
from statistics import mean
from collections import Counter, defaultdict
from itertools import chain
import csv
import json
import math
import random

WORK = Path('/Users/lsk/Desktop/论文/experiment')
AUDIT = WORK / 'results/final_delivery/05_uncertainty'
ARCH = WORK / 'results/architecture_comparison/06_architecture'
FIG4 = WORK / 'release_bundle/UCF-MAS_完整方案仿真_五组实验/results/final_experiment1_control_aware/01_scheduling/load_88'
REV = WORK / 'results/revision_reviewer1_20261117'

def read_files(paths):
    for f in sorted(paths):
        with f.open() as stream:
            yield from csv.DictReader(stream)

def quantile(data, p):
    vals = sorted(data)
    return vals[math.ceil(p*len(vals))-1]

def pooled_score(groups, agg=None, boot=20000):
    if agg is None:
        agg = lambda pairs: [sum(x) for x in zip(*pairs)]
    orig = agg(groups)
    r = random.Random(27180)
    ratio = []
    for _ in range(boot):
        nn,dd = agg(r.choices(groups,k=len(groups)))
        if dd:
            ratio.append(nn/dd)
    return orig, [round(100*x,4) for x in (orig[0]/orig[1],quantile(ratio,.025),quantile(ratio,.975))]

rows = list(read_files(AUDIT.glob('delay_*/*/paired_candidates.csv')))
def report_risk(delay, t1=0., t2=.01, filt=lambda x:True):
    s = defaultdict(lambda:[0,0])
    rows_filtered = [x for x in rows if not delay or int(x['delay'])==delay]
    for x in rows_filtered:
        v = s[x['seed']]
        if x['active']=='True' and int(x['cohort_n'])>0 and t1 <= float(x['risk']) <= t2 and filt(x):
            v[0] += float(x['true_risk'])>.01
            v[1] += 1
    print(delay, t1, t2, len(s), pooled_score(list(s.values())), sep=' | ')

for detail_delay in (20,60,100,140,0):
    report_risk(detail_delay)
report_risk(0,t1=.005)
report_risk(0, filt=lambda x:x['full_eligible']=='True')
print('ALL',len(rows),Counter(x['full_reason'] for x in rows))
for case, group in sorted({(x['horizon'],x['delay']) for x in rows}):
    vals=[x for x in rows if x['delay']==group and x['horizon']==case]
    print('audit',group,'states',len({x['state'] for x in vals}),'proposal risk',sum(float(x['risk'])*float(x['cohort_n']) for x in vals)/sum(float(x['cohort_n']) for x in vals),'assessed risk',sum(float(x['true_risk'])*float(x['cohort_n']) for x in vals)/sum(float(x['cohort_n']) for x in vals))
print('Figure 4 PG-LB rejection reasons', Counter(x['reason'] for x in read_files((FIG4/'UCF-MAS').glob('*/decisions.csv'))))
for n in [8,16,24]:
    for policy in ['Local','Distributed-PG-LB','Central-Ideal','Central-Budgeted']:
        subset=ARCH/f'nodes_{n}'/policy
        ms=[json.loads(y.read_text()) for y in subset.glob('*/metrics.json')]
        if not ms:continue
        evals=list(read_files(subset.glob('*/decisions.csv')))
        print(n, policy, 'whole rejection %', round(100*sum(x['rejected'] for x in ms)/sum(x['requests'] for x in ms),3), 'critP95', round(mean(float(x['critical_p95_ms']) for x in ms),3), 'critP99 infinite', sum(math.isinf(float(x['critical_p99_ms'])) for x in ms), 'critP99 complete', round(mean(float(x['completed_critical_p99_ms']) for x in ms),3), 'reason',len(evals),Counter(x['reason'] for x in evals))
        if evals:
            r=[x for x in evals if x['active']=='True']
            print('  active',len(r),'qos pred<=1%',sum(float(x['risk'])<=.01 for x in r),'ref pred>1%',sum(float(x['ref_risk'])>.01 for x in r),'entry accepted',sum(x['accepted']=='True' for x in r))
    if n<=0: break

for n in ('UCF-MAS','P2C-DPU','Greedy-DPU'):
    rows_t = list(read_files((FIG4/n).glob('*/table_update_timing.csv')))
    for basis,xs in [('all',rows_t),('proposed',[x for x in rows_t if int(x['proposed_updates'])>0])]:
        v = [float(x['control_ms']) for x in xs]
        print('Fig4 timing',n,basis,len(v),*(round(x,6) for x in (mean(v),quantile(v,.95),quantile(v,.99),max(v),100*sum(x['timeout']=='True' for x in xs)/len(xs))))

for r in read_files([REV/'gate/closed_loop_summary.csv']):
    print('Gate burst2.00',r['delay_ms'],r['gate'],round(float(r['mean_latency_ms_mean']),3),round(float(r['modeled_planning_ms_mean']),3))
for r in read_files([REV/'gate_control_aware/summary.csv']):
    print('Gate burst1.75',r['delay_ms'],r['policy'],round(float(r['mean_latency_ms']),3),round(float(r['mean_control_ms']),3),round(float(r['control_timeouts_per_cycle'])*100/8,3))
