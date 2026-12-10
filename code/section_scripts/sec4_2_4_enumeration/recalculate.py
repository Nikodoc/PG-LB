"""Independently recalculate the finite action bounds from the logged CSV."""
import csv
import json
from pathlib import Path

folder = Path(__file__).parent
with (folder / 'actions.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
summary = json.loads((folder / 'summary.json').read_text())
n = summary['nodes']
reference = int(summary['reference_id'])

def choices(row):
    return tuple((int(row[f'target_{i}T']), float(row[f'quota_{i}T'])) for i in (0,1))

incumbent = choices(rows[reference])
central = [i for i,r in enumerate(rows) if r['central']=='True']
full = [i for i,r in enumerate(rows) if r['distributed']=='True']
ring = [i for i in central
        if all((action[0]-j)%n!=2 or action==incumbent[j]
               for j,action in enumerate(choices(rows[i])))]
assert set(full) <= set(ring) <= set(central)
def cost(id):
    return float(rows[id]['replay_cost'])

def stale(id):
    return float(rows[id]['predicted_delayed'])

def fresh(id):
    return float(rows[id]['predicted_fresh'])

def evaluate(ids):
    id_selected = reference
    locked = set()
    while len(locked)<len(incumbent):
        candidates = []
        for i in ids:
            differences = [j for j, (a,b) in enumerate(zip(choices(rows[i]),choices(rows[id_selected]))) if a!=b]
            if len(differences)==1 and differences[0] not in locked:
                candidates.append((i,differences[0]))
        if not candidates:
            break
        new,k = min(candidates, key=lambda ik: (stale(ik[0]),ik[0]))
        if stale(new)>=stale(id_selected)-1e-12:
            break
        id_selected=new
        locked.add(k)
    costs = dict(size=len(ids),chosen=id_selected,pred_best=min(ids,key=stale),
                 replay_best=min(ids,key=cost),central_best=min(central,key=cost))
    ep = max(abs(fresh(i)-cost(i)) for i in ids)
    age = max(abs(fresh(i)-stale(i)) for i in ids)
    eps_direct = max(abs(stale(i)-cost(i)) for i in ids)
    eta = stale(id_selected)-min(stale(i) for i in ids)
    delta = min(cost(i) for i in ids)-min(cost(i) for i in central)
    gap = cost(id_selected)-min(cost(i) for i in central)
    bound = 2*(ep+age)+eta+delta
    assert eps_direct<=ep+age+1e-12
    assert 0<=gap<=bound+1e-12
    costs.update(ep=ep,staleness=age,eps_direct=eps_direct,eta=eta,delta=delta,gap=gap,bound=bound)
    return costs

full_values=evaluate(full)
for key in ('ep','staleness','eps_direct','eta','delta','gap','bound'):
    assert abs(full_values[key]-float(summary[key])) < 1e-12
ring_values=evaluate(ring)
output={'full_gate':full_values,'ring_only_diagnostic':ring_values}
(folder/'verify.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
