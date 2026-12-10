"""Common-state audits; eligible alternatives are not jointly executed decisions."""
import csv,json
from pathlib import Path
from ucf.config import Config
from ucf.predictor import Predictor
from ucf.calibration import Calibration,gate
from ucf.export import write_csv,write_json
from .calibrate import audit_job

def uncertainty_job(job):
    seed,delay,modeldir,caldir,root,*extra=job
    burst=extra[0] if extra else 1.4
    folder=Path(root)/'05_uncertainty'/f'delay_{delay}'/str(seed)
    if (folder/'summary.json').exists():return json.loads((folder/'summary.json').read_text())
    rows=audit_job((modeldir,seed,delay,False,burst));model=Predictor(modeldir);cal=Calibration.load(Path(caldir)/'calibration.json');result=[]
    for mode in ('full','no_uncertainty','no_gate'):
        selected=[]
        for row in rows:
            ok,reason,lower=gate(row,Config(),cal,mode,model.support_threshold)
            row[mode+'_eligible']=ok;row[mode+'_reason']=reason
            if ok:selected.append(row)
        beneficial=[x for x in rows if x['true_delta']>0]
        result.append(dict(group='05_uncertainty',case=f'delay_{delay}',policy=mode,seed=seed,burst=burst,candidates=len(rows),states=len(set(x['state'] for x in rows)),eligible=len(selected),harmful=sum(x['true_delta']<0 for x in selected),beneficial=len(beneficial),missed_beneficial=sum(x['true_delta']>0 and not x[mode+'_eligible'] for x in rows),net_gain=sum(x['true_delta'] for x in selected),harmful_rate_all=sum(x['true_delta']<0 for x in selected)/max(1,len(rows)),harmful_rate_eligible=sum(x['true_delta']<0 for x in selected)/len(selected) if selected else None))
    write_csv(folder/'paired_candidates.csv',rows);write_json(folder/'summary.json',result);return result
