"""Bounded sequential pipeline; 30-second heartbeats and hard per-stage timeout."""
import subprocess,time,os,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MPLCONFIGDIR']='/private/tmp/ucf_full_mpl'
PYTHON=str(Path('.venv/bin/python').absolute())
def run(name,args,limit=3600):
    path=Path('artifacts')/(name+'.log');start=time.monotonic()
    with path.open('w') as log:
        p=subprocess.Popen([PYTHON]+args,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
        while True:
            try:code=p.wait(timeout=30);break
            except subprocess.TimeoutExpired:
                print(name,'alive',round(time.monotonic()-start),'seconds',flush=True)
                if time.monotonic()-start>limit:p.terminate();raise TimeoutError(name)
    if code:raise RuntimeError(f'{name} failed; see {path}')
    print(name,'completed',round(time.monotonic()-start),'seconds',flush=True)
if __name__=='__main__':
    run('train_release',['-m','experiments.train','--data','artifacts/data_factorial','--output','artifacts/model_release','--epochs','30'])
    run('freeze_release',['-m','experiments.freeze','--data','artifacts/data_factorial','--model','artifacts/model_release'])
    run('calibrate_release',['-m','experiments.calibrate','--model','artifacts/model_release','--output','artifacts/calibration_release','--seeds','3'])
    run('experiments_release',['run.py','--model','artifacts/model_release','--calibration','artifacts/calibration_release','--output','results/revised','--seeds','6'])
    run('publish_release',['reporting/publish.py','results/revised'])
