"""Explicit background jobs; reading job state never launches model work."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .store import atomic_json
from .benchmark import validate_plan
from curve_opt.runner import _digest

ROOT=Path(__file__).resolve().parents[1]
JOB_ROOT=ROOT/'workbench_data'/'v12_jobs'


def job_path(job_id, root=None):
    if not isinstance(job_id,str) or len(job_id)!=32 or any(x not in '0123456789abcdef' for x in job_id):
        raise ValueError('Invalid job id.')
    return Path(root or JOB_ROOT)/job_id


def launch(world, config, root=None):
    config,plan=validate_plan(world,config)
    job_id=uuid.uuid4().hex;p=job_path(job_id,root);p.mkdir(parents=True,exist_ok=False)
    (p/'runs').mkdir();(p/'specs').mkdir();(p/'logs').mkdir();(p/'outcomes').mkdir()
    source_paths=[*ROOT.glob('v12workbench/*.py'),*ROOT.glob('v12opt/*.py'),*ROOT.glob('v12bench/*.py'),
                  *ROOT.glob('v11opt/*.py'),*ROOT.glob('v11bench/*.py'),
                  *ROOT.glob('v10opt/*.py'),*ROOT.glob('v10bench/*.py'),
                  *ROOT.glob('curve_opt/*.py'),*ROOT.glob('v9opt/*.py'),*ROOT.glob('v9bench/*.py'),ROOT/'v8opt'/'acquisition.py']
    sources={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(source_paths)}
    manifest={'schema':'v12-gui-benchmark-plan-v1','config':config,'world_sha256':_digest(world),
              'plan':plan,'source_sha256':sources,'created_at':datetime.now(timezone.utc).isoformat()}
    manifest['identity_sha256']=_digest(manifest)
    atomic_json(p/'world.json',world);atomic_json(p/'manifest.json',manifest)
    for item in plan:atomic_json(p/'specs'/(item['run_id']+'.json'),item['spec'])
    atomic_json(p/'status.json',{'state':'queued','completed':0,'returned':0,'failures':0,'total':len(plan),'job_id':job_id})
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        with (p/'worker.log').open('ab') as log:
            process=subprocess.Popen([sys.executable,'-m','v12workbench.worker','--job',str(p)],
                cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atomic_json(p/'process.json',{'pid':process.pid,'python':sys.executable})
    except Exception as exc:
        atomic_json(p/'status.json',{'state':'launch_failed','completed':0,'returned':0,'failures':1,'total':len(plan),'error':str(exc),'job_id':job_id})
        raise
    return job_id


def read_status(job_id,root=None):
    p=job_path(job_id,root)
    result=json.loads((p/'status.json').read_text(encoding='utf-8'))
    if result.get('current_run'):
        path=p/'runs'/(result['current_run']+'.json')
        if path.exists():
            try:
                raw=json.loads(path.read_text(encoding='utf-8'))
                result['current_phase']=raw.get('phase');result['current_round']=raw.get('current_round')
                result['current_rounds_completed']=len(raw.get('metrics',[]))
            except (OSError,ValueError):pass
    return result


def cancel(job_id,root=None):
    p=job_path(job_id,root)
    (p/'STOP').touch(exist_ok=True)


def list_jobs(root=None):
    root=Path(root or JOB_ROOT)
    if not root.exists():return []
    result=[]
    for p in sorted(root.iterdir(),key=lambda x:x.stat().st_mtime,reverse=True):
        if not p.is_dir():continue
        try:result.append({'job_id':p.name,**read_status(p.name,root)})
        except (OSError,ValueError) as exc:result.append({'job_id':p.name,'state':'unreadable','error':str(exc)})
    return result


def read_runs(job_id,root=None):
    p=job_path(job_id,root);runs=[]
    for f in sorted((p/'runs').glob('*.json')):
        if f.name.endswith('.terminal.json'):continue
        try:
            run=json.loads(f.read_text(encoding='utf-8'))
            outcome=p/'outcomes'/f.name
            if outcome.exists():
                outer=json.loads(outcome.read_text(encoding='utf-8'))
                if outer.get('status')!='completed':
                    run=dict(run,status=outer.get('status','failed'),outer_outcome=outer)
            runs.append(run)
        except (OSError,ValueError) as exc:
            runs.append({'run_id':f.stem,'status':'unreadable','error':str(exc),'record_file':f.name})
    return runs
