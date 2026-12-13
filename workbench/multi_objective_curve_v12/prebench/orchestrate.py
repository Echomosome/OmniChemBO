"""Run each frozen synthetic benchmark once in a bounded subprocess.

This is a local research runner, not an autonomous background service. Every
completed/failing record is kept. Resume only skips prior complete records;
failed cases are never retried automatically.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,os,subprocess,sys,time
from pathlib import Path


def atomic(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)


def run_campaign(root,workers=4,groups=None):
    root=Path(root).resolve();plan=json.loads((root/'frozen_plan.json').read_text())
    (root/'runs').mkdir(exist_ok=True);(root/'logs').mkdir(exist_ok=True);(root/'specs').mkdir(exist_ok=True)
    jobs=[r for r in plan['runs'] if groups is None or set(groups)&set(r['comparisons'])]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    code_root=Path(__file__).resolve().parents[1]
    def worker(job):
        rid=job['run_id'];out=root/'runs'/(rid+'.json');started=time.monotonic()
        if (root/'STOP').exists():return {'run_id':rid,'status':'not_started_stop'}
        if out.exists():
            old=json.loads(out.read_text())
            if old.get('manifest_sha256')!=plan['manifest_sha256']:raise ValueError('Existing record manifest mismatch: '+rid)
            return {'run_id':rid,'status':old.get('status'),'reused':True}
        for rel,digest in plan['scientific_source_sha256'].items():
            if hashlib.sha256((code_root/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen scientific source changed: '+rel)
        specpath=root/'specs'/(rid+'.json');atomic(specpath,dict(job['spec'],run_id=rid,comparisons=job['comparisons']))
        cmd=[sys.executable,'-m','prebench.runner','--world',str(root/'worlds'/(job['world_id']+'.json')),'--spec',str(specpath),'--output',str(out),'--manifest',plan['manifest_sha256']]
        hard_limit=int(job.get('timeout_seconds',plan.get('hard_timeout_seconds',600)))
        log=root/'logs'/(rid+'.log')
        result={'run_id':rid,'status':'failed'}
        with log.open('w',encoding='utf-8') as stream:
            try:
                proc=subprocess.run(cmd,cwd=code_root,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=hard_limit)
                if out.exists():record=json.loads(out.read_text());result['status']=record.get('status','failed');result['error']=record.get('error')
                else:result['error']=f'Worker returned {proc.returncode} without a record'
                result['exit_code']=proc.returncode
            except subprocess.TimeoutExpired:
                result['status']='timeout';result['error']=f'Hard wall-clock limit {hard_limit}s'
                stream.write('\n'+result['error']+'\n')
        if result['status'] in ('failed','timeout'):
            record=json.loads(out.read_text()) if out.exists() else {'schema':'curve-run-v7-rebuilt','config':job['spec'],'seed':job['spec']['seed'],'events':[],'metrics':[]}
            record.update(status=result['status'],error=result.get('error'),manifest_sha256=plan['manifest_sha256'],run_id=rid,comparisons=job['comparisons'],world_id=job['world_id'])
            atomic(out,record)
        result['wall_seconds']=time.monotonic()-started
        return result
    started=time.monotonic();statuses=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,job):job for job in jobs}
        for fut in as_completed(futures):
            job=futures[fut]
            try:row=fut.result()
            except Exception as exc:row={'run_id':job['run_id'],'status':'orchestrator_error','error':str(exc)}
            statuses.append(row)
            summary={'state':'running','submitted':len(jobs),'returned':len(statuses),'completed':sum(x['status']=='completed' for x in statuses),'failures':sum(x['status'] in ('failed','timeout','orchestrator_error') for x in statuses),'elapsed_seconds':time.monotonic()-started,'records':statuses}
            atomic(root/'campaign_status.json',summary)
            print(json.dumps({k:summary[k] for k in ['returned','submitted','completed','failures','elapsed_seconds']},ensure_ascii=False),flush=True)
    summary['state']='completed' if summary['completed']==len(jobs) else 'finished_with_failures_or_stops';atomic(root/'campaign_status.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--groups',nargs='*');a=p.parse_args()
    if not 1<=a.workers<=8:raise ValueError('workers must be1..8')
    run_campaign(a.root,a.workers,a.groups)
if __name__=='__main__':main()
