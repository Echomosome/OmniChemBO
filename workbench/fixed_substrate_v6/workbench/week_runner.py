"""Bounded, resumable process runner for the frozen weekly evaluator."""
import json,sys,shutil,platform,importlib.metadata as md
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from bench_v2.run import source_hash,jobs_for,job_name,worker
from bench_v2.data import ROOT
from .store import atomic_json,read_json

def run(plan,out,workers=2,resume=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);code=source_hash();mf=out/'manifest.json'
    if mf.exists():
        m=read_json(mf)
        if not resume or m['plan']!=plan or m['source_hash']!=code:raise ValueError('恢复要求相同协议及源码；请另建新任务。')
    else:
        atomic_json(mf,dict(plan=plan,source_hash=code,python=platform.python_version(),environment={k:md.version(k) for k in ['botorch','torch','gpytorch','numpy','scikit-learn']}))
        for name in ['bench_v2','lab_opt','unified_opt','reaction_opt']:
            shutil.copytree(ROOT/name,out/'source'/name,ignore=shutil.ignore_patterns('__pycache__'))
    if resume:(out/'cancel.flag').unlink(missing_ok=True)
    jobs=jobs_for(plan);pending=[];done=bad=0
    for j in jobs:
        p=out/('run_'+job_name(j)+'.json')
        if p.exists():
            r=read_json(p)
            if r.get('source_hash')!=code or any(r.get(k)!=v for k,v in j.items()):raise ValueError('结果与协议不一致。')
            done+=1;bad+=r['status']!='ok'
        else:pending.append(j)
    def status(state):atomic_json(out/'status.json',dict(state=state,completed=done,total=len(jobs),failures=bad))
    status('running');queue=iter(pending);active={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def fill():
            while len(active)<workers and not (out/'cancel.flag').exists():
                j=next(queue,None)
                if j is None:break
                active[pool.submit(worker,j)]=j
        fill()
        while active:
            ready,_=wait(active,return_when=FIRST_COMPLETED)
            for f in ready:
                j=active.pop(f);r=f.result();r['source_hash']=code
                atomic_json(out/('run_'+job_name(j)+'.json'),r);done+=1;bad+=r['status']!='ok';status('running')
            fill()
    status('cancelled' if (out/'cancel.flag').exists() else 'completed_with_failures' if bad else 'completed')

if __name__=='__main__':
    path=Path(sys.argv[1]);request=read_json(path/'request.json')
    try:run(request['plan'],path,request['workers'],request.get('resume',False))
    except Exception as e:
        import traceback
        old=read_json(path/'status.json') if (path/'status.json').exists() else {}
        atomic_json(path/'status.json',{**old,'state':'failed','error':str(e),'traceback':traceback.format_exc()});raise
