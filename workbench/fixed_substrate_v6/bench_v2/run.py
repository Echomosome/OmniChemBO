"""Run paired weekly replays; source/plan frozen before outcomes are evaluated."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib,json,os,platform,shutil,time,traceback,warnings
from pathlib import Path
import numpy as np
import torch
from .data import ROOT,load_task,task_catalog
from .initialization import initial_ids
from .optimizer import WeeklyOptimizer
from .io import atomic_json

METHODS=[(e,m) for e in ['onehot','dft'] for m in ['onehot_qlog','signed_qlog','role_mix_qlog']]+[('dft','onehot_eikb'),('onehot','random')]

def source_hash():
    h=hashlib.sha256()
    for folder in ['bench_v2','unified_opt','lab_opt','reaction_opt']:
        for p in sorted((ROOT/folder).glob('*.py')):h.update(str(p.relative_to(ROOT)).encode()+p.read_bytes())
    return h.hexdigest()

def make_plan(seeds=range(6100,6105),tasks=None,steps=100,mc=64,label='fixed_protocol_comparison'):
    tasks=tasks or [t['task'] for t in task_catalog()]
    arms=[dict(encoding=e,method=m,batch_size=5) for e,m in METHODS]
    arms += [dict(encoding='dft',method='onehot_qlog',batch_size=q) for q in [10,15]]
    return dict(version='benchmark-v2-weekly-1',label=label,tasks=tasks,seeds=list(seeds),initializations=['random','kmeans'],
                rounds=7,primary_round=4,thresholds_pp=[1,2,5],arms=arms,
                fit_steps=steps,mc_samples=mc,allocation='global',noise_sd=0,
                aggregation='equal family, then equal fixed-substrate task, then equal seed',
                initialization_features='condition-only numeric minmax + full categorical onehot, shared across models',
                note='Week one is initialization; fixed-substrate tasks; known public families, no external electrochemistry claim; configurations carried forward without v2 tuning.')

def job_name(job):
    return '__'.join(str(job[k]) for k in ['task','encoding','method','initialization','batch_size','seed'])

def jobs_for(plan):
    return [dict(task=t,seed=s,initialization=i,**a,rounds=plan['rounds'],fit_steps=plan['fit_steps'],mc_samples=plan['mc_samples'])
            for t in plan['tasks'] for s in plan['seeds'] for i in plan['initializations'] for a in plan['arms']]

def evaluate(job):
    torch.set_num_threads(1);torch.manual_seed(job['seed'])
    space,truth,meta=load_task(job['task'],job['encoding'])
    q=job['batch_size'];config=dict(batch_size=q,allocation='global',fit_steps=job['fit_steps'],mc_samples=job['mc_samples'])
    if q*job['rounds']>len(truth):raise ValueError('Weekly budget exceeds measured pool')
    init=initial_ids(job['task'],job['initialization'],q,job['seed'])
    opt=WeeklyOptimizer(space,job['method'],config,job['seed'],init)
    batches=[];trajectory=[];seen=[];started=time.perf_counter();caught=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for week in range(1,job['rounds']+1):
            visible_before=len(opt.observations)
            ids=opt.suggest(q)
            if len(ids)!=q or len(set(ids))!=q or set(ids)&set(seen) or not set(ids)<=set(space.ids):raise AssertionError('Invalid selection')
            # Only now does the evaluator reveal labels for the complete batch.
            rows=[dict(experiment_id=i,measurement_id=f'w{week}:{i}',yield_value=float(truth[space.index[i]])) for i in ids]
            observations=[dict(experiment_id=r['experiment_id'],measurement_id=r['measurement_id'],**{'yield':r['yield_value']}) for r in rows]
            opt.observe(observations);seen+=ids
            best=max(float(truth[space.index[i]]) for i in seen);goal=float(truth.max());gap=max(0.,goal-best)
            best_id=max(seen,key=lambda i:truth[space.index[i]])
            trajectory.append(dict(week=week,n=len(seen),best_yield=best,best_id=best_id,goal=goal,gap_pp=gap,
                                   normalized_gap=gap/float(np.ptp(truth)),**{f'hit_{t}pp':gap<=t+1e-10 for t in [1,2,5]}))
            batches.append(dict(week=week,visible_n_before=visible_before,ids=ids,observations=observations,
                                group_counts=space.frame.set_index('experiment_id').loc[ids,'Ligand_SMILES'].value_counts().to_dict(),
                                diagnostics=opt.last_diagnostics))
    metrics={}
    for week in [4,7]:
        if week<=len(trajectory):
            r=trajectory[week-1];metrics.update({f'gap_w{week}':r['gap_pp'],f'R_w{week}':float(np.mean([x['normalized_gap'] for x in trajectory[:week]]))})
            metrics.update({f'hit_{t}pp_w{week}':r[f'hit_{t}pp'] for t in [1,2,5]})
    for t in [1,2,5]:metrics[f'first_hit_{t}pp']=next((r['week'] for r in trajectory if r[f'hit_{t}pp']),None)
    return dict(**job,status='ok',dataset=meta,initial_ids=list(init),truth_sha256=hashlib.sha256(truth.tobytes()).hexdigest(),
                trajectory=trajectory,batches=batches,metrics=metrics,compute_seconds=time.perf_counter()-started,
                warnings=sorted({str(w.message) for w in caught}),python=platform.python_version(),torch=torch.__version__)

def worker(job):
    try:return evaluate(job)
    except Exception as exc:return dict(**job,status='failed',error=repr(exc),traceback=traceback.format_exc())

def run_plan(plan,out,workers=4,resume=False):
    out=Path(out);code=source_hash();manifest_path=out/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if not resume:raise ValueError('Output exists; use --resume without changing source or plan')
        if manifest['plan']!=plan or manifest['source_hash']!=code:raise ValueError('Source or plan changed: create a new output directory')
    else:
        out.mkdir(parents=True,exist_ok=True)
        import importlib.metadata as md
        env={k:md.version(k) for k in ['torch','botorch','gpytorch','numpy','pandas','scipy','scikit-learn']}
        manifest=dict(created_at=datetime.now(timezone.utc).isoformat(),source_hash=code,plan=plan,environment=env)
        atomic_json(manifest_path,manifest)
        for folder in ['bench_v2','lab_opt','unified_opt','reaction_opt']:
            shutil.copytree(ROOT/folder,out/'source'/folder,ignore=shutil.ignore_patterns('__pycache__'))
    jobs=jobs_for(plan);pending=[];complete=0;failures=0
    for job in jobs:
        p=out/('run_'+job_name(job)+'.json')
        if p.exists():
            d=json.loads(p.read_text(encoding='utf-8'))
            if d.get('source_hash')!=code or any(d.get(k)!=v for k,v in job.items()):raise ValueError('Mismatched existing result')
            complete+=1;failures+=d['status']!='ok'
        else:pending.append(job)
    atomic_json(out/'status.json',dict(state='running',completed=complete,total=len(jobs),failures=failures))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,j):j for j in pending}
        for f in as_completed(futures):
            result=f.result();result['source_hash']=code
            atomic_json(out/('run_'+job_name(result)+'.json'),result)
            complete+=1;failures+=result['status']!='ok'
            atomic_json(out/'status.json',dict(state='running',completed=complete,total=len(jobs),failures=failures))
            print(f'{complete}/{len(jobs)} failures={failures} {job_name(result)} seconds={result.get("compute_seconds",0):.1f}',flush=True)
    atomic_json(out/'status.json',dict(state='completed' if not failures else 'completed_with_failures',completed=complete,total=len(jobs),failures=failures))
    return failures

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--out',required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');args=p.parse_args()
    plan=json.loads(Path(args.plan).read_text(encoding='utf-8'))
    raise SystemExit(bool(run_plan(plan,args.out,args.workers,args.resume)))

if __name__=='__main__':main()
