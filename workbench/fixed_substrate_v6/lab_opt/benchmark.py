"""Replay truth is held only by evaluator, never passed into Optimizer."""
import argparse,hashlib,json,platform,time,traceback,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .optimizer import Optimizer,METHODS
from .datasets import synthetic,public_cube
from .space import Space

ROOT=Path(__file__).resolve().parents[1]
def code_hash():
    h=hashlib.sha256()
    for p in sorted((ROOT/'lab_opt').glob('*.py')):h.update(p.name.encode()+p.read_bytes())
    return h.hexdigest()

def evaluate(space,truth,meta,method,seed,config,noise_sd=0.,drift_sd=0.):
    torch.set_num_threads(1);torch.manual_seed(seed)
    truth=np.asarray(truth,float)
    if len(truth)!=len(space.ids) or not np.isfinite(truth).all():raise ValueError('Complete finite measured/reference table required')
    if np.ptp(truth)<=0:raise ValueError('Constant-response table has no regret scale')
    n0,q,budget=(int(config[k]) for k in ['initial_n','batch_size','budget'])
    if budget>len(truth) or budget<n0 or (budget-n0)%q:raise ValueError('Budget must fit full batches and finite space')
    opt=Optimizer(space,method,config,seed);seen=[];traj=[];batches=[]
    t0=time.perf_counter()
    result={'method':method,'seed':seed,'config':config,'noise_sd':noise_sd,'drift_sd':drift_sd,'dataset':meta,
        'space_fingerprint':space.fingerprint,'truth_sha256':hashlib.sha256(truth.tobytes()).hexdigest(),
        'code_hash':code_hash(),'python':platform.python_version(),'torch':torch.__version__,'status':'running'}
    rng=np.random.default_rng(seed+88321)
    # Paired errors fixed by condition ID; drift paired by feedback round. No redraw on repeated method calls.
    errors={i:np.random.default_rng(int(hashlib.sha256(f'{seed}/{i}'.encode()).hexdigest()[:12],16)).normal(0,noise_sd) for i in space.ids}
    while len(seen)<budget:
        n=n0 if not seen else q
        started=time.perf_counter(); ids=opt.suggest(n); suggest_s=time.perf_counter()-started
        if not seen:result['initial_ids']=ids.copy()
        indices=[space.index[i] for i in ids]
        if set(indices)&set(seen):raise AssertionError('Repeated selected condition')
        batch_drift=float(rng.normal(0,drift_sd));rows=[]
        for i,k in zip(ids,indices):
            rows.append({'experiment_id':i,'measurement_id':f'{len(batches)}:{i}','yield':float(truth[k]+errors[i]+batch_drift)})
        # Entire batch is committed above; labels become available together here.
        opt.observe(rows);seen+=indices
        rec=opt.recommend();gap=float(truth.max()-truth[seen].max())
        pergroup={g:float(truth[space.groups==g].max()-max(truth[k] for k in seen if space.groups[k]==g))
                  for g in space.levels if any(space.groups[k]==g for k in seen)}
        traj.append({'n':len(seen),'feedback_round':len(traj)+1,'gap_pp':gap,'normalized_gap':gap/float(np.ptp(truth)),
            'recommendation_id':rec,'recommendation_gap_pp':float(truth.max()-truth[space.index[rec]]),
            'per_group_gap_pp':pergroup,'suggest_seconds':suggest_s})
        batches.append({'ids':ids,'observations':rows,'diagnostics':opt.last_diagnostics})
    ns=np.array([r['n'] for r in traj]);gs=np.array([r['normalized_gap'] for r in traj])
    result.update(status='ok',trajectory=traj,batches=batches,metrics={
      'R':float(gs.mean()),'R_common_15_30_45':float(np.mean([next(r['normalized_gap'] for r in reversed(traj) if r['n']<=n) for n in [15,30,45]])) if n0<=15 and budget>=45 else None,'final_gap_pp':traj[-1]['gap_pp'],
      'recommendation_gap_pp':traj[-1]['recommendation_gap_pp'],
      'success_5pp':traj[-1]['gap_pp']<=5.,'recommendation_success_5pp':traj[-1]['recommendation_gap_pp']<=5.,
      'first_hit_n':next((r['n'] for r in traj if r['gap_pp']<=5),None),
      'R_post_initial_step':float(np.sum(gs[:-1]*np.diff(ns))/(budget-n0)) if budget>n0 else None,
      'compute_seconds':time.perf_counter()-t0})
    return result

def aggregate(out):
    records=[json.loads(p.read_text()) for p in Path(out).glob('run_*.json')]
    rows=[{'task':r['task'],'method':r['method'],'seed':r['seed'],'status':r['status'],**r.get('metrics',{})} for r in records]
    d=pd.DataFrame(rows);d.to_csv(Path(out)/'runs.csv',index=False)
    ok=d[d.status=='ok']
    if not ok.empty:
        summary=ok.groupby(['task','method']).agg(n=('seed','size'),R=('R','mean'),gap=('final_gap_pp','mean'),
            recommendation_gap=('recommendation_gap_pp','mean'),success=('success_5pp','mean'),seconds=('compute_seconds','mean'))
        summary.to_csv(Path(out)/'summary.csv')
        pairs=[]
        for task,g in ok.groupby('task'):
            base=g[g.method=='onehot_qlog'].set_index('seed')
            for m,h in g.groupby('method'):
                if m=='onehot_qlog':continue
                pair=h.set_index('seed')[['R']].join(base[['R']],lsuffix='_new',rsuffix='_base',how='inner')
                delta=(pair.R_new-pair.R_base).to_numpy()
                if len(delta):
                    draws=np.random.default_rng(931).choice(delta,(5000,len(delta)),replace=True).mean(1)
                    pairs.append({'task':task,'method':m,'reference':'onehot_qlog','n_pairs':len(delta),'delta_R':float(delta.mean()),
                        'ci_low':float(np.quantile(draws,.025)),'ci_high':float(np.quantile(draws,.975)),
                        'interpretation':'exploratory paired seeds, no multiplicity adjustment'})
        pd.DataFrame(pairs).to_csv(Path(out)/'paired.csv',index=False)
    return len(records),int((d.status!='ok').sum())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--tasks',nargs='+',default=['synthetic:shared','synthetic:opposed','synthetic:independent','synthetic:cliff'])
    ap.add_argument('--methods',nargs='+',default=list(METHODS));ap.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    ap.add_argument('--noise-sd',type=float,default=0.);ap.add_argument('--drift-sd',type=float,default=0.)
    ap.add_argument('--conditions');ap.add_argument('--schema');ap.add_argument('--truth')
    a=ap.parse_args();out=Path(a.out)
    if out.exists():raise FileExistsError('Use a new output directory; do not overwrite evidence')
    out.mkdir(parents=True);config=json.loads(Path(a.config).read_text())
    manifest={'arguments':vars(a),'config':config,'code_hash':code_hash(),'role':'development_prebenchmark',
        'warning':'Synthetic and historically used public families are not new external validation'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    # Snapshot exact source before evaluations.
    import shutil
    shutil.copytree(ROOT/'lab_opt',out/'source',ignore=shutil.ignore_patterns('__pycache__'))
    for task in a.tasks:
        if task=='measured':
            space=Space(pd.read_csv(a.conditions),json.loads(Path(a.schema).read_text()))
            labels=pd.read_csv(a.truth,dtype={'experiment_id':str})
            if set(labels.columns)!={'experiment_id','yield'} or labels.experiment_id.duplicated().any() or set(labels.experiment_id)!=set(space.ids):
                raise ValueError('Truth must contain exactly one yield per candidate ID; use a predeclared complete subspace for missing data')
            truth=labels.set_index('experiment_id').loc[space.ids,'yield'].to_numpy(float)
            meta={'kind':'user_measured_table','file_sha256':hashlib.sha256(Path(a.truth).read_bytes()).hexdigest()}
        else:
            kind,name=task.split(':',1)
            space,truth,meta=synthetic(name,config.get('include_pb',False)) if kind=='synthetic' else public_cube(name)
        for seed in a.seeds:
            for method in a.methods:
                try:r=evaluate(space,truth,meta,method,seed,config,a.noise_sd,a.drift_sd)
                except Exception as e:
                    r={'method':method,'seed':seed,'status':'failed','error':repr(e),'traceback':traceback.format_exc()}
                r['task']=task
                filename=f"run_{task.replace(':','_')}_{seed}_{method}.json"
                (out/filename).write_text(json.dumps(r,indent=2,allow_nan=False))
                print(task,seed,method,r['status'],r.get('metrics',{}).get('R'),flush=True)
    n,failed=aggregate(out);print(f'{n} runs, {failed} failures')
    if failed:sys.exit(1)
if __name__=='__main__':main()
