"""The only module that reveals historical outcomes and computes optimization scores."""
from __future__ import annotations
import hashlib
import json
import platform
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .data import ROOT,load_task
from .optimizer import METHODS,Optimizer

def code_hash():
    digest=hashlib.sha256()
    for path in sorted((ROOT/'reaction_opt').glob('*.py')):
        digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()

def evaluate(task,method,seed,*,initial_n=5,batch_size=5,budget=30,noise_sd=0.,probe=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start=time.perf_counter()
    result={'task':task,'method':method,'seed':seed,'initial_n':initial_n,'batch_size':batch_size,
            'budget':budget,'noise_sd':noise_sd,'probe':probe,'code_hash':code_hash(),
            'encoding':METHODS[method].encoding,'status':'running','trajectory':[],'batches':[],
            'platform':platform.platform()}
    try:
        space,truth=load_task(task,METHODS[method].encoding)
        probe_indices=[]
        if probe:
            probe_indices=[i for i,key in enumerate(space.frame.experiment_id) if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%10==0]
            queryable=np.setdiff1d(np.arange(len(truth)),probe_indices)
        else:queryable=np.arange(len(truth))
        if probe:
            # A separate diagnostic track: optimizer can predict probes, never query them.
            # Keeping only queryable conditions in optimizer would remove probe feature IDs;
            # predictions are assessed in a dedicated fit at the fixed budget below.
            search=space.subset(queryable)
        else:search=space
        lookup={key:float(truth[i]) for i,key in enumerate(space.frame.experiment_id)}
        ymax,ymin=float(truth[queryable].max()),float(truth[queryable].min())
        if ymax<=ymin:raise ValueError('Constant-yield task has no optimization information')
        opt=Optimizer(search,method,seed)
        initial_ids=opt.initialize(initial_n)
        result['initial_ids']=initial_ids
        result['space_fingerprint']=search.fingerprint
        completed=[]
        def reveal(ids):
            rows=[]
            for key in ids:
                noise_seed=int(hashlib.sha256(f'{task}:{seed}:{key}'.encode()).hexdigest()[:16],16)
                error=np.random.default_rng(noise_seed).normal(0,noise_sd)
                rows.append({'experiment_id':key,'yield':lookup[key]+float(error)})
            return rows
        def checkpoint(seconds):
            best=max(lookup[key] for key in completed)
            result['trajectory'].append({'n':len(completed),'best_yield':best,'gap_pp':ymax-best,
                                         'normalized_regret':(ymax-best)/(ymax-ymin),'recommend_seconds':seconds})
        opt.observe(reveal(initial_ids));completed.extend(initial_ids);checkpoint(0.)
        while len(completed)<budget:
            q=min(batch_size,budget-len(completed))
            t=time.perf_counter()
            ids=opt.suggest(q,remaining_budget=budget-len(completed))
            seconds=time.perf_counter()-t
            if len(ids)!=q or len(set(ids))!=q or set(ids)&set(completed):raise AssertionError('Invalid selected batch')
            # Only after the WHOLE batch has been committed do outcomes become visible.
            batch={'n_before':len(completed),'ids':ids,'seconds':seconds,'model_diagnostics':opt.diagnostics}
            if opt.last_prediction is not None:
                p=opt.last_prediction
                batch['pred_mean']=p.mean.tolist()
                batch['pred_variance']=p.variance.tolist()
                batch['observation_variance']=p.observation_variance.tolist()
            measured=reveal(ids)
            batch['observed_yield']=[r['yield'] for r in measured]
            batch['reference_yield']=[lookup[key] for key in ids]
            opt.observe(measured)
            completed.extend(ids)
            checkpoint(seconds)
            result['batches'].append(batch)
        trajectory=result['trajectory']
        hit=[row['n'] for row in trajectory if row['gap_pp']<=5.]
        residuals=[];cover=[];nll=[]
        for b in result['batches']:
            if 'pred_mean' in b:
                residual=np.array(b['observed_yield'])-np.array(b['pred_mean'])
                v=np.maximum(b['observation_variance'],1e-8)
                residuals.extend(residual.tolist())
                cover.extend((abs(residual)<=1.6448536269514722*np.sqrt(v)).tolist())
                nll.extend((.5*(np.log(2*np.pi*v)+residual**2/v)).tolist())
        result['metrics']={'R':float(np.mean([r['normalized_regret'] for r in trajectory])),
                           'final_gap_pp':trajectory[-1]['gap_pp'],'success_5pp':bool(hit),
                           'first_hit_n':hit[0] if hit else None,
                           'recommend_seconds':sum(b['seconds'] for b in result['batches']),
                           'prequential_rmse':float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None,
                           'gaussian_moment_90pct_coverage':float(np.mean(cover)) if cover else None,
                           'gaussian_moment_nll':float(np.mean(nll)) if nll else None}
        result['weight_history']=opt.weight_history
        if probe and method!='random':
            # Independent final fit on exactly the same revealed measurements.
            # The shared probes are never eligible for experiment queries.
            audit_model=Optimizer(space,method,seed)
            audit_model.observe([{'experiment_id':key,'yield':value} for key,value in zip(
                [search.frame.experiment_id.iloc[i] for i in opt.observed],opt.y)])
            audit_model.round=opt.round
            audit_model.weights=opt.weights.copy()
            audit_model._fit()
            probe_predictions=[m.predict(probe_indices) for m in audit_model.models]
            p=audit_model._combine(probe_predictions)
            error=p.mean-truth[probe_indices]
            result['probe_metrics']={'n':len(probe_indices),'mae':float(np.abs(error).mean()),
                                     'rmse':float(np.sqrt(np.mean(error**2)))}
            result['probe_predictions']={'ids':space.frame.iloc[probe_indices].experiment_id.tolist(),
                                         'pred_mean':p.mean.tolist(),'reference_yield':truth[probe_indices].tolist()}
        result['status']='ok'
    except Exception as error:
        result['status']='failed'
        result['error']=repr(error)
        result['traceback']=traceback.format_exc()
    result['wall_seconds']=time.perf_counter()-start
    return result

def run_to_file(job):
    task,method,seed,settings,directory=job
    path=Path(directory)/f'{task}__{method}__{seed}.json'
    if path.exists():
        existing=json.loads(path.read_text())
        if existing['code_hash']!=code_hash():raise ValueError(f'Code changed; use a new results directory: {path}')
        return {'cached':True,'task':task,'method':method,'seed':seed,'status':existing['status']}
    result=evaluate(task,method,seed,**settings)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)
    return {'task':task,'method':method,'seed':seed,'status':result['status'],
            'R':result.get('metrics',{}).get('R'),'seconds':round(result['wall_seconds'],2),
            'error':result.get('error')}
