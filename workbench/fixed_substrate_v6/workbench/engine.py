"""Only the evaluator receives truth. Real-project operations never accept it."""
import copy
from datetime import datetime,timezone
import hashlib
import json
import numpy as np
import pandas as pd
from .registry import build,validate_spec,fingerprint
from .data import validate_dataset,clean_observations
from lab_opt.protocol import make_rule


def validate_protocol(config,n):
    c=copy.deepcopy(config)
    for k in ['initial_n','batch_size','budget']:
        if type(c.get(k)) is not int or c[k]<1:raise ValueError('初始数、批量和预算必须是正整数。')
    if not c['initial_n']<=c['budget']<=n:raise ValueError('需要 初始数 ≤ 总预算 ≤ 候选数。')
    if (c['budget']-c['initial_n'])%c['batch_size']:raise ValueError('预算必须容纳完整批次。')
    if c.get('allocation','equal') not in ['equal','global']:raise ValueError('无效分配策略。')
    capacity=c.get('block_capacity')
    if capacity is not None and (type(capacity) is not int or capacity<1):raise ValueError('模块容量需为正整数。')
    if c.get('protocol')=='weekly-v2':
        if c.get('allocation')!='global' or c['initial_n']!=c['batch_size']:raise ValueError('周协议要求首批等于batch，后续全局自由选点。')
        if c.get('rounds')*c['batch_size']!=c['budget']:raise ValueError('周数与总管数不一致。')
        if c.get('block_capacity'):raise ValueError('本版周协议不接受共享模块容量；请先筛选可独立执行的候选条件。')
    return c


def restore(space,spec,config,seed,observations,pending,round_index):
    opt=build(space,spec,config,seed)
    opt.observations=copy.deepcopy(observations);opt.pending=list(pending);opt.round=int(round_index);opt.seed=int(seed)
    return opt


def snapshot(opt,space):
    if not opt.observations or not hasattr(opt,'fit'):return None
    gp=opt.fit()
    if not hasattr(gp,'predict'):return None
    mu,var=gp.predict(range(len(space.ids)))
    return {'ids':space.ids,'mean':np.asarray(mu).tolist(),'sd':np.sqrt(np.maximum(var,0)).tolist()}


def safe_suggest(opt,space,q,config):
    old_pending=list(opt.pending)
    if old_pending:raise ValueError('请先完成当前批次。')
    if config.get('protocol')=='weekly-v2' and not opt.observations:
        from .weekly import choose_initial
        ids=choose_initial(space,config.get('initialization','kmeans'),q,opt.seed,config.get('initial_coverage'))
    elif not opt.observations:
        rule=make_rule(space,config,q,opt.round,initial=True)
        indices=rule.random_batch(list(range(len(space.ids))),np.random.default_rng(opt.seed))
        ids=[space.ids[i] for i in indices]
    else:
        ids=list(opt.suggest(q))
    seen={r['experiment_id'] for r in opt.observations}
    if len(ids)!=q or len(set(ids))!=q or set(ids)&seen or not set(ids)<=set(space.ids):raise ValueError('模型返回了无效、重复或已测条件。')
    rule=make_rule(space,config,q,opt.round,initial=not opt.observations and config.get('protocol')!='weekly-v2')
    indices=[space.index[i] for i in ids]
    if not rule.feasible(indices,[]):raise ValueError('模型建议不满足统一批次约束。')
    opt.pending=ids
    return ids


def benchmark_events(dataset,truth,spec,config,seed,noise_sd=0.,drift_sd=0.,cancel=lambda:False):
    spaces=validate_dataset(dataset);space=spaces[spec['encoding']]
    c=validate_protocol(config,len(space.ids));opt=build(space,spec,c,seed);opt.seed=int(seed)
    if set(truth)!=set(space.ids):raise ValueError('答案表不完整。')
    values=np.asarray([truth[i] for i in space.ids],float)
    if not np.isfinite(values).all() or np.ptp(values)<=0:raise ValueError('无效答案表。')
    error={i:np.random.default_rng(int(hashlib.sha256(f'{seed}/{i}'.encode()).hexdigest()[:12],16)).normal(0,noise_sd) for i in space.ids}
    rng=np.random.default_rng(seed+88321);seen=[];round_index=0
    while len(seen)<c['budget']:
        if cancel():return
        q=c['initial_n'] if not seen else c['batch_size']
        # Predict only using past observations; this snapshot precedes reveal.
        before=snapshot(opt,space)
        ids=safe_suggest(opt,space,q,c)
        yield {'kind':'propose','round':round_index,'ids':ids,'prediction':before,'visible_n':len(seen)}
        if cancel():return
        drift=float(rng.normal(0,drift_sd))
        rows=[{'experiment_id':i,'measurement_id':f'{round_index}:{i}','yield':float(truth[i]+error[i]+drift)} for i in ids]
        opt.observe(rows);seen+=ids
        best=float(max(truth[i] for i in seen));gap=float(values.max()-best)
        rec=opt.recommend()
        yield {'kind':'reveal','round':round_index,'ids':ids,'observations':rows,'n':len(seen),
               'best_observed':float(max(r['yield'] for r in opt.observations)),
               'goal':float(values.max()),'reference_best_tried':best,'gap_pp':gap,'normalized_gap':gap/float(np.ptp(values)),
               'recommendation_id':rec,'recommendation_gap_pp':float(values.max()-truth[rec])}
        round_index+=1


def new_project(dataset,spec,config,seed,prior=None):
    spaces=validate_dataset(dataset);spec=validate_spec(spec)
    if spec['encoding'] not in spaces:raise ValueError('该模型需要描述符；请导入特征或选择one-hot模型。')
    space=spaces[spec['encoding']];c=validate_protocol(config,len(space.ids))
    observations=[]
    if prior is not None and len(prior):
        observations=clean_observations(prior,space)
        if len({r['experiment_id'] for r in observations})!=len(observations):raise ValueError('初次导入请先聚合重复条件；重复反应可通过专用接口追加。')
        if len(observations)>c['budget']:raise ValueError('历史数据已经超过总预算。')
        if (c['budget']-len(observations))%c['batch_size']:raise ValueError('导入后剩余预算不能容纳完整批次，请调整预算或batch。')
    return {'format':'smbo-workbench-project-v1','dataset':copy.deepcopy(dataset),'spec':spec,'config':c,
            'seed':int(seed),'observations':observations,'pending':[], 'round':int(bool(observations)),
            'revision':0,'events':[],'created_at':datetime.now(timezone.utc).isoformat()}


def validate_project(p):
    allowed={'format','dataset','spec','config','seed','observations','pending','round','revision','events','created_at'}
    if set(p)!=allowed or p['format']!='smbo-workbench-project-v1':raise ValueError('不是工作台项目备份。')
    spaces=validate_dataset(p['dataset']);spec=validate_spec(p['spec'])
    s=spaces[spec['encoding']];validate_protocol(p['config'],len(s.ids))
    if p['observations']:clean_observations(pd.DataFrame(p['observations']),s)
    for key in ['seed','round','revision']:
        if type(p[key]) is not int or p[key]<0:raise ValueError('无效种子或项目版本。')
    seen={r['experiment_id'] for r in p['observations']}
    if len(seen)!=len(p['observations']):raise ValueError('当前界面要求每个条件只有一条观测。')
    se=[r.get('yield_se') for r in p['observations']]
    if any(v is not None for v in se) and not all(v is not None for v in se):raise ValueError('标准误需要全部提供或全部不提供。')
    if len(p['observations'])>p['config']['budget']:raise ValueError('观测超过预算。')
    if len(p['pending'])!=len(set(p['pending'])) or set(p['pending'])&seen or not set(p['pending'])<=set(s.ids):raise ValueError('无效待测批次。')
    if len(p['observations'])+len(p['pending'])>p['config']['budget']:raise ValueError('待测批次超过剩余预算。')
    return spaces


def project_optimizer(p,spec=None):
    spaces=validate_project(p);spec=validate_spec(spec or p['spec'])
    if spec['encoding'] not in spaces:raise ValueError('项目没有该模型要求的描述符。')
    s=spaces[spec['encoding']]
    return s,restore(s,spec,p['config'],p['seed'],p['observations'],[],p['round'])


def propose_project(p,spec=None):
    if p['pending']:raise ValueError('本批尚未完成，不能推荐下一批或切换主模型。')
    out=copy.deepcopy(p);spec=validate_spec(spec or out['spec']);s,opt=project_optimizer(out,spec)
    left=out['config']['budget']-len(out['observations'])
    if left<=0:raise ValueError('已达到实验总预算。')
    q=out['config']['initial_n'] if not out['observations'] else out['config']['batch_size']
    if q>left:raise ValueError('剩余预算不足一个完整批次，请新建修订方案。')
    ids=safe_suggest(opt,s,q,out['config'])
    out['pending']=ids;out['spec']=spec
    out['events'].append({'kind':'propose','round':out['round'],'ids':ids,'spec':spec,'visible_n':len(out['observations'])})
    out['revision']+=1
    return out


def observe_project(p,frame):
    if not p['pending']:raise ValueError('没有待回填批次。')
    out=copy.deepcopy(p);spaces=validate_project(out);s=spaces[out['spec']['encoding']]
    rows=clean_observations(frame,s,[r['measurement_id'] for r in out['observations']])
    opt=restore(s,out['spec'],out['config'],out['seed'],out['observations'],out['pending'],out['round'])
    if len(rows)!=len(out['pending']) or {r['experiment_id'] for r in rows}!=set(out['pending']):raise ValueError('必须恰好回填完整待测批次。')
    opt.observe(rows)
    if opt.pending or opt.round!=out['round']+1 or opt.observations!=out['observations']+rows:raise ValueError('适配器没有正确完成反馈状态更新。')
    out.update(observations=opt.observations,pending=[],round=opt.round,revision=out['revision']+1)
    out['events'].append({'kind':'reveal','round':p['round'],'observations':rows,'n':len(opt.observations)})
    return out


def shadow_compare(p,specs):
    if p['pending']:raise ValueError('请在批次边界比较候选模型。')
    rows=[];predictions={}
    for spec in specs:
        proposal=propose_project(p,spec)
        s,opt=project_optimizer(p,spec);pred=snapshot(opt,s)
        rows.append({'model':spec['name'],'id':spec['id'],'ids':proposal['pending']})
        predictions[spec['id']]=pred
    return rows,predictions
