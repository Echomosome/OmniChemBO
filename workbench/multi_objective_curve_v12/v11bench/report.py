"""Read-only v11 development/heldout reporting with family-stratified inference.

No optimizer, posterior, observation generator, or campaign is executed here.
Development selects a locked candidate elsewhere; this report only describes
that stage. Heldout inference uses new parameter worlds as its sampling units.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from v9bench.report import load_campaign, md_table, _div, _layout
from v11bench.freeze import (CANDIDATES, MATCHED_SHORT, MATCHED_LONG,
                            VARIANTS as FROZEN_VARIANTS, heldout_controls)

BASELINE='ordinary_legacy240'
MC_CONTROL='ordinary_mc512_240'
VARIANTS=tuple(FROZEN_VARIANTS)
LABELS={BASELINE:'普通GP · Adam240 · MC128',MC_CONTROL:'普通GP · Adam240 · MC512',
        'ordinary_adam360':'普通GP · Adam360 · MC128',
        'ordinary_hybrid240_120':'普通GP · Adam240 + L-BFGS≤120 · MC128',
        'tube_noise240':'同管噪声GP · Adam240 · MC128',
        'tube_noise_adam360':'同管噪声GP · Adam360 · MC128',
        'tube_noise_hybrid240_120':'同管噪声GP · Adam240 + L-BFGS≤120 · MC128'}
COLORS=('#526db0','#87923e','#238478','#c76e42','#aa5790','#60517c','#929292')
METRICS=('hvr','yield_gap','identified_yield_gap','best_yield','goal_yield',
         'within_1pp','within_2pp','within_5pp','elapsed_seconds','fit_seconds','acquisition_seconds','tubes')
STRATIFIED_SCOPE='family_stratified_new_parameter_worlds_same_four_families'
CONDITIONAL_SCOPE='exploratory_conditional_on_fixed_test_worlds_new_starts'
TIE_ATOL=1e-12
DEV_CONTRASTS={
    'ordinary_adam360_minus_adam240':{'ordinary_adam360':1,BASELINE:-1},
    'tube_adam360_minus_adam240':{'tube_noise_adam360':1,'tube_noise240':-1},
    'ordinary_hybrid_minus_adam240':{'ordinary_hybrid240_120':1,BASELINE:-1},
    'tube_hybrid_minus_adam240':{'tube_noise_hybrid240_120':1,'tube_noise240':-1},
    'ordinary_hybrid_minus_adam360':{'ordinary_hybrid240_120':1,'ordinary_adam360':-1},
    'tube_hybrid_minus_adam360':{'tube_noise_hybrid240_120':1,'tube_noise_adam360':-1},
    'tube_minus_ordinary_at_adam240':{'tube_noise240':1,BASELINE:-1},
    'tube_minus_ordinary_at_adam360':{'tube_noise_adam360':1,'ordinary_adam360':-1},
    'tube_minus_ordinary_at_hybrid':{'tube_noise_hybrid240_120':1,'ordinary_hybrid240_120':-1},
    'noise_training_interaction_vs_adam240':{'tube_noise_hybrid240_120':1,'tube_noise240':-1,'ordinary_hybrid240_120':-1,BASELINE:1},
    'noise_training_interaction_vs_adam360':{'tube_noise_hybrid240_120':1,'tube_noise_adam360':-1,'ordinary_hybrid240_120':-1,'ordinary_adam360':1},
    'mc512_minus_mc128':{MC_CONTROL:1,BASELINE:-1},
}


def _welch(values,dfs,mean,divisor):
    from scipy.stats import t
    values=np.asarray(values,float);dfs=np.asarray(dfs,float)
    if not len(values) or (values<0).any() or not np.isfinite(values).all() or (dfs<=0).any():
        raise ValueError('Invalid variance terms or degrees of freedom')
    total=float(values.sum());denom=float((values*values/dfs).sum())
    se=math.sqrt(total)/divisor
    df=total*total/denom if denom>0 else math.inf
    radius=float(t.ppf(.975,df))*se if se else 0.
    return dict(mean=float(mean),se=se,df=df,lo=float(mean)-radius,hi=float(mean)+radius,
                zero_estimated_variance=bool(total==0))


def stratified_world_interval(frame,value='delta'):
    """Primary: average paired repeats first, then equal fixed-family means.

    Each row is one paired replicate. Variance is across parameter-world means
    within each family, not across all replicate rows as independent worlds.
    """
    required={'world_id','family',value}
    if not required.issubset(frame):raise ValueError('Missing world/family/value fields')
    if not np.isfinite(frame[value].to_numpy(float)).all():raise ValueError('Nonfinite contrast')
    if (frame.groupby('world_id').family.nunique()!=1).any():raise ValueError('A world cannot belong to multiple families')
    worlds=frame.groupby(['family','world_id'],as_index=False)[value].mean()
    groups=[part[value].to_numpy(float) for _,part in worlds.groupby('family',sort=True)]
    if len(groups)<2 or any(len(g)<2 for g in groups):raise ValueError('At least two families with two worlds each are required')
    v=[g.var(ddof=1)/len(g) for g in groups]
    result=_welch(v,[len(g)-1 for g in groups],np.mean([g.mean() for g in groups]),len(groups))
    result.update(scope=STRATIFIED_SCOPE,n_families=len(groups),n_worlds=len(worlds),n_pairs=len(frame),
                  min_worlds_per_family=min(map(len,groups)),max_worlds_per_family=max(map(len,groups)))
    return result


def fixed_world_interval(frame,value='delta'):
    """Exploratory repeat uncertainty conditional on these fixed worlds."""
    groups=[part[value].to_numpy(float) for _,part in frame.groupby('world_id',sort=True)]
    if not groups or any(len(g)<2 or not np.isfinite(g).all() for g in groups):
        raise ValueError('Each fixed world needs at least two finite paired repeats')
    v=[g.var(ddof=1)/len(g) for g in groups]
    result=_welch(v,[len(g)-1 for g in groups],np.mean([g.mean() for g in groups]),len(groups))
    result.update(scope=CONDITIONAL_SCOPE,n_worlds=len(groups),n_pairs=len(frame),
                  min_repeats=min(map(len,groups)),max_repeats=max(map(len,groups)))
    return result


def registry(plan):
    worlds=plan['worlds'];reps=plan['replicates'];seed_map=plan['seeds_by_world']
    if len(set(worlds))!=len(worlds) or set(seed_map)!=set(worlds) or reps!=list(range(1,len(reps)+1)):
        raise ValueError('Invalid world/replicate registry')
    seeds=[s for w in worlds for s in seed_map[w]]
    if any(len(seed_map[w])!=len(reps) for w in worlds) or len(set(seeds))!=len(seeds) or set(plan['seeds'])!=set(seeds) or len(plan['seeds'])!=len(seeds):
        raise ValueError('Seeds must be unique world-specific entries; global list is the union')
    variants=list(plan['variants']);seen=set();rows=[]
    for item in plan['runs']:
        w=item['world_id'];spec=item['spec'];seed=spec['seed'];variant=spec['variant']
        if w not in seed_map or seed not in seed_map[w] or variant not in variants:raise ValueError('Unregistered run')
        rep=seed_map[w].index(seed)+1
        if item.get('replicate')!=rep:raise ValueError('Replicate does not match actual seed')
        key=(w,seed,variant)
        if key in seen:raise ValueError('Duplicate world-seed-arm')
        seen.add(key);rows.append(dict(run_id=item['run_id'],world_id=w,family=plan['world_metadata'][w]['family'],seed=int(seed),replicate=rep,variant=variant))
    expected={(w,s,v) for w in worlds for s in seed_map[w] for v in variants}
    if seen!=expected:raise ValueError('Frozen matrix missing pair arm')
    frame=pd.DataFrame(rows)
    if frame.run_id.duplicated().any():raise ValueError('Duplicate run ID')
    return frame


def check_official_shape(plan,metadata):
    if plan.get('schema')!='v11-paired-campaign-v1':raise ValueError('Unexpected v11 plan schema')
    split=plan['split'];variants=set(metadata.variant)
    families=metadata[['world_id','family']].drop_duplicates().groupby('family').size()
    if split=='development':
        valid=len(metadata)==168 and len(plan['worlds'])==8 and len(plan['replicates'])==3 and variants==set(VARIANTS) and len(families)==4 and (families==2).all()
    elif split=='heldout':
        primary=plan['primary'];candidate=primary['candidate']
        expected=set(heldout_controls(candidate))|{candidate}
        key=plan['key_confirmatory']
        valid=(len(metadata)==24*4*len(expected) and len(plan['worlds'])==24 and len(plan['replicates'])==4 and candidate in CANDIDATES and variants==expected and len(families)==4 and (families==6).all() and primary['metric']=='hvr' and primary['round']==4 and primary['baseline']==BASELINE and key==dict(metric='hvr',round=4,candidate=candidate,baseline=MATCHED_LONG[candidate]))
    else:valid=False
    if not valid:raise ValueError('Frozen design differs from the predeclared v11 stage')


def complete_coverage(rows,metadata):
    completed=set(rows.loc[rows['round']==4,'run_id']) if len(rows) else set()
    missing=metadata[~metadata.run_id.isin(completed)]
    return dict(complete=missing.empty,planned_runs=len(metadata),completed_runs=len(completed),
                planned_worlds=int(metadata.world_id.nunique()),missing_runs=missing.to_dict('records'),
                formal_inference_if_complete_only=True)


def paired_table(rows,metadata,candidate,baseline):
    selected=rows[rows.variant.isin([candidate,baseline])].merge(metadata[['run_id','replicate']],on='run_id',validate='many_to_one')
    output=[]
    for (world,seed,round_n),part in selected.groupby(['world_id','seed','round'],sort=False):
        if set(part.variant)!={candidate,baseline}:continue
        if part.variant.duplicated().any():raise ValueError('Duplicate actual arm in pair')
        p=part.set_index('variant');a=p.loc[baseline];b=p.loc[candidate]
        row=dict(world_id=world,family=a.family,seed=int(seed),replicate=int(a.replicate),round=int(round_n),candidate=candidate,baseline=baseline,baseline_run_id=a.run_id,candidate_run_id=b.run_id)
        for metric in METRICS:
            row['baseline_'+metric]=a[metric];row['candidate_'+metric]=b[metric];row['delta_'+metric]=b[metric]-a[metric]
        output.append(row)
    return pd.DataFrame(output)


def summarize_pairs(paired,formal):
    worlds=[];contrasts=[]
    if paired.empty:return pd.DataFrame(),pd.DataFrame()
    for (candidate,baseline,world,family,round_n),part in paired.groupby(['candidate','baseline','world_id','family','round'],sort=False):
        for metric in METRICS:
            values=part['delta_'+metric].to_numpy(float)
            worlds.append(dict(candidate=candidate,baseline=baseline,world_id=world,family=family,round=round_n,metric=metric,n_pairs=len(values),mean=float(values.mean()),sd=float(values.std(ddof=1)) if len(values)>1 else None,se=float(values.std(ddof=1)/math.sqrt(len(values))) if len(values)>1 else None,negative_differences=int((values < -TIE_ATOL).sum()),ties=int((abs(values)<=TIE_ATOL).sum()),positive_differences=int((values>TIE_ATOL).sum())))
    if formal:
        for (candidate,baseline,round_n),part in paired.groupby(['candidate','baseline','round'],sort=False):
            for metric in METRICS:
                for fn in [stratified_world_interval,fixed_world_interval]:
                    contrasts.append(dict(candidate=candidate,baseline=baseline,round=round_n,metric=metric,**fn(part,'delta_'+metric)))
    return pd.DataFrame(worlds),pd.DataFrame(contrasts)


def aggregate_rows(rows,formal):
    output=[]
    for (variant,round_n),part in rows.groupby(['variant','round'],sort=False):
        for metric in METRICS:
            world=part.groupby(['family','world_id'])[metric].mean()
            mean=float(world.groupby('family').mean().mean())
            row=dict(variant=variant,round=round_n,metric=metric,mean=mean,n_worlds=int(part.world_id.nunique()),n_runs=len(part),scope=STRATIFIED_SCOPE if formal else 'development_descriptive_no_confirmatory_interval',lo=None,hi=None)
            if formal:row.update(stratified_world_interval(part,metric))
            output.append(row)
    return pd.DataFrame(output)


def initial_diversity(records,metadata):
    rows=[]
    for world,part in metadata[metadata.variant==BASELINE].groupby('world_id',sort=False):
        sets=[tuple(sorted(records[rid]['initial_indices'])) for rid in part.run_id if rid in records]
        rows.append(dict(world_id=world,observed_pairs=len(sets),unique_initial_sets=len(set(sets)),duplicate_occurrences=len(sets)-len(set(sets))))
    return pd.DataFrame(rows)


def development_contrasts(rows):
    if rows.empty:
        return pd.DataFrame(columns=['effect','round','metric','mean','n_worlds','n_pairs','weights','scope'])
    result=[]
    for (round_n,metric) in [(r,m) for r in range(1,5) for m in ('hvr','yield_gap','identified_yield_gap','elapsed_seconds')]:
        d=rows[rows['round']==round_n].pivot(index=['family','world_id','seed'],columns='variant',values=metric)
        for name,weights in DEV_CONTRASTS.items():
            if not set(weights).issubset(d.columns):continue
            p=d[list(weights)].dropna()
            if p.empty:continue
            delta=sum(p[v]*weight for v,weight in weights.items())
            world=delta.groupby(['family','world_id']).mean()
            result.append(dict(effect=name,round=round_n,metric=metric,mean=float(world.groupby('family').mean().mean()),n_worlds=len(world),n_pairs=len(p),weights=json.dumps(weights,sort_keys=True),scope='development_only_postselection_description_no_confirmatory_CI'))
    return pd.DataFrame(result)


def curve_figure(aggregate,rows,variants,metric,title):
    import plotly.graph_objects as go
    fig=go.Figure()
    for variant in variants:
        part=aggregate[(aggregate.variant==variant)&(aggregate.metric==metric)].sort_values('round');color=COLORS[VARIANTS.index(variant)]
        if part.lo.notna().all():
            fig.add_scatter(x=list(part['round'])+list(part['round'])[::-1],y=list(part.hi)+list(part.lo)[::-1],fill='toself',fillcolor=color,opacity=.12,line=dict(width=0),showlegend=False,hoverinfo='skip')
        fig.add_scatter(x=part['round'],y=part['mean'],mode='lines+markers',name=LABELS[variant],line=dict(color=color))
    if metric=='hvr':fig.add_hline(y=0,line_dash='dash',annotation_text='完整池Goal')
    if metric=='best_yield':
        goal=rows.groupby(['family','world_id']).goal_yield.first().groupby('family').mean().mean()
        for gap in (0,1,2,5):fig.add_scatter(x=[1,4],y=[goal-gap]*2,mode='lines',name='平均Goal' if gap==0 else f'平均Goal−{gap}pp',line=dict(color='#243b50',width=1,dash='dash' if gap==0 else 'dot'))
    _layout(fig,title,x='轮数（第1轮计入初始化）',y='归一化HV遗憾' if metric=='hvr' else '潜在产率/%')
    fig.update_layout(height=530,margin=dict(b=140),legend=dict(orientation='h',y=-.25))
    return fig


def paired_figures(paired, element_id="paired-world-heatmap"):
    import plotly.graph_objects as go
    final=paired[paired['round']==4]
    heat=final.pivot(index='world_id',columns='replicate',values='delta_hvr')
    seeds=final.pivot(index='world_id',columns='replicate',values='seed').reindex(index=heat.index,columns=heat.columns)
    limit=max(.001,float(abs(heat.to_numpy()).max()))
    fig=go.Figure(go.Heatmap(z=heat.to_numpy(),x=heat.columns,y=heat.index,customdata=seeds.to_numpy(),zmin=-limit,zmax=limit,zmid=0,colorscale=[[0,'#238478'],[.5,'#fffdf5'],[1,'#c76e42']],hovertemplate='%{y}<br>重复%{x}，seed%{customdata}<br>候选−对照ΔHVR=%{z:.6f}<extra></extra>',colorbar_title='ΔHVR'))
    _layout(fig,'每个世界、每个新起点的配对差',x='世界内部重复编号（跨世界seed不同）',y='')
    fig.update_layout(height=max(500,30*len(heat)+170),margin=dict(l=250))
    return [_div(fig,element_id)]


def verify_selection_reference(root,plan):
    from v11bench.audit import validate_selection_receipt
    if plan['split']=='development':
        path=root/'selection_receipt.json'
        if not path.exists():return None
        receipt=json.loads(path.read_text(encoding='utf-8'))
        if receipt.get('schema')!='v11-selection-v1' or receipt.get('development_manifest_sha256')!=plan['manifest_sha256']:
            raise ValueError('Development selection receipt does not identify this freeze')
        if receipt.get('status')=='selected' and receipt.get('selected_variant') not in CANDIDATES:
            raise ValueError('Receipt selected an unregistered candidate')
        if receipt.get('status')!='selected' and receipt.get('selected_variant') is not None:
            raise ValueError('Failed gate must leave selected_variant null')
        validate_selection_receipt(receipt)
        return receipt
    filename=plan['selection_receipt_file'];expected=plan['selection_receipt_sha256'];raw=(root/filename).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Locked selection receipt checksum mismatch')
    receipt=json.loads(raw)
    validate_selection_receipt(receipt)
    if receipt.get('status')!='selected' or receipt.get('selected_variant')!=plan['primary']['candidate']:
        raise ValueError('Locked receipt candidate does not match heldout primary')
    if plan.get('selection_receipt') is not None and receipt!=plan['selection_receipt']:
        raise ValueError('Embedded selection receipt differs from its frozen file')
    return receipt


def build_report(root,output):
    from plotly.offline import get_plotlyjs
    root,output=Path(root),Path(output)
    plan,rows,statuses,records,extras=load_campaign(root)
    meta=registry(plan);check_official_shape(plan,meta)
    split=plan['split'];dev=split=='development';receipt=verify_selection_reference(root,plan)
    coverage=complete_coverage(rows,meta)
    candidate=(receipt.get('selected_variant') if receipt is not None and receipt.get('status')=='selected' else None) if dev else plan['primary']['candidate']
    formal=not dev and coverage['complete']
    variants=list(plan['variants']);pairs=[]
    if len(rows):
        comparisons=([(v,BASELINE) for v in variants if v!=BASELINE] + [(v,MATCHED_LONG[v]) for v in CANDIDATES]) if dev else [(candidate,b) for b in heldout_controls(candidate)]
        pairs=[paired_table(rows,meta,c,b) for c,b in dict.fromkeys(comparisons)]
    paired=pd.concat(pairs,ignore_index=True) if pairs else pd.DataFrame()
    worlds,contrasts=summarize_pairs(paired,formal)
    aggregate=aggregate_rows(rows,formal) if len(rows) else pd.DataFrame()
    initial=initial_diversity(records,meta)
    output.mkdir(parents=True,exist_ok=True)
    for name,frame in [('run_status',statuses),('round_metrics',rows),('pair_registry',meta),('paired_round_metrics',paired),('world_paired_summary',worlds),('metric_contrasts',contrasts),('aggregate_curves',aggregate),('initial_set_diversity',initial)]:frame.to_csv(output/f'{name}.csv',index=False)
    coverage.update(split=split,primary_scope=STRATIFIED_SCOPE,development_performance_pooled=False,selected_candidate=candidate,v10_heldout_raw_records_restored=False)
    (output/'analysis_coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf-8')
    if receipt is not None:(output/'locked_selection_reference.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    primary=key=None
    comparison_files={'primary_contrast':BASELINE,'key_training_budget_contrast':MATCHED_LONG.get(candidate),'secondary_own_adam240_contrast':MATCHED_SHORT.get(candidate),'secondary_mc512_contrast':MC_CONTROL}
    for name,baseline in comparison_files.items():
        if formal:
            frame=contrasts[(contrasts['round']==4)&(contrasts.metric=='hvr')&(contrasts.baseline==baseline)&(contrasts.scope==STRATIFIED_SCOPE)]
            if len(frame)!=1:raise ValueError('Predeclared final contrast unavailable: '+name)
        else:frame=pd.DataFrame(columns=['candidate','baseline','metric','scope','mean','se','df','lo','hi','n_worlds','n_pairs'])
        frame.to_csv(output/f'{name}.csv',index=False)
        if formal and name=='primary_contrast':primary=frame.iloc[0]
        if formal and name=='key_training_budget_contrast':key=frame.iloc[0]
    conditional=contrasts[(contrasts['round']==4)&(contrasts.metric=='hvr')&(contrasts.scope==CONDITIONAL_SCOPE)] if formal else pd.DataFrame()
    conditional.to_csv(output/'conditional_fixed_world_intervals.csv',index=False)
    decision=superiority_decision(contrasts,candidate,MATCHED_LONG.get(candidate),formal)
    (output/'superiority_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    development=development_contrasts(rows) if dev else pd.DataFrame()
    if dev:development.to_csv(output/'development_factorial_descriptive.csv',index=False)
    calibration=calibration_tables(records,meta)
    for name,frame in zip(['calibration_per_tube','calibration_per_run','calibration_per_world','calibration_summary'],calibration[:4]):frame.to_csv(output/f'{name}.csv',index=False)
    (output/'calibration_coverage.json').write_text(json.dumps(calibration[4],ensure_ascii=False,indent=2),encoding='utf-8')
    diag_rows,diagnostics,stops=training_diagnostics(records)
    for name,frame in [('training_per_fit',diag_rows),('diagnostics',diagnostics),('training_stop_counts',stops)]:frame.to_csv(output/f'{name}.csv',index=False)
    counts=statuses.state.value_counts().to_dict()
    title='v11开发阶段：训练方法与模型的分开比较' if dev else 'v11新参数世界：训练方法独立验证'
    banner=('开发数据用于筛选候选，不是确认性优越证据。未通过冻结门槛时 selected=null，不补选其他模型。' if dev else '开发阶段已锁定候选；这里只测试同四类解析家族的新参数世界，不代表新化学机制或真实实验。')
    chunks=["<p class='alert'>合成数据 · 不含DFT · 同一整管产率–时间目标 · 初始化后统一样本池</p>",f'<h1>{title}</h1>',f'<p class="alert">{banner}</p>',
            f"<p>完成{counts.get('completed',0)}/{len(meta)}条；{len(plan['worlds'])}个参数世界，每世界{len(plan['replicates'])}次配对。每条初始12管，后续3轮各10管，共42管／210个观测。</p>",
            "<nav><a href='#result'>结论范围</a> · <a href='#curves'>曲线与Goal</a> · <a href='#factorial'>2×3比较</a> · <a href='#pairs'>世界与起点</a> · <a href='#diagnostics'>训练与耗时</a> · <a href='#calibration'>揭晓前预测</a> · <a href='#replay'>条件回放</a> · <a href='#status'>来源</a></nav>"]
    md=['# '+title,'',banner,'',f'状态：{counts}。','']
    if not coverage['complete']:
        msg='矩阵未完整完成，不生成正式主区间；缺失或失败不记为零分，也不补世界或重抽种子。'
        chunks.append('<p class="alert">'+msg+'</p>');md += [msg,'']
    chunks.append("<h2 id='result'>这一阶段能回答什么</h2>")
    if formal:
        primary_text=f"候选{candidate}−原Adam240/MC128：ΔHVR={primary['mean']:.6f}，95%家族分层世界区间[{primary.lo:.6f}, {primary.hi:.6f}]。"
        key_text=f"同一候选−同模型Adam360：ΔHVR={key['mean']:.6f}，95%区间[{key.lo:.6f}, {key.hi:.6f}]。"
        claim=('两个预设比较的区间上界均小于零，满足本次合成分布下的联合判据。' if decision['stable_lead_claim'] else '未同时满足两个预设比较的上界小于零，不能宣称稳定领先。')
        chunks += ['<p class="alert">'+primary_text+'<br>'+key_text+'<br>'+claim+'</p>',
                   '<p>负ΔHVR有利于候选。先平均同一世界的4次重复，再按每家族6个世界的方差构造区间，四家族等权：24个世界、96组配对，不是96个独立世界。只有第4轮HVR相对原基线与同模型Adam360的这两个预设比较用于上述判据；同模型Adam240、MC512、其他指标与轮次为探索性。</p>',
                   '<p>两个区间分别计算，报告的是同时满足两个条件的判据，不是一个多变量联合置信区间。跨零不证明等效；固定这24个世界的新起点区间另列，不能替换主区间。</p>']
        md += [primary_text,'',key_text,'',claim,'']
    elif dev:
        selected_text=f'已锁定候选：{candidate}。' if candidate else ('门槛未通过，selected=null。' if receipt is not None else '选择凭据尚未生成；本报告不自行选择候选，selected=null。')
        chunks += ['<p>七臂包括两种GP × 三种训练方式，以及MC512参照。Adam360用来回答多给训练计算是否已足够；Hybrid在Adam240后增加至多120次L-BFGS目标评估。只有两个Hybrid进入冻结的候选筛选。</p>', '<p class="alert">'+selected_text+'</p>']
        md += [selected_text,'']
    chunks.append('<p>本次恢复的是v10冻结代码和开发HTML；v10独立验证原始记录未恢复。本页不重建、合并或冒充v10的最终验证结果。</p>')
    if len(aggregate):
        chunks += ["<h2 id='curves'>优化曲线与完整池Goal</h2>",'<div class="grid">',_div(curve_figure(aggregate,rows,variants,'hvr','整管产率–时间HVR'),'hvr'),_div(curve_figure(aggregate,rows,variants,'best_yield','最高产率与Goal'),'yield'),'</div>',
                   '<p>开发曲线只展示均值。完整留出曲线的阴影是逐轮家族分层世界近似区间，不是同时置信带。每世界分别按自身Goal判断1/2/5个绝对产率百分点；平均Goal仅作图示。</p>']
        final=aggregate[aggregate['round']==4].pivot(index='variant',columns='metric',values='mean')
        final.to_csv(output/'final_summary.csv');cols=['hvr','yield_gap','identified_yield_gap','within_1pp','within_2pp','within_5pp','elapsed_seconds']
        chunks += [final[cols].round(6).to_html(classes='table'),'<p>identified_yield_gap先按观测选优，再评价所选点的潜在产率；它区分没有发现好点与发现后未识别好点。</p>']
        md += ['## 最终均值','',md_table(final[cols].round(6).reset_index()),'']
    if receipt is not None:chunks += ['<details><summary>开发选择凭据（只读）</summary><pre>'+html.escape(json.dumps(receipt,ensure_ascii=False,indent=2))+'</pre></details>']
    chunks.append("<h2 id='factorial'>训练方式 × 噪声模型：2×3拆分</h2>")
    if dev and len(development):
        d=development[(development['round']==4)&(development.metric=='hvr')]
        chunks += [d.round(6).to_html(index=False,classes='table'),'<p>仅作开发阶段描述，不从多个差值中挑显著者；资源与性能门槛由独立审计产生的选择凭据决定。</p>']
    else:chunks += ['<p>2×3拆分只使用独立开发阶段；正式验证不补回未入选的开发臂，不合并开发数据计算区间。</p>']
    if len(paired):
        chunks += ["<h2 id='pairs'>每个世界和起点的实际差异</h2>",'<p>绿色为候选HVR更低，橙色为对照更低；重复编号只在其世界内有意义，展示全部配对。</p>']
        heat_choices=[(v,BASELINE) for v in CANDIDATES] if dev else [(candidate,BASELINE),(candidate,MATCHED_LONG[candidate])]
        for n,(c,b) in enumerate(heat_choices):
            chosen=paired[(paired.candidate==c)&(paired.baseline==b)]
            if len(chosen):chunks += ['<h3>'+html.escape(LABELS[c]+' − '+LABELS[b])+'</h3>',*paired_figures(chosen, 'paired-world-heatmap-'+str(n))]
        chunks += ['<p>初始集合按排序后的条件集合计数；seed不同不保证集合不同，重复如实保留。</p>',initial.to_html(index=False,classes='table')]
    chunks.append("<h2 id='diagnostics'>训练做了多少计算，为什么停止</h2>")
    if len(diagnostics):
        chunks += [diagnostics.round(6).to_html(index=False,classes='table'),stops.to_html(index=False,classes='table'),
                   '<p>Adam240有241次目标评估、240次梯度评估；Adam360有361次目标评估；Hybrid最多241+120=361次目标评估。相同评估次数上限不等于相同墙钟成本。耗时来自本次共同环境，不是电解或HPLC耗时。</p>',
                   '<p>训练目标包含边际似然与已注册先验并按观测数归一化。目标更低不保证选点更好；优化器停止或原始参数梯度小，也不证明全局收敛。Hybrid的best_step仅指Adam热身，最终位置看best_stage和best_evaluation。</p>']
    chunks.append("<h2 id='calibration'>揭晓新管之前，预测是否可信</h2>")
    if len(calibration[3]):
        chunks += [calibration[3].round(6).to_html(index=False,classes='table'),*calibration_figures(calibration[3]),
                   '<p>模型先保存本轮所选新管的预测，再揭晓结果。95%覆盖率分别比较潜在真值与潜在区间、带噪观测与含新管噪声的区间；联合NLPD按一管五点的完整协方差计算。更窄的区间只有在覆盖合理时才有意义。</p>',
                   '<p>每次轨迹先汇总30根新管，再平均重复、世界与家族。latent RMSE在每条轨迹内先平均平方误差再开根。不同策略选择的管不同，这些是各策略实际选点上的前瞻诊断，不是同一个固定测试集上的预测能力排名；不据此另选验证赢家。</p>']
    chunks += ['<p>预测记录完整性：'+html.escape(json.dumps(calibration[4],ensure_ascii=False))+'</p>']
    if len(records):chunks += replay(records,candidate or BASELINE)
    problems=statuses[statuses.state!='completed']
    chunks += ["<h2 id='status'>原始状态与来源</h2>",f'<p>状态：{html.escape(str(counts))}。计划外文件未纳入：{html.escape(str(extras))}。报告只读冻结计划、选择凭据、原始记录与预先保存的预测；不拟合、不产生新观测。</p>',problems.to_html(index=False,classes='table') if len(problems) else '<p>全部计划记录正常完成，无失败替换。</p>']
    md += ['## 范围','', '开发与验证严格分开；四类解析函数的新参数世界不等于真实电化学泛化。v10独立验证原始记录未恢复。校准评价局限于各策略实际选择的新管。','']
    (output/'README.md').write_text('\n'.join(md),encoding='utf-8')
    css="body{max-width:1480px;margin:30px auto;padding:0 22px;font:16px/1.6 Arial,'Microsoft YaHei',sans-serif;color:#243b50;background:#fafcfb}h1,h2{color:#238478}h2{margin-top:40px}.alert{background:#fff0d3;padding:12px 18px;border-left:5px solid #c76e42}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}th,td{border:1px solid #d5dedb;padding:6px 10px;text-align:left}th{background:#e9f2ef}nav,.replay-controls{background:#e9f2ef;padding:12px}.replay-controls{display:flex;flex-wrap:wrap;gap:16px}.replay-controls select{max-width:330px;padding:6px}nav a,summary{color:#17675d}@media(max-width:950px){.grid{grid-template-columns:1fr}}"
    document="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>"+title+"</title><style>"+css+"</style><script>"+get_plotlyjs()+"</script></head><body>"+'\n'.join(chunks)+"</body></html>"
    (output/'report.html').write_text(document,encoding='utf-8')
    return dict(split=split,planned=len(meta),counts=counts,complete=coverage['complete'],formal_inference=formal,selected_candidate=candidate,stable_lead_claim=decision['stable_lead_claim'],report=str(output/'report.html'))


def training_diagnostics(records):
    """Read exact saved call counts and stop reasons, not a convergence guess."""
    rows=[]
    for rid,record in records.items():
        for event in record['events']:
            if event.get('kind')!='propose' or event['round']==1:continue
            diag=event.get('diagnostics',{});fit=diag.get('model',{});acq=diag.get('acquisition',{})
            required=('fit_method','total_objective_evaluations','total_gradient_evaluations','termination_reason','best_stage','best_evaluation')
            if any(k not in fit for k in required):raise ValueError('Saved v11 fit diagnostics incomplete: '+rid)
            steps=acq.get('steps',[]);history=fit.get('warmup_loss_history',fit.get('loss_history',[]))
            zeros=[x.get('raw_hard_mc_zero_count',x.get('all_mc_zero_count')) for x in steps]
            total=sum(x.get('eligible_candidates',0) for x in steps)
            fields=dict(run_id=rid,variant=record['config']['variant'],round=event['round'],fit_seconds=diag.get('fit_seconds'),acquisition_seconds=diag.get('acquisition_seconds'),fit_method=fit['fit_method'],total_objective_evaluations=fit['total_objective_evaluations'],total_gradient_evaluations=fit['total_gradient_evaluations'],warmup_objective_evaluations=fit.get('warmup_objective_evaluations'),polish_objective_evaluations=fit.get('polish_objective_evaluations'),termination_reason=fit['termination_reason'],optimizer_iterations=fit.get('optimizer_iterations'),optimizer_iteration_cap=fit.get('optimizer_iteration_cap'),polish_evaluation_cap=fit.get('polish_evaluation_cap'),best_stage=fit['best_stage'],best_evaluation=fit['best_evaluation'],best_gradient_inf=fit.get('best_gradient_inf'),warmup_best_at_budget=float(fit.get('warmup_best_step',fit.get('best_step'))==fit.get('fit_steps_requested')),warmup_last10_objective_improvement=history[-11]-history[-1] if len(history)>=11 else None,polish_objective_improvement=fit.get('objective_improvement'),polish_seconds=fit.get('polish_seconds',0),numerical_fallback=int(fit.get('numerical_failure') is not None),budget_stop=int(fit['termination_reason'] in ('evaluation_budget_exhausted','iteration_budget_exhausted','fixed_adam_budget')),raw_hard_zero_fraction=sum(zeros)/total if zeros and all(v is not None for v in zeros) and total else None,all_candidates_raw_zero_steps=sum(v==x.get('eligible_candidates') for v,x in zip(zeros,steps)) if zeros and all(v is not None for v in zeros) else None,tied_selection_steps=sum(x.get('max_score_ties',0)>1 for x in steps),tube_correlation=fit.get('rho',fit.get('tube_correlation')),tube_noise_variance_standardized=fit.get('tube_noise_variance_standardized'))
            rows.append(fields)
    frame=pd.DataFrame(rows)
    if frame.empty:return frame,pd.DataFrame(),pd.DataFrame()
    summary=frame.groupby('variant',sort=False).agg(adaptive_fits=('variant','size'),mean_fit_seconds=('fit_seconds','mean'),mean_acquisition_seconds=('acquisition_seconds','mean'),mean_total_objective_evaluations=('total_objective_evaluations','mean'),max_total_objective_evaluations=('total_objective_evaluations','max'),mean_total_gradient_evaluations=('total_gradient_evaluations','mean'),mean_polish_objective_evaluations=('polish_objective_evaluations','mean'),median_polish_objective_improvement=('polish_objective_improvement','median'),median_warmup_last10_objective_improvement=('warmup_last10_objective_improvement','median'),warmup_best_at_budget_fraction=('warmup_best_at_budget','mean'),budget_stop_fraction=('budget_stop','mean'),numerical_fallbacks=('numerical_fallback','sum'),mean_raw_hard_zero_fraction=('raw_hard_zero_fraction','mean'),all_candidates_raw_zero_steps=('all_candidates_raw_zero_steps','sum'),tied_selection_steps=('tied_selection_steps','sum'),mean_tube_correlation=('tube_correlation','mean')).reset_index()
    stops=frame.groupby(['variant','termination_reason','best_stage'],dropna=False).size().rename('fit_count').reset_index()
    return frame,summary,stops


def diagnostic_table(records):
    return training_diagnostics(records)[1]


def calibration_figures(summary):
    import plotly.graph_objects as go
    labels=[LABELS.get(v,v) for v in summary.variant]
    figure=go.Figure()
    for key,label,color in [('latent_coverage95','潜在函数95%覆盖','#238478'),('observation_coverage95','新管观测95%覆盖','#c76e42')]:
        figure.add_bar(x=summary[key],y=labels,name=label,orientation='h',marker_color=color)
    figure.add_vline(x=.95,line_dash='dash',annotation_text='名义95%')
    _layout(figure,'各策略实际新选管上的预测覆盖',x='覆盖比例',y='')
    figure.update_layout(barmode='group',height=max(480,65*len(summary)+160),margin=dict(l=340,b=120),legend=dict(orientation='h',y=-.18),xaxis_range=[0,1])
    width=go.Figure()
    for key,label,color in [('latent_width95_pp','潜在95%区间宽度','#238478'),('observation_width95_pp','观测95%区间宽度','#c76e42')]:
        width.add_bar(x=summary[key],y=labels,name=label,orientation='h',marker_color=color)
    _layout(width,'区间宽度需结合覆盖率阅读',x='绝对产率百分点',y='')
    width.update_layout(barmode='group',height=max(480,65*len(summary)+160),margin=dict(l=340,b=120),legend=dict(orientation='h',y=-.18))
    return [_div(figure,'calibration-coverage'),_div(width,'calibration-width')]


CALIBRATION_METRICS = (
    'latent_coverage95', 'observation_coverage95', 'latent_rmse_pp',
    'observation_joint_nlpd', 'observation_joint_nlpd_per_point',
    'latent_width95_pp', 'observation_width95_pp',
)


def calibration_tables(records, metadata):
    """Aggregate saved, pre-reveal forecasts; never recompute a posterior.

    Individual tubes -> run -> world -> equal family means. Run-level latent
    RMSE is sqrt(mean MSE), not mean of per-tube RMSE. All later aggregation
    averages that run-level metric. Methods selected different new tubes.
    """
    by_id = metadata.set_index('run_id')
    tubes, missing, expected = [], [], 0
    for rid, record in records.items():
        info = by_id.loc[rid]
        for event in record['events']:
            if event.get('kind') != 'reveal' or event['round'] == 1:
                continue
            expected += 1
            forecast = event.get('forward_calibration')
            if forecast is None:
                missing.append({'run_id': rid, 'round': event['round']})
                continue
            if forecast.get('schema') != 'v11_forward_calibration_v1':
                raise ValueError('Unknown forward calibration schema')
            if forecast.get('evaluation_scope') != 'policy_selected_new_tubes':
                raise ValueError('Calibration scope is not prospective selected tubes')
            entries = forecast['per_tube']
            if len(entries) != forecast['tube_count'] or len(entries) != len(event['indices']):
                raise ValueError('Calibration count differs from newly revealed tubes')
            for entry in entries:
                tubes.append(dict(run_id=rid, world_id=info.world_id, family=info.family,
                                  variant=info.variant, seed=int(info.seed),
                                  replicate=int(info.replicate), round=event['round'],
                                  latent_available=bool(forecast['latent_available']), **entry))
    tube = pd.DataFrame(tubes)
    coverage = dict(expected_adaptive_reveals=expected,
                    recorded_adaptive_reveals=expected-len(missing),
                    missing=missing, complete=not missing,
                    evaluation_scope='policy_selected_new_tubes',
                    posterior_recomputed=False,
                    independent_fixed_test_set=False)
    if tube.empty:
        return tube, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), coverage
    required = {'latent_mse_pp2', *CALIBRATION_METRICS}
    if not required.issubset(tube):
        raise ValueError('Forward calibration per-tube fields are incomplete')
    run_rows = []
    keys = ['variant', 'family', 'world_id', 'run_id', 'seed', 'replicate']
    for key, part in tube.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row.update(tube_count=len(part), adaptive_rounds=int(part['round'].nunique()))
        for metric in CALIBRATION_METRICS:
            values = part[metric].dropna().to_numpy(float)
            if len(values) and not np.isfinite(values).all():
                raise ValueError(f'Nonfinite saved calibration metric: {metric}')
            if metric == 'latent_rmse_pp':
                mse = part.latent_mse_pp2.dropna().to_numpy(float)
                if len(mse) and (not np.isfinite(mse).all() or (mse < 0).any()):
                    raise ValueError('Invalid latent calibration MSE')
                row[metric] = float(np.sqrt(mse.mean())) if len(mse) else None
            else:
                row[metric] = float(values.mean()) if len(values) else None
        run_rows.append(row)
    runs = pd.DataFrame(run_rows)
    worlds = runs.groupby(['variant', 'family', 'world_id'], as_index=False)[list(CALIBRATION_METRICS)].mean()
    summary = []
    for variant, part in worlds.groupby('variant', sort=False):
        row = dict(variant=variant, n_worlds=len(part),
                   n_runs=int((runs.variant == variant).sum()),
                   n_tubes=int((tube.variant == variant).sum()),
                   scope='descriptive_policy_selected_new_tubes_equal_family_world_means')
        for metric in CALIBRATION_METRICS:
            value = part.groupby('family')[metric].mean().mean()
            row[metric] = float(value) if pd.notna(value) else None
        summary.append(row)
    return tube, runs, worlds, pd.DataFrame(summary), coverage


def superiority_decision(contrasts, candidate, own_budget_baseline, complete):
    """Conjunctive predeclared gate; no replacement by a secondary contrast."""
    decision = dict(selected_candidate=candidate, complete=bool(complete),
                    primary_baseline=BASELINE, budget_baseline=own_budget_baseline,
                    primary_hi=None, budget_hi=None, both_upper_bounds_below_zero=False,
                    stable_lead_claim=False,
                    scope=STRATIFIED_SCOPE,
                    note='No equivalence claim follows from an interval crossing zero.')
    if not complete or candidate is None or own_budget_baseline is None or contrasts.empty:
        return decision
    values = []
    for baseline in [BASELINE, own_budget_baseline]:
        p = contrasts[(contrasts.candidate == candidate) &
                      (contrasts.baseline == baseline) &
                      (contrasts['round'] == 4) &
                      (contrasts.metric == 'hvr') &
                      (contrasts.scope == STRATIFIED_SCOPE)]
        if len(p) != 1:
            raise ValueError('Missing or duplicated predeclared superiority contrast')
        values.append(float(p.iloc[0].hi))
    decision.update(primary_hi=values[0], budget_hi=values[1],
                    both_upper_bounds_below_zero=all(v < 0 for v in values),
                    stable_lead_claim=all(v < 0 for v in values))
    return decision


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args(argv)
    print(json.dumps(build_report(a.root,a.output),ensure_ascii=False,indent=2))


# Replay is copied as presentation-only code below; it reads completed records.

def replay(records, primary_variant):
    """Read-only chooser: actual observations appear only after their reveal.

    The artifact necessarily stores the full evaluator record, but the replay
    never presents future conditions as if the optimizer already selected them.
    """
    if not records:
        return []
    available={r['config']['variant'] for r in records.values()}
    if primary_variant not in available:
        primary_variant=BASELINE if BASELINE in available else sorted(available)[0]
    payload=[]
    for key,record in sorted(records.items()):
        events=[e for e in record["events"] if e.get("kind")=="reveal"]
        truth=np.asarray(record["truth"],float)
        obs=np.asarray(record["observations_table"],float)
        final_indices=events[-1]["observed_indices"]
        local={original:slot for slot,original in enumerate(final_indices)}
        rounds=[]
        for event in events:
            seen=event["observed_indices"]
            rounds.append(dict(round=int(event["round"]),seen=[local[i] for i in seen],
                               added=[local[i] for i in event["indices"]],
                               best_by_time=truth[seen].max(0).tolist(),best_yield=float(truth[seen].max())))
        config=record["config"]
        payload.append(dict(run_id=key,world=record["world_id"],seed=config["seed"],variant=config["variant"],
                            label=LABELS.get(config["variant"],config["variant"]),rounds=rounds,
                            conditions=[record["conditions"][i] for i in final_indices],
                            observations=obs[final_indices].tolist(),
                            goal_by_time=truth.max(0).tolist(),goal_yield=float(truth.max())))
    serial=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    controls="""<h2 id='replay'>逐轮回放：可切换每个模型、世界和重复</h2>
<p>先选择同一个世界与重复，再比较模型。默认是主候选的第一条完整轨迹，不按效果选例子。蓝绿色热图只显示已经揭晓的带噪声结果；尚未做的管及其条件不会提前显示。</p>
<div class='replay-controls'><label>世界 <select id='replay-world'></select></label><label>重复seed <select id='replay-seed'></select></label><label>模型 <select id='replay-model'></select></label><label>揭晓至第 <input type='range' min='1' max='4' value='1' id='replay-round'> <strong id='replay-round-value'>1</strong> 轮</label></div>
<p id='replay-info'></p><div class='grid'><div id='replay-heatmap'></div><div id='replay-time-goal'></div></div>
<p>左图是优化器实际收到的观测；右图是评估者的潜在真值视图。右图的包络可以来自不同配方，不是一管的动力学曲线。完整池Goal仅用于评估，不输入模型。</p>
<div id='replay-model-curves'></div>
<details open><summary>本轮新选管的完整条件与五点观测</summary><div id='replay-condition-table'></div></details>
<p>想看最终累计条件，逐轮查看本表即可；全部记录与每轮选择已保存在原始JSON中。曲线的1/2/5差距均是绝对产率百分点。</p>
"""
    script="""<script>
(function(){
const runs=__PAYLOAD__, colors=__COLORS__, labels=__LABELS__, order=__ORDER__;
const world=document.getElementById('replay-world'), seed=document.getElementById('replay-seed'), model=document.getElementById('replay-model'), slider=document.getElementById('replay-round');
const style={font:{family:'Arial, Microsoft YaHei, sans-serif',size:13,color:'#243b50'},paper_bgcolor:'#fafcfb',plot_bgcolor:'#fafcfb',margin:{l:80,r:25,t:55,b:65}};
function options(element,values,label){const old=element.value;element.replaceChildren();values.forEach(v=>{let o=document.createElement('option');o.value=String(v);o.textContent=label?label(v):String(v);element.appendChild(o)});if(values.map(String).includes(old))element.value=old;}
options(world,[...new Set(runs.map(r=>r.world))].sort());
options(model,order.filter(v=>runs.some(r=>r.variant===v)),v=>labels[v]||v);model.value=__PRIMARY__;
function updateSeeds(){options(seed,[...new Set(runs.filter(r=>r.world===world.value).map(r=>r.seed))].sort((a,b)=>a-b));}
function render(){
 const run=runs.find(r=>r.world===world.value&&String(r.seed)===seed.value&&r.variant===model.value);if(!run)return;
 slider.max=run.rounds.length;if(Number(slider.value)>run.rounds.length)slider.value=run.rounds.length;
 const index=Number(slider.value)-1,e=run.rounds[index],times=[40,60,80,100,120];
 document.getElementById('replay-round-value').textContent=e.round;
 document.getElementById('replay-info').textContent=`${run.run_id}｜本轮新增${e.added.length}管，累计${e.seen.length}管／${e.seen.length*5}个观测；完整池最高潜在产率${run.goal_yield.toFixed(2)}%。`;
 const rows=e.seen.map(i=>run.conditions[i]),z=e.seen.map(i=>run.observations[i]);
 const names=rows.map(c=>`${c.recipe_id} · ${c.electrode} · J=${c.current_density}`);
 const hover=rows.map(c=>{const text=Object.entries(c).map(([k,v])=>`${k}: ${String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;')}`).join('<br>');return times.map(()=>text)});
 Plotly.react('replay-heatmap',[{type:'heatmap',z,x:times,y:names,zmin:0,zmax:100,colorscale:'Viridis',customdata:hover,hovertemplate:'%{customdata}<br>%{x}min：观测%{z:.2f}%<extra></extra>',colorbar:{title:'观测/%'}}],{...style,title:'已经揭晓的实验结果',height:Math.max(470,Math.min(1100,23*rows.length+130)),margin:{l:180,r:60,t:55,b:65},xaxis:{title:'时间/min'},yaxis:{autorange:'reversed'}},{responsive:true,displaylogo:false});
 const traces=[{x:times,y:run.goal_by_time,name:'完整池逐时间Goal',mode:'lines+markers',line:{color:'#243b50',dash:'dash'}}];
 run.rounds.slice(0,index+1).forEach((r,j)=>traces.push({x:times,y:r.best_by_time,name:`第${r.round}轮已发现包络`,mode:'lines+markers',line:{color:colors[(j+1)%colors.length]}}));
 Plotly.react('replay-time-goal',traces,{...style,title:'逐时间Goal与已发现潜在产率',height:500,xaxis:{title:'时间/min'},yaxis:{title:'潜在产率/%',range:[0,100]},legend:{orientation:'h',y:-.2},margin:{l:65,r:20,t:55,b:130}},{responsive:true,displaylogo:false});
 const paired=runs.filter(r=>r.world===world.value&&String(r.seed)===seed.value).sort((a,b)=>order.indexOf(a.variant)-order.indexOf(b.variant));
 const curves=paired.map(r=>({x:r.rounds.slice(0,index+1).map(e=>e.round),y:r.rounds.slice(0,index+1).map(e=>e.best_yield),name:r.label,mode:'lines+markers',line:{color:colors[order.indexOf(r.variant)%colors.length],width:r.variant===run.variant?4:1.5},opacity:r.variant===run.variant?1:.7}));
 [0,1,2,5].forEach(gap=>curves.push({x:[1,run.rounds.length],y:[run.goal_yield-gap,run.goal_yield-gap],name:gap?`Goal−${gap}个百分点`:'完整池最高产率Goal',mode:'lines',line:{color:'#243b50',width:1,dash:gap?'dot':'dash'}}));
 Plotly.react('replay-model-curves',curves,{...style,title:'相同世界、相同起点：各模型实际优化轨迹',height:520,xaxis:{title:'实验轮数（第1轮计入初始化）',dtick:1},yaxis:{title:'已发现最高潜在产率/%'},legend:{orientation:'h',y:-.2},margin:{l:70,r:25,t:55,b:150}},{responsive:true,displaylogo:false});
 const table=document.createElement('table');table.className='table';let header=document.createElement('tr');const columns=['round',...Object.keys(run.conditions[e.added[0]]||{}),...times.map(t=>`observed_${t}min_percent`)];columns.forEach(k=>{let th=document.createElement('th');th.textContent=k;header.appendChild(th)});table.appendChild(header);
 e.added.forEach(i=>{let tr=document.createElement('tr');const values={round:e.round,...run.conditions[i]};times.forEach((t,j)=>values[`observed_${t}min_percent`]=run.observations[i][j].toFixed(3));columns.forEach(k=>{let td=document.createElement('td');td.textContent=String(values[k]);tr.appendChild(td)});table.appendChild(tr)});document.getElementById('replay-condition-table').replaceChildren(table);
}
world.addEventListener('change',()=>{updateSeeds();render()});seed.addEventListener('change',render);model.addEventListener('change',render);slider.addEventListener('input',render);updateSeeds();render();
})();
</script>"""
    script=script.replace('__PAYLOAD__',serial).replace('__COLORS__',json.dumps(COLORS)).replace('__LABELS__',json.dumps(LABELS,ensure_ascii=False)).replace('__ORDER__',json.dumps(VARIANTS)).replace('__PRIMARY__',json.dumps(primary_variant))
    return [controls,script]



if __name__=="__main__":main()
