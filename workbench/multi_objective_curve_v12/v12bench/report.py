"""Read-only V12 full-factorial report. Never fits a model or generates observations.

Development is technical/resource qualification only. Heldout inference uses
world means, fixed-family Welch uncertainty and predeclared Holm families.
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
from v11bench.report import (
    METRICS, STRATIFIED_SCOPE, registry, complete_coverage, paired_table,
    aggregate_rows, stratified_world_interval,
    calibration_tables as _calibration_tables,
    training_diagnostics as _training_diagnostics,
)
from v12bench.freeze import VARIANTS as FROZEN_VARIANTS, CORE_VARIANTS, MODELS, BASELINE
VARIANTS=tuple(FROZEN_VARIANTS)
GP_NAMES={'ordinary':'普通 GP','role_mix':'Role-mix GP','signed':'Signed GP','joint_time':'Joint-time GP'}
POLICY_NAMES={'curve240':'整曲线 MC NEHVI','qlognehvi240':'整曲线 qLogNEHVI','endpoint240':'120 min qLogNEI'}
COLORS=('#526db0','#b18b30','#238478','#c76e42','#aa5790','#60517c','#7c981e','#ce7198','#3a91a6','#9b6840','#929292')
LABELS={'random':'随机选管'}
for _gp in MODELS:
    for _suffix,_policy in POLICY_NAMES.items():
        _key=f'{_gp}_{_suffix}'
        if _key in VARIANTS: LABELS[_key]=f'{GP_NAMES[_gp]} · {_policy}'
PRIMARY_COMPARISONS=tuple((v,BASELINE) for v in CORE_VARIANTS if v!=BASELINE)
SECONDARY_COMPARISONS=(
    ('role_mix_curve240','ordinary_curve240'),
    ('role_mix_qlognehvi240','ordinary_qlognehvi240'),
    *((f'{m}_qlognehvi240',f'{m}_curve240') for m in MODELS),
)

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

def initial_diversity(records,metadata):
    rows=[]
    for world,part in metadata[metadata.variant==BASELINE].groupby('world_id',sort=False):
        sets=[tuple(sorted(records[rid]['initial_indices'])) for rid in part.run_id if rid in records]
        rows.append(dict(world_id=world,observed_pairs=len(sets),unique_initial_sets=len(set(sets)),
                         duplicate_occurrences=len(sets)-len(set(sets))))
    return pd.DataFrame(rows)


def check_official_shape(plan, metadata):
    if plan.get('schema')!='v12-paired-campaign-v1':
        raise ValueError('Unexpected V12 plan schema')
    split=plan['split']
    nw,nr,nf=(4,1,1) if split=='development' else (16,3,4) if split=='heldout' else (0,0,0)
    families=metadata[['world_id','family']].drop_duplicates().groupby('family').size()
    if not (len(metadata)==nw*nr*11 and len(plan['worlds'])==nw and len(plan['replicates'])==nr
            and set(metadata.variant)==set(VARIANTS) and len(families)==4 and (families==nf).all()):
        raise ValueError('Frozen design differs from the full V12 11-arm matrix')


def holm_adjust(pvalues):
    """Holm step-down adjusted two-sided p-values, returned in input order."""
    p=np.asarray(pvalues,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('All predeclared p-values must be finite and in [0,1]')
    order=np.argsort(p,kind='stable');out=np.empty(len(p));running=0.
    for i,index in enumerate(order):
        running=max(running,(len(p)-i)*p[index]);out[index]=min(1.,running)
    return out


def paired_test(frame):
    """World-averaged fixed-family Welch interval with a two-sided t test."""
    from scipy.stats import t
    result=stratified_world_interval(frame,'delta_hvr')
    if result['se']==0:
        p=1. if result['mean']==0 else 0.
        statistic=0. if result['mean']==0 else math.copysign(math.inf,result['mean'])
    else:
        statistic=result['mean']/result['se']
        p=float(2*t.sf(abs(statistic),result['df']))
    return dict(**result,test_statistic=statistic,p_two_sided=p,
                ci_level=.95,ci_adjusted_for_multiplicity=False,
                test='fixed_family_stratified_world_Welch_t_approximation')


def contrast_family(paired, comparisons, family_name, formal):
    """Keep each prespecified family complete; no deletion of inconvenient tests."""
    rows=[]
    for candidate,baseline in comparisons:
        part=paired[(paired.candidate==candidate)&(paired.baseline==baseline)&(paired['round']==4)]
        if part.empty:
            if formal: raise ValueError('Missing prespecified contrast: '+candidate+' / '+baseline)
            continue
        world=part.groupby(['family','world_id']).delta_hvr.mean()
        row=dict(candidate=candidate,baseline=baseline,round=4,metric='hvr',
                 test_family=family_name,family_size=len(comparisons),
                 mean=float(world.groupby('family').mean().mean()),n_worlds=len(world),n_pairs=len(part),
                 scope=STRATIFIED_SCOPE if formal else 'descriptive_only_no_inference',
                 lo=None,hi=None,p_two_sided=None,p_holm=None,reject_holm=False,better_after_holm=False)
        if formal: row.update(paired_test(part))
        rows.append(row)
    frame=pd.DataFrame(rows)
    if formal:
        if len(frame)!=len(comparisons):raise ValueError('Incomplete hypothesis family')
        frame['p_holm']=holm_adjust(frame.p_two_sided)
        frame['reject_holm']=frame.p_holm<.05
        frame['better_after_holm']=frame.reject_holm & (frame['mean']<0)
    return frame


def default_decision(primary,final_means,formal):
    """Best mean among Holm-qualified core arms only; not a global-best claim."""
    decision=dict(schema='v12-report-default-decision-v1',formal_inference=bool(formal),
                  baseline=BASELINE,selected_default=BASELINE,qualified_arms=[],
                  default_changed=False,stable_lead_claim=False,
                  claim_scope='tested_same_objective_arms_on_new_parameter_worlds_in_same_four_families',
                  global_best_claim=False,development_performance_used=False,
                  recommendation_only=True,frozen_ui_default=BASELINE,automatic_ui_configuration_change=False)
    if not formal:return decision
    if len(primary)!=7 or set(primary.candidate)!={c for c,b in PRIMARY_COMPARISONS}:
        raise ValueError('Default selection requires the full seven-test primary family')
    qualified=primary.loc[primary.better_after_holm,'candidate'].tolist()
    decision['qualified_arms']=qualified
    if qualified:
        selected=min(qualified,key=lambda v:(float(final_means[v]),v))
        decision.update(selected_default=selected,default_changed=True,stable_lead_claim=True)
    return decision


def calibration_tables(records,metadata):
    # Random has no GP and therefore no posterior; absence is expected, not a failure.
    kept={rid:r for rid,r in records.items() if r['config']['variant']!='random'}
    result=list(_calibration_tables(kept,metadata))
    result[-1].update(random_excluded_no_posterior=True,
                      random_runs_excluded=len(records)-len(kept))
    return tuple(result)


def training_diagnostics(records):
    kept={rid:r for rid,r in records.items() if r['config']['variant']!='random'}
    return _training_diagnostics(kept)


def layers_table():
    rows=[]
    for variant in VARIANTS:
        if variant=='random':
            rows.append(dict(variant=variant,gp='无',training='无',acquisition='统一池随机选管',
                             mc_samples=None,objective='随机对照；按相同产率–时间指标评价',primary_grid=False))
            continue
        gp=next(m for m in MODELS if variant.startswith(m+'_'))
        suffix=variant[len(gp)+1:]
        rows.append(dict(variant=variant,gp=GP_NAMES[gp],training='Adam 240 steps',
                         acquisition=POLICY_NAMES[suffix],mc_samples=128,
                         objective='120 min终点产率' if suffix=='endpoint240' else '整管产率–时间HV',
                         primary_grid=variant in CORE_VARIANTS))
    return pd.DataFrame(rows)


def factorial_figure(final):
    import plotly.graph_objects as go
    z=[[float(final.loc[f'{gp}_{suffix}','hvr']) for suffix in ('curve240','qlognehvi240')] for gp in MODELS]
    figure=go.Figure(go.Heatmap(z=z,x=['整曲线 MC NEHVI','整曲线 qLogNEHVI'],
                              y=[GP_NAMES[m] for m in MODELS],colorscale='Viridis_r',
                              text=[[f'{v:.5f}' for v in row] for row in z],texttemplate='%{text}',
                              colorbar_title='HVR↓',hovertemplate='%{y}<br>%{x}<br>平均HVR=%{z:.6f}<extra></extra>'))
    _layout(figure,'相同 Adam240 / MC128：4种 GP × 2种采集',x='',y='')
    figure.update_layout(height=430,margin=dict(l=150))
    return figure


def audit_reference(root,plan):
    path=root/'final_record_audit.json'
    if not path.exists():return dict(pass_for_inference=False,reason='final_record_audit.json missing')
    raw=path.read_bytes();audit=json.loads(raw)
    good=(audit.get('schema')=='v12-readonly-audit-v1' and audit.get('result')=='pass'
          and audit.get('exit_code')==0 and audit.get('complete_campaign') is True
          and audit.get('manifest_sha256')==plan.get('manifest_sha256')
          and audit.get('error_count')==0)
    # Use the once-completed audit as evidence and reject a changed plan/record.
    mismatches=[]
    if good:
        for relative,expected in audit.get('input_file_sha256',{}).items():
            target=root/relative
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=expected:
                mismatches.append(relative)
        if not audit.get('input_file_sha256'):mismatches.append('audit missing input_file_sha256')
    return dict(pass_for_inference=good and not mismatches,sha256=hashlib.sha256(raw).hexdigest(),
                manifest_sha256=audit.get('manifest_sha256'),changed_since_audit=mismatches,
                reason=None if good and not mismatches else 'audit incomplete, failed, mismatched, or inputs changed')


def gate_reference(root,plan):
    path=root/'development_gate.json' if plan['split']=='development' else root/plan['gate_receipt_file']
    if not path.exists():return None
    raw=path.read_bytes();receipt=json.loads(raw)
    if receipt.get('schema')!='v12-development-gate-v1':raise ValueError('Unexpected gate receipt schema')
    if plan['split']=='heldout' and hashlib.sha256(raw).hexdigest()!=plan['gate_receipt_sha256']:
        raise ValueError('Frozen heldout gate receipt checksum mismatch')
    return receipt


def build_report(root,output):
    from plotly.offline import get_plotlyjs
    root,output=Path(root),Path(output)
    plan,rows,statuses,records,extras=load_campaign(root)
    metadata=registry(plan);check_official_shape(plan,metadata)
    dev=plan['split']=='development';coverage=complete_coverage(rows,metadata)
    audit=audit_reference(root,plan);gate=gate_reference(root,plan)
    formal=not dev and coverage['complete'] and audit['pass_for_inference']
    comparisons=list(dict.fromkeys([*PRIMARY_COMPARISONS,*SECONDARY_COMPARISONS,
                                    ('ordinary_endpoint240',BASELINE),('role_mix_endpoint240',BASELINE),('random',BASELINE)]))
    pairs=[paired_table(rows,metadata,c,b) for c,b in comparisons] if len(rows) else []
    paired=pd.concat(pairs,ignore_index=True) if pairs else pd.DataFrame(columns=['candidate','baseline','round'])
    aggregate=aggregate_rows(rows,formal) if len(rows) else pd.DataFrame()
    primary=contrast_family(paired,PRIMARY_COMPARISONS,'primary_core_vs_baseline_Holm7',formal)
    secondary=contrast_family(paired,SECONDARY_COMPARISONS,'secondary_matched_kernel_policy_Holm6',formal)
    final=aggregate[aggregate['round']==4].pivot(index='variant',columns='metric',values='mean') if len(aggregate) else pd.DataFrame()
    decision=default_decision(primary,final.hvr.to_dict() if len(final) else {},formal)
    initial=initial_diversity(records,metadata);layers=layers_table()
    calibration=calibration_tables(records,metadata)
    fits,diagnostics,stops=training_diagnostics(records)
    output.mkdir(parents=True,exist_ok=True)
    tables={'run_status':statuses,'round_metrics':rows,'pair_registry':metadata,
            'paired_round_metrics':paired,'aggregate_curves':aggregate,'initial_set_diversity':initial,
            'primary_contrasts_holm7':primary,'secondary_matched_contrasts_holm6':secondary,
            'strategy_layers':layers,'training_per_fit':fits,'diagnostics':diagnostics,'training_stop_counts':stops}
    for name,frame in zip(['calibration_per_tube','calibration_per_run','calibration_per_world','calibration_summary'],calibration[:4]):tables[name]=frame
    for name,frame in tables.items():frame.to_csv(output/f'{name}.csv',index=False)
    final.to_csv(output/'final_summary.csv')
    coverage.update(split=plan['split'],formal_inference=formal,primary_scope=STRATIFIED_SCOPE,
                    development_performance_used_for_selection=False,audit=audit)
    for name,value in [('analysis_coverage',coverage),('default_decision',decision),
                       ('calibration_coverage',calibration[4]),('audit_reference',audit)]:
        (output/f'{name}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    if gate is not None:(output/'resource_gate_reference.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2),encoding='utf-8')
    counts=statuses.state.value_counts().to_dict()
    title='V12 开发预检：完整模型矩阵的技术与资源检查' if dev else 'V12 独立验证：GP结构 × 整曲线采集函数'
    banner=('本阶段只有4个世界、每世界1次重复，只判断技术和资源可行性；不按效果淘汰模型，不用开发结果选择赢家。' if dev else
            '全部11个配置按冻结计划进入新参数世界；主要比较为相同目标下的4种GP × 2种采集。')
    chunks=[f'<h1>{title}</h1>',f'<p class="alert">{banner}</p>',
            '<p class="alert">合成数据 · 不含DFT · 固定反应物 · 初始化覆盖电极后统一候选池 · Adam与采集函数是不同层</p>',
            f'<p>完成 {counts.get("completed",0)}/{len(metadata)} 条；{len(plan["worlds"])} 个参数世界，每世界 {len(plan["replicates"])} 次配对。每条初始12管，后续3轮各10管，共42管／210个观测（每管五时间点）。</p>',
            "<nav><a href='#result'>结论范围</a> · <a href='#layers'>方案层次</a> · <a href='#curves'>曲线与Goal</a> · <a href='#factorial'>4×2热图</a> · <a href='#contrasts'>配对比较</a> · <a href='#pairs'>逐世界热图</a> · <a href='#diagnostics'>训练与耗时</a> · <a href='#calibration'>预测校准</a> · <a href='#replay'>条件回放</a></nav>",
            "<h2 id='result'>结论及其适用范围</h2>"]
    md=['# '+title,'',banner,'']
    if formal:
        eligible=decision['qualified_arms']
        text=('通过Holm7校正且HVR低于基线的配置：'+('、'.join(eligible) if eligible else '无')+'。')
        text+='本轮建议配置：'+decision['selected_default']+'；界面初始配置仍为固定基线，推荐卡片不自动改写实验设置。'
        chunks += ['<p class="alert">'+html.escape(text)+'</p>',
            '<p>主分析先平均同一世界的3次重复，再按每家族4个世界计算方差，4个家族等权：16个世界是推断单位，48次配对不是48个独立世界。七个预设双侧检验统一做Holm校正，负效应且校正p<0.05才视为优于基线。区间为逐比较名义95%区间，未作多重比较校正。</p>',
            '<p>若多项通过，只在这些配置中按本轮平均HVR提出推荐；这不证明其优于其余通过者，也不证明全局最优。未通过不等于模型等效。结论限于相同四类解析机制的新参数世界，不代表真实电化学或未知机制。</p>']
        md += [text,'','主判断使用七项Holm校正；名义95%区间未作多重比较校正。配置推荐不构成全局最优证明。','']
    elif dev:
        state=gate.get('status') if gate else '尚无资源门槛凭据'
        chunks += ['<p>开发预检状态：'+html.escape(str(state))+'。建议保持 ordinary_curve240；无性能筛选。</p>']
        md += ['开发阶段不选择性能赢家；建议保持 ordinary_curve240。','']
    else:
        chunks += ['<p class="alert">正式矩阵未完整通过审计，停止确认性推断；失败或缺失不算作零分，不补抽有利世界。</p>']
        md += ['矩阵或审计未完整通过，不生成确认性结论。','']
    chunks += ["<h2 id='layers'>每一层究竟改了什么</h2>",layers.to_html(index=False,classes='table'),
               '<p>四种GP只改变相似性结构；Adam240固定训练预算；MC128固定后验积分样本数；整曲线MC NEHVI与qLogNEHVI都评价产率–时间超体积，但实现与数值近似不同。qLogNEI在本代码中仅看120 min终点，作为目标差异对照，不进入同目标优越性检验。随机配置不训练GP、不产生后验区间。</p>']
    if len(aggregate):
        chunks += ["<h2 id='curves'>优化曲线与完整候选池Goal</h2>",'<div class="grid">',
                   _div(curve_figure(aggregate,rows,list(CORE_VARIANTS),'hvr','同目标8配置：整曲线HVR'),'hvr-core'),
                   _div(curve_figure(aggregate,rows,list(VARIANTS),'best_yield','全部配置：最高产率与Goal'),'yield-all'),'</div>',
                   '<p>HVR越低越好，完整池Goal为0；产率差距按各世界自己的最高潜在产率计算。1/2/5pp均为绝对产率百分点。阴影仅在完整验证后绘制，表示逐轮名义95%区间，不是同时置信带。</p>',
                   final[['hvr','yield_gap','identified_yield_gap','within_1pp','within_2pp','within_5pp','elapsed_seconds']].round(6).to_html(classes='table'),
                   '<p>identified_yield_gap先按带噪观测选出最佳点，再评价该点潜在产率；最高潜在产率则检查已做过的实验中实际发现了多好的点。</p>']
        md += ['## 第4轮均值','',md_table(final.round(6).reset_index()),'']
    if set(CORE_VARIANTS).issubset(final.index):
        chunks += ["<h2 id='factorial'>GP结构 × 采集函数</h2>",_div(factorial_figure(final),'factorial-heatmap')]
    chunks += ["<h2 id='contrasts'>预设配对比较</h2>",'<h3>主要比较：7个同目标配置分别减去普通GP＋整曲线MC NEHVI</h3>',primary.round(6).to_html(index=False,classes='table'),
               '<h3>次要比较：Role-mix效应与每种GP内的采集函数效应</h3>',secondary.round(6).to_html(index=False,classes='table'),
               '<p>次要6项构成单独Holm6家族，只解释结构和采集的匹配效应，不替换Holm7主结论；两个家族并非合并控制所有13项的总体错误率。负差值有利于candidate。终点qLogNEI和随机臂只作描述性对照。</p>']
    if len(paired):
        chunks += ["<h2 id='pairs'>每个世界、每个起点：全部七项主比较</h2>",'<p>绿色为candidate的HVR更低；橙色为baseline更低。展示全部配对，不挑有利例子。</p>']
        for n,(candidate,baseline) in enumerate(PRIMARY_COMPARISONS):
            part=paired[(paired.candidate==candidate)&(paired.baseline==baseline)]
            if len(part):chunks += ['<details><summary>'+html.escape(LABELS[candidate]+' − '+LABELS[baseline])+'</summary>',*paired_figures(part,'paired-world-'+str(n)),'</details>']
        chunks += [initial.to_html(index=False,classes='table'),'<p>初始集合按排序后的条件集合计数，seed不同不保证集合不同；重复如实保留。</p>']
    chunks += ["<h2 id='diagnostics'>相同训练预算下的实际耗时与停止记录</h2>",diagnostics.round(6).to_html(index=False,classes='table'),stops.to_html(index=False,classes='table'),
               '<p>非随机配置均使用Adam240／MC128，通常为241次目标评估与240次梯度评估。参数量与后验运算不同，因此相同步数不等于相同耗时；运行时间来自本次CPU环境，非电解或检测耗时。目标值包含先验且按观测数归一化，不跨结构直接解释为预测能力排名。</p>',
               "<h2 id='calibration'>揭晓前预测诊断</h2>"]
    if len(calibration[3]):
        chunks += [calibration[3].round(6).to_html(index=False,classes='table'),*calibration_figures(calibration[3]),
                   '<p>预测在揭晓前保存。每管5点联合NLPD使用完整协方差；95%覆盖率分别评价潜在真值与带噪观测。先按30根新管汇总到轨迹，再按重复、世界与家族等权；轨迹RMSE先平均平方误差再开根。各策略选点不同，因此是各自实际选点上的前瞻诊断，不是共同固定测试集，不据此另选赢家。</p>']
    chunks += ['<p>预测覆盖记录：'+html.escape(json.dumps(calibration[4],ensure_ascii=False))+'</p>']
    if records:chunks += replay(records,decision['selected_default'])
    if gate is not None:chunks += ['<details><summary>技术与资源门槛凭据</summary><pre>'+html.escape(json.dumps(gate,ensure_ascii=False,indent=2))+'</pre></details>']
    chunks += ['<details><summary>审计与完整性</summary><pre>'+html.escape(json.dumps(coverage,ensure_ascii=False,indent=2))+'</pre></details>',
               '<p>报告只读取冻结计划、原始记录和预测证明，不拟合、不生成新观测。状态：'+html.escape(str(counts))+'；计划外文件未使用：'+html.escape(str(extras))+'</p>']
    md += ['## 比较边界','','终点qLogNEI优化的目标不同，不据此宣称qLogNEI普遍较差。该矩阵不包含新的DFT描述符方案。各预测指标为各自选点诊断。','']
    (output/'README.md').write_text('\n'.join(md),encoding='utf-8')
    css="body{max-width:1480px;margin:30px auto;padding:0 22px;font:16px/1.6 Arial,'Microsoft YaHei',sans-serif;color:#243b50;background:#fafcfb}h1,h2{color:#238478}h2{margin-top:40px}.alert{background:#fff0d3;padding:12px 18px;border-left:5px solid #c76e42}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}th,td{border:1px solid #d5dedb;padding:6px 10px;text-align:left}th{background:#e9f2ef}nav,.replay-controls{background:#e9f2ef;padding:12px}.replay-controls{display:flex;flex-wrap:wrap;gap:16px}.replay-controls select{max-width:440px;padding:6px}nav a,summary{color:#17675d}@media(max-width:950px){.grid{grid-template-columns:1fr}}"
    document="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>"+title+"</title><style>"+css+"</style><script>"+get_plotlyjs()+"</script></head><body>"+'\n'.join(chunks)+"</body></html>"
    (output/'report.html').write_text(document,encoding='utf-8')
    return dict(split=plan['split'],planned=len(metadata),counts=counts,complete=coverage['complete'],
                formal_inference=formal,selected_default=decision['selected_default'],
                qualified_arms=decision['qualified_arms'],report=str(output/'report.html'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    print(json.dumps(build_report(args.root,args.output),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
