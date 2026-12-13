"""Family-balanced weekly results, paired comparisons, explicit incomplete-run handling."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import task_catalog
from .run import jobs_for,job_name
from .io import atomic_json

LABELS={'onehot_qlog':'GP + qLogNEI','signed_qlog':'Signed + qLogNEI','role_mix_qlog':'Role mix + qLogNEI','onehot_eikb':'GP + EI-KB','random':'Random search'}
KEYS=['encoding','method','initialization','batch_size']

def arm_name(encoding,method,initialization,batch_size):
    return f'{encoding} / {LABELS[method]} / {initialization} / q{batch_size}'

def balanced(values):
    """One observation per task/seed; equally weight families, then tasks, then seeds."""
    return float(values.groupby(['family','task']).value.mean().groupby('family').mean().mean())

def bootstrap_seed_interval(d,metric,draws=5000):
    # Known tasks kept fixed, resample seed blocks, same multiplicities for all families/tasks.
    v=d.assign(value=d[metric]).groupby(['seed','family','task']).value.mean().groupby(['seed','family']).mean().groupby('seed').mean()
    if len(v)<2:return [None,None]
    rng=np.random.default_rng(19753);b=rng.choice(v.to_numpy(),(draws,len(v)),replace=True).mean(1)
    return [float(x) for x in np.quantile(b,[.025,.975])]

def collect(out):
    out=Path(out);manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    expected={job_name(j):j for j in jobs_for(manifest['plan'])};runs=[];missing=[];failed=[];rows=[];initials={};truth_hashes={}
    for name,job in expected.items():
        p=out/('run_'+name+'.json')
        if not p.exists():missing.append(name);continue
        r=json.loads(p.read_text(encoding='utf-8'))
        if r['source_hash']!=manifest['source_hash'] or any(r[k]!=v for k,v in job.items()):raise ValueError('Result provenance mismatch')
        if r['status']!='ok':failed.append(dict(run=name,error=r.get('error')));continue
        key=(r['task'],r['seed'],r['initialization'],r['batch_size'])
        if key in initials and initials[key]!=r['initial_ids']:raise ValueError('Unpaired initialization')
        initials[key]=r['initial_ids']
        if r['task'] in truth_hashes and truth_hashes[r['task']]!=r['truth_sha256']:raise ValueError('Reference table mismatch')
        truth_hashes[r['task']]=r['truth_sha256']
        ids=[i for b in r['batches'] for i in b['ids']]
        if len(ids)!=len(set(ids)) or len(ids)!=r['batch_size']*r['rounds']:raise ValueError('Repeated/missing candidates')
        if any(b['visible_n_before']!=(b['week']-1)*r['batch_size'] for b in r['batches']):raise ValueError('Feedback leakage')
        runs.append(r)
        for t in r['trajectory']:
            rows.append({k:r[k] for k in KEYS+['task','seed']}|dict(family=r['dataset']['family'],split=r['dataset']['split'],arm=arm_name(**{k:r[k] for k in KEYS}),**t))
    # Verify nested random starts on every task/seed where all throughputs are available.
    for task in manifest['plan']['tasks']:
        for seed in manifest['plan']['seeds']:
            starts={q:initials.get((task,seed,'random',q)) for q in [5,10,15]}
            if all(starts.values()) and not (starts[5]==starts[10][:5] and starts[10]==starts[15][:10]):raise ValueError('Random prefixes not nested')
    return manifest,runs,pd.DataFrame(rows),dict(expected=len(expected),completed=len(runs),failures=failed,missing=missing,
                      complete=not failed and not missing,paired_initials_verified=True,truth_alignment_verified=True)

def generate(out):
    out=Path(out);manifest,runs,df,audit=collect(out)
    atomic_json(out/'integrity_v2.json',audit)
    if df.empty:raise ValueError('No completed runs to summarize')
    df.to_csv(out/'trajectories.csv',index=False)
    summary=[]
    for scope,z in [('all_known_tasks',df),('development',df[df.split=='development']),('validation',df[df.split=='validation'])]:
        for key,g in z.groupby(KEYS+['week']):
            row=dict(zip(KEYS+['week'],key));row.update(scope=scope,task_count=g.task.nunique(),seed_count=g.seed.nunique(),runs=len(g),complete=audit['complete'])
            for metric in ['gap_pp','normalized_gap','hit_1pp','hit_2pp','hit_5pp']:
                row[metric]=balanced(g.assign(value=g[metric]));ci=bootstrap_seed_interval(g,metric)
                row[metric+'_ci_low'],row[metric+'_ci_high']=ci
            summary.append(row)
    summary=pd.DataFrame(summary);summary.to_csv(out/'summary.csv',index=False)
    # Within-family outputs prevent aggregation from hiding reversal between chemical families.
    df.groupby(['family']+KEYS+['week'])[['gap_pp','normalized_gap','hit_1pp','hit_2pp','hit_5pp']].mean().to_csv(out/'family_results.csv')
    hit_rows=[]
    for r in runs:
        for threshold in [1,2,5]:
            first=r['metrics'][f'first_hit_{threshold}pp']
            hit_rows.append({k:r[k] for k in KEYS+['task','seed']}|dict(family=r['dataset']['family'],threshold_pp=threshold,
                              first_hit_week=first,reached=first is not None,censor_week=7))
    pd.DataFrame(hit_rows).to_csv(out/'first_hits.csv',index=False)
    comparisons=[]
    # No implicit dropping of failed/unmatched runs for formal comparisons.
    if audit['complete']:
        pairs=[]
        arms=manifest['plan']['arms']
        for init in manifest['plan']['initializations']:
            base=('dft','onehot_qlog',init,5)
            for a in arms:
                new=(a['encoding'],a['method'],init,a['batch_size'])
                if new!=base:pairs.append(('model' if a['batch_size']==5 else 'throughput',new,base))
        for a in arms:
            pairs.append(('initialization',(a['encoding'],a['method'],'kmeans',a['batch_size']),
                                          (a['encoding'],a['method'],'random',a['batch_size'])))
        for scope,z in [('all_known_tasks',df),('validation',df[df.split=='validation'])]:
            for week in [4,7]:
                zz=z[z.week==week]
                for kind,new,base in pairs:
                    def get(key):
                        mask=np.ones(len(zz),bool)
                        for c,v in zip(KEYS,key):mask&=zz[c].to_numpy()==v
                        return zz[mask].set_index(['family','task','seed']).sort_index()
                    a,b=get(new),get(base)
                    if a.empty or not a.index.equals(b.index):continue
                    for metric in ['gap_pp','hit_1pp','hit_2pp','hit_5pp']:
                        diff=(a[metric].astype(float)-b[metric].astype(float)).rename('value').reset_index()
                        ci=bootstrap_seed_interval(diff,'value')
                        comparisons.append(dict(scope=scope,week=week,kind=kind,new=arm_name(*new),base=arm_name(*base),metric=metric,
                                                delta=balanced(diff),ci_low=ci[0],ci_high=ci[1],pairs=len(diff),
                                                inference='descriptive paired seed bootstrap; fixed known tasks; no multiplicity correction'))
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    make_html(out,df,summary,audit)
    return audit

def make_html(out,df,summary,audit):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plotly.offline import get_plotlyjs
    parts=['<!doctype html><html><head><meta charset="utf-8"><title>Benchmark ver2</title><style>body{font-family:system-ui;max-width:1250px;margin:30px auto;padding:0 20px;color:#243343}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ddd}small{color:#586574}</style><script>'+get_plotlyjs()+'</script></head><body>',
           '<h1>固定底物 · 每周一批 · Benchmark ver2</h1>',
           f'<p>完整轨迹 {audit["completed"]}/{audit["expected"]}；失败 {len(audit["failures"])}。第一轮为初始化，第四轮为主要终点，第七轮为长期终点。</p>',
           '<p>阈值：距表内最高产率 ≤1 / 2 / 5 个百分点。汇总先按任务、再按家族等权。误差线是固定任务下种子重采样的95%区间，不表示新化学体系的不确定性。随机重复次数较少时区间应谨慎解读。</p>']
    if not audit['complete']:parts.append('<p style="color:#b03932">运行不完整：以下为已完成记录的暂存展示，禁止据此宣称模型胜出。配对检验未生成。</p>')
    z=summary[summary.scope=='all_known_tasks']
    for init in ['random','kmeans']:
        for title,subset in [('模型比较',z[(z.initialization==init)&(z.batch_size==5)]),('通量比较',z[(z.initialization==init)&(z.encoding=='dft')&(z.method=='onehot_qlog')])]:
            fig=make_subplots(rows=1,cols=2,subplot_titles=['距各自最高产率的平均差距','达到最高产率以下1个百分点的比例'])
            for keys,g in subset.groupby(KEYS):
                g=g.sort_values('week');name=arm_name(*keys)
                fig.add_trace(go.Scatter(x=g.week,y=g.gap_pp,mode='lines+markers',name=name,error_y=dict(type='data',array=g.gap_pp_ci_high-g.gap_pp,arrayminus=g.gap_pp-g.gap_pp_ci_low)),row=1,col=1)
                fig.add_trace(go.Scatter(x=g.week,y=g.hit_1pp,mode='lines+markers',name=name,showlegend=False,error_y=dict(type='data',array=g.hit_1pp_ci_high-g.hit_1pp,arrayminus=g.hit_1pp-g.hit_1pp_ci_low)),row=1,col=2)
            fig.add_hline(y=0,line_dash='dash',annotation_text='Goal：差距=0',row=1,col=1)
            for threshold in [1,2,5]:fig.add_hline(y=threshold,line_dash='dot',opacity=.3,row=1,col=1)
            fig.update_xaxes(title_text='轮数 / 周（第一周为初始化）',dtick=1)
            fig.update_yaxes(title_text='产率百分点',row=1,col=1);fig.update_yaxes(title_text='达标比例',range=[0,1.02],row=1,col=2)
            fig.update_layout(title=f'{title} · {init}',height=530,legend=dict(orientation='h',y=-.25),margin=dict(b=150))
            parts.append(fig.to_html(full_html=False,include_plotlyjs=False))
    # Representative traces chosen by task order and first seed, never by quality of result.
    family_tasks=df[['family','task']].drop_duplicates().sort_values('task').groupby('family').head(1)
    seed=int(df.seed.min())
    for task in family_tasks.task:
        g=df[(df.task==task)&(df.seed==seed)&(df.method=='onehot_qlog')&(df.encoding=='dft')]
        fig=go.Figure()
        for (init,q),gg in g.groupby(['initialization','batch_size']):
            fig.add_trace(go.Scatter(x=gg.week,y=gg.best_yield,mode='lines+markers',name=f'{init}, batch {q}'))
        goal=float(g.goal.iloc[0]);fig.add_hline(y=goal,line_dash='dash',annotation_text=f'Goal {goal:.2f}%')
        fig.update_layout(title=f'单任务示例：{task} · seed {seed}（按任务编号选取）',xaxis_title='周',yaxis_title='累计已发现最高产率 / %',height=450)
        parts.append(fig.to_html(full_html=False,include_plotlyjs=False))
    table=z[z.week.isin([4,7])][KEYS+['week','gap_pp','hit_1pp','hit_2pp','hit_5pp']]
    parts.append('<h2>第四、七轮结果</h2>'+table.round(4).to_html(index=False))
    parts.append('<p>公开固定底物条件优化；不是真实电化学验证。不同通量消耗不同数量实验。所有方法均取消类别配额。</p></body></html>')
    (out/'report.html').write_text('\n'.join(parts),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('out');args=p.parse_args();print(json.dumps(generate(args.out),ensure_ascii=False))
if __name__=='__main__':main()
