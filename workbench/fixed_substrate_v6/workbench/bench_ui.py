"""Weekly benchmark UI: immutable historical evidence and new paired comparisons."""
import json,os,subprocess,sys,time,uuid
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from bench_v2.data import ROOT,task_catalog,load_task
from bench_v2.run import METHODS,make_plan,job_name
from bench_v2.report import KEYS,LABELS,balanced,bootstrap_seed_interval
from . import store,charts
from .conditions import detail,LABELS as COLS

@st.cache_data
def read_csv(path,stamp):return pd.read_csv(path)

def frame(path):return read_csv(str(path),path.stat().st_mtime_ns)

def sources():
    return sorted([p.parent for p in (ROOT/'results_benchmark_v2').glob('*/manifest.json')])+sorted([p.parent for p in (store.HOME/'weekly_jobs').glob('*/manifest.json')])

def launch(plan,workers=2,path=None,resume=False):
    if path is None:path=store.HOME/'weekly_jobs'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);path.mkdir(parents=True)
    if resume:(path/'cancel.flag').unlink(missing_ok=True)
    store.atomic_json(path/'request.json',dict(plan=plan,workers=workers,resume=resume))
    store.atomic_json(path/'status.json',dict(state='queued',completed=0,total=len(plan['tasks'])*len(plan['seeds'])*len(plan['arms'])*len(plan['initializations']),failures=0))
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (path/'worker.log').open('ab') as log:
        p=subprocess.Popen([sys.executable,'-m','workbench.week_runner',str(path.resolve())],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,**({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
    store.atomic_json(path/'process.json',dict(pid=p.pid));return path

@st.cache_data
def historical_events(path,stamp):
    r=store.read_json(path);events=[];seen=[]
    for b,t in zip(r['batches'],r['trajectory']):
        events.append(dict(kind='propose',round=b['week']-1,ids=b['ids'],visible_n=len(seen)))
        seen.extend(b['observations']);events.append(dict(kind='reveal',round=b['week']-1,ids=b['ids'],observations=b['observations'],best_observed=t['best_yield'],reference_best_tried=t['best_yield'],**t))
    return events,r

def pick_folder(key):
    options=sources()
    if not options:st.info('还没有完整结果，可先运行一个小规模比较。');return None
    return st.selectbox('结果集',options,format_func=lambda p:p.name,key=key)

def replay(view):
    st.title('让 benchmark 一步一步发生')
    st.caption('固定反应物，每周一批；先锁定整批条件，再揭晓产率。历史回放无需训练。')
    folder=pick_folder('v2_replay_folder')
    if folder is None:return
    plan=store.read_json(folder/'manifest.json')['plan'];c=st.columns(3)
    task=c[0].selectbox('固定反应物任务',plan['tasks']);seed=c[1].selectbox('重复种子',plan['seeds']);init=c[2].selectbox('初始化',plan['initializations'])
    arms={f"{a['encoding']} / {LABELS[a['method']]} / batch {a['batch_size']}":a for a in plan['arms']}
    preferred=[k for k,a in arms.items() if a['batch_size']==10 and a['encoding']=='dft' and a['method'] in ['role_mix_qlog','onehot_qlog']]
    selected=st.multiselect('同一起点比较',list(arms),default=preferred or list(arms)[:2]);series={}
    for label in selected:
        p=folder/('run_'+job_name(dict(task=task,seed=seed,initialization=init,**arms[label]))+'.json')
        if not p.exists():st.warning(label+' 尚未完成');continue
        r=store.read_json(p)
        if r['status']!='ok':st.warning(label+' 运行失败，未纳入比较');continue
        series[label]=historical_events(str(p),p.stat().st_mtime_ns)[0]
    from .weekly import public_fixed
    d,truth=public_fixed(task)
    qset={arms[k]['batch_size'] for k in selected}
    if len(qset)>1:st.caption('当前比较不同batch：按同周数对齐，各自首批数量不同。')
    view(series,d,truth,'weekly_replay',weekly=True)

def summarize(folder):
    from bench_v2.report import collect
    _,runs,df,audit=collect(folder)
    if df.empty:raise ValueError('还没有完成的轨迹。')
    df.to_csv(folder/'trajectories.csv',index=False)
    store.atomic_json(folder/'integrity_v2.json',audit)
    return audit

def comparison():
    st.title('比较不同方法的优化曲线')
    folder=pick_folder('v2_compare_folder')
    if folder is None:return
    status=store.read_json(folder/'status.json') if (folder/'status.json').exists() else {}
    audit_path=folder/'integrity_v2.json'
    if not audit_path.exists():audit_path=folder/'integrity.json'
    if audit_path.exists():
        audit=store.read_json(audit_path)
        st.caption(f"完成 {audit.get('completed','?')} / {audit.get('expected','?')} 条；失败 {len(audit.get('failures',[]))} 条")
        if not audit.get('complete'):st.warning('运行未完成：仅供进度查看，不生成正式配对结论。')
    if st.button('从轨迹更新汇总',disabled=folder.parent.name=='results_benchmark_v2'):
        with st.spinner('核验首批、协议和反馈记录…'):summarize(folder)
    p=folder/'trajectories.csv'
    if not p.exists():st.info('完成部分轨迹后，点击更新汇总。');return
    df=frame(p);kind=st.radio('比较类型',['模型','初始化','通量','编码','自由组合'],horizontal=True)
    scopes=['全部家族等权']+sorted(df.family.unique())+sorted(df.task.unique())
    scope=st.selectbox('任务范围',scopes);z=df if scope==scopes[0] else df[(df.family==scope)|(df.task==scope)]
    c=st.columns(4)
    defaults={k:sorted(z[k].unique()) for k in KEYS}
    fixed={ '模型':['initialization','batch_size','encoding'], '初始化':['method','batch_size','encoding'], '通量':['method','initialization','encoding'], '编码':['method','initialization','batch_size'], '自由组合':[]}[kind]
    labels={'method':'模型','encoding':'输入表示','initialization':'初始化','batch_size':'每周通量'}
    for col,k in zip(c,KEYS):
        opts=defaults[k]
        preferred=10 if k=='batch_size' else 'kmeans' if k=='initialization' else 'dft' if k=='encoding' else 'role_mix_qlog'
        if k in fixed:
            val=col.selectbox(labels[k],opts,index=opts.index(preferred) if preferred in opts else 0,key='cmp_'+kind+k);z=z[z[k]==val]
        else:
            vals=col.multiselect(labels[k],opts,default=opts,key='cmp_'+kind+k);z=z[z[k].isin(vals)]
    if z.empty:st.info('该组合没有记录；不同通量并非都已运行全部模型。');return
    metric=st.selectbox('纵轴',['gap_pp','hit_1pp','hit_2pp','hit_5pp','best_yield'],format_func=lambda x:{'gap_pp':'距各任务最高产率的差距 / pp','hit_1pp':'1pp达标比例','hit_2pp':'2pp达标比例','hit_5pp':'5pp达标比例','best_yield':'累计最好产率 / %'}[x])
    if metric=='best_yield' and z.task.nunique()>1:st.info('绝对产率曲线请先选择单个固定反应物任务；跨任务采用Goal差距或达标比例。');return
    fig=go.Figure();stats=[]
    for key,g in z.groupby(KEYS):
        rows=[]
        for week,h in g.groupby('week'):
            val=balanced(h.assign(value=h[metric]));lo,hi=bootstrap_seed_interval(h,metric);rows.append((week,val,lo,hi))
            stats.append(dict(zip(KEYS,key))|dict(week=week,value=val,ci_low=lo,ci_high=hi,seeds=h.seed.nunique(),tasks=h.task.nunique()))
        rr=pd.DataFrame(rows,columns=['week','value','low','high']);rr[['low','high']]=rr[['low','high']].apply(pd.to_numeric,errors='coerce');name=f'{key[0]} / {LABELS[key[1]]} / {key[2]} / q{key[3]}'
        fig.add_trace(go.Scatter(x=rr.week,y=rr.value,mode='lines+markers',name=name,error_y=dict(type='data',array=(rr.high-rr.value).clip(lower=0),arrayminus=(rr.value-rr.low).clip(lower=0))))
    if metric=='best_yield':fig.add_hline(y=float(z.goal.iloc[0]),line_dash='dash',annotation_text=f'Goal={z.goal.iloc[0]:.2f}%')
    if metric=='gap_pp':
        for value in [0,1,2,5]:fig.add_hline(y=value,line_dash='dash' if value==0 else 'dot',opacity=.45,annotation_text='Goal' if value==0 else f'{value} pp')
    fig.update_layout(xaxis_title='周数（第1周为初始化）',yaxis_title=metric,height=520);st.plotly_chart(fig,use_container_width=True)
    table=pd.DataFrame(stats);st.dataframe(table[table.week.isin([4,7])],hide_index=True,use_container_width=True)
    st.download_button('下载当前比较数据',table.to_csv(index=False).encode('utf-8-sig'),'comparison.csv')
    st.caption('家族→任务→seed等权；误差条为固定任务、seed块bootstrap的95%区间。5个seed只是初步证据；未作多重比较校正。')
    paired=folder/'paired_comparisons.csv'
    if paired.exists():
        with st.expander('已保存的配对比较及区间'):
            pp=frame(paired);st.dataframe(pp,use_container_width=True)

def run_page():
    st.title('运行新的周预算 benchmark')
    st.caption('每次创建独立结果目录；首周初始化占一批，之后全局自由选点。默认100步拟合、64次MC。')
    tasks=st.multiselect('固定反应物任务',[m['task'] for m in task_catalog()],default=['suzuki__s00'])
    kind=st.radio('比较预设',['模型','初始化','通量','编码','完整矩阵'],horizontal=True)
    labels={f'{e} / {LABELS[m]}':(e,m) for e,m in METHODS};allnames=list(labels)
    if kind in ['初始化','通量']:
        default='dft / Role mix + qLogNEI';selected=[st.selectbox('固定算法',allnames,index=allnames.index(default))]
    else:selected=st.multiselect('模型配置',allnames,default=[n for n,(e,m) in labels.items() if e=='dft'] if kind=='模型' else allnames)
    qs=st.multiselect('每周通量',[5,10,15],default=[5,10,15] if kind=='通量' else [10])
    init=st.multiselect('初始化',['random','kmeans'],default=['random','kmeans'] if kind in ['初始化','完整矩阵'] else ['kmeans'])
    c=st.columns(4);rounds=int(c[0].number_input('轮数 / 周',1,7,7));repeats=int(c[1].number_input('重复seed数',1,100,5));seed=int(c[2].number_input('种子起点',0,100000,7100));workers=int(c[3].number_input('并行轨迹',1,8,2))
    with st.expander('训练设置（修改后作为自定义协议）'):
        steps=int(st.number_input('GP拟合步数',3,1000,100));mc=int(st.selectbox('MC样本',[8,32,64,128],index=2))
    arms=[dict(encoding=labels[n][0],method=labels[n][1],batch_size=q) for n in selected for q in qs]
    st.write(f'共 {len(tasks)*len(arms)*len(init)*repeats} 条轨迹；每条首批也计入{rounds}周。')
    invalid=[m['task'] for m in task_catalog() if m['task'] in tasks and qs and max(qs)*rounds>m['n']]
    if invalid:st.error('这些任务不足以执行完整周预算：'+', '.join(invalid))
    if st.button('启动比较',type='primary',disabled=not(tasks and arms and init) or bool(invalid)):
        plan=make_plan(range(seed,seed+repeats),tasks,steps,mc,label='workbench_v6_custom');plan.update(arms=arms,initializations=init,rounds=rounds,primary_round=min(4,rounds))
        path=launch(plan,workers);st.success('已启动：'+path.name)
    folders=sorted((store.HOME/'weekly_jobs').glob('*/request.json'),reverse=True)
    if not folders:return
    path=st.selectbox('本地任务',[p.parent for p in folders],format_func=lambda p:p.name)
    status=store.read_json(path/'status.json');st.json(status)
    if status['state'] in ['running','queued']:
        if st.button('停止继续提交（已运行轨迹完成后停）'):(path/'cancel.flag').touch();st.info('已请求停止。')
    elif status['state']=='cancelled':
        if st.button('恢复未完成轨迹'):r=store.read_json(path/'request.json');launch(r['plan'],r['workers'],path,True);st.rerun()
    if st.button('刷新状态'):st.rerun()
    if st.button('生成 / 更新曲线数据'):
        with st.spinner('核验并汇总…'):audit=summarize(path)
        st.success(f"已汇总{audit['completed']}条完整轨迹；到结果比较页查看。")
    with st.expander('运行日志'):
        p=path/'worker.log';st.code(p.read_text(encoding='utf-8',errors='replace')[-6000:] if p.exists() else '暂无日志')
