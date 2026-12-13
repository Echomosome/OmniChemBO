"""Local visual workbench. Run: python -m streamlit run workbench_app.py."""
import copy
import io
import json
import zipfile
from pathlib import Path
import pandas as pd
import streamlit as st
from workbench import store,jobs,charts
from workbench.data import public_dataset,custom_dataset,validate_dataset,validate_truth
from workbench.registry import defaults,validate_spec
from workbench.engine import new_project,propose_project,observe_project,shadow_compare,project_optimizer,snapshot
from workbench.replay import historical,visible
from workbench.weekly import public_fixed
from workbench.conditions import detail,fixed_of,LABELS as CONDITION_LABELS
from workbench import bench_ui
from bench_v2.data import task_catalog
TASKS=[m["task"] for m in task_catalog()]

st.set_page_config(page_title='SMBO · 实验工作台',page_icon='🧪',layout='wide')
st.markdown('''<style>
.stApp{background:#f5f7f8;color:#243b50} [data-testid="stSidebar"]{background:#eaf0f1}
h1,h2,h3{color:#243b50} .stButton>button[kind="primary"]{background:#238478;border-color:#238478}
[data-testid="stMetric"]{background:white;padding:18px;border-radius:8px;border:1px solid #e2e8eb}
.block-container{padding-top:3.6rem;max-width:1500px} h1{font-size:2.2rem!important} [data-testid="stMetricValue"]{font-size:1.7rem} .eyebrow{color:#238478;letter-spacing:2px;font-size:12px;font-weight:700}
</style>''',unsafe_allow_html=True)

@st.cache_data
def load_public(task):return public_fixed(task) if "__s" in task else public_dataset(task)
@st.cache_data
def load_history(task,spec,seed):return historical(task,spec,seed)

def specs_all():
    found={s['id']:s for s in defaults()}
    for p in (store.HOME/'models').glob('*.json'):
        try:s=validate_spec(store.read_json(p));found[s['id']]=s
        except Exception:pass
    return found

SPECS=specs_all()
def shortname(s):
    return s['name'].replace('DFT / 描述符 · ','DFT · ').replace('One-hot · ','OHE · ').replace(' · qLogNEI','')
def model_choice(label,key,multi=False,encodings=None,default=None):
    ids=[k for k,v in SPECS.items() if encodings is None or v['encoding'] in encodings]
    default=[v for v in (default or ['dft_role_mix_qlog','dft_onehot_qlog','dft_signed_qlog']) if v in ids]
    if multi:return [SPECS[k] for k in st.multiselect(label,ids,default=default,key=key,format_func=lambda k:shortname(SPECS[k]))]
    idx=ids.index(default[0]) if default else 0
    return SPECS[st.selectbox(label,ids,index=idx,key=key,format_func=lambda k:shortname(SPECS[k]))]

def download_json(label,obj,name,key=None):
    st.download_button(label,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),file_name=name,mime='application/json',key=key)

def csv_bytes(frame):return frame.to_csv(index=False).encode('utf-8-sig')
def csv_read(file):return pd.read_csv(file,dtype={'experiment_id':str,'measurement_id':str})

def protocol(key,n):
    c=st.columns(3)
    q=int(c[0].number_input('每周通量 / batch',1,n,min(10,n),key=key+'q'))
    weeks=int(c[1].number_input('轮数 / 周（含首批）',1,max(1,n//q),min(7,max(1,n//q)),key=key+'weeks'))
    seed=int(c[2].number_input('随机种子',0,1000000,6100,key=key+'seed'))
    init=st.selectbox('首批策略',['kmeans','random'],key=key+'init')
    st.caption(f'首批{q}管，第1周计入预算；共{weeks}周、{q*weeks}个新条件；初始化之后全局自由选点。')
    return dict(protocol='weekly-v2',initialization=init,initial_n=q,batch_size=q,rounds=weeks,budget=q*weeks,allocation='global',block_capacity=None,fit_steps=100,mc_samples=64),seed


def dataset_input(key):
    source=st.radio('候选空间来源',['公开数据示例','导入自己的条件'],horizontal=True,key=key+'source')
    if source=='公开数据示例':
        task=st.selectbox('固定反应物任务',TASKS,key=key+'task');d,_=load_public(task)
        st.caption('公开示例仅用于熟悉界面；真实项目不会载入这份数据的产率答案。')
        return d
    st.caption('条件 CSV：experiment_id ＋全部可控参数，不能带产率。描述符 CSV 按 experiment_id 对齐；roles.json 把每个组分映射到对应特征列。')
    f=st.file_uploader('条件 CSV',type=['csv'],key=key+'conditions')
    if not f:return None
    frame=csv_read(f);factors=[c for c in frame.columns if c!='experiment_id']
    group=st.selectbox('分组变量（例如电极材料）',factors,key=key+'group')
    categorical=st.multiselect('类别变量',factors,default=[c for c in factors if frame[c].dtype=='object'],key=key+'cat')
    block=st.selectbox('模块变量（共享电源等限制）',['无']+factors,key=key+'block')
    schema={'factors':factors,'categorical':list(set(categorical+[group])),'group_col':group,'block_col':None if block=='无' else block}
    a,b=st.columns(2);features=a.file_uploader('可选：描述符 CSV',type=['csv'],key=key+'features');roles=b.file_uploader('有描述符时必需：roles.json',type=['json'],key=key+'roles')
    if features and not roles:st.info('请同时上传 roles.json。');return None
    schema['fixed_conditions']={c:(frame[c].iloc[0].item() if hasattr(frame[c].iloc[0],'item') else frame[c].iloc[0]) for c in factors if frame[c].nunique()==1}
    return custom_dataset(frame,schema,csv_read(features) if features else None,json.load(roles) if roles else None)


def replay_view(series,dataset,truth,key,weekly=False):
    if not series:st.info('请先选择模型。');return
    max_step=max(map(len,series.values()))
    if max_step==0:st.info('正在计算第一个批次。');return
    step_key=key+'step'
    if step_key not in st.session_state or st.session_state[step_key]>max_step:st.session_state[step_key]=0
    a,b,c=st.columns([1,1,5])
    if a.button('← 上一步',key=key+'prev'):st.session_state[step_key]=max(0,st.session_state[step_key]-1)
    if b.button('下一步 →',key=key+'next'):st.session_state[step_key]=min(max_step,st.session_state[step_key]+1)
    step=st.slider('过程进度：选点和揭晓分别占一步',0,max_step,key=step_key)
    name=st.selectbox('查看这个模型的条件空间',list(series),key=key+'focus')
    shown,obs,pending=visible(series[name],step)
    last=shown[-1] if shown else None
    if not last:explain='尚未开始：所有产率都对模型隐藏。各模型使用相同种子与初始选点规则。'
    elif last['kind']=='propose':explain=f'第 {last["round"]+1} 批已选点：橙色条件还没有反馈。初始批由规则生成；后续批使用此前数据拟合模型，再用采集函数选择。'
    else:explain=f'第 {last["round"]+1} 批已揭晓：只有这一批的产率追加到训练集。再点下一步，模型会使用累计数据选下一批。'
    st.info(explain)
    m=st.columns(3);m[0].metric('模型已知',f'{len(obs)} 组');m[1].metric('本批待反馈',f'{len(pending)} 组');m[2].metric('已观测最高产率',f'{max(r["yield"] for r in obs):.2f}%' if obs else '—')
    frame=pd.DataFrame(next(iter(dataset['spaces'].values()))['conditions'])
    fixed=fixed_of(dataset)
    if fixed:st.write('本任务固定的反应物 / 条件');st.dataframe(pd.DataFrame([fixed]).rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
    st.caption('分子原始数据为SMILES时按结构字符串显示；不把编号当成试剂名称。')
    for col,value in fixed.items():
        if col not in frame:frame[col]=value
    evaluator=st.checkbox('评测器视角：查看完整答案与最优差距（不会传给模型）',key=key+'eval')
    left,right=st.columns([1,1.3])
    left.plotly_chart(charts.grid(frame,obs,pending,truth if evaluator else None),use_container_width=True,key=key+'grid')
    left.caption('一格＝一个候选条件；位置仅按编号排列，不代表化学距离。悬停可看完整条件；下方表格可直接复制和下载。')
    curve_metric=right.radio('曲线指标',['累计最好产率','距Goal的归一化差距'] if evaluator else ['累计最好产率'],horizontal=True,key=key+'metric')
    right.plotly_chart(charts.convergence({k:visible(v,step)[0] for k,v in series.items()},curve_metric!='累计最好产率',goal=max(truth.values()),weekly=weekly),use_container_width=True,key=key+'curve')
    right.caption('曲线只在整批反馈后更新。Goal来自当前固定反应物的候选池，只供评测器画基线，不参与模型选点。')
    pred=next((e.get('prediction') for e in reversed(shown) if e['kind']=='propose'),None)
    if pred and pending:
        st.plotly_chart(charts.prediction_chart(pred,obs,pending),use_container_width=True,key=key+'pred')
        st.caption('选点前的预测均值与不确定性。qLogNEI 还考虑候选间的相关性，不是简单选择右上角点。')
    st.subheader('本批具体条件')
    current_ids=pending if pending else last.get('ids',[]) if last else []
    current=detail(frame,current_ids,obs,fixed)
    if len(current):
        st.dataframe(current.rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
        st.download_button('下载本批完整条件',csv_bytes(current),'batch_conditions.csv',key=key+'batchcsv')
    else:st.info('点击“下一步”查看首批条件。')
    with st.expander('全部已揭晓条件与观测'):
        all_seen=detail(frame,[r['experiment_id'] for r in obs],obs,fixed)
        st.dataframe(all_seen.rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
        if obs:st.download_button('下载当前可见完整观测',csv_bytes(all_seen),'visible_observations.csv',key=key+'csv')


def page_replay():
    st.title('让 benchmark 一步一步发生')
    st.write('先隐藏答案，再让模型选实验；只揭晓选中的那一批，重复到预算用完。你可以站在模型或评测器的视角看同一场比较。')
    a,b=st.columns([2,1]);task=a.selectbox('反应窗口',TASKS);seed=b.selectbox('已有回放种子',list(range(4000,4020)),index=1)
    selected=model_choice('并排比较模型','replaymodels',True)
    d,truth=load_public(task);series={};configs=[]
    for spec in selected:
        try:events,run=load_history(task,spec,seed);series[shortname(spec)]=events;configs.append(run['config'])
        except FileNotFoundError:st.warning(f'{spec["name"]} 没有 v4 历史轨迹，请去“运行 benchmark”生成。')
    if configs:st.caption(f'来源：v4 已保存的验证轨迹，未重新训练。初始 {configs[0]["initial_n"]} 组，每批 {configs[0]["batch_size"]} 组，总预算 {configs[0]["budget"]} 组。公开反应窗口不等于电极实验。')
    st.caption('默认 seed 4001 用来观察曲线变化；这只是教学回放，不能用单一种子判定模型优劣。')
    replay_view(series,d,truth,'hist')
    with st.expander('怎样才算公平比较？'):
        st.write('相同候选空间、答案、初始点、批量、预算和约束；每个模型只能看到自己已经测过的点。一个种子的回放用来理解过程，多个配对种子用来评估稳定性。历史回放不能改参数；改参数需要重新运行。')
        st.write('这里对比的是完整决策策略。若只想归因于 kernel，需保持编码、采集函数、拟合设置完全一致。DFT 与 one-hot 是不同输入表示，必须单独标明。')


def job_panel(jid):
    p=jobs.job_dir(jid);status=store.read_json(p/'status.json');request=store.read_json(p/'request.json')
    st.subheader('运行状态')
    st.write(f"{status['state']} · 完成 {status.get('completed',0)}/{status.get('total',0)} 次 · 失败 {status.get('failures',0)} 次")
    st.progress(min(1.,status.get('completed',0)/max(1,status.get('total',1))))
    if status.get('current_model'):st.caption(f"正在运行：{status['current_model']} / seed {status['current_seed']} / {status.get('phase','')}")
    if status['state'] in ['queued','running']:
        if st.button('在下一阶段边界停止',key=jid+'stop'):jobs.request_stop(jid);st.info('已请求停止；当前模型拟合结束后生效。')
    records=[store.read_json(f) for f in sorted(p.glob('run_*.json'))];summary=[]
    for r in records:summary.append({'模型':r['spec']['name'],'seed':r['seed'],'状态':r['status'],**r.get('metrics',{}),'错误':r.get('error','')})
    if summary:
        df=pd.DataFrame(summary);st.dataframe(df,hide_index=True,use_container_width=True)
        ok=df[df['状态']=='ok']
        if 'R' in ok and len(ok):
            st.dataframe(ok.groupby('模型')['R'].agg(['count','mean','std']).rename(columns={'count':'完成种子数','mean':'平均 R ↓','std':'种子间标准差'}),use_container_width=True)
            st.caption('R＝每次整批反馈后的归一化差距均值，越小越好。标准差不是置信区间；少量种子不能证明优越性。失败运行单列，不计入均值。')
    if status['state'] not in ['queued','running']:
        events=jobs.read_events(jid)
        if events:
            seed=st.selectbox('回放种子',request['seeds'],key=jid+'seed')
            series={shortname(s):[e for e in events if e['seed']==seed and e['model_id']==s['id']] for s in request['specs']}
            replay_view(series,request['dataset'],store.read_json(p/'evaluator_truth.json'),jid)
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for f in p.iterdir():
                if f.is_file():z.write(f,f.name)
        st.download_button('导出本次 benchmark（含答案、配置、轨迹和日志）',buf.getvalue(),'benchmark_run.zip',key=jid+'export')
        if status.get('error'):st.error(status['error'])
    elif jobs.read_events(jid):
        events=jobs.read_events(jid);seed=events[-1]['seed']
        series={shortname(s):[e for e in events if e['seed']==seed and e['model_id']==s['id']] for s in request['specs']}
        st.plotly_chart(charts.convergence(series,True),use_container_width=True,key=jid+'live')
    with st.expander('运行日志'):
        log=p/'worker.log'
        st.code(log.read_text(encoding='utf-8',errors='replace')[-6000:] if log.exists() else '尚无日志。')

@st.fragment(run_every=3)
def live_job(jid):job_panel(jid)


def page_benchmark():
    st.title('在同一套规则下比较模型')
    st.write('新任务会真正拟合模型并选点。公开完整数据可模拟实验反馈；真实实验只有部分产率时，请使用“真实实验”。')
    with st.expander('配置并启动新比较',expanded=not jobs.list_jobs()):
        d=dataset_input('bench')
        if d:
            spaces=validate_dataset(d);s=next(iter(spaces.values()));truth=None
            if d['name'] in TASKS:_,truth=load_public(d['name'])
            else:
                f=st.file_uploader('完整答案 CSV（experiment_id、yield）',type=['csv'],key='benchtruth')
                if f:truth=validate_truth(csv_read(f),s)
            models=model_choice('比较哪些模型','benchmodels',True,list(spaces))
            config,seed=protocol('bench',len(s.ids))
            a,b,c=st.columns(3);count=int(a.number_input('连续配对种子数',1,100,5));noise=float(b.number_input('观测噪声标准差 / pp',0.,30.,0.));drift=float(c.number_input('整批漂移标准差 / pp',0.,30.,0.))
            st.caption('默认保留 v4 的 100 步拟合、64 次 MC 采样。第一次可用随机模型检查流程；不要把缩短拟合的试运行当成正式结论。初始数量和 batch 可按实际能力调整。')
            if st.button('开始新 benchmark',type='primary',disabled=truth is None or not models):
                jid=jobs.launch(d,truth,models,config,list(range(seed,seed+count)),noise,drift);st.session_state['active_job']=jid;st.rerun()
    alljobs=jobs.list_jobs()
    if alljobs:
        active=st.session_state.get('active_job',alljobs[0]);jid=st.selectbox('已保存的比较任务',alljobs,index=alljobs.index(active) if active in alljobs else 0)
        if store.read_json(jobs.job_dir(jid)/'status.json')['state'] in ['queued','running']:live_job(jid)
        else:job_panel(jid)


def page_real():
    st.title('把下一批建议带回实验室')
    st.write('导入可做的条件和已经测得的产率 → 比较模型建议 → 确认本批 → 完成检测后回填。未测条件没有“真实答案”。')
    with st.expander('创建项目 / 导入项目备份',expanded=not store.projects()):
        restore_file=st.file_uploader('恢复工作台项目 JSON',type=['json'],key='restore')
        if restore_file and st.button('恢复为新项目'):
            pid=store.create_project(json.load(restore_file),'恢复的项目');st.session_state['active_project']=pid;st.rerun()
        name=st.text_input('项目名称','我的电化学优化')
        d=dataset_input('real')
        if d:
            spaces=validate_dataset(d);spec=model_choice('初始主模型','realmodel',encodings=list(spaces))
            config,seed=protocol('real',len(next(iter(spaces.values())).ids))
            coverage=st.checkbox('真实首批覆盖每一种指定类别（例如电极）',key='realcoverage')
            if coverage:config['initial_coverage']=st.selectbox('首批覆盖变量',next(iter(spaces.values())).schema['factors'])
            st.caption('覆盖仅约束首批；与公开benchmark的自由K-means区分。后续不按类别均分。')
            prior=st.file_uploader('可选：已有实验 CSV（experiment_id、measurement_id、yield）',type=['csv'],key='prior')
            if st.button('创建并保存项目',type='primary'):
                p=new_project(d,spec,config,seed,csv_read(prior) if prior else None);pid=store.create_project(p,name);st.session_state['active_project']=pid;st.rerun()
    ps=dict(store.projects())
    if not ps:return
    ids=list(ps);active=st.session_state.get('active_project',ids[0]);pid=st.selectbox('打开项目',ids,index=ids.index(active) if active in ids else 0,format_func=lambda k:ps[k]);p=store.read_json(store.project_path(pid));spaces=validate_dataset(p['dataset']);space=spaces[p['spec']['encoding']]
    a,b,c=st.columns(3);a.metric('已完成',len(p['observations']));b.metric('待反馈',len(p['pending']));c.metric('总预算',p['config']['budget'])
    st.caption(f"主模型：{p['spec']['name']} · 每批 {p['config']['batch_size']} · 项目修订 {p['revision']}")
    if p['config'].get('protocol')!='weekly-v2':st.warning('这是旧版项目，继续保留原有预算和分配规则。若要按每周一批、后续不均分的新协议运行，请新建项目并导入已有观测。')
    fixed=fixed_of(p['dataset'])
    if fixed:st.dataframe(pd.DataFrame([fixed]).rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
    display_frame=detail(space.frame,space.ids,fixed=fixed)
    left,right=st.columns([1,1.3]);left.plotly_chart(charts.grid(display_frame,p['observations'],p['pending']),use_container_width=True)
    if p['observations']:
        recorded={r['measurement_id'] for e in p['events'] if e['kind']=='reveal' for r in e['observations']}
        known=[r for r in p['observations'] if r['measurement_id'] not in recorded];ev=[]
        if known:ev.append(dict(kind='reveal',round=-1,n=len(known),best_observed=max(r['yield'] for r in known)))
        for e in p['events']:
            if e['kind']=='reveal':
                known.extend(e['observations']);ev.append(dict(kind='reveal',round=e['round'],n=len(known),best_observed=max(r['yield'] for r in known)))
        if ev:st.plotly_chart(charts.convergence({'累计最好实测':ev},weekly=True),use_container_width=True)
        st.caption('真实实验不知道全空间最优，不显示虚构的Goal。')
    with right:
        if p['pending']:
            st.subheader('这批已经确认，等待检测结果')
            st.dataframe(detail(display_frame,p['pending']).rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
            template=pd.DataFrame({'experiment_id':p['pending'],'measurement_id':[f'{p["round"]}:{i}' for i in p['pending']],'yield':[None]*len(p['pending'])})
            template=detail(display_frame,p['pending']).merge(template,on='experiment_id',validate='one_to_one')
            st.download_button('下载本批回填模板（含完整条件）',csv_bytes(template),'pending_results.csv')
            feedback=st.file_uploader('上传完整批次结果 CSV',type=['csv'],key=pid+str(p['revision'])+'feedback')
            st.caption('yield 以百分数填写，例如 72.5。可整批提供 yield_se；空值或检测失败不能填成零。')
            if feedback and st.button('校验并写入本批结果',type='primary'):
                updated=observe_project(p,csv_read(feedback));store.save_project(pid,updated,p['revision']);st.rerun()
        elif len(p['observations'])>=p['config']['budget']:st.success('本轮预算已完成。请导出结果，并独立复核推荐条件。')
        else:
            st.subheader('下一批用哪个模型？')
            chosen=model_choice('主模型','commitmodel'+pid,encodings=list(spaces),default=[p['spec']['id']])
            if st.button('生成并确认下一批',type='primary'):
                with st.spinner('仅使用当前观测数据选点…'):updated=propose_project(p,chosen)
                store.save_project(pid,updated,p['revision']);st.rerun()
            comparison=model_choice('先比较几个模型的建议','shadow'+pid,True,list(spaces))
            if st.button('只预览，不占用实验名额',disabled=not comparison):
                with st.spinner('各模型使用相同的已测数据…'):rows,preds=shadow_compare(p,comparison)
                st.session_state['shadow_result']=(pid,p['revision'],rows,preds)
            saved=st.session_state.get('shadow_result')
            if saved and saved[:2]==(pid,p['revision']):
                for proposal in saved[2]:
                    st.markdown('**'+proposal['model']+'**')
                    full=detail(display_frame,proposal['ids'])
                    st.dataframe(full.rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
                    st.download_button('下载这套建议',csv_bytes(full),'model_proposal.csv',key='proposal_'+proposal['id'])
                st.caption('建议重合度反映选点差异；尚无实验反馈，不能据此判断谁更准确。这不是 benchmark。')
                for row in saved[2]:
                    pred=saved[3][row['id']]
                    if pred:
                        with st.expander(row['model']+'：预测与不确定性'):st.plotly_chart(charts.prediction_chart(pred,p['observations'],row['ids']),use_container_width=True)
    if p['observations']:
        best=max(p['observations'],key=lambda r:r['yield'])
        st.write(f"当前最高实测产率：{best['yield']:.2f}%。")
        st.dataframe(detail(display_frame,[best['experiment_id']],[best]).rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
        if not p['pending'] and st.button('计算当前模型的复核推荐'):
            with st.spinner('根据已测数据重新拟合…'):
                _,opt=project_optimizer(p);rec=opt.recommend()
            st.info('模型建议复核的具体条件如下；尚不能当作独立验证结果。')
            st.dataframe(detail(display_frame,[rec]).rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
    with st.expander('全部已测数据、条件表与项目备份'):
        observed=detail(display_frame,[r['experiment_id'] for r in p['observations']],p['observations'])
        st.dataframe(observed.rename(columns=CONDITION_LABELS),hide_index=True,use_container_width=True)
        st.download_button('导出已测数据（含条件）',csv_bytes(observed),'observations.csv')
        st.download_button('导出全部候选条件',csv_bytes(space.frame),'conditions.csv')
        download_json('下载可恢复的完整项目备份',p,'smbo_project.json')
    st.caption('每次写入都会保存上一版备份；关闭网页不会丢失项目。当前界面要求整批回填，重复性验证需在独立记录中完成；本版不提供跨批追加重复测量入口。')


def page_models():
    st.title('模型可以替换，比较规则保持一致')
    st.write('模型配置用于指定输入表示、GP 结构和选点方法。真正的新算法需要接入同一个 Python 适配器接口。')
    st.dataframe(pd.DataFrame([{'ID':s['id'],'名称':s['name'],'输入':s['encoding'],'后端':s['backend'],'方法':s['method'],'设置':json.dumps(s['settings'])} for s in SPECS.values()]),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    with a:
        st.subheader('导入已有模型的配置')
        f=st.file_uploader('模型 JSON',type=['json'],key='importspec')
        if f:
            spec=validate_spec(json.load(f));st.json(spec)
            st.caption('同名 ID 会更新对应配置；已创建项目和任务保留自己的配置快照。')
            if st.button('保存模型配置'):
                store.atomic_json(store.HOME/'models'/f'{spec["id"]}.json',spec);st.rerun()
        template=copy.deepcopy(SPECS['dft_signed_qlog']);template.update(id='my_signed_dft',name='我的 Signed GP');template['settings']={'fit_steps':100,'mc_samples':64}
        download_json('下载配置示例',template,'model_spec.json')
    with b:
        st.subheader('接入一个新算法')
        st.write('把自己审查过的 Python 适配器放到 model_plugins，再导入 backend 为 plugin:模块名 的 JSON。适配器会在本机执行，网页不接收任意 Python、pickle 或权重文件。')
        st.code('build_optimizer(space, method, config, seed)\n  → observations / pending / round\n  → suggest(q)\n  → observe(full_batch)\n  → recommend()\n  → fit().predict(indices)  # 可选可视化接口',language='python')
        st.caption('GP 在每批实验后重新拟合；不是导入一次权重后固定预测。自定义描述符由用户提供，本界面不做量子化学 DFT 计算，也不把任意特征自动证明为 DFT。')
        st.write('适配器示例与状态恢复约定见 model_plugins/README.md。')

st.sidebar.markdown('### SMBO 实验工作台')
st.sidebar.caption('v6 · 周预算 benchmark · 完整条件详情')
page=st.sidebar.radio('工作区',['逐批回放','结果比较','运行 benchmark','真实实验','自定义数据 benchmark','模型管理'],label_visibility='collapsed')
st.sidebar.divider();st.sidebar.write('先看懂，再开始实验。')
st.sidebar.caption('灰：未测\n\n橙：本批待反馈\n\n绿：已测')
st.markdown('<div class="eyebrow">REACTION OPTIMIZATION / WORKBENCH</div>',unsafe_allow_html=True)
try:
    {'逐批回放':lambda:bench_ui.replay(replay_view),'结果比较':bench_ui.comparison,'运行 benchmark':bench_ui.run_page,'真实实验':page_real,'自定义数据 benchmark':page_benchmark,'模型管理':page_models}[page]()
except Exception as exc:
    st.error(str(exc))
    with st.expander('技术详情'):
        import traceback
        st.code(traceback.format_exc())
