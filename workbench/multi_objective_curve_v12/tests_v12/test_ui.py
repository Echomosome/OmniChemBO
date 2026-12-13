"""V12 UI / data / persistence contracts. No model fits or performance runs."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from curve_opt.space import TIMES,make_space
from v12workbench import real,store,dashboard,benchmark,jobs,worker
from v12opt import strategy


def table_fixture():
    frame=make_space().iloc[[0,1,540,541,1080,1081,1620,1621]].reset_index(drop=True)
    table=pd.DataFrame([dict(recipe_id=row.recipe_id,nominal_time=float(t),yield_percent=float(10+i+j))
        for i,row in frame.iterrows() for j,t in enumerate(TIMES)])
    return frame,table


def test_default_registry_and_isolated_paths():
    p=real.new_project('default')
    assert p['schema']=='curve-project-v12'
    assert p['settings']['fit_steps']==240 and p['settings']['mc_samples']==128
    assert p['settings']['model']=='ordinary' and p['settings']['policy']=='curve_nehvi'
    ids={row['id'] for row in strategy.catalog()}
    assert {'ordinary_legacy240','ordinary_adam360','ordinary_hybrid240_120',
        'tube_noise240','tube_noise_adam360','tube_noise_hybrid240_120','ordinary_mc512_240',
        'ordinary_rb240','tube_noise_rb240','ordinary_legacy60'}<=ids
    assert p['settings']['fit_method']=='adam' and p['settings']['polish_evals']==0
    assert dashboard.STORE_ROOT.name=='v12_projects' and jobs.JOB_ROOT.name=='v12_jobs'
    assert 'tube_noise' in dashboard.MODEL_NAMES and 'curve_rb' in dashboard.POLICY_NAMES


@pytest.mark.parametrize('policy',['endpoint','pareto','curve_log_softplus'])
def test_invalid_tube_noise_pair_rejected_by_real_and_benchmark(policy):
    with pytest.raises(ValueError):real.new_project('bad',{'model':'tube_noise','policy':policy})
    with pytest.raises(ValueError):benchmark.validate_config({'mode':'strategies','strategies':[{'id':'bad','model':'tube_noise','policy':policy}]})


@pytest.mark.parametrize('version',['v7','v9','v10','v11'])
def test_old_project_restore_is_new_identity_and_preserves_strategy_data(version,tmp_path):
    if version=='v7':from curve_opt.real import new_project,import_history
    elif version=='v9':from v9workbench.real import new_project,import_history
    elif version=='v10':from v10workbench.real import new_project,import_history
    else:from v11workbench.real import new_project,import_history
    frame,_=table_fixture()
    old=new_project('old',{'model':'signed','policy':'endpoint','fit_steps':60,'device_mode':False},frame=frame)
    history=pd.DataFrame([dict(tube_id='literal-replicate',recipe_id=frame.iloc[0].recipe_id,nominal_time=float(t),yield_percent=42.) for t in TIMES])
    old=import_history(old,history);before=deepcopy(old)
    path=store.restore_project(old,tmp_path);new=store.load_project(path)
    assert old==before and new['project_id']!=old['project_id'] and new['schema']=='curve-project-v12'
    assert new['settings']['fit_steps']==60 and new['settings']['policy']=='endpoint'
    assert new['observations']==old['observations'] and new['batches']==old['batches']
    assert new['migrated_from']['schema']==old['schema']
    assert new['settings']['fit_method']=='adam' and new['settings']['polish_evals']==0


def test_random_rb_combination_is_not_hidden_by_benchmark_adapter():
    with pytest.raises(ValueError):
        benchmark.validate_config({'mode':'strategies','strategies':[{'id':'bad','model':'random','policy':'curve_rb'}]})


def test_tube_ids_actual_times_and_replicates_reach_v12_adapter(monkeypatch,tmp_path):
    frame,_=table_fixture()
    p=real.new_project('literal',{'model':'tube_noise','policy':'curve_nehvi','fit_method':'adam_lbfgs','polish_evals':120,'device_mode':False,'batch_size':1},seed=7,frame=frame)
    records=pd.DataFrame([dict(tube_id=tube,recipe_id=frame.iloc[0].recipe_id,nominal_time=float(t),
        actual_time=float(t)+(1. if t==60 else 0.),yield_percent=42.,yield_se=.7)
        for tube in ['z-first','a-repeat'] for t in TIMES])
    with pytest.raises(ValueError):real.import_history(p,records.iloc[:-1])
    p=real.import_history(p,records);calls=[]
    def propose(**kwargs):
        calls.append(deepcopy(kwargs))
        return [0],dict(fit={'fixture':True},acquisition={'fixture':True},fit_seconds=0.,acquisition_seconds=0.,strategy=kwargs['settings'],
            selected_forecast={'fixture':'before measuring'},forecast_seconds=.1)
    monkeypatch.setattr(strategy,'propose_batch',propose)
    out=real.propose_project(p);assert len(calls)==1
    c=calls[0]
    assert c['tube_ids']==['z-first']*5+['a-repeat']*5
    assert c['train_X'].shape==(10,7) and c['candidate_X'].shape==(7,5,7)
    assert c['X_baseline'].shape==(5,7) and c['train_X'][1,5]==(61.-40.)/80.
    assert c['settings']['model']=='tube_noise' and c['settings']['policy']=='curve_nehvi'
    assert c['settings']['fit_method']=='adam_lbfgs' and c['settings']['polish_evals']==120
    assert out['last_diagnostics']['selected_forecast']=={'fixture':'before measuring'}
    assert c['seed']==(7+100003*2)%(2**31-1)
    assert out['observations']==p['observations'] and len(out['pending'])==1
    with pytest.raises(ValueError,match='pending'):real.update_settings(out,{'model':'ordinary'})
    path=store.restore_project(out,tmp_path);restored=store.load_project(path)
    assert restored['observations']==out['observations'] and restored['pending']==out['pending']


def test_initial_batch_and_revision_snapshot_roundtrip(tmp_path):
    p=real.new_project('first batch',{'equal_area_confirmed':True,'model':'tube_noise','policy':'curve_rb'})
    first=real.propose_project(p)
    assert len(first['pending'])==12 and first['settings']['batch_size']==10
    assert not first['observations']
    assert len(real.feedback_template(first))==60
    path=store.save_project(p,tmp_path);store.save_project(first,tmp_path,expected_revision=0)
    assert len(list((tmp_path/'history'/p['project_id']).glob('*.json')))==2
    assert store.load_project(path)['pending']==first['pending']


def test_benchmark_uses_v12_source_registry_and_worker_cancel_marker(tmp_path,monkeypatch):
    frame,table=table_fixture();world=benchmark.world_from_tables(frame,table,'literal fixture')
    cfg={'mode':'strategies','strategies':[{'id':'tube_hybrid','model':'tube_noise','policy':'curve_nehvi','fit_steps':240,'mc_samples':128,'fit_method':'adam_lbfgs','polish_evals':120}],
         'initial_n':4,'batch_size':1,'rounds':2,'seeds':[41],'initialization':'coverage_random'}
    calls=[]
    class Process:
        pid=123
        def __init__(self,*args,**kwargs):calls.append((args,kwargs))
    monkeypatch.setattr(jobs.subprocess,'Popen',Process)
    jid=jobs.launch(world,cfg,tmp_path);p=tmp_path/jid
    assert calls[0][0][0][2]=='v12workbench.worker'
    manifest=json.loads((p/'manifest.json').read_text())
    assert manifest['schema']=='v12-gui-benchmark-plan-v1'
    assert 'v12opt/strategy.py' in manifest['source_sha256'] and 'v9opt/models.py' in manifest['source_sha256']
    assert manifest['plan'][0]['spec']['fit_method']=='adam_lbfgs' and manifest['plan'][0]['spec']['polish_evals']==120 and manifest['plan'][0]['spec']['noise']=='none'
    assert jobs.read_status(jid,tmp_path)['state']=='queued'
    jobs.cancel(jid,tmp_path);assert (p/'STOP').exists()
    assert not list((p/'runs').iterdir())


def test_worker_rejects_changed_world_before_starting_model(tmp_path,monkeypatch):
    frame,table=table_fixture();world=benchmark.world_from_tables(frame,table,'literal fixture')
    cfg={'mode':'strategies','strategies':[{'id':'ordinary','model':'ordinary'}],
         'initial_n':4,'batch_size':1,'rounds':2,'seeds':[41],'initialization':'coverage_random'}
    class Launcher:
        pid=123
        def __init__(self,*args,**kwargs):pass
    monkeypatch.setattr(jobs.subprocess,'Popen',Launcher)
    jid=jobs.launch(world,cfg,tmp_path);p=tmp_path/jid
    data=json.loads((p/'world.json').read_text());data['truth'][0][0]+=1;store.atomic_json(p/'world.json',data)
    def forbidden(*args,**kwargs):raise AssertionError('Must not launch child')
    monkeypatch.setattr(worker.subprocess,'Popen',forbidden);worker.work(p)
    status=jobs.read_status(jid,tmp_path)
    assert status['state']=='failed' and 'changed' in status['error']


def test_ui_pages_matrix_and_role_mix_project(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(dashboard,'STORE_ROOT',tmp_path/'projects');monkeypatch.setattr(jobs,'JOB_ROOT',tmp_path/'jobs')
    monkeypatch.setattr(dashboard,'ROOT',tmp_path)
    receipt=tmp_path/'v12_results/development/development_gate.json';receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({'schema':'v12-development-gate-v1','status':'stop'}))
    app=Path(__file__).resolve().parents[1]/'workbench_v12.py'
    at=AppTest.from_file(str(app),default_timeout=30).run()
    assert not at.exception and not at.error
    for page in ['benchmark 配置与运行','结果回放','研究报告','实测 SMBO']:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and not at.error,[e.value for e in at.error]
        if page=='研究报告':assert any('未启动：开发技术 / 资源门槛未通过' in e.value for e in at.info)
    assert at.number_input(key='new_custom_steps').value==240
    at.selectbox(key='new_preset').set_value('role_mix_qlognehvi240').run()
    policy=at.selectbox(key='new_role_mix_qlognehvi240_policy')
    assert policy.value=='pareto' and len(policy.options)==5
    assert at.selectbox(key='new_role_mix_qlognehvi240_fit_method').value=='adam'
    at.checkbox(key='new_area').check().run();at.button(key='create_project').click().run()
    assert not at.exception and not at.error,[e.value for e in at.error]
    paths=list((tmp_path/'projects').glob('*.json'));assert len(paths)==1
    project=store.load_project(paths[0]);assert project['settings']['model']=='role_mix' and project['settings']['policy']=='pareto'
    assert project['settings']['fit_method']=='adam' and project['settings']['polish_evals']==0
    assert project['schema']=='curve-project-v12' and not project['observations'] and not project['pending']


@pytest.mark.parametrize('override',[
    {'fit_method':'adam','polish_evals':120},
    {'fit_method':'adam_lbfgs','polish_evals':0},
    {'fit_method':'adam_lbfgs','polish_evals':120,'model':'signed'},
    {'fit_method':'adam_lbfgs','polish_evals':120,'policy':'curve_rb'},
    {'fit_method':'not-an-optimizer','polish_evals':0},
])
def test_invalid_fit_settings_rejected_everywhere(override):
    with pytest.raises(ValueError):real.new_project('invalid',override)
    with pytest.raises(ValueError):benchmark.validate_config({'strategies':[{'id':'invalid',**override}]})


def test_benchmark_rejects_misspelled_scientific_field():
    with pytest.raises(ValueError,match='Unknown strategy fields'):
        benchmark.validate_config({'strategies':[{'id':'bad','polish_eval':120}]})


def test_fit_settings_revision_history_and_export_roundtrip(tmp_path):
    p=real.new_project('settings')
    first=store.save_project(p,tmp_path)
    changed=real.update_settings(p,{'fit_method':'adam_lbfgs','polish_evals':120})
    store.save_project(changed,tmp_path,expected_revision=0)
    restored=store.load_project(first)
    assert restored['settings']['fit_method']=='adam_lbfgs'
    assert restored['settings_history'][0]['before']['fit_method']=='adam'
    assert restored['settings_history'][0]['after']['polish_evals']==120
    exported=dashboard.read_json_bytes(dashboard.json_text(restored).encode())
    copied=store.load_project(store.restore_project(exported,tmp_path))
    assert copied['settings']==restored['settings']
    assert copied['settings_history']==restored['settings_history']
    assert copied['project_id']!=restored['project_id']


def test_strategy_replay_allows_fitting_contrast_without_mixing_domains():
    frame,table=table_fixture()
    truth=table['yield_percent'].to_numpy().reshape(len(frame),5).tolist()
    runs=[]
    for name,method,polish in [('ordinary','adam',0),('hybrid','adam_lbfgs',120)]:
        runs.append(dict(schema='curve-run-v12',status='completed',manifest_sha256='same-frozen-plan',seed=9,
            conditions=frame.to_dict('records'),truth=truth,
            config=dict(mode='strategies',variant=name,rounds=1,batch_size=4,fit_method=method,polish_evals=polish),
            events=[dict(kind='propose',round=1,indices=[0,2,4,6]),dict(kind='reveal',round=1,indices=[0,2,4,6])]))
    table,info=dashboard.paired_comparison(runs)
    assert len(table)==2 and info['common_seeds']==[9]
    runs[1]['config']['batch_size']=5
    with pytest.raises(ValueError):dashboard.paired_comparison(runs)


def test_current_report_paths_do_not_fall_back_to_old_results(tmp_path):
    choices=dashboard.report_choices(tmp_path)
    assert [(name,str(p.relative_to(tmp_path))) for name,p in choices]==[
        ('v12 开发阶段','v12_results/development/report/report.html'),
        ('v12 独立验证','v12_results/heldout/report/report.html')]


def test_ui_research_matrix_labels_and_fixed_budget():
    catalog={row['id']:row for row in strategy.catalog()}
    assert len(dashboard.RESEARCH_IDS)==11 and set(dashboard.RESEARCH_IDS)==set(s['id'] for s in strategy.research_catalog())
    for name in dashboard.RESEARCH_IDS:
        spec=catalog[name]
        assert spec['fit_steps']==240 and spec['mc_samples']==128
        assert spec['fit_method']=='adam' and spec['polish_evals']==0
    table=dashboard.research_matrix()
    assert table.shape==(4,5)
    assert any('Role-mix' in x for x in table['GP'])
    assert catalog['role_mix_qlognehvi240']['policy']=='pareto'
    assert catalog['role_mix_endpoint240']['policy']=='endpoint'
    cfg=benchmark.validate_config({'strategies':[catalog[x] for x in dashboard.RESEARCH_IDS]})
    assert len(benchmark.build_plan(cfg))==33
    assert cfg['domain']=='free' and cfg['batch_size']==10 and cfg['rounds']==4


def test_ui_launchers_reuse_existing_313_and_new_port():
    root=Path(__file__).resolve().parents[1]
    start=(root/'START_V12_WINDOWS.bat').read_text()
    assert '..\\.venv-workbench313\\Scripts\\python.exe' in start
    assert '--server.port 8512' in start and 'workbench_v12.py' in start
    assert 'pip install' not in start
    setup=(root/'SETUP_V12_WINDOWS.bat').read_text()
    assert 'py -3.13 -m venv .venv-v12' in setup
    assert '-r requirements-v7.txt' in setup and '--upgrade' not in setup


def test_ui_v11_copy_retains_hybrid_and_history(tmp_path):
    from v11workbench.real import new_project as old_new, update_settings as old_update
    old=old_new('existing v11',{'device_mode':False})
    old=old_update(old,{'fit_method':'adam_lbfgs','polish_evals':120})
    before=deepcopy(old)
    copied=store.load_project(store.restore_project(old,tmp_path))
    assert old==before and copied['settings']==old['settings']
    assert copied['settings_history']==old['settings_history']
    assert copied['project_id']!=old['project_id'] and copied['schema']=='curve-project-v12'
