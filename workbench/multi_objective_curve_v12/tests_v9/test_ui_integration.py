"""UI and transaction fixtures only. No performance benchmark or synthetic world."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from curve_opt.space import make_space,TIMES
from v9workbench import real,store,dashboard,benchmark,jobs


def table_fixture():
    frame=make_space().iloc[[0,1,540,541,1080,1081,1620,1621]].reset_index(drop=True)
    table=pd.DataFrame([dict(recipe_id=r.recipe_id,nominal_time=float(t),yield_percent=float(10+i*5+j)) for i,r in frame.iterrows() for j,t in enumerate(TIMES)])
    return frame,table


def fake_adapter(calls):
    def propose(**kwargs):
        calls.append(deepcopy(kwargs))
        return [0],{'fit':{'fixture':True},'acquisition':{'fixture':True},'fit_seconds':0.,'acquisition_seconds':0.,'strategy':dict(kwargs['settings'])}
    return propose


def test_v7_migration_is_explicit_copy_preserves_strategy_and_measurements(tmp_path):
    from curve_opt.real import new_project
    old=new_project('legacy',{'policy':'endpoint','model':'signed','device_mode':False})
    original=deepcopy(old)
    path=store.restore_project(old,tmp_path)
    new=store.load_project(path)
    assert old==original
    assert new['schema']=='curve-project-v9' and new['project_id']!=old['project_id']
    assert new['settings']['policy']=='endpoint' and new['settings']['model']=='signed'
    assert new['migrated_from']['project_id']==old['project_id']
    assert new['observations']==[]


def test_initial_twelve_independent_of_batch_ten_and_pending_blocks_strategy(tmp_path):
    p=real.new_project('initial',{'equal_area_confirmed':True})
    proposal=real.propose_project(p)
    assert len(proposal['pending'])==12 and proposal['settings']['batch_size']==10
    with pytest.raises(ValueError,match='pending'):
        real.update_settings(proposal,{'policy':'curve_log_softplus'})
    path=store.save_project(p,tmp_path)
    store.save_project(proposal,tmp_path,expected_revision=0)
    assert len(list((tmp_path/'history'/p['project_id']).glob('*.json')))==2
    assert store.load_project(path)['pending']==proposal['pending']
    bad=real.feedback_template(proposal)
    with pytest.raises(ValueError):real.observe_project(proposal,bad)
    assert not proposal['observations']


def test_real_and_runner_have_identical_observed_arrays_and_new_strategy_dispatch(tmp_path,monkeypatch):
    from v9bench.runner import run_one
    import v9opt.strategy
    frame,table=table_fixture();world=benchmark.world_from_tables(frame,table,'literal contract fixture')
    settings={'model':'joint_time','policy':'curve_log_softplus','fit_steps':2,'mc_samples':8,'tau_pp':.5,
              'initial_n':4,'batch_size':1,'initial_method':'coverage_random','device_mode':False}
    p=real.new_project('parity',settings,seed=41,frame=frame)
    p=real.propose_project(p)
    feedback=real.feedback_template(p)
    lookup=table.set_index(['recipe_id','nominal_time']).yield_percent
    feedback['yield_percent']=[lookup.loc[(r.recipe_id,r.nominal_time)] for r in feedback.itertuples()]
    # Reverse import row order deliberately; stored batch order remains authoritative.
    p=real.observe_project(p,feedback.iloc[::-1])
    calls=[];monkeypatch.setattr(v9opt.strategy,'propose_batch',fake_adapter(calls))
    real_result=real.propose_project(p)
    spec=dict(model='joint_time',policy='curve_log_softplus',fit_steps=2,mc_samples=8,tau_pp=.5,
              initial_n=4,batch_size=1,initialization='coverage_random',rounds=2,seed=41,noise='none',domain='free',variant='fixture')
    record=run_one(world,spec,tmp_path/'parity.json','0'*64)
    assert record['status']=='completed',record.get('error')
    assert len(calls)==2
    a,b=calls
    for key in ('train_X','train_y','candidate_X','X_baseline'):
        np.testing.assert_array_equal(a[key],b[key])
    for key in ('q','seed','settings'):assert a[key]==b[key]
    assert [x['recipe_id'] for x in real_result['pending']]==[x['recipe_id'] for x in record['events'][-2]['conditions']]
    assert real_result['last_diagnostics']['strategy']['policy']=='curve_log_softplus'
    assert real_result['last_diagnostics']['strategy']['model']=='joint_time'


def test_actual_times_and_repeat_tubes_survive_to_adapter(monkeypatch):
    import v9opt.strategy
    frame,_=table_fixture();p=real.new_project('replicates',{'device_mode':False,'batch_size':1},frame=frame)
    history=pd.DataFrame([dict(tube_id=tube,recipe_id=frame.iloc[0].recipe_id,nominal_time=float(t),actual_time=float(t)+(1 if t==60 else 0),yield_percent=40.) for tube in ['z-first','a-second'] for t in TIMES])
    p=real.import_history(p,history);calls=[]
    monkeypatch.setattr(v9opt.strategy,'propose_batch',fake_adapter(calls));real.propose_project(p)
    assert calls[0]['tube_ids']==['z-first']*5+['a-second']*5
    assert len(calls[0]['train_y'])==10 and len(calls[0]['X_baseline'])==5
    assert calls[0]['train_X'][1,-2]!=calls[0]['train_X'][0,-2]  # time column differs


def test_benchmark_plan_rejects_missing_values_and_launch_does_not_execute_in_parent(tmp_path,monkeypatch):
    frame,table=table_fixture()
    with pytest.raises(ValueError):benchmark.world_from_tables(frame,table.iloc[:-1])
    world=benchmark.world_from_tables(frame,table,'literal fixture')
    cfg={'mode':'strategies','strategies':[{'id':'joint','model':'joint_time','policy':'curve_log_softplus','fit_steps':2,'mc_samples':8}],
         'initial_n':4,'batch_size':1,'rounds':2,'seeds':[41],'initialization':'coverage_random'}
    cfg,plan=benchmark.validate_plan(world,cfg)
    calls=[]
    class Process:
        pid=123
        def __init__(self,*args,**kwargs):calls.append((args,kwargs))
    monkeypatch.setattr(jobs.subprocess,'Popen',Process)
    jid=jobs.launch(world,cfg,tmp_path)
    assert len(calls)==1 and calls[0][0][0][2]=='v9workbench.worker'
    assert not list((tmp_path/jid/'runs').iterdir())
    assert jobs.read_status(jid,tmp_path)['state']=='queued'
    manifest=json.loads((tmp_path/jid/'manifest.json').read_text())
    assert manifest['plan'][0]['spec']['model']=='joint_time'
    assert manifest['plan'][0]['spec']['policy']=='curve_log_softplus'
    assert manifest['plan'][0]['spec']['noise']=='none'
    jobs.cancel(jid,tmp_path);assert (tmp_path/jid/'STOP').exists()


def test_v9_strategy_replay_masks_unknowns_and_pairs_variants():
    frame,_=table_fixture()
    def fixture(variant,model):
        return {'schema':'curve-run-v7-rebuilt','status':'completed','manifest_sha256':'fixture',
            'reference_kind':'measured_lookup','world_id':'fixture','seed':1,
            'conditions':frame.iloc[:2].to_dict('records'),'truth':[[1,2,3,4,5],[6,7,8,9,10]],
            'config':{'mode':'strategies','variant':variant,'model':model,'policy':'curve_nehvi','rounds':1,'fit_steps':60},
            'events':[{'kind':'propose','round':1,'indices':[0]},{'kind':'reveal','round':1,'indices':[0]}]}
    a,b=fixture('ordinary','ordinary'),fixture('joint','joint_time')
    assert np.isnan(dashboard.replay_state(a,0)['known']).all()
    assert np.isnan(dashboard.replay_state(a,1)['known'][1]).all()
    rows,info=dashboard.paired_comparison([a,b])
    assert set(rows.group)=={'ordinary','joint'} and info['goal_yield']==10


def test_all_pages_and_real_new_strategy_widgets(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(dashboard,'STORE_ROOT',tmp_path/'projects')
    monkeypatch.setattr(jobs,'JOB_ROOT',tmp_path/'jobs')
    app=Path(__file__).resolve().parents[1]/'workbench_v9.py'
    at=AppTest.from_file(str(app),default_timeout=30).run()
    assert not at.exception and not at.error
    for page in ['benchmark 配置与运行','结果回放','研究报告','实测 SMBO']:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and not at.error,[x.value for x in at.error]
    at.selectbox(key='new_preset').set_value('rolemix_smooth240').run()
    at.checkbox(key='new_area').check().run()
    at.button(key='create_project').click().run()
    assert not at.exception and not at.error,[x.value for x in at.error]
    paths=list((tmp_path/'projects').glob('*.json'));assert len(paths)==1
    project=store.load_project(paths[0])
    assert project['settings']['policy']=='curve_log_softplus'
    assert project['settings']['model']=='role_mix' and project['settings']['fit_steps']==240
    at=AppTest.from_file(str(app),default_timeout=30)
    at.session_state['active_project_path']=str(paths[0]);at.run()
    at.sidebar.radio[0].set_value('实测 SMBO').run();at.button(key='propose_next').click().run()
    assert not at.exception and not at.error,[x.value for x in at.error]
    project=store.load_project(paths[0]);assert len(project['pending'])==12 and not project['observations']
    assert len(real.feedback_template(project))==60
