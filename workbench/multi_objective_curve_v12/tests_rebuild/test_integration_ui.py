"""Small UI/data contract fixtures only; no benchmark or chemical simulation."""
from pathlib import Path
import copy
import numpy as np
import pandas as pd


def test_goal_tolerances_are_percentage_points():
    from curve_opt.metrics import curve_metrics
    reference=np.array([[50.,60.,70.,80.,90.]])
    seen=np.array([[50.,86.,88.,89.,87.]])
    metrics=curve_metrics(seen,reference)
    assert metrics['goal_tolerances_pp']['1']['earliest_time_min']==100
    assert metrics['goal_tolerances_pp']['2']['earliest_time_min']==80
    assert metrics['goal_tolerances_pp']['5']['earliest_time_min']==60


def test_replay_masking_is_not_zero_filling():
    from curve_opt.space import make_space
    from curve_opt.dashboard import replay_state,progress_frame
    # Literal display fixture: these numbers are not reaction measurements.
    run={'schema':'curve-run-v7-rebuilt','conditions':make_space().iloc[:2].to_dict('records'),
         'truth':[[1.,2.,3.,4.,5.],[6.,7.,8.,9.,10.]],
         'events':[{'kind':'propose','round':1,'indices':[0]},
                   {'kind':'reveal','round':1,'indices':[0]},
                   {'kind':'propose','round':2,'indices':[1]}]}
    original=copy.deepcopy(run)
    assert np.isnan(replay_state(run,0)['known']).all()
    view=replay_state(run,2)
    assert view['observed']==[0] and view['pending']==[1]
    assert np.isnan(view['known'][1]).all()
    assert progress_frame(run)['best_yield'].tolist()==[5.]
    assert run==original


def test_four_pages_and_initial_project_ui(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from curve_opt import dashboard
    monkeypatch.setattr(dashboard,'STORE_ROOT',tmp_path/'projects')
    app=Path(__file__).resolve().parents[1]/'workbench_v7.py'
    at=AppTest.from_file(str(app),default_timeout=30).run()
    assert not at.exception and not at.error
    for page in ['benchmark 配置','结果回放','实测 SMBO']:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and not at.error, [x.value for x in at.error]
    at.checkbox(key='new_area').check().run()
    at.button(key='create_project').click().run()
    assert not at.exception and not at.error,[x.value for x in at.error]
    # Open a fresh browser session after the creation-triggered st.rerun.
    # Streamlit 1.50 AppTest can retain removed creation-form widgets in its
    # element tree; this checks persistence separately from that driver cache.
    paths=list((tmp_path/'projects').glob('*.json'))
    assert len(paths)==1
    at=AppTest.from_file(str(app),default_timeout=30)
    at.session_state['active_project_path']=str(paths[0])
    at.run()
    at.sidebar.radio[0].set_value('实测 SMBO').run()
    at.button(key='propose_next').click().run()
    assert not at.exception and not at.error,[x.value for x in at.error]
    from curve_opt.store import load_project
    from curve_opt.real import feedback_template
    project=load_project(paths[0])
    assert len(project['pending'])==12
    assert len(feedback_template(project))==60
    assert not project['observations']
