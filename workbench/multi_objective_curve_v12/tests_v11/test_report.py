"""Pure arithmetic and saved-record fixtures; no GP, experiment or benchmark."""
import copy
import math
import sys

import pandas as pd
import pytest

from v11bench.freeze import build_design, MATCHED_LONG
from v11bench.report import (
    BASELINE, CANDIDATES, VARIANTS, STRATIFIED_SCOPE,
    calibration_tables, check_official_shape, development_contrasts,
    registry, stratified_world_interval, superiority_decision,
    training_diagnostics,
)


def test_worlds_are_units_not_replicates():
    rows=[]
    for family,world,mean in [('a','a1',1),('a','a2',3),('b','b1',2),('b','b2',6)]:
        for replicate,offset in enumerate([-.1,.1],1):
            rows.append(dict(family=family,world_id=world,replicate=replicate,delta=mean+offset))
    result=stratified_world_interval(pd.DataFrame(rows))
    assert result['mean']==pytest.approx(3)
    assert result['se']==pytest.approx(math.sqrt(5)/2)
    assert result['df']==pytest.approx(25/17)
    assert result['n_worlds']==4 and result['n_pairs']==8


def test_frozen_stage_shapes_cover_both_selected_models():
    # build_design builds dictionaries and seed registries, never synthetic worlds.
    for split,candidate in [('development',None),*[("heldout",c) for c in CANDIDATES]]:
        plan=build_design(split,candidate)
        plan.update(schema='v11-paired-campaign-v1',split=split)
        if candidate:
            plan['primary']=dict(metric='hvr',round=4,candidate=candidate,baseline=BASELINE)
            plan['key_confirmatory']=dict(metric='hvr',round=4,candidate=candidate,baseline=MATCHED_LONG[candidate])
        meta=registry(plan)
        check_official_shape(plan,meta)
        assert len(meta)==(168 if split=='development' else (384 if candidate.startswith('ordinary') else 480))


def gate_frame(primary_hi,budget_hi):
    candidate=CANDIDATES[0]
    return pd.DataFrame([
        dict(candidate=candidate,baseline=BASELINE,round=4,metric='hvr',scope=STRATIFIED_SCOPE,hi=primary_hi),
        dict(candidate=candidate,baseline=MATCHED_LONG[candidate],round=4,metric='hvr',scope=STRATIFIED_SCOPE,hi=budget_hi),
    ])


def test_superiority_requires_both_predeclared_upper_bounds_strictly_negative():
    c=CANDIDATES[0];b=MATCHED_LONG[c]
    assert superiority_decision(gate_frame(-.001,-.002),c,b,True)['stable_lead_claim']
    for p,q in [(-.001,.001),(.001,-.001),(-.001,0.)]:
        assert not superiority_decision(gate_frame(p,q),c,b,True)['stable_lead_claim']
    assert not superiority_decision(gate_frame(-1,-1),c,b,False)['stable_lead_claim']
    assert not superiority_decision(pd.DataFrame(),None,None,True)['stable_lead_claim']
    with pytest.raises(ValueError):
        superiority_decision(gate_frame(-1,-1).iloc[:1],c,b,True)


def fixture_records():
    per=[]
    for i,mse in enumerate([1.,9.]):
        per.append(dict(recipe_index=i,latent_coverage95=.8,observation_coverage95=1.,
                        latent_mse_pp2=mse,latent_rmse_pp=math.sqrt(mse),
                        observation_joint_nlpd=10.+i,observation_joint_nlpd_per_point=(10.+i)/5,
                        latent_width95_pp=4.,observation_width95_pp=6.,nlpd_jitter_pp2=0.))
    forecast=dict(schema='v11_forward_calibration_v1',evaluation_scope='policy_selected_new_tubes',
                  tube_count=2,point_count=10,latent_available=True,per_tube=per)
    records={'r1':{'events':[dict(kind='reveal',round=1,indices=[2]),
                             dict(kind='reveal',round=2,indices=[0,1],forward_calibration=forecast)]}}
    metadata=pd.DataFrame([dict(run_id='r1',world_id='w1',family='f',variant=BASELINE,seed=1,replicate=1)])
    return records,metadata


def test_calibration_rmse_uses_mse_then_sqrt_and_preserves_scope():
    records,meta=fixture_records()
    tubes,runs,worlds,summary,coverage=calibration_tables(records,meta)
    assert len(tubes)==2 and len(runs)==len(worlds)==len(summary)==1
    assert summary.iloc[0].latent_rmse_pp==pytest.approx(math.sqrt(5))
    assert summary.iloc[0].latent_rmse_pp!=pytest.approx(2)
    assert summary.iloc[0].observation_joint_nlpd==pytest.approx(10.5)
    assert summary.iloc[0].observation_joint_nlpd_per_point==pytest.approx(2.1)
    assert coverage['complete'] and not coverage['independent_fixed_test_set']
    assert not coverage['posterior_recomputed']


def test_calibration_missing_or_malformed_evidence_is_explicit():
    records,meta=fixture_records()
    bad=copy.deepcopy(records)
    del bad['r1']['events'][1]['forward_calibration']
    result=calibration_tables(bad,meta)
    assert not result[-1]['complete'] and result[-1]['missing']==[{'run_id':'r1','round':2}]
    bad=copy.deepcopy(records)
    bad['r1']['events'][1]['forward_calibration']['tube_count']=3
    with pytest.raises(ValueError):calibration_tables(bad,meta)


def test_training_report_uses_final_stage_not_warmup_best_step():
    fit=dict(fit_method='adam_lbfgs',total_objective_evaluations=270,total_gradient_evaluations=269,
             termination_reason='optimizer_returned',best_stage='lbfgs',best_evaluation=260,
             best_step=240,warmup_best_step=240,fit_steps_requested=240,
             warmup_loss_history=list(range(241,0,-1)),polish_objective_evaluations=29,
             objective_improvement=.2,numerical_failure=None)
    records={'r':dict(config={'variant':CANDIDATES[0]},events=[dict(kind='propose',round=2,
                    diagnostics=dict(model=fit,acquisition={},fit_seconds=2.,acquisition_seconds=3.))])}
    rows,summary,stops=training_diagnostics(records)
    assert rows.iloc[0].best_stage=='lbfgs' and rows.iloc[0].best_evaluation==260
    assert rows.iloc[0].warmup_best_at_budget==1
    assert summary.iloc[0].mean_total_objective_evaluations==270
    assert summary.iloc[0].budget_stop_fraction==0
    assert stops.iloc[0].termination_reason=='optimizer_returned'


def test_development_factorial_is_descriptive_and_separates_compute_control():
    values={BASELINE:10.,'ordinary_adam360':8.,'ordinary_hybrid240_120':7.,
            'tube_noise240':9.,'tube_noise_adam360':7.,'tube_noise_hybrid240_120':5.,
            'ordinary_mc512_240':9.5}
    rows=[]
    for variant in VARIANTS:
        rows.append(dict(family='f',world_id='w',seed=1,round=4,variant=variant,
                         hvr=values[variant],yield_gap=values[variant],
                         identified_yield_gap=values[variant],elapsed_seconds=values[variant]))
    result=development_contrasts(pd.DataFrame(rows))
    h=result[result.metric=='hvr'].set_index('effect')
    assert h.loc['ordinary_hybrid_minus_adam360','mean']==-1
    assert h.loc['tube_hybrid_minus_adam360','mean']==-2
    assert h.loc['noise_training_interaction_vs_adam360','mean']==-1
    assert h.loc['mc512_minus_mc128','mean']==-.5
    assert 'lo' not in result and 'hi' not in result
    assert result.scope.str.contains('no_confirmatory_CI').all()


def test_report_imports_no_model_or_torch():
    assert 'torch' not in sys.modules
    assert 'v11opt.models' not in sys.modules
    assert 'v11opt.strategy' not in sys.modules
