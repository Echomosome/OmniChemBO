"""Literal-data scientific contracts; no performance experiment or GP fitting."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from v11bench.calibration import evaluate_forecast, Z95


def forecast(n=1, rho=0.0):
    latent = np.eye(5)
    observed = latent + np.eye(5) + rho * np.ones((5, 5))
    return dict(schema='v11_selected_forecast_v1', units='yield_percentage_points',
                covariance_units='percentage_points_squared', time_min=[40,60,80,100,120],
                selected_positions=list(range(n)), truth_used=False, new_physical_tubes=True,
                jitter_max=0.0,
                tubes=[dict(selected_position=i, mean=[0.0]*5,
                            latent_covariance=latent.tolist(),
                            observation_covariance=observed.tolist()) for i in range(n)])


def test_joint_gaussian_score_uses_full_covariance():
    f = forecast(rho=.6)
    r = evaluate_forecast(f, np.zeros((1,5)), [17], latent=np.zeros((1,5)))
    # Eigenvalues of 2I + 0.6 * 11' are 2 (fourfold) and 5.
    exact = .5 * (5 * math.log(2*math.pi) + 4*math.log(2) + math.log(5))
    assert r['observation_joint_nlpd'] == pytest.approx(exact)
    assert r['observation_joint_nlpd_per_point'] == pytest.approx(exact/5)
    assert r['latent_coverage95'] == 1
    assert r['latent_width95_pp'] == pytest.approx(2*Z95)
    assert r['nlpd_jitter_pp2'] == 0


def test_rmse_aggregates_squared_errors_and_measured_has_no_latent_truth():
    f=forecast(2)
    y=np.array([[0]*5,[2]*5],dtype=float)
    r=evaluate_forecast(f,y,[1,2],latent=y)
    assert r['latent_rmse_pp'] == pytest.approx(math.sqrt(2))
    assert r['latent_coverage95'] == .5
    measured=evaluate_forecast(f,y,[1,2])
    assert measured['latent_available'] is False
    assert measured['latent_mse_pp2'] is None
    assert measured['latent_coverage95'] is None


@pytest.mark.parametrize('change', ['units','ordering','negative_noise','not_symmetric','truth_used'])
def test_invalid_forecast_is_rejected(change):
    f=forecast()
    if change=='units':f['units']='fraction'
    elif change=='ordering':f['tubes'][0]['selected_position']=9
    elif change=='negative_noise':f['tubes'][0]['observation_covariance']=(.5*np.eye(5)).tolist()
    elif change=='not_symmetric':f['tubes'][0]['latent_covariance'][0][1]=1
    else:f['truth_used']=True
    with pytest.raises(ValueError):evaluate_forecast(f,np.zeros((1,5)),[1])


def test_forecast_is_durably_saved_before_reveal(tmp_path,monkeypatch):
    from curve_opt.space import make_space
    from v11bench import runner, calibration
    import v11opt.strategy
    conditions=make_space().iloc[[0,1,2,3,540,541,1080,1620]].reset_index(drop=True)
    values=np.arange(40,dtype=float).reshape(8,5)+10
    world=dict(schema='measured-curve-world-v1',world_id='literal_fixture',
               conditions=conditions.to_dict('records'),truth=values.tolist(),times=[40,60,80,100,120])
    path=tmp_path/'literal_fixture.json'
    calls=[]
    def propose(train_X,train_y,tube_ids,candidate_X,X_baseline,q,settings,seed,allowed_callback=None):
        assert len(train_y)==20
        assert len(tube_ids)==20
        assert settings['fit_method']=='adam' and settings['polish_evals']==0
        calls.append(len(train_y))
        return [0,1],dict(fit={'kind':'ordinary'},acquisition={},fit_seconds=0,
                         acquisition_seconds=0,strategy=settings,selected_forecast=forecast(2))
    original=calibration.evaluate_forecast
    def evaluate(*args,**kwargs):
        saved=json.loads(path.read_text())
        assert saved['phase']=='proposed'
        assert saved['events'][-1]['kind']=='propose'
        entry=saved['events'][-1]['forecast_checkpoint']
        proof=json.loads((path.parent/entry['path']).read_text())
        assert proof['observed_indices']==saved['selected_indices']
        assert len(proof['observed_indices'])==4
        assert len(proof['proposed_indices'])==2
        assert not set(proof['observed_indices']) & set(proof['proposed_indices'])
        assert 'yields' not in proof and 'truth' not in proof
        return original(*args,**kwargs)
    monkeypatch.setattr(v11opt.strategy,'propose_batch',propose)
    monkeypatch.setattr(calibration,'evaluate_forecast',evaluate)
    spec=dict(model='ordinary',policy='curve_nehvi',initial_n=4,batch_size=2,
              rounds=2,noise='none',seed=170,fit_steps=240,fit_method='adam',polish_evals=0)
    result=runner.run_one(world,spec,path,'a'*64)
    assert result['status']=='completed',result.get('traceback')
    assert calls==[20]
    assert len(result['forecast_checkpoints'])==1
    assert result['events'][-1]['forward_calibration']['latent_available'] is False
    assert result['metrics'][-1]['forecast_latent_coverage95'] is None
    assert path.with_suffix('.terminal.json').exists()
