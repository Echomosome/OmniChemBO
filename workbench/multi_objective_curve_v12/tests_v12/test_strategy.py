"""Bounded compatibility checks, not performance benchmarks or model ranking."""
from copy import deepcopy
import json

import numpy as np
import pytest

from v12opt import strategy


def test_research_catalog_is_complete_matched_factorial_plus_controls():
    presets = strategy.research_catalog()
    assert len(presets) == len({p['id'] for p in presets}) == 11
    core = presets[:8]
    assert {(p['model'],p['policy']) for p in core} == {
        (m,p) for m in strategy.CORE_MODELS for p in strategy.CORE_POLICIES}
    assert [p['id'] for p in presets[-3:]] == ['ordinary_endpoint240','role_mix_endpoint240','random']
    for p in presets:
        config = strategy.validate_strategy(p)
        assert config['fit_steps'] == 240 and config['mc_samples'] == 128
        assert config['fit_method'] == 'adam' and config['polish_evals'] == 0
    presets[0]['fit_steps'] = 99
    assert strategy.research_catalog()[0]['fit_steps'] == 240
    assert 'rolemix_legacy240' in {p['id'] for p in strategy.legacy_catalog()}


def test_layer_metadata_distinguishes_goal_and_no_fit_random():
    whole = strategy.strategy_components(dict(model='role_mix',policy='pareto'))
    endpoint = strategy.strategy_components(dict(model='role_mix',policy='endpoint'))
    random = strategy.strategy_components(dict(model='random'))
    assert whole['gp']['kind'] == 'role_mix'
    assert 'qLogNoisyExpectedHypervolumeImprovement' in whole['acquisition']['implementation']
    assert endpoint['acquisition']['objective'] == 'yield at 120 min'
    assert 'hypervolume' in whole['acquisition']['objective']
    assert random['fitting']['adam_steps'] == 0
    assert random['numerical_integration']['mc_samples'] is None


def test_wrapper_preserves_exact_dispatch_inputs_and_results(monkeypatch):
    objects = [object() for _ in range(5)]
    config = strategy.research_catalog()[3]
    callback = lambda indices: True
    diagnostics = dict(strategy=strategy.validate_strategy(config),selected_forecast={'kept':True})
    def historical(*args,**kwargs):
        assert list(args[:5]) == objects
        assert args[5:] == (2,config,17)
        assert kwargs == {'allowed_callback':callback}
        return [3,1],diagnostics
    monkeypatch.setattr(strategy,'historical_propose',historical)
    positions, result = strategy.propose_batch(*objects,2,config,17,allowed_callback=callback)
    assert positions == [3,1]
    assert result['selected_forecast'] is diagnostics['selected_forecast']
    assert 'strategy_components' in result and 'strategy_components' not in diagnostics


@pytest.mark.parametrize('preset',strategy.research_catalog(),ids=lambda p:p['id'])
def test_all_presets_tiny_real_dispatch_including_pending_qlognehvi(preset):
    """Two fit steps / eight MC draws / four candidates: API and finiteness only."""
    import torch
    from curve_opt.space import make_space, encode
    torch.set_num_threads(1)
    frame = make_space().iloc[[0,17,541,900,1090,1700]].reset_index(drop=True)
    x = encode(frame)
    y = np.array([[10,20,25,28,30],[15,23,31,35,38]],dtype=float).reshape(-1)
    config = dict(preset,fit_steps=2,mc_samples=8,chunk_size=2)
    selected, diag = strategy.propose_batch(x[:2].reshape(-1,7),y,
        np.repeat(['tube_a','tube_b'],5).tolist(),x[2:],x[:2].reshape(-1,7),2,config,37)
    assert len(set(selected)) == 2 and all(0 <= i < 4 for i in selected)
    assert diag['acquisition']['candidate_subsampling'] is False
    assert diag['acquisition']['selected_tubes'] == 2
    if preset['model'] == 'random':
        assert diag['selected_forecast'] is None
        assert diag['fit_seconds'] == 0
    else:
        assert diag['fit']['total_gradient_evaluations'] == 2
        assert diag['fit']['total_objective_evaluations'] == 3
        forecast = diag['selected_forecast']
        assert forecast['selected_positions'] == selected
        assert len(forecast['tubes']) == 2 and forecast['truth_used'] is False
        assert np.isfinite(np.asarray([t['mean'] for t in forecast['tubes']])).all()
        if preset['policy'] == 'pareto':
            assert 'qLogNoisyExpectedHypervolumeImprovement' in diag['acquisition']['implementation']
        if preset['policy'] == 'endpoint':
            assert 'qLogNoisyExpectedImprovement' in diag['acquisition']['implementation']


def test_v12_runner_forecast_written_before_reveal(tmp_path,monkeypatch):
    from curve_opt.space import make_space
    from v12bench import runner
    from v11bench import calibration
    conditions = make_space().iloc[[0,1,2,3,540,541,1080,1620]].reset_index(drop=True)
    values = np.arange(40,dtype=float).reshape(8,5)+10
    world = dict(schema='measured-curve-world-v1',world_id='literal_v12_fixture',
        conditions=conditions.to_dict('records'),truth=values.tolist(),times=[40,60,80,100,120])
    path = tmp_path/'literal_v12_fixture.json'
    forecast = dict(schema='v11_selected_forecast_v1',units='yield_percentage_points',
        covariance_units='percentage_points_squared',time_min=[40,60,80,100,120],
        selected_positions=[0,1],truth_used=False,new_physical_tubes=True,jitter_max=0,
        tubes=[dict(selected_position=i,mean=[0.]*5,latent_covariance=np.eye(5).tolist(),
                    observation_covariance=(2*np.eye(5)).tolist()) for i in range(2)])
    calls = []
    def propose(train_X,train_y,tube_ids,candidate_X,X_baseline,q,settings,seed,allowed_callback=None):
        assert len(train_y) == len(tube_ids) == 20
        assert len(candidate_X) == 4 and settings['model'] == 'role_mix'
        calls.append(len(train_y))
        return [0,1],dict(fit={'kind':'role_mix'},acquisition={},fit_seconds=0,
            acquisition_seconds=0,strategy=settings,selected_forecast=deepcopy(forecast),
            strategy_components=strategy.strategy_components(settings))
    original = calibration.evaluate_forecast
    def evaluate(*args,**kwargs):
        saved = json.loads(path.read_text())
        assert saved['phase'] == 'proposed' and saved['events'][-1]['kind'] == 'propose'
        entry = saved['events'][-1]['forecast_checkpoint']
        proof = json.loads((path.parent/entry['path']).read_text())
        assert proof['schema'] == 'curve-v12-forecast-proof-v1'
        assert proof['observed_indices'] == saved['selected_indices']
        assert len(proof['observed_indices']) == 4 and len(proof['proposed_indices']) == 2
        assert not set(proof['observed_indices']) & set(proof['proposed_indices'])
        assert 'yields' not in proof and 'truth' not in proof
        return original(*args,**kwargs)
    monkeypatch.setattr(strategy,'propose_batch',propose)
    monkeypatch.setattr(calibration,'evaluate_forecast',evaluate)
    spec = dict(model='role_mix',policy='pareto',initial_n=4,batch_size=2,
                rounds=2,noise='none',seed=170,fit_steps=240,fit_method='adam',polish_evals=0)
    result = runner.run_one(world,spec,path,'a'*64)
    assert result['status'] == 'completed',result.get('traceback')
    assert result['schema'] == 'curve-run-v12'
    assert calls == [20]
    assert result['events'][-2]['diagnostics']['strategy_components']['gp']['kind'] == 'role_mix'
    assert result['events'][-1]['forward_calibration']['latent_available'] is False
    assert result['metrics'][-1]['forecast_latent_coverage95'] is None
    assert json.loads(path.with_suffix('.terminal.json').read_text())['schema'] == 'curve-v12-terminal-proof-v1'
