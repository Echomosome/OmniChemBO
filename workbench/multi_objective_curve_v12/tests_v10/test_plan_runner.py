"""Bounded plan/API correctness fixtures, not performance campaign runs."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from v10bench import freeze, runner, orchestrate
from v10opt import strategy

ROOT = Path(__file__).resolve().parents[1]


def test_plans_preserve_budgets_pairs_and_fixed_stage_caps():
    development = freeze.build_design('development')
    assert len(development['world_ids']) == 8 and len(development['runs']) == 160
    assert set(development['variants']) == set(freeze.VARIANTS)
    assert freeze.STAGE_SECONDS == {'development':5400,'heldout':10800}
    for selected in freeze.CANDIDATES:
        heldout = freeze.build_design('heldout', selected)
        assert len(heldout['world_ids']) == 24 and len(heldout['runs']) == 576
        assert set(heldout['variants']) == {*freeze.CONTROLS, selected}
        assert not set(development['world_ids']) & set(heldout['world_ids'])
        for design, repetitions, arms in ((development,4,5),(heldout,8,3)):
            pairs={}
            for job in design['runs']:
                spec=job['spec']; key=job['world_id'],job['replicate']
                pairs.setdefault(key,[]).append(job)
                assert all(spec[k]==value for k,value in freeze.COMMON.items())
                assert spec['mc_samples']==(512 if spec['variant']=='ordinary_mc512_240' else 128)
                assert spec==runner.validate_spec(spec)
                assert job['timeout_seconds']==600
            assert all(len(jobs)==arms and len({j['spec']['seed'] for j in jobs})==1 for jobs in pairs.values())
            assert all(len(values)==repetitions for values in design['seeds_by_world'].values())
    with pytest.raises(ValueError,match='prespecified'):
        freeze.build_design('heldout','ordinary_legacy240')


def test_global_seed_registry_is_fresh_and_formula_reproducible():
    maps=freeze.all_seed_registries()
    flat=[s for by_world in maps.values() for values in by_world.values() for s in values]
    assert len(flat)==len(set(flat))==224
    assert not set(flat)&freeze.previous_optimization_seeds()
    for split,by_world in maps.items():
        for wid,seeds in by_world.items():
            for rep,seed in enumerate(seeds,1):
                raw='\0'.join(('v10-20261004',split,wid,str(rep))).encode('utf-8')
                assert seed==int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')%(2**31)


def test_original_thirteen_scientific_sources_are_unchanged():
    original,_=freeze.original_sources(ROOT)
    assert len(original['scientific_source_sha256'])==13
    for rel,expected in original['scientific_source_sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected


def test_strategy_legacy_dispatch_is_direct_and_defaults_explicit(monkeypatch):
    import v9opt.strategy as legacy
    captured={}; sentinel=([3],{'original':'unchanged'})
    def fake(*args,**kwargs):
        captured.update(args=args,kwargs=kwargs)
        return sentinel
    monkeypatch.setattr(legacy,'propose_batch',fake)
    X=np.zeros((5,7)); y=np.arange(5.); ids=['tube']*5
    candidates=np.zeros((4,5,7)); callback=lambda positions:True
    result=strategy.propose_batch(X,y,ids,candidates,X,1,{},7,callback)
    assert result is sentinel
    assert captured['args'][:3]==(X,y,ids)
    assert captured['args'][6]==dict(model='ordinary',policy='curve_nehvi',fit_steps=240,mc_samples=128,tau_pp=.5,chunk_size=32)
    assert captured['kwargs']['allowed_callback'] is callback
    presets=strategy.catalog()
    assert len({s['id'] for s in presets})==len(presets)
    assert {'ordinary_rb240','tube_noise240','tube_noise_rb240','ordinary_mc512_240'}<={s['id'] for s in presets}


@pytest.mark.parametrize('model,policy',[('ordinary','curve_rb'),('tube_noise','curve_nehvi'),('tube_noise','curve_rb')])
def test_new_dispatch_uses_observed_tube_ids_and_generalized_acquisition(monkeypatch,model,policy):
    import v10opt.models as noise_models
    import v9opt.models as old_models
    import v10opt.acquisition as acquisition
    captured={}
    class GP:
        def __init__(self,**kwargs):
            captured['model']=kwargs; self.diagnostics={'kind':kwargs['kind']}
        def fit(self,X,y,tube_ids):
            captured.update(X=X,y=y,tube_ids=tube_ids); return self
    def suggest(gp,X,q,**kwargs):
        captured.update(candidate_X=X,q=q,options=kwargs)
        return [1],{'policy':kwargs['policy']}
    monkeypatch.setattr(noise_models,'CurveGP',GP)
    monkeypatch.setattr(old_models,'CurveGP',GP)
    monkeypatch.setattr(acquisition,'suggest',suggest)
    X=np.zeros((10,7)); y=np.arange(10.); ids=['a']*5+['b']*5
    candidates=np.zeros((4,5,7)); callback=lambda positions:True
    result,diag=strategy.propose_batch(X,y,ids,candidates,X,1,
                    dict(model=model,policy=policy),11,callback)
    assert result==[1] and captured['tube_ids'] is ids and captured['y'] is y
    assert captured['candidate_X'] is candidates
    assert captured['options']['allowed_callback'] is callback
    assert captured['options']['X_baseline'] is X
    assert captured['model']==dict(kind=model,steps=240,seed=11)
    assert set(diag)=={'fit','acquisition','fit_seconds','acquisition_seconds','strategy'}
    assert not {'world','truth','observations_table'}&set(captured)


@pytest.mark.parametrize('policy',['endpoint','pareto','curve_log_softplus'])
def test_correlated_noise_cannot_enter_iid_only_paths(policy):
    with pytest.raises(ValueError,match='supports curve_nehvi and curve_rb only'):
        strategy.validate_strategy({'model':'tube_noise','policy':policy})


def test_stage_budget_and_stop_reason_are_bounded(tmp_path):
    assert orchestrate._remaining_limit(1000,600,now=100)==600
    assert orchestrate._remaining_limit(1000,600,now=800)==200
    assert orchestrate._remaining_limit(1000,600,now=1001)==0
    assert orchestrate._budget_reason(tmp_path,1000,now=999) is None
    assert orchestrate._budget_reason(tmp_path,1000,now=1000)=='stage_budget'
    (tmp_path/'STOP').touch()
    assert orchestrate._budget_reason(tmp_path,1000,now=999)=='stop'


def _science(value):
    if isinstance(value,dict):
        return {k:_science(v) for k,v in value.items() if not k.endswith('_seconds') and k!='peak_rss_mb'}
    if isinstance(value,list): return [_science(v) for v in value]
    return value


def test_runner_old_control_matches_v9_bounded_fixture(tmp_path):
    from curve_opt.space import make_space
    from v9bench.runner import run_one as old_run
    frame=make_space(); row=np.arange(len(frame),dtype=float)
    truth=10+30*(1+np.sin(row[:,None]/127))/2+np.arange(5)[None]*8
    world=dict(schema='synthetic-curve-world-v1',world_id='v10_runner_fixture',family='fixture',
               world_seed=0,conditions=frame.to_dict('records'),times=[40,60,80,100,120],truth=truth.tolist())
    spec=dict(model='ordinary',policy='curve_nehvi',variant='bounded_fixture',initial_n=12,
              initialization='coverage_maximin',rounds=2,batch_size=1,fit_steps=0,mc_samples=8,
              seed=123,noise='moderate')
    old=old_run(world,spec,tmp_path/'old.json','a'*64)
    new=runner.run_one(world,spec,tmp_path/'new.json','a'*64)
    assert old['status']==new['status']=='completed',new.get('traceback')
    assert old['initial_indices']==new['initial_indices']
    assert old['selected_indices']==new['selected_indices']
    assert old['observation_table_sha256']==new['observation_table_sha256']
    assert _science(old['metrics'])==_science(new['metrics'])
    assert new['runner_version']=='v10-shared-strategy'
    proof=json.loads((tmp_path/'new.terminal.json').read_text())
    assert proof['schema']=='curve-v10-terminal-proof-v1'
    assert proof['record_sha256']==hashlib.sha256((tmp_path/'new.json').read_bytes()).hexdigest()
    assert orchestrate._validate_terminal(tmp_path/'new.json')['status']=='completed'
