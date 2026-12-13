"""Handwritten evidence/metadata fixtures. No model fitting, simulation or benchmark."""
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import sys

import pytest
from v11bench.audit import (ARMS, BASELINE, COMPUTE_CONTROL, CANDIDATES, CONTROLS,
    FAMILIES, NAMESPACE, V11Audit, covariance_valid, heldout_arms,
    independent_calibration, p90, seed_for, selection_summary, validate_selection_receipt)


def registry():
    worlds=[f'{f}_w{411001+1000*i+j}' for i,f in enumerate(FAMILIES) for j in range(2)]
    common=dict(initial_n=12,initialization='coverage_maximin',batch_size=10,rounds=4,
                domain='free',noise='moderate',tau_pp=.5,chunk_size=32,settings={})
    variants={a:dict(common,variant=a,model=m,policy=p,mc_samples=mc,fit_steps=steps,
                    fit_method=method,polish_evals=cap,seed=1) for a,(m,p,mc,steps,method,cap) in ARMS.items()}
    seeds={w:[seed_for('development',w,r) for r in range(1,4)] for w in worlds}
    jobs=[dict(run_id=f'{w}__{a}__r{r}',world_id=w,replicate=r,spec=dict(variants[a],seed=seeds[w][r-1]),timeout_seconds=600)
          for w in worlds for r in range(1,4) for a in ARMS]
    return dict(schema='v11-paired-campaign-v1',split='development',world_ids=worlds,
        world_metadata={w:dict(family=w.rsplit('_w',1)[0],world_seed=int(w.rsplit('_w',1)[1]),split='development') for w in worlds},
        variants=variants,seeds_by_world=seeds,seeds=[s for w in worlds for s in seeds[w]],replicates=[1,2,3],
        seed_namespace=NAMESPACE,excluded_optimization_seeds=[9400,9401,9402],runs=jobs,
        primary=dict(metric='hvr',round=4,candidate='selected_after_development',baseline=BASELINE),
        key_confirmatory=dict(metric='hvr',round=4,candidate='selected_after_development',baseline='matched_after_development'),
        stage_max_seconds=5400,max_workers=6,hard_timeout_seconds=600,shared_optimizer='v11opt.strategy.propose_batch')


def rows_for(plan, scores=None, runtimes=None):
    scores=scores or {**{a:.05 for a in ARMS},CANDIDATES[0]:.03,CANDIDATES[1]:.02}
    runtimes=runtimes or {a:40. for a in ARMS}
    return [dict(world_id=j['world_id'],seed=j['spec']['seed'],variant=j['spec']['variant'],status='completed',
        valid=True,hvr_r4=scores[j['spec']['variant']],wall_seconds=runtimes[j['spec']['variant']]) for j in plan['runs']]


def test_exact_registry_and_fit_method_contract(tmp_path):
    p=registry();a=V11Audit(tmp_path,tmp_path,10);a.design_checks(p)
    assert a.error_count==0
    p['runs'][0]['spec']['polish_evals']=1
    a=V11Audit(tmp_path,tmp_path,10);a.design_checks(p)
    assert a.error_count>0


def test_selection_requires_strict_improvement_over_all_matched_controls():
    p=registry();scores={a:.05 for a in ARMS};scores.update({CANDIDATES[0]:.04,CANDIDATES[1]:.03,'tube_noise_adam360':.03})
    r=selection_summary(p,rows_for(p,scores))
    assert r['selected_variant']==CANDIDATES[0]
    assert r['candidates'][CANDIDATES[1]]['reason']=='strict_improvement_gate_failed'
    scores[CANDIDATES[0]]=.05
    r=selection_summary(p,rows_for(p,scores))
    assert r['status']=='no_candidate' and r['selected_variant'] is None


def test_complete_control_gate_and_failed_candidate():
    p=registry();rows=rows_for(p)
    next(r for r in rows if r['variant']==CANDIDATES[1]).update(status='failed',valid=False)
    assert selection_summary(p,rows)['selected_variant']==CANDIDATES[0]
    next(r for r in rows if r['variant']=='tube_noise_adam360').update(status='failed',valid=False)
    r=selection_summary(p,rows)
    assert r['status']=='no_candidate' and not r['controls_valid']


def test_numeric_fallback_is_not_silently_eligible():
    p=registry();rows=rows_for(p)
    next(r for r in rows if r['variant']==CANDIDATES[1]).update(valid=False,numerical_failure=True)
    r=selection_summary(p,rows)
    assert r['selected_variant']==CANDIDATES[0]
    assert r['candidates'][CANDIDATES[1]]['numerical_failure_runs']==1


def test_unique_heldout_arms_resource_gate_and_exact_tie():
    assert math.isclose(p90([1.,2.,3.,4.]),3.7)
    assert len(heldout_arms(CANDIDATES[0]))==4 and len(heldout_arms(CANDIDATES[1]))==5
    p=registry();scores={a:.05 for a in ARMS};scores.update({a:.02 for a in CANDIDATES})
    r=selection_summary(p,rows_for(p,scores))
    assert r['selected_variant']==CANDIDATES[0] and r['tied_minimum_ids']==list(CANDIDATES)
    r=selection_summary(p,rows_for(p,runtimes={a:100. for a in ARMS}))
    assert r['candidates'][CANDIDATES[0]]['projected_heldout_seconds']==10800.
    assert r['status']=='no_candidate'


def test_receipt_rejects_tamper_duplicate_missing_wrong_winner():
    p=registry();rows=rows_for(p);receipt=dict(selection_summary(p,rows),schema='v11-selection-v1')
    assert validate_selection_receipt(receipt)
    for key in ('eligible','strict_improvement_gate'):
        bad=deepcopy(receipt);bad['candidates'][CANDIDATES[0]][key]=False
        with pytest.raises(ValueError):validate_selection_receipt(bad)
    bad=deepcopy(receipt);bad['selected_variant']=CANDIDATES[0]
    with pytest.raises(ValueError):validate_selection_receipt(bad)
    for malformed in (rows[:-1],rows+[rows[0]]):
        with pytest.raises(ValueError):selection_summary(p,malformed)


def fit_fixture(hybrid=True):
    spec=dict(fit_method='adam_lbfgs' if hybrid else 'adam',fit_steps=2,polish_evals=120 if hybrid else 0)
    warm=[3.,2.,1.];polish=[.9,.8] if hybrid else []
    model=dict(fit_method=spec['fit_method'],polish_evals=spec['polish_evals'],loss_history=warm+polish,
        warmup_loss_history=warm,warmup_steps_requested=2,warmup_objective_evaluations=3,warmup_gradient_evaluations=2,
        best_step=2,warmup_best_objective=1.,polish_evaluation_cap=spec['polish_evals'],
        polish_objective_evaluations=len(polish),polish_gradient_evaluations=len(polish),polish_loss_history=polish,
        polish_evaluation_outcomes=[dict(evaluation=i+1,objective=v,gradient_finite=True,gradient_inf=.01,status='finite') for i,v in enumerate(polish)],
        invalid_evaluation_indices=[],numerical_failure=None,total_objective_evaluations=3+len(polish),total_gradient_evaluations=2+len(polish),
        extra_diagnostic_evaluations=0,best_negative_log_marginal_likelihood=min(warm+polish),best_evaluation=2+len(polish),
        best_stage='lbfgs' if hybrid else 'adam',global_convergence_proven=False,optimizer_iteration_cap=60 if hybrid else 2,
        optimizer_iterations=2,termination_reason='optimizer_returned' if hybrid else 'fixed_adam_budget',best_gradient_inf=.01)
    return model,spec


def test_fit_audit_separates_warmup_polish_and_total_counts(tmp_path):
    for hybrid in (True,False):
        model,spec=fit_fixture(hybrid);a=V11Audit(tmp_path,tmp_path,10);a.fit_checks(model,spec,'fixture')
        assert a.error_count==0,a.errors
    model,spec=fit_fixture();model['polish_objective_evaluations']=121
    a=V11Audit(tmp_path,tmp_path,10);a.fit_checks(model,spec,'fixture')
    assert a.error_count>0


def test_fit_audit_records_failed_closure_without_false_best_claim(tmp_path):
    model,spec=fit_fixture()
    model['polish_evaluation_outcomes'].append(dict(evaluation=3,objective=None,gradient_finite=False,gradient_inf=None,status='nonfinite_objective'))
    model.update(polish_objective_evaluations=3,total_objective_evaluations=6,invalid_evaluation_indices=[3],numerical_failure={'type':'fixture'},termination_reason='numerical_failure_restored_best')
    a=V11Audit(tmp_path,tmp_path,10);a.fit_checks(model,spec,'fixture')
    assert a.error_count==0,a.errors


def forecast_fixture(tube=False):
    latent=[[1. if i==j else .1 for j in range(5)] for i in range(5)]
    shared=.4 if tube else 0.;point=.6 if tube else 1.
    observed=[[latent[i][j]+shared+(point if i==j else 0) for j in range(5)] for i in range(5)]
    forecast=dict(schema='v11_selected_forecast_v1',units='yield_percentage_points',covariance_units='percentage_points_squared',time_min=[40,60,80,100,120],
        selected_positions=[4],truth_used=False,new_physical_tubes=True,noise_variance_pp2=1.,tube_noise_variance_pp2=shared,point_noise_variance_pp2=point,jitter_max=0.,
        tubes=[dict(selected_position=4,mean=[20.]*5,latent_covariance=latent,observation_covariance=observed)])
    model=dict(noise_sd_percentage_points=1.,tube_noise_sd_percentage_points=math.sqrt(shared),point_noise_sd_percentage_points=math.sqrt(point))
    event=dict(indices=[8],diagnostics=dict(acquisition=dict(selected_positions=[4]),model=model))
    return forecast,event,dict(model='tube_noise' if tube else 'ordinary')


def test_forecast_shape_units_psd_and_exact_noise(tmp_path):
    for tube in (False,True):
        f,e,s=forecast_fixture(tube);a=V11Audit(tmp_path,tmp_path,10);a.forecast_checks(f,e,s,'fixture')
        assert a.error_count==0,a.errors
    f,e,s=forecast_fixture(True);f['tubes'][0]['observation_covariance'][0][1]+=.2
    a=V11Audit(tmp_path,tmp_path,10);a.forecast_checks(f,e,s,'fixture')
    assert a.error_count>0
    assert not covariance_valid([[1.]])
    bad=[[-1. if i==j else 0. for j in range(5)] for i in range(5)]
    assert not covariance_valid(bad)


def test_independent_forward_scores_match_closed_form():
    f,_,_=forecast_fixture();f['tubes'][0]['latent_covariance']=[[1. if i==j else 0. for j in range(5)] for i in range(5)]
    f['tubes'][0]['observation_covariance']=[[2. if i==j else 0. for j in range(5)] for i in range(5)]
    score=independent_calibration(f,[[20.]*5],[[20.]*5],[8])
    assert score['latent_rmse_pp']==0 and score['observation_coverage95']==1
    assert math.isclose(score['observation_joint_nlpd'],.5*5*math.log(4*math.pi))


def test_module_import_is_stdlib_only():
    root=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,'-c',"import v11bench.audit,sys;assert 'torch' not in sys.modules;assert 'numpy' not in sys.modules"],cwd=root,check=True,timeout=10)


def test_immutable_forecast_round_terminal_chain_and_tamper(tmp_path):
    import hashlib
    import json
    from v11bench.audit import digest
    def save(path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        raw=json.dumps(data,sort_keys=True).encode();path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    forecast,event,spec=forecast_fixture()
    event.update(kind='propose',round=2,observed_indices=[0]);event['diagnostics']['forecast']=forecast
    calibration=independent_calibration(forecast,[[20.]*5],[[20.]*5],[8])
    reveal=dict(kind='reveal',round=2,indices=[8],observed_indices=[0,8],yields=[[20.]*5],latent_yields=[[20.]*5],forward_calibration=calibration)
    events=[dict(kind='propose',round=1,indices=[0]),dict(kind='reveal',round=1,indices=[0],observed_indices=[0]),event,reveal]
    metric={f'forecast_{k}':calibration[k] for k in ('latent_rmse_pp','latent_coverage95','observation_coverage95','observation_joint_nlpd_per_point','latent_width95_pp','observation_width95_pp')}
    metric['round']=2
    record=dict(run_id='fixture',config=spec,seed=1,world_id='fixture',manifest_sha256='m',world_sha256='w',observation_table_sha256='o',initial_indices=[0],events=events,
        metrics=[{'round':1},metric],round_checkpoints=[],forecast_checkpoints=[],observations_table=[[20.]*5 for _ in range(9)],status='completed',selected_indices=[0,8])
    runs=tmp_path/'runs';run_path=runs/'fixture.json'
    metadata={k:record.get(k) for k in ('run_id','config','seed','world_id','manifest_sha256','world_sha256','observation_table_sha256','initial_indices')}
    first=dict(metadata,schema='curve-v11-round-proof-v1',phase='revealed',previous_checkpoint_sha256=None,current_round=1,metrics=record['metrics'][:1],events=events[:2],selected_indices=[0],forecast_checkpoints=[])
    sha=save(runs/'round_checkpoints/fixture/round_001.json',first)
    record['round_checkpoints'].append(dict(round=1,path='round_checkpoints/fixture/round_001.json',sha256=sha))
    proof=dict(metadata,schema='curve-v11-forecast-proof-v1',current_round=2,previous_checkpoint_sha256=sha,observed_indices=[0],proposed_indices=[8],selected_positions=[4],observations_hash_before=digest([[20.]*5]),forecast=forecast,model_diagnostics=event['diagnostics']['model'])
    path=runs/'forecast_checkpoints/fixture/round_002.json'
    entry=dict(round=2,path='forecast_checkpoints/fixture/round_002.json',sha256=save(path,proof))
    record['forecast_checkpoints'].append(entry);event['forecast_checkpoint']=entry
    second=dict(metadata,schema='curve-v11-round-proof-v1',phase='revealed',previous_checkpoint_sha256=sha,current_round=2,metrics=record['metrics'],events=events,selected_indices=[0,8],forecast_checkpoints=record['forecast_checkpoints'])
    sha2=save(runs/'round_checkpoints/fixture/round_002.json',second)
    record['round_checkpoints'].append(dict(round=2,path='round_checkpoints/fixture/round_002.json',sha256=sha2));record['last_checkpoint_sha256']=sha2
    rawsha=save(run_path,record);raw=run_path.read_bytes()
    terminal={k:record.get(k) for k in ('run_id','config','world_id','manifest_sha256','status','phase','finished_utc','elapsed_seconds','selected_indices','last_checkpoint_sha256','error')}
    terminal.update(schema='curve-v11-terminal-proof-v1',record_file=run_path.name,record_bytes=len(raw),record_sha256=rawsha,rounds_completed=2,events_count=4,final_metric=metric)
    save(runs/'fixture.terminal.json',terminal)
    a=V11Audit(tmp_path,tmp_path,10);a.persistence_checks(record,raw,run_path)
    assert a.error_count==0,a.errors
    assert a.proofs=={'forecast':1,'round':2,'terminal':1}
    proof['observations_hash_before']='tampered';save(path,proof)
    a=V11Audit(tmp_path,tmp_path,10);a.persistence_checks(record,raw,run_path)
    assert a.error_count>0
