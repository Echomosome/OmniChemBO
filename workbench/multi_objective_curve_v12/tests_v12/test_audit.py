"""Handwritten v12 evidence fixtures: no GP fitting or benchmark execution."""
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import sys
import json
import pytest
from v12bench.audit import ARMS, BASELINE, FAMILIES, NAMESPACE, V12Audit, covariance_valid, independent_calibration, seed_for


def registry():
    worlds=[f'{f}_w{611001+1000*i}' for i,f in enumerate(FAMILIES)]
    common=dict(initial_n=12,initialization='coverage_maximin',batch_size=10,rounds=4,domain='free',noise='moderate',tau_pp=.5,chunk_size=32,settings={})
    variants={a:dict(common,variant=a,model=m,policy=p,mc_samples=mc,fit_steps=steps,fit_method=method,polish_evals=cap,seed=1) for a,(m,p,mc,steps,method,cap) in ARMS.items()}
    seeds={w:[seed_for('development',w,1)] for w in worlds}
    jobs=[dict(run_id=f'{w}__{a}__r1',world_id=w,replicate=1,spec=dict(variants[a],seed=seeds[w][0]),timeout_seconds=1200) for w in worlds for a in ARMS]
    return dict(schema='v12-paired-campaign-v1',split='development',world_ids=worlds,world_metadata={w:dict(family=w.rsplit('_w',1)[0],world_seed=int(w.rsplit('_w',1)[1]),split='development') for w in worlds},variants=variants,seeds_by_world=seeds,seeds=[s for w in worlds for s in seeds[w]],replicates=[1],seed_namespace=NAMESPACE,excluded_optimization_seeds=[],runs=jobs,stage_max_seconds=5400,max_workers=6,hard_timeout_seconds=1200,shared_optimizer='v12opt.strategy.propose_batch',core_variants=[a for a in ARMS if ARMS[a][0]!='random' and ARMS[a][1]!='endpoint'],diagnostic_variants=['ordinary_endpoint240','role_mix_endpoint240','random'],primary=dict(metric='hvr',round=4,baseline=BASELINE,variants=[a for a in ARMS if ARMS[a][0]!='random' and ARMS[a][1]!='endpoint' and a!=BASELINE],multiplicity='Holm seven two-sided tests',alpha=.05,superiority='adjusted_p<0.05 and negative mean difference'))


def test_complete_factorial_and_endpoint_random_registry(tmp_path):
    p=registry();a=V12Audit(tmp_path,tmp_path,10);a.design_checks(p)
    assert a.error_count==0,a.errors
    assert len(p['runs'])==44 and len(ARMS)==11
    assert len([v for v in ARMS if 'role_mix' in v])==3
    p['variants'].pop('role_mix_qlognehvi240')
    with pytest.raises(KeyError):
        # Missing arm is an invalid matrix, never silently dropped.
        V12Audit(tmp_path,tmp_path,10).design_checks(p)


def test_training_budget_or_post_initial_quota_changes_rejected(tmp_path):
    for key,value in [('fit_steps',360),('mc_samples',512),('domain','device')]:
        p=registry();p['variants']['ordinary_curve240'][key]=value
        a=V12Audit(tmp_path,tmp_path,10);a.design_checks(p)
        assert a.error_count>0


def test_duplicate_or_unpaired_job_is_rejected(tmp_path):
    p=registry();p['runs'][0]['spec']['seed']+=1
    a=V12Audit(tmp_path,tmp_path,10);a.design_checks(p)
    assert a.error_count>0
    p=registry();p['runs'][-1]=deepcopy(p['runs'][0])
    a=V12Audit(tmp_path,tmp_path,10);a.design_checks(p)
    assert a.error_count>0


def test_missing_manifest_is_reported_without_retry(tmp_path):
    a=V12Audit(tmp_path,tmp_path,1);out=a.run()
    assert out['schema']=='v12-readonly-audit-v1' and out['exit_code']==1
    assert out['execution']['model_fits']==0 and out['execution']['benchmark_runs']==0
    assert out['visited_records']==0


def test_output_refuses_overwriting_existing_report(tmp_path):
    from v12bench.audit import main
    report=tmp_path/'audit.json';report.write_text('untouched')
    with pytest.raises(SystemExit):main(['audit','--root',str(tmp_path),'--output',str(report)])
    assert report.read_text()=='untouched'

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

def test_fit_audit_separates_warmup_polish_and_total_counts(tmp_path):
    for hybrid in (True,False):
        model,spec=fit_fixture(hybrid);a=V12Audit(tmp_path,tmp_path,10);a.fit_checks(model,spec,'fixture')
        assert a.error_count==0,a.errors
    model,spec=fit_fixture();model['polish_objective_evaluations']=121
    a=V12Audit(tmp_path,tmp_path,10);a.fit_checks(model,spec,'fixture')
    assert a.error_count>0

def test_all_four_kernels_share_iid_forecast_noise(tmp_path):
    for kind in ('ordinary','role_mix','signed','joint_time'):
        f,e,s=forecast_fixture(False);s['model']=kind
        a=V12Audit(tmp_path,tmp_path,10);a.forecast_checks(f,e,s,'fixture')
        assert a.error_count==0,a.errors
    f,e,s=forecast_fixture(False);f['tubes'][0]['observation_covariance'][0][1]+=.2
    a=V12Audit(tmp_path,tmp_path,10);a.forecast_checks(f,e,s,'fixture')
    assert a.error_count>0
    assert not covariance_valid([[1.]])


def test_independent_forward_scores_match_closed_form():
    f,_,_=forecast_fixture();f['tubes'][0]['latent_covariance']=[[1. if i==j else 0. for j in range(5)] for i in range(5)]
    f['tubes'][0]['observation_covariance']=[[2. if i==j else 0. for j in range(5)] for i in range(5)]
    score=independent_calibration(f,[[20.]*5],[[20.]*5],[8])
    assert score['latent_rmse_pp']==0 and score['observation_coverage95']==1
    assert math.isclose(score['observation_joint_nlpd'],.5*5*math.log(4*math.pi))

def test_module_import_is_stdlib_only():
    root=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,'-c',"import v12bench.audit,sys;assert 'torch' not in sys.modules;assert 'numpy' not in sys.modules"],cwd=root,check=True,timeout=10)

def test_immutable_forecast_round_terminal_chain_and_tamper(tmp_path):
    import hashlib
    import json
    from v12bench.audit import digest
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
    first=dict(metadata,schema='curve-v12-round-proof-v1',phase='revealed',previous_checkpoint_sha256=None,current_round=1,metrics=record['metrics'][:1],events=events[:2],selected_indices=[0],forecast_checkpoints=[])
    sha=save(runs/'round_checkpoints/fixture/round_001.json',first)
    record['round_checkpoints'].append(dict(round=1,path='round_checkpoints/fixture/round_001.json',sha256=sha))
    proof=dict(metadata,schema='curve-v12-forecast-proof-v1',current_round=2,previous_checkpoint_sha256=sha,observed_indices=[0],proposed_indices=[8],selected_positions=[4],observations_hash_before=digest([[20.]*5]),forecast=forecast,model_diagnostics=event['diagnostics']['model'])
    path=runs/'forecast_checkpoints/fixture/round_002.json'
    entry=dict(round=2,path='forecast_checkpoints/fixture/round_002.json',sha256=save(path,proof))
    record['forecast_checkpoints'].append(entry);event['forecast_checkpoint']=entry
    second=dict(metadata,schema='curve-v12-round-proof-v1',phase='revealed',previous_checkpoint_sha256=sha,current_round=2,metrics=record['metrics'],events=events,selected_indices=[0,8],forecast_checkpoints=record['forecast_checkpoints'])
    sha2=save(runs/'round_checkpoints/fixture/round_002.json',second)
    record['round_checkpoints'].append(dict(round=2,path='round_checkpoints/fixture/round_002.json',sha256=sha2));record['last_checkpoint_sha256']=sha2
    rawsha=save(run_path,record);raw=run_path.read_bytes()
    terminal={k:record.get(k) for k in ('run_id','config','world_id','manifest_sha256','status','phase','finished_utc','elapsed_seconds','selected_indices','last_checkpoint_sha256','error')}
    terminal.update(schema='curve-v12-terminal-proof-v1',record_file=run_path.name,record_bytes=len(raw),record_sha256=rawsha,rounds_completed=2,events_count=4,final_metric=metric)
    save(runs/'fixture.terminal.json',terminal)
    a=V12Audit(tmp_path,tmp_path,10);a.persistence_checks(record,raw,run_path)
    assert a.error_count==0,a.errors
    assert a.proofs=={'forecast':1,'round':2,'terminal':1}
    proof['observations_hash_before']='tampered';save(path,proof)
    a=V12Audit(tmp_path,tmp_path,10);a.persistence_checks(record,raw,run_path)
    assert a.error_count>0


def test_random_round_and_terminal_proofs_need_no_forecast(tmp_path):
    import hashlib
    from v12bench.audit import digest
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        raw=json.dumps(value,sort_keys=True).encode();path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    events=[dict(kind='propose',round=1,indices=[0]),dict(kind='reveal',round=1,indices=[0],observed_indices=[0]),dict(kind='propose',round=2,indices=[1],observed_indices=[0]),dict(kind='reveal',round=2,indices=[1],observed_indices=[0,1])]
    record=dict(run_id='random_fixture',config={'model':'random'},seed=1,world_id='fixture',manifest_sha256='m',world_sha256='w',observation_table_sha256='o',initial_indices=[0],events=events,metrics=[dict(round=1),dict(round=2)],round_checkpoints=[],forecast_checkpoints=[],status='completed',selected_indices=[0,1])
    run_path=tmp_path/'runs/random_fixture.json';previous=None
    metadata={k:record.get(k) for k in ('run_id','config','seed','world_id','manifest_sha256','world_sha256','observation_table_sha256','initial_indices')}
    for j in (1,2):
        proof=dict(metadata,schema='curve-v12-round-proof-v1',phase='revealed',previous_checkpoint_sha256=previous,current_round=j,metrics=record['metrics'][:j],events=events[:2*j],selected_indices=events[2*j-1]['observed_indices'],forecast_checkpoints=[])
        path=run_path.parent/f'round_checkpoints/random_fixture/round_{j:03d}.json';previous=save(path,proof)
        record['round_checkpoints'].append(dict(round=j,path=str(path.relative_to(run_path.parent)),sha256=previous))
    record['last_checkpoint_sha256']=previous
    sha=save(run_path,record);raw=run_path.read_bytes()
    terminal={k:record.get(k) for k in ('run_id','config','world_id','manifest_sha256','status','phase','finished_utc','elapsed_seconds','selected_indices','last_checkpoint_sha256','error')}
    terminal.update(schema='curve-v12-terminal-proof-v1',record_file=run_path.name,record_bytes=len(raw),record_sha256=sha,rounds_completed=2,events_count=4,final_metric=record['metrics'][-1])
    save(run_path.with_name('random_fixture.terminal.json'),terminal)
    audit=V12Audit(tmp_path,tmp_path,10);audit.persistence_checks(record,raw,run_path)
    assert audit.error_count==0,audit.errors
    assert audit.proofs=={'round':2,'terminal':1}
