"""Bounded read-only v11 evidence audit and prespecified development selection; no fit, simulation or noise generation.

Reuses the v7 stdlib-only independent rectangle-union metric checker. Adds
controlled-arm coverage, preserved-baseline bytes, smoother diagnostics,
source-level information-boundary checks, and immutable persistence proofs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import statistics
from pathlib import Path
import time

from prebench.audit_records import Audit, TIMES, ELECTRODES, checked_path, close, digest, read_json, table_valid

FAMILIES = ['fast_plateau', 'slow_high_yield', 'transient_degradation', 'induction_regime']
BASELINE = 'ordinary_legacy240'
COMPUTE_CONTROL = 'ordinary_mc512_240'
CANDIDATES = ('ordinary_hybrid240_120', 'tube_noise_hybrid240_120')
CONTROLS = (BASELINE, COMPUTE_CONTROL, 'ordinary_adam360', 'tube_noise240', 'tube_noise_adam360')
# model, policy, MC samples, Adam steps, fit method, extra objective cap.
ARMS = {
    BASELINE: ('ordinary', 'curve_nehvi', 128, 240, 'adam', 0),
    COMPUTE_CONTROL: ('ordinary', 'curve_nehvi', 512, 240, 'adam', 0),
    'ordinary_adam360': ('ordinary', 'curve_nehvi', 128, 360, 'adam', 0),
    'ordinary_hybrid240_120': ('ordinary', 'curve_nehvi', 128, 240, 'adam_lbfgs', 120),
    'tube_noise240': ('tube_noise', 'curve_nehvi', 128, 240, 'adam', 0),
    'tube_noise_adam360': ('tube_noise', 'curve_nehvi', 128, 360, 'adam', 0),
    'tube_noise_hybrid240_120': ('tube_noise', 'curve_nehvi', 128, 240, 'adam_lbfgs', 120),
}
NAMESPACE = 'v11-20261005'


def own_controls(candidate):
    if candidate not in CANDIDATES:
        raise ValueError('Unregistered refinement candidate')
    return (BASELINE, 'ordinary_adam360') if candidate.startswith('ordinary_') else ('tube_noise240', 'tube_noise_adam360')


def heldout_arms(candidate):
    return list(dict.fromkeys((BASELINE, COMPUTE_CONTROL, *own_controls(candidate), candidate)))



def seed_for(split, wid, replicate):
    raw = '\0'.join((NAMESPACE, split, wid, str(replicate))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % (2**31)


def p90(values):
    values = sorted(values)
    if not values or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError('Need finite nonnegative wall times')
    position = .9 * (len(values)-1); lo = math.floor(position); hi = math.ceil(position)
    return values[lo] + (values[hi]-values[lo])*(position-lo)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def covariance_valid(matrix):
    """Fixed 5x5 symmetric PSD check with only roundoff tolerance; no GP import."""
    if not isinstance(matrix,list) or len(matrix)!=5 or any(not isinstance(r,list) or len(r)!=5 or not all(finite(x) for x in r) for r in matrix):
        return False
    scale=max(1.,max(abs(x) for row in matrix for x in row)); tolerance=1e-8*scale
    if any(abs(matrix[i][j]-matrix[j][i])>tolerance for i in range(5) for j in range(5)):
        return False
    lower=[[0.]*5 for _ in range(5)]
    for i in range(5):
        for j in range(i+1):
            value=matrix[i][j]-sum(lower[i][k]*lower[j][k] for k in range(j))
            if i==j:
                value += tolerance
                if value<=0:return False
                lower[i][j]=math.sqrt(value)
            else:lower[i][j]=value/lower[j][j]
    return True


def independent_calibration(forecast, observed, truth, indices):
    """Stdlib-only five-point Gaussian scores, independently reconstructed."""
    z95=1.959963984540054; rows=[]
    def cholesky(matrix,jitter):
        lower=[[0.]*5 for _ in range(5)]
        for i in range(5):
            for j in range(i+1):
                value=(matrix[i][j]+matrix[j][i])/2-sum(lower[i][k]*lower[j][k] for k in range(j))
                if i==j:
                    if value+jitter<=0:raise ValueError('Nonpositive covariance pivot')
                    lower[i][j]=math.sqrt(value+jitter)
                else:lower[i][j]=value/lower[j][j]
        return lower
    for tube,y,t,index in zip(forecast['tubes'],observed,truth,indices):
        mean=tube['mean'];signal=tube['latent_covariance'];noise=tube['observation_covariance']
        jitter=0.
        try:lower=cholesky(noise,jitter)
        except ValueError:
            jitter=1e-10*max(1.,max(noise[i][i] for i in range(5)))
            lower=cholesky(noise,jitter)
        whitened=[]
        for i in range(5):whitened.append((y[i]-mean[i]-sum(lower[i][j]*whitened[j] for j in range(i)))/lower[i][i])
        nlpd=.5*(5*math.log(2*math.pi)+2*sum(math.log(lower[i][i]) for i in range(5))+sum(v*v for v in whitened))
        lsd=[math.sqrt(max(signal[i][i],0)) for i in range(5)];osd=[math.sqrt(max(noise[i][i],0)) for i in range(5)]
        mse=sum((t[i]-mean[i])**2 for i in range(5))/5
        rows.append(dict(recipe_index=index,
            latent_coverage95=sum(abs(t[i]-mean[i])<=z95*lsd[i] for i in range(5))/5,
            observation_coverage95=sum(abs(y[i]-mean[i])<=z95*osd[i] for i in range(5))/5,
            latent_mse_pp2=mse,latent_rmse_pp=math.sqrt(mse),
            observation_joint_nlpd=nlpd,observation_joint_nlpd_per_point=nlpd/5,
            latent_width95_pp=2*z95*sum(lsd)/5,observation_width95_pp=2*z95*sum(osd)/5,nlpd_jitter_pp2=jitter))
    summary={k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!='recipe_index'}
    summary['latent_rmse_pp']=math.sqrt(summary['latent_mse_pp2'])
    summary.update(schema='v11_forward_calibration_v1',evaluation_scope='policy_selected_new_tubes',tube_count=len(rows),point_count=5*len(rows),latent_available=True,per_tube=rows)
    return summary


class V11Audit(Audit):
    def __init__(self, root, source_root, seconds, other_plan=None):
        super().__init__(root, source_root, seconds)
        self.other_plan = Path(other_plan) if other_plan else None
        self.proofs = Counter()
        self.variant_records = Counter()
        self.design = {}
        self.current_plan = None

    def fit_checks(self, model, spec, rid):
        method, steps, cap = spec['fit_method'], spec['fit_steps'], spec['polish_evals']
        history=model.get('loss_history',[])
        hybrid=method=='adam_lbfgs'
        warm=model.get('warmup_loss_history',[]) if hybrid else history
        polish=model.get('polish_loss_history',[]) if hybrid else []
        self.require(model.get('fit_method')==method and model.get('polish_evals')==cap,rid,'fit_method_and_cap_match')
        self.require(len(warm)==steps+1 and all(finite(x) for x in warm),rid,'warmup_history_exact_budget')
        best=model.get('best_step')
        self.require(isinstance(best,int) and not isinstance(best,bool) and 0<=best<len(warm) and close(warm[best],min(warm)),rid,'best_warmup_iterate')
        self.require(model.get('warmup_steps_requested')==steps and model.get('warmup_objective_evaluations')==steps+1 and model.get('warmup_gradient_evaluations')==steps,rid,'warmup_counted_evaluations')
        count=model.get('polish_objective_evaluations'); grad=model.get('polish_gradient_evaluations')
        self.require(isinstance(count,int) and not isinstance(count,bool) and 0<=count<=cap and isinstance(grad,int) and not isinstance(grad,bool) and 0<=grad<=count,rid,'strict_polish_objective_cap')
        outcomes=model.get('polish_evaluation_outcomes',[]) if hybrid else []
        valid_outcomes=[r for r in outcomes if r.get('status')=='finite']
        invalid=[r.get('evaluation') for r in outcomes if r.get('status')!='finite']
        self.require(model.get('polish_evaluation_cap')==cap and isinstance(polish,list) and all(finite(x) for x in polish),rid,'polish_finite_history')
        if hybrid:
            self.require(len(outcomes)==count and [r.get('evaluation') for r in outcomes]==list(range(1,count+1)),rid,'every_polish_attempt_recorded')
            self.require(polish==[r.get('objective') for r in valid_outcomes] and all(r.get('gradient_finite') is True and finite(r.get('gradient_inf')) and r['gradient_inf']>=0 for r in valid_outcomes),rid,'polish_history_contains_only_valid_states')
            self.require(model.get('invalid_evaluation_indices')==invalid and all(r.get('status') in {'finite','nonfinite_objective','nonfinite_gradient','numerical_exception'} for r in outcomes),rid,'explicit_invalid_polish_attempts')
            self.require((model.get('numerical_failure') is not None)==bool(invalid) and (model.get('termination_reason')=='numerical_failure_restored_best')==bool(invalid),rid,'numerical_failure_status_consistent')
        self.require(history==warm+polish and all(finite(x) for x in history),rid,'combined_history_exact')
        self.require(model.get('total_objective_evaluations')==steps+1+count and model.get('total_gradient_evaluations')==steps+grad and model.get('extra_diagnostic_evaluations')==0,rid,'no_uncounted_diagnostic_evaluations')
        final=model.get('best_negative_log_marginal_likelihood'); selected=model.get('best_evaluation')
        self.require(finite(final) and close(final,min(history)) and close(model.get('warmup_best_objective'),min(warm)) and final<=min(warm)+1e-10,rid,'final_retains_global_finite_best')
        self.require(isinstance(selected,int) and not isinstance(selected,bool) and 0<=selected<len(history) and close(history[selected],final),rid,'best_evaluation_matches_retained_state')
        stage=model.get('best_stage')
        self.require(stage==('adam' if selected<len(warm) else 'lbfgs'),rid,'best_stage_matches_evaluation')
        self.require(model.get('global_convergence_proven') is False,rid,'no_unsupported_global_convergence_claim')
        if hybrid:
            iterations=model.get('optimizer_iterations')
            self.require(model.get('optimizer_iteration_cap')==60 and isinstance(iterations,int) and not isinstance(iterations,bool) and 0<=iterations<=60,rid,'bounded_polish_iterations')
            self.require(isinstance(model.get('termination_reason'),str) and bool(model['termination_reason']),rid,'explicit_polish_termination')
            gradient=model.get('best_gradient_inf')
            self.require(gradient is None or finite(gradient) and gradient>=0,rid,'recorded_best_gradient')
        else:
            self.require(cap==0 and count==0 and model.get('termination_reason')=='fixed_adam_budget' and stage=='adam',rid,'historical_adam_has_no_polish')

    def forecast_checks(self, forecast, event, spec, rid):
        positions=event['diagnostics']['acquisition']['selected_positions']
        self.require(forecast.get('schema')=='v11_selected_forecast_v1' and forecast.get('units')=='yield_percentage_points' and forecast.get('covariance_units')=='percentage_points_squared',rid,'forecast_schema_units')
        self.require(forecast.get('time_min')==TIMES and forecast.get('selected_positions')==positions and forecast.get('truth_used') is False and forecast.get('new_physical_tubes') is True,rid,'forecast_prior_only_mapping')
        tubes=forecast.get('tubes',[])
        self.require(isinstance(tubes,list) and len(tubes)==len(event['indices']),rid,'one_forecast_per_selected_tube')
        total=forecast.get('noise_variance_pp2'); shared=forecast.get('tube_noise_variance_pp2'); point=forecast.get('point_noise_variance_pp2')
        self.require(all(finite(x) and x>=0 for x in (total,shared,point)) and close(total,shared+point),rid,'forecast_noise_decomposition')
        model=event['diagnostics']['model']
        self.require(close(total,model['noise_sd_percentage_points']**2),rid,'forecast_noise_matches_fitted_model')
        if spec['model']=='ordinary':
            self.require(shared==0 and close(point,total),rid,'ordinary_predictive_noise_is_diagonal')
        else:
            self.require(close(shared,model['tube_noise_sd_percentage_points']**2) and close(point,model['point_noise_sd_percentage_points']**2),rid,'tube_predictive_noise_matches_model')
        self.require(finite(forecast.get('jitter_max')) and 0<=forecast['jitter_max']<=1e-4,rid,'bounded_forecast_training_jitter')
        for tube,position in zip(tubes,positions):
            mean=tube.get('mean',[]);latent=tube.get('latent_covariance'); observed=tube.get('observation_covariance')
            self.require(tube.get('selected_position')==position and isinstance(mean,list) and len(mean)==5 and all(finite(x) for x in mean),rid,'forecast_mean_exact_shape_finite')
            good=covariance_valid(latent) and covariance_valid(observed)
            self.require(good,rid,'forecast_covariance_shape_symmetric_psd')
            if good:
                expected=[[latent[i][j]+shared+(point if i==j else 0) for j in range(5)] for i in range(5)]
                self.require(close(observed,expected),rid,'exact_new_tube_observation_covariance')

    def source_checks(self, plan):
        for relative,expected in plan.get('analysis_source_sha256',{}).items():
            self.require(self.file_hash(checked_path(self.source_root,relative))==expected,relative,'frozen_analysis_source_hash')
        self.require({'v11bench/audit.py','v11bench/report.py'} <= set(plan.get('analysis_source_sha256',{})), 'source','analysis_chain_frozen_before_results')
        for relative, expected in plan['scientific_source_sha256'].items():
            p = checked_path(self.source_root, relative)
            self.require(p.is_file() and self.file_hash(p) == expected, relative, 'frozen_source_hash')
        baseline_path = self.source_root / 'provenance/v7_baseline_sources.json'
        baseline, _ = read_json(baseline_path)
        self.require(bool(baseline.get('sha256')), 'baseline', 'baseline_hash_registry_nonempty')
        self.require(baseline.get('sha256') == plan.get('original_v7_source_sha256'), 'baseline', 'baseline_registry_matches_frozen_plan')
        self.require(self.file_hash(self.source_root / 'docs/V11_PROTOCOL.md') == plan.get('protocol_sha256'), 'source', 'frozen_protocol_hash')
        reference_root = checked_path(self.source_root, baseline['reference_root'])
        for relative, expected in baseline['sha256'].items():
            original = checked_path(reference_root, relative)
            active = checked_path(self.source_root, relative)
            self.require(self.file_hash(original) == expected, relative, 'retained_v7_reference_hash')
            self.require(self.file_hash(active) == expected, relative, 'active_v7_baseline_unmodified')
            self.require(original.read_bytes() == active.read_bytes(), relative, 'v7_baseline_byte_identity')
        original_path=checked_path(self.source_root,plan['original_v9_plan_file'])
        original, raw=read_json(original_path)
        self.require(hashlib.sha256(raw).hexdigest()==plan.get('original_v9_plan_file_sha256'), 'source', 'original_v9_plan_exact_hash')
        self.require(digest({k:v for k,v in original.items() if k!='manifest_sha256'})==original.get('manifest_sha256'), 'source', 'original_v9_plan_manifest')
        old_sources=original.get('scientific_source_sha256',{})
        self.require(len(old_sources)==13 and old_sources==plan.get('original_v9_scientific_source_sha256'), 'source', 'original_thirteen_hash_registry')
        self.require(all(plan['scientific_source_sha256'].get(rel)==sha for rel,sha in old_sources.items()), 'source', 'all_thirteen_baselines_unchanged')
        self.require(original.get('protocol_sha256')==plan.get('original_v9_protocol_sha256')==self.file_hash(self.source_root/'docs/V9_FROZEN_DESIGN.md'), 'source', 'original_v9_protocol_hash_retained')
        restored_path=checked_path(self.source_root,plan['restored_v10_plan_file'])
        restored,restored_raw=read_json(restored_path)
        self.require(hashlib.sha256(restored_raw).hexdigest()==plan.get('restored_v10_plan_file_sha256') and digest({k:v for k,v in restored.items() if k!='manifest_sha256'})==restored.get('manifest_sha256')==plan.get('restored_v10_manifest_sha256'),'source','restored_v10_plan_identity')
        for name in ('scientific','analysis'):
            registry=restored.get(name+'_source_sha256',{})
            self.require(registry==plan.get('restored_v10_'+name+'_source_sha256'),'source','restored_v10_'+name+'_registry')
            for relative,expected in registry.items():
                self.require(self.file_hash(checked_path(self.source_root,relative))==expected,relative,'original_v10_'+name+'_unmodified')
        self.require({'v11opt/forecast.py','v11opt/fitting.py','v11bench/calibration.py'}<=set(plan['scientific_source_sha256']),'source','prospective_forecast_and_fitting_frozen')
        if plan.get('split')=='heldout':
            sp=checked_path(self.root,plan['selection_receipt_file']);receipt,raw=read_json(sp)
            self.require(hashlib.sha256(raw).hexdigest()==plan.get('selection_receipt_sha256') and receipt==plan.get('selection_receipt'), 'source', 'selection_receipt_exact_copy')
            dp=checked_path(self.root,plan['development_plan_file']);development,raw=read_json(dp)
            self.require(hashlib.sha256(raw).hexdigest()==plan.get('development_plan_file_sha256'), 'source', 'development_plan_exact_copy')
            self.require(digest({k:v for k,v in development.items() if k!='manifest_sha256'})==development.get('manifest_sha256')==plan.get('development_manifest_sha256')==receipt.get('development_manifest_sha256'), 'source', 'development_selection_manifest_link')
            self.require(receipt.get('protocol_sha256')==plan.get('protocol_sha256') and receipt.get('scientific_source_sha256')==plan['scientific_source_sha256'], 'source', 'selection_same_frozen_science')
            validate_selection_receipt(receipt)
            dev_root=checked_path(self.source_root,receipt['development_root_relative'])
            recomputed=select_development(dev_root,checked_path(dev_root,receipt['audit_report_file']),self.source_root,
                                         max_seconds=max(1,self.seconds-(time.monotonic()-self.started)))
            for key in ('status','selected_variant','selected_spec','candidates','controls','controls_valid','tied_minimum_ids',
                        'baseline_p90_seconds','computecontrol_p90_seconds','input_file_sha256','audit_report_sha256','analysis_source_sha256'):
                self.require(close(receipt.get(key),recomputed.get(key)), 'selection', 'recomputed_receipt_'+key)
        # This is a deliberately narrow source contract, not a formal taint proof.
        runner = ast.parse((self.source_root / 'v11bench/runner.py').read_text(encoding='utf-8'))
        target_assignments = [n for n in ast.walk(runner) if isinstance(n, ast.Assign) and
                              any(isinstance(t, ast.Name) and t.id == 'train_y' for t in n.targets)]
        self.require(len(target_assignments) == 1, 'source', 'single_training_target_assignment')
        if len(target_assignments) == 1:
            self.require(ast.unparse(target_assignments[0].value) == 'observed_table[selected].reshape(-1).copy()',
                         'source', 'training_targets_selected_noisy_only')
        calls = [n for n in ast.walk(runner) if isinstance(n, ast.Call)]
        forecasts=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_forecast_checkpoint']
        reveals=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='dict' and any(k.arg=='kind' and isinstance(k.value,ast.Constant) and k.value.value=='reveal' for k in n.keywords)]
        self.require(len(forecasts)==1 and len(reveals)==1 and forecasts[0].lineno<reveals[0].lineno,'source','forecast_persist_call_precedes_reveal')
        proposals = [n for n in calls if isinstance(n.func, ast.Name) and n.func.id == 'propose_batch']
        self.require(len(proposals) == 1, 'source', 'single_shared_optimizer_boundary')
        if len(proposals) == 1:
            kw = {k.arg: k.value for k in proposals[0].keywords}
            expected = {'train_X': 'all_x[selected].reshape(-1, 7)', 'train_y': 'train_y',
                        'tube_ids': 'tube_ids', 'candidate_X': 'all_x[remaining]',
                        'X_baseline': 'all_x[selected].reshape(-1, 7)'}
            for key, value in expected.items():
                self.require(key in kw and ast.unparse(kw[key]) == value, 'source', 'shared_boundary_' + key)
            names = {n.id for n in ast.walk(proposals[0]) if isinstance(n, ast.Name)}
            self.require(not (names & {'truth', 'observed_table', 'world', 'record'}), 'source', 'adapter_receives_no_oracle_tables')
        imports = {(n.module, a.name) for n in ast.walk(runner) if isinstance(n, ast.ImportFrom) for a in n.names}
        self.require(('v11opt.strategy', 'propose_batch') in imports, 'source', 'shared_strategy_import')
        adapter = ast.parse((self.source_root / 'v11opt/strategy.py').read_text(encoding='utf-8'))
        functions = [n for n in adapter.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == 'propose_batch']
        self.require(len(functions) == 1, 'source', 'adapter_definition_unique')
        if functions:
            args = {arg.arg for arg in functions[0].args.args + functions[0].args.kwonlyargs}
            self.require(not (args & {'truth', 'observed_table', 'world', 'record', 'goal'}), 'source', 'adapter_signature_no_oracle')
        adapter_imports = {(n.module, a.name) for n in ast.walk(adapter) if isinstance(n, ast.ImportFrom) for a in n.names}
        self.require(('v10opt.strategy', 'propose_batch') in adapter_imports, 'source', 'legacy_delegation_present')

    def design_checks(self, plan):
        self.current_plan = plan
        split = plan.get('split')
        self.require(plan.get('schema') == 'v11-paired-campaign-v1' and split in {'development','heldout'}, 'design', 'v11_split_schema')
        dev = split == 'development'; per_family = 2 if dev else 6; repeats = 3 if dev else 4
        world_map = {f'{f}_w{(411001 if dev else 511001)+1000*i+j}': (f,(411001 if dev else 511001)+1000*i+j)
                     for i,f in enumerate(FAMILIES) for j in range(per_family)}
        worlds = plan['world_ids']; metadata = plan['world_metadata']
        self.require(len(worlds) == 4*per_family and set(worlds) == set(world_map), 'design', 'exact_new_worlds')
        self.require(set(metadata) == set(world_map), 'design', 'world_metadata_complete')
        for wid,(family,ws) in world_map.items():
            self.require(metadata.get(wid,{}).get('family') == family and metadata.get(wid,{}).get('world_seed') == ws and
                         metadata.get(wid,{}).get('split') == split, wid, 'world_metadata_matches_split')
        expected_reps = list(range(1,repeats+1))
        self.require(plan.get('replicates') == expected_reps and plan.get('seed_namespace') == NAMESPACE, 'design', 'frozen_seed_namespace_repeats')
        by_world = {wid:[seed_for(split,wid,r) for r in expected_reps] for wid in worlds}
        self.require(plan.get('seeds_by_world') == by_world, 'design', 'independent_world_specific_sha_seeds')
        union = [seed for wid in worlds for seed in by_world[wid]]
        self.require(plan.get('seeds') == union and len(set(union)) == len(union), 'design', 'unique_seed_union_not_cartesian')
        self.require(not (set(union) & set(plan.get('excluded_optimization_seeds',[]))), 'design', 'no_declared_old_seeds')
        variants = plan['variants']
        if dev:
            expected_variants = set(ARMS); candidate = 'selected_after_development'
        else:
            receipt = plan['selection_receipt'];candidate = receipt.get('selected_variant')
            self.require(receipt.get('status') == 'selected' and candidate in CANDIDATES, 'design', 'selected_registered_candidate')
            expected_variants = set(heldout_arms(candidate))
        self.require(set(variants) == expected_variants, 'design', 'exact_planned_arms')
        common = dict(initial_n=12,initialization='coverage_maximin',batch_size=10,rounds=4,
                      domain='free',noise='moderate',tau_pp=.5,chunk_size=32,settings={})
        for arm, spec in variants.items():
            self.require(tuple(spec.get(k) for k in ('model','policy','mc_samples','fit_steps','fit_method','polish_evals')) == ARMS.get(arm), arm, 'frozen_model_policy_mc')
            self.require(spec.get('variant') == arm and all(spec.get(k)==v for k,v in common.items()), arm, 'fixed_experimental_budget')
        expected_grid={(wid,r,arm) for wid in worlds for r in expected_reps for arm in expected_variants}
        grid=[(j['world_id'],j['replicate'],j['spec']['variant']) for j in plan['runs']]
        self.require(len(grid)==len(set(grid)) and set(grid)==expected_grid and len(grid)==(168 if dev else 96*len(expected_variants)), 'design', 'complete_world_repeat_arm_matrix')
        for job in plan['runs']:
            spec=job['spec'];wid=job['world_id'];rep=job['replicate'];arm=spec['variant']
            self.require(spec.get('seed')==seed_for(split,wid,rep), job['run_id'], 'matched_pair_seed')
            self.require(all(spec.get(k)==v for k,v in variants[arm].items() if k!='seed'), job['run_id'], 'job_matches_frozen_arm')
            self.require(job.get('timeout_seconds')==600, job['run_id'], 'run_timeout')
        self.require(plan.get('primary')==dict(metric='hvr',round=4,candidate=candidate,baseline=BASELINE), 'design', 'prespecified_primary')
        self.require(plan.get('key_confirmatory')==dict(metric='hvr',round=4,candidate=candidate,baseline='matched_after_development' if dev else own_controls(candidate)[1]), 'design', 'prespecified_training_control_contrast')
        self.require(plan.get('stage_max_seconds')==(5400 if dev else 10800) and plan.get('max_workers')==6 and
                     plan.get('hard_timeout_seconds')==600, 'design', 'fixed_resource_caps')
        self.require(plan.get('shared_optimizer')=='v11opt.strategy.propose_batch', 'design', 'shared_optimizer')
        if not dev:
            dp,_=read_json(checked_path(self.root,plan['development_plan_file']))
            self.require(not(set(worlds)&set(dp['world_ids'])) and not(set(union)&set(dp['seeds'])), 'design', 'development_holdout_disjoint')
            self.require(dp['scientific_source_sha256']==plan['scientific_source_sha256'] and dp.get('analysis_source_sha256')==plan.get('analysis_source_sha256'), 'design', 'science_and_analysis_frozen_across_selection')
            for arm,spec in variants.items():
                self.require({k:v for k,v in spec.items() if k!='seed'}=={k:v for k,v in dp['variants'][arm].items() if k!='seed'}, arm, 'unchanged_selected_spec')
        self.design=dict(split=split,worlds=len(worlds),families=4,worlds_per_family=per_family,replicates_per_world=repeats,
                         variants=len(variants),expected_runs=len(grid),statistical_unit='independent parameter world',
                         primary_interval='four-family stratified world-mean Welch t interval on 24 heldout worlds' if not dev else 'development selection only; no confirmatory interval')

    def persistence_checks(self, record, raw, run_path):
        rid = record['run_id']
        checkpoints = record.get('round_checkpoints', [])
        metrics = record.get('metrics', [])
        proposals=[e for e in record.get('events',[]) if e.get('kind')=='propose' and e.get('round',0)>1]
        forecasts=record.get('forecast_checkpoints',[])
        self.require(len(forecasts)==len(proposals),rid,'one_immutable_forecast_per_adaptive_proposal')
        for event,item in zip(proposals,forecasts):
            path=checked_path(run_path.parent,item['path']);proof,proof_raw=read_json(path)
            self.require(hashlib.sha256(proof_raw).hexdigest()==item.get('sha256') and item.get('round')==event['round'],rid,'forecast_proof_exact_hash')
            self.require(proof.get('schema')=='curve-v11-forecast-proof-v1' and proof.get('current_round')==event['round'],rid,'forecast_proof_schema')
            for key in ('run_id','config','seed','world_id','manifest_sha256','world_sha256','observation_table_sha256','initial_indices'):
                self.require(proof.get(key)==record.get(key),rid,'forecast_proof_metadata',key)
            previous=next((x['sha256'] for x in checkpoints if x['round']==event['round']-1),None)
            prior=event['observed_indices'];diagnostics=event['diagnostics']
            self.require(previous is not None and proof.get('previous_checkpoint_sha256')==previous,rid,'forecast_links_prior_revealed_checkpoint')
            self.require(proof.get('observed_indices')==prior and proof.get('proposed_indices')==event['indices'] and proof.get('selected_positions')==diagnostics['acquisition']['selected_positions'],rid,'forecast_indices_exact_alignment')
            self.require(proof.get('observations_hash_before')==digest([record['observations_table'][i] for i in prior]),rid,'forecast_labels_prior_only_hash')
            self.require(event.get('forecast_checkpoint')==item and proof.get('forecast')==diagnostics.get('forecast') and proof.get('model_diagnostics')==diagnostics.get('model'),rid,'forecast_event_identity')
            self.require(not(set(proof)&{'truth','yields','latent_yields','observations_table'}),rid,'forecast_proof_contains_no_new_labels')
            self.forecast_checks(proof['forecast'],event,record['config'],rid)
            reveal=next((e for e in record['events'] if e.get('kind')=='reveal' and e.get('round')==event['round']),None)
            if reveal is not None:
                expected=independent_calibration(proof['forecast'],reveal['yields'],reveal['latent_yields'],reveal['indices'])
                self.require(close(reveal.get('forward_calibration'),expected),rid,'independent_forward_calibration')
                metric=next((m for m in metrics if m.get('round')==event['round']),None)
                if metric is not None:
                    for key,value in expected.items():
                        if key not in {'latent_rmse_pp','latent_coverage95','observation_coverage95','observation_joint_nlpd_per_point','latent_width95_pp','observation_width95_pp'}:continue
                        self.require(close(metric.get('forecast_'+key),value),rid,'forward_metric_identity',key)
            self.proofs['forecast']+=1
        self.require(len(checkpoints) == len(metrics), rid, 'one_proof_per_complete_round')
        previous = None
        for j, item in enumerate(checkpoints, 1):
            self.deadline()
            path = checked_path(run_path.parent, item['path'])
            proof, proof_raw = read_json(path)
            sha = hashlib.sha256(proof_raw).hexdigest()
            self.require(item.get('round') == j and sha == item.get('sha256'), rid, 'round_proof_file_hash')
            self.require(proof.get('schema') == 'curve-v11-round-proof-v1' and proof.get('phase') == 'revealed', rid, 'round_proof_schema')
            self.require(proof.get('previous_checkpoint_sha256') == previous, rid, 'round_proof_hash_chain')
            for k in ('run_id', 'config', 'seed', 'world_id', 'manifest_sha256', 'world_sha256', 'observation_table_sha256', 'initial_indices'):
                self.require(proof.get(k) == record.get(k), rid, 'round_proof_metadata', k)
            self.require(proof.get('current_round') == j and proof.get('metrics') == metrics[:j] and
                         proof.get('events') == record['events'][:2*j], rid, 'round_proof_prefix_identity')
            self.require(proof.get('selected_indices') == record['events'][2*j-1]['observed_indices'], rid, 'round_proof_selected_identity')
            self.require(proof.get('forecast_checkpoints',[])==[x for x in forecasts if x['round']<=j],rid,'revealed_round_embeds_prior_forecasts')
            previous = sha
            self.proofs['round'] += 1
        self.require(record.get('last_checkpoint_sha256') == previous, rid, 'final_round_proof_identity')
        terminal_path = run_path.with_name(run_path.stem + '.terminal.json')
        if record.get('status') != 'running':
            terminal, _ = read_json(terminal_path)
            self.require(terminal.get('schema') == 'curve-v11-terminal-proof-v1', rid, 'terminal_proof_schema')
            self.require(terminal.get('record_file') == run_path.name and terminal.get('record_bytes') == len(raw) and
                         terminal.get('record_sha256') == hashlib.sha256(raw).hexdigest(), rid, 'terminal_raw_byte_proof')
            for k in ('run_id', 'config', 'world_id', 'manifest_sha256', 'status', 'phase', 'finished_utc',
                      'elapsed_seconds', 'selected_indices', 'last_checkpoint_sha256', 'error'):
                self.require(terminal.get(k) == record.get(k), rid, 'terminal_metadata_identity', k)
            self.require(terminal.get('rounds_completed') == len(metrics) and terminal.get('events_count') == len(record['events']) and
                         terminal.get('final_metric') == (metrics[-1] if metrics else None), rid, 'terminal_final_metric_identity')
            self.proofs['terminal'] += 1

    def audit_run(self, record, job, world, manifest_hash):
        super().audit_run(record, job, world, manifest_hash)
        rid, spec = job['run_id'], job['spec']
        self.variant_records[spec['variant']] += 1
        self.require(record.get('runner_version') == 'v11-training-strategy', rid, 'v11_runner_identity')
        initial = record.get('initial_indices', [])
        if initial:
            self.require(Counter(record['conditions'][i]['electrode'] for i in initial) == Counter({e: 3 for e in ELECTRODES}),
                         rid, 'initial_three_per_electrode')
        for event in record.get('events', []):
            if event['kind'] != 'propose' or event['round'] == 1:
                continue
            diag = event['diagnostics']['acquisition']
            model = event['diagnostics']['model']
            if spec['model'] == 'random':
                self.require(diag.get('policy') == 'random' and not model.get('loss_history') and not model.get('fit_steps_requested', 0), rid, 'random_has_no_gp_fit')
                continue
            self.require(diag.get('policy') == spec['policy'] and diag.get('mc_samples') == spec['mc_samples'], rid, 'acquisition_policy_and_samples')
            self.require(model.get('kind') == spec['model'], rid, 'recorded_model_matches_arm')
            if spec['model'] in {'joint_time', 'time_fusion'}:
                self.require(model.get('lengthscale_count') == (10 if spec['model'] == 'joint_time' else 20), rid, 'new_kernel_lengthscale_count')
                self.require(model.get('kernel_scale_layers') == 1, rid, 'one_outer_scale')
            if spec['model'] == 'time_fusion':
                self.require(all(isinstance(model.get(key), (int, float)) and 0 <= model[key] <= 1 for key in ('separable_weight', 'additive_weight')), rid, 'fusion_mixture_weights')
            if spec['model']=='tube_noise':
                rho=model.get('rho');total=model.get('noise_variance_standardized')
                self.require(isinstance(rho,(int,float)) and 0<=rho<=1 and isinstance(total,(int,float)) and total>0,
                             rid,'finite_learned_tube_noise_parameters')
                if isinstance(rho,(int,float)) and isinstance(total,(int,float)):
                    self.require(close(model.get('tube_noise_variance_standardized'),total*rho) and
                                 close(model.get('point_noise_variance_standardized'),total*(1-rho)),rid,'noise_variance_decomposition')
                self.require(diag.get('training_noise_covariance')=='full_training_covariance',rid,'acquisition_uses_full_correlated_training_noise')
                self.require(model.get('posterior_target')=='latent chemical signal, excluding tube measurement bias',rid,'latent_target_excludes_measurement_bias')
            if spec['policy']=='curve_rb':
                self.require(diag.get('estimator')=='coordinate_averaged_rao_blackwell' and diag.get('rb_coordinate_count')==5 and
                             diag.get('objective_smoothing') is False,rid,'rb_estimator_hard_target')
                zeros=sum(step['all_mc_zero_count'] for step in diag['steps'])
                self.require(diag.get('all_mc_zero_count')==zeros and diag.get('raw_hard_mc_zero_count')==zeros,rid,'rb_raw_hard_zero_aggregation')
            self.fit_checks(model, spec, rid)
            if spec['policy'] == 'curve_log_softplus':
                self.require(diag.get('tau_pp') == spec['tau_pp'] and close(diag.get('tau_normalized'), spec['tau_pp']/100) and
                             close(diag.get('pointwise_hv_smoothing_error_bound'), .9*spec['tau_pp']/100*math.log(2)), rid, 'smoothing_temperature_and_bias_bound')
                nzero = sum(s['all_mc_zero_count'] for s in diag['steps'])
                self.require(diag.get('all_mc_zero_count') == nzero and diag.get('raw_hard_mc_zero_count') == nzero and
                             close(diag.get('all_mc_zero_fraction'), nzero/max(1, diag['scored_candidates'])) and
                             close(diag.get('raw_hard_mc_zero_fraction'), diag.get('all_mc_zero_fraction')), rid, 'raw_hard_zero_aggregation')
                for step in diag['steps']:
                    self.require(step.get('raw_hard_mc_zero_count') == step['all_mc_zero_count'] and
                                 step.get('raw_hard_all_candidates_zero') == (step['all_mc_zero_count'] == step['eligible_candidates']), rid, 'hard_zero_separate_from_smooth_score')
                    self.require(math.isfinite(step['log_acquisition']) and math.isfinite(step['min_log_acquisition']) and
                                 close(step['log_score_spread'], step['log_acquisition']-step['min_log_acquisition']) and
                                 step['log_score_spread'] >= 0 and 1 <= step['exact_max_score_ties'] <= step['max_score_ties'] <= step['eligible_candidates'],
                                 rid, 'finite_smooth_score_diagnostics')
        # Independently check apparent-winner evaluation in addition to latent
        # discovered-set metrics checked by the inherited rectangle evaluator.
        truth, observed = record.get('truth'), record.get('observations_table')
        if truth and observed:
            for metric, reveal in zip(record.get('metrics', []), [e for e in record.get('events', []) if e['kind'] == 'reveal']):
                indices = reveal['observed_indices']
                _, _, i, t = max(((observed[i][t], -p*5-t, i, t) for p, i in enumerate(indices) for t in range(5)), key=lambda x: (x[0], x[1]))
                expected = {'observed_argmax_recipe_id': record['conditions'][i]['recipe_id'], 'observed_argmax_time_min': TIMES[t],
                            'observed_argmax_latent_yield': truth[i][t], 'identified_yield_gap': max(max(row) for row in truth)-truth[i][t]}
                self.require(close(metric, expected), rid, 'independent_observed_argmax_evaluation')

    def run(self):
        plan, timed_out = None, False
        try:
            plan, _ = read_json(self.root / 'frozen_plan.json')
            self.require(digest({k: v for k, v in plan.items() if k != 'manifest_sha256'}) == plan.get('manifest_sha256'), 'manifest', 'canonical_manifest_hash')
            jobs = plan['runs']
            if not isinstance(jobs, list) or len(jobs) > 10000:
                raise ValueError('At most 10000 planned records are permitted')
            ids = [j['run_id'] for j in jobs]
            self.require(len(ids) == len(set(ids)), 'manifest', 'unique_planned_ids')
            self.source_checks(plan)
            self.design_checks(plan)
            worlds = {}
            for wid in plan['world_ids']:
                self.deadline()
                world, raw = read_json(checked_path(self.root/'worlds', wid+'.json'))
                self.require(hashlib.sha256(raw).hexdigest() == plan['worlds_sha256'][wid], wid, 'world_file_hash')
                self.require(world.get('world_id') == wid and world.get('schema') == 'synthetic-curve-world-v1', wid, 'world_identity')
                metadata = plan['world_metadata'][wid]
                self.require(world.get('family') == metadata['family'] and world.get('world_seed') == metadata['world_seed'], wid, 'world_parameter_identity')
                self.require(world.get('times') == TIMES and table_valid(world.get('truth')), wid, 'world_table')
                self.require(len(world.get('conditions', [])) == 2160 and len({r['recipe_id'] for r in world['conditions']}) == 2160, wid, 'world_conditions_unique')
                self.require(world.get('provenance', {}).get('measured_chemistry') is False, wid, 'explicit_synthetic_provenance')
                worlds[wid] = world
            present = {p.stem for p in (self.root/'runs').glob('*.json') if not p.name.endswith('.terminal.json')}
            self.unexpected = sorted(present-set(ids))
            self.require(not self.unexpected, 'records', 'no_unplanned_records', self.unexpected)
            for job in jobs:
                self.deadline()
                path = checked_path(self.root/'runs', job['run_id']+'.json')
                if not path.exists():
                    self.missing.append(job['run_id'])
                    self.statuses['missing'] += 1
                    continue
                try:
                    record, raw = read_json(path)
                    self.require(record.get('status') != 'completed_recovered', job['run_id'], 'no_undeclared_recovery')
                    self.audit_run(record, job, worlds[job['world_id']], plan['manifest_sha256'])
                    self.persistence_checks(record, raw, path)
                    outcome_path = checked_path(self.root/'outcomes', job['run_id']+'.json')
                    outcome, _ = read_json(outcome_path)
                    self.require(outcome.get('run_id') == job['run_id'] and outcome.get('manifest_sha256') == plan['manifest_sha256'],
                                 job['run_id'], 'outer_outcome_identity')
                    if record.get('status') == 'completed' or outcome.get('status') == 'completed':
                        self.require(outcome.get('status') == record.get('status'), job['run_id'], 'completed_outer_and_raw_state_agree')
                    if record.get('status') == 'completed':
                        self.require(outcome.get('exit_code') == 0, job['run_id'], 'completed_process_exit_zero')
                except TimeoutError:
                    raise
                except Exception as exc:
                    self.require(False, job['run_id'], 'record_read_or_validation_exception', f'{type(exc).__name__}: {exc}')
                self.visited += 1
        except TimeoutError as exc:
            timed_out = True
            self.warnings.append(str(exc))
        except Exception as exc:
            self.require(False, 'audit', 'manifest_or_source_exception', f'{type(exc).__name__}: {exc}')
        input_hashes={}
        try:
            for job in (plan['runs'] if plan else []):
                rid=job['run_id']
                for relative in (f'runs/{rid}.json',f'runs/{rid}.terminal.json',f'outcomes/{rid}.json'):
                    path=checked_path(self.root,relative)
                    if path.exists():input_hashes[relative]=self.file_hash(path)
                record_path=checked_path(self.root,f'runs/{rid}.json')
                if record_path.exists():
                    record,_=read_json(record_path)
                    for item in record.get('round_checkpoints',[])+record.get('forecast_checkpoints',[]):
                        proof_path=checked_path(self.root/'runs',item['path'])
                        input_hashes[str(proof_path.relative_to(self.root))]=self.file_hash(proof_path)
            if plan:input_hashes['frozen_plan.json']=self.file_hash(self.root/'frozen_plan.json')
        except TimeoutError as exc:
            timed_out=True;self.warnings.append(str(exc))
        initial_sets=defaultdict(list)
        for (wid,seed,method,count),indices in self.initials.items():initial_sets[wid].append(tuple(sorted(indices)))
        realized=dict(by_world={wid:dict(observed_pairs=len(rows),unique_initial_sets=len(set(rows))) for wid,rows in sorted(initial_sets.items())},
                      overall_observed_pairs=sum(len(x) for x in initial_sets.values()),
                      overall_unique_sets=len({row for rows in initial_sets.values() for row in rows}),
                      definition='sorted recipe indices; each world/seed counted once; no filtering or redraw')
        n = len(plan['runs']) if plan else None
        complete = n is not None and self.statuses['completed'] == n and not self.missing and not self.unfinished and not timed_out
        code = 1 if self.error_count else 0 if complete else 2
        return {'schema': 'v11-readonly-audit-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'result': 'pass' if code == 0 else 'integrity_errors' if code == 1 else 'incomplete', 'exit_code': code,
                'manifest_sha256': plan.get('manifest_sha256') if plan else None, 'planned_records': n, 'visited_records': self.visited,
                'status_counts': dict(self.statuses), 'variant_record_counts': dict(self.variant_records), 'proof_counts': dict(self.proofs),
                'complete_campaign': complete, 'error_count': self.error_count, 'errors': self.errors, 'errors_truncated': self.error_count > len(self.errors),
                'missing_records': self.missing, 'unfinished_records': self.unfinished, 'unexpected_records': self.unexpected,
                'check_counts': dict(self.checks), 'warnings': self.warnings, 'design': self.design,
                'input_file_sha256':input_hashes,'realized_initial_sets':realized,
                'analysis_source_sha256':plan.get('analysis_source_sha256',{}) if plan else {},
                'paired_initial_groups': len(self.initials), 'paired_noise_groups': len(self.noise_hashes),
                'execution': {'elapsed_seconds': time.monotonic()-self.started, 'maximum_seconds': self.seconds, 'deadline_exceeded': timed_out,
                              'benchmark_runs': 0, 'model_fits': 0, 'noise_regeneration': False, 'simulation': False, 'evidence_modified': False},
                'limitations': ['Source inspection checks specific call boundaries, not a formal whole-program oracle-isolation proof.',
                                'Noise values are hashed and paired, not regenerated.', 'Stored metrics are checked independently of model predictions.',
                                'This audit is not a Windows platform test or a generalization guarantee.']}



def selection_summary(plan, rows):
    """Prespecified pure development gate. Every planned row, including failures, counts."""
    if plan.get('split') != 'development' or set(plan['variants']) != set(ARMS):
        raise ValueError('Selection requires the complete seven-arm development registry')
    worlds = plan['world_ids']
    expected = {(j['world_id'], j['spec']['seed'], j['spec']['variant']) for j in plan['runs']}
    keys = [(r['world_id'],r['seed'],r['variant']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Selection rows must represent every planned trajectory once, including failures')
    def summary(arm):
        records = [r for r in rows if r['variant'] == arm]
        complete = [r for r in records if r.get('status') == 'completed']
        valid = (len(records) == 24 and len(complete) == 24 and all(
            r.get('valid') is True and r.get('numerical_failure') is not True and finite(r.get('hvr_r4')) and 0 <= r['hvr_r4'] <= 1 and
            finite(r.get('wall_seconds')) and r['wall_seconds'] >= 0 for r in complete))
        world_values = {wid:[r['hvr_r4'] for r in complete if r['world_id']==wid] for wid in worlds} if valid else {}
        valid = valid and len(worlds) == 8 and all(len(x) == 3 for x in world_values.values())
        return dict(runs_expected=24, runs_completed=len(complete), valid=valid,
            failed_or_invalid_runs=sum(r.get('status')!='completed' or r.get('valid') is not True for r in records),
            numerical_failure_runs=sum(r.get('numerical_failure') is True for r in records),
            mean_world_hvr_r4=statistics.mean(statistics.mean(world_values[w]) for w in worlds) if valid else None,
            p90_run_seconds=p90([r['wall_seconds'] for r in complete]) if valid else None)
    summaries = {arm:summary(arm) for arm in ARMS}
    controls_valid = all(summaries[a]['valid'] for a in CONTROLS)
    candidates = {}
    for arm in CANDIDATES:
        item = dict(summaries[arm]); controls = list(dict.fromkeys((BASELINE, *own_controls(arm))))
        arms = heldout_arms(arm)
        valid = controls_valid and item['valid']
        improved = bool(valid and all(item['mean_world_hvr_r4'] < summaries[c]['mean_world_hvr_r4'] for c in controls))
        projected = 1.5*96*sum(summaries[c]['p90_run_seconds'] for c in arms)/6+1200 if valid else None
        item.update(comparison_control_ids=controls, heldout_arm_ids=arms,
            strict_improvement_gate=improved, projected_heldout_seconds=projected,
            eligible=bool(valid and improved and projected<10800),
            reason=('controls_not_complete_valid' if not controls_valid else
                    'candidate_not_complete_valid' if not item['valid'] else
                    'strict_improvement_gate_failed' if not improved else
                    'resource_gate_failed' if projected>=10800 else 'eligible'))
        candidates[arm] = item
    eligible = [a for a in CANDIDATES if candidates[a]['eligible']]
    winner = min(eligible,key=lambda a:(candidates[a]['mean_world_hvr_r4'],a)) if eligible else None
    tied = sorted(a for a in eligible if candidates[a]['mean_world_hvr_r4']==candidates[winner]['mean_world_hvr_r4']) if winner else []
    return dict(status='selected' if winner else 'no_candidate', selected_variant=winner,
        selected_spec=plan['variants'][winner] if winner else None,
        selection_rule='All five controls and candidate complete valid; candidate strictly improves equal eight-world mean R4 HVR over original ordinary240, own240 and own360; pass resource gate; minimum eligible mean then lexical exact ties.',
        controls_valid=controls_valid, controls={a:summaries[a] for a in CONTROLS}, candidates=candidates,
        baseline_p90_seconds=summaries[BASELINE]['p90_run_seconds'],
        computecontrol_p90_seconds=summaries[COMPUTE_CONTROL]['p90_run_seconds'], tied_minimum_ids=tied,
        resource_gate=dict(formula='1.5 * 96 * sum(p90 of unique heldout arms) / 6 + 1200',
            strict_upper_seconds=10800,quantile='linear interpolation at 0.9*(n-1)',time_source='outer outcome wall_seconds'))


def validate_selection_receipt(receipt):
    if receipt.get('schema') != 'v11-selection-v1':
        raise ValueError('Unexpected selection receipt schema')
    candidates, controls = receipt.get('candidates',{}), receipt.get('controls',{})
    if set(candidates) != set(CANDIDATES) or set(controls) != set(CONTROLS):
        raise ValueError('Selection receipt must include both candidates and all five controls')
    controls_valid = all(controls[a].get('valid') is True for a in CONTROLS)
    if controls_valid != receipt.get('controls_valid'):
        raise ValueError('Controls gate mismatch')
    for item in list(controls.values()) + list(candidates.values()):
        if item.get('valid') and (item.get('runs_expected') != 24 or item.get('runs_completed') != 24 or item.get('numerical_failure_runs') != 0 or
                not finite(item.get('mean_world_hvr_r4')) or not 0 <= item['mean_world_hvr_r4'] <= 1 or
                not finite(item.get('p90_run_seconds')) or item['p90_run_seconds'] < 0):
            raise ValueError('Malformed valid arm summary')
    if not close(receipt.get('baseline_p90_seconds'),controls[BASELINE].get('p90_run_seconds')) or not close(receipt.get('computecontrol_p90_seconds'),controls[COMPUTE_CONTROL].get('p90_run_seconds')):
        raise ValueError('Control p90 summary mismatch')
    summaries = {**controls, **candidates}; eligible = []
    for arm, item in candidates.items():
        comparison = list(dict.fromkeys((BASELINE,*own_controls(arm))))
        arms = heldout_arms(arm); valid = controls_valid and item.get('valid') is True
        improved = bool(valid and all(item['mean_world_hvr_r4'] < controls[c]['mean_world_hvr_r4'] for c in comparison))
        projected = 1.5*96*sum(summaries[c]['p90_run_seconds'] for c in arms)/6+1200 if valid else None
        if item.get('comparison_control_ids') != comparison or item.get('heldout_arm_ids') != arms:
            raise ValueError('Candidate control registry mismatch')
        if not close(item.get('projected_heldout_seconds'),projected):
            raise ValueError('Resource estimate mismatch: '+arm)
        accepted = bool(valid and improved and projected < 10800)
        if item.get('strict_improvement_gate') != improved or item.get('eligible') != accepted:
            raise ValueError('Eligibility mismatch: '+arm)
        if accepted: eligible.append(arm)
    winner = min(eligible,key=lambda a:(candidates[a]['mean_world_hvr_r4'],a)) if eligible else None
    tied = sorted(a for a in eligible if candidates[a]['mean_world_hvr_r4']==candidates[winner]['mean_world_hvr_r4']) if winner else []
    if receipt.get('selected_variant') != winner or receipt.get('status') != ('selected' if winner else 'no_candidate') or receipt.get('tied_minimum_ids') != tied:
        raise ValueError('Receipt did not choose the prespecified minimum')
    return True


def select_development(root, audit_path=None, source_root=None, max_seconds=180):
    """Read audited immutable inputs and derive one receipt; never rerun audit/fit."""
    started=time.monotonic()
    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Selection read deadline reached; no retries')
    root=Path(root).resolve();source_root=Path(source_root or Path(__file__).resolve().parents[1]).resolve()
    audit_path=Path(audit_path or root/'final_record_audit.json')
    plan,plan_raw=read_json(root/'frozen_plan.json');audit,audit_raw=read_json(audit_path)
    if digest({k:v for k,v in plan.items() if k!='manifest_sha256'})!=plan.get('manifest_sha256'):
        raise ValueError('Development plan manifest mismatch')
    if audit.get('schema')!='v11-readonly-audit-v1' or audit.get('manifest_sha256')!=plan['manifest_sha256'] or audit.get('error_count')!=0:
        raise ValueError('Need an integrity-clean v11 development record audit')
    if audit.get('execution',{}).get('deadline_exceeded') or audit.get('visited_records',0)+len(audit.get('missing_records',[]))!=len(plan['runs']):
        raise ValueError('The prior audit did not finish checking the planned evidence')
    if audit.get('analysis_source_sha256')!=plan.get('analysis_source_sha256'):
        raise ValueError('Audit analysis source registry differs from the frozen plan')
    for rel,expected in plan.get('analysis_source_sha256',{}).items():
        deadline()
        if hashlib.sha256(checked_path(source_root,rel).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen analysis code changed: '+rel)
    snapshot=audit.get('input_file_sha256',{})
    if not snapshot:raise ValueError('Audit lacks its exact input hash snapshot')
    for rel,expected in snapshot.items():
        deadline()
        if hashlib.sha256(checked_path(root,rel).read_bytes()).hexdigest()!=expected:
            raise ValueError('Audited selection input changed: '+rel)
    rows=[];input_hashes={}
    for job in plan['runs']:
        deadline()
        rid=job['run_id'];rawpath=root/'runs'/(rid+'.json');outerpath=root/'outcomes'/(rid+'.json')
        row=dict(world_id=job['world_id'],seed=job['spec']['seed'],variant=job['spec']['variant'],status='missing',valid=False,hvr_r4=None,wall_seconds=None,numerical_failure=False)
        if rawpath.exists() and outerpath.exists():
            raw,rb=read_json(rawpath);outer,ob=read_json(outerpath)
            for path,content in ((rawpath,rb),(outerpath,ob)):
                rel=str(path.relative_to(root));sha=hashlib.sha256(content).hexdigest()
                if snapshot.get(rel)!=sha:raise ValueError('Selection input was not in prior audit: '+rel)
                input_hashes[rel]=sha
            state=outer.get('status')
            row['status']=state
            metrics=raw.get('metrics',[])
            metric=next((m for m in metrics if m.get('round')==4),None)
            if state=='completed' and raw.get('status')=='completed' and outer.get('exit_code')==0 and metric is not None:
                terminal_path=rawpath.with_name(rawpath.stem+'.terminal.json');terminal,tb=read_json(terminal_path)
                rel=str(terminal_path.relative_to(root));sha=hashlib.sha256(tb).hexdigest()
                if snapshot.get(rel)!=sha or terminal.get('record_sha256')!=hashlib.sha256(rb).hexdigest():
                    raise ValueError('Completed terminal evidence changed: '+rid)
                input_hashes[rel]=sha
                failed=any(e.get('diagnostics',{}).get('model',{}).get('numerical_failure') is not None or e.get('diagnostics',{}).get('model',{}).get('termination_reason')=='numerical_failure_restored_best' for e in raw.get('events',[]) if e.get('kind')=='propose' and e.get('round',0)>1)
                row.update(valid=not failed,numerical_failure=failed,hvr_r4=metric.get('hvr'),wall_seconds=outer.get('wall_seconds'))
        rows.append(row)
    result=selection_summary(plan,rows)
    result.update(schema='v11-selection-v1',created_utc=datetime.now(timezone.utc).isoformat(),
                  development_manifest_sha256=plan['manifest_sha256'],development_plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
                  development_root_relative=str(root.relative_to(source_root)),audit_report_file=str(audit_path.resolve().relative_to(root)),
                  audit_report_sha256=hashlib.sha256(audit_raw).hexdigest(),protocol_sha256=plan['protocol_sha256'],
                  scientific_source_sha256=plan['scientific_source_sha256'],analysis_source_sha256=plan.get('analysis_source_sha256',{}),input_file_sha256=input_hashes,
                  model_fits=0,benchmark_runs=0,noise_generation=False,world_generation=False)
    validate_selection_receipt(result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['audit','select'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--audit-report',type=Path)
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args(argv)
    if args.output.exists():parser.error('Refusing to overwrite an audit report or selection receipt')
    if not math.isfinite(args.max_seconds) or not 1<=args.max_seconds<=1800:parser.error('Invalid --max-seconds')
    if any(args.output.resolve().is_relative_to(args.root.resolve()/d) for d in ('runs','worlds','logs','specs','outcomes','provenance')):
        parser.error('Output must be outside raw evidence directories')
    if args.action=='audit':
        result=V11Audit(args.root,args.source_root,args.max_seconds).run();code=result['exit_code']
    else:
        result=select_development(args.root,args.audit_report,args.source_root,args.max_seconds);code=0 if result['status']=='selected' else 2
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    if args.action=='audit':print(json.dumps({k:result[k] for k in ('result','exit_code','planned_records','visited_records','status_counts','error_count')}))
    else:print(json.dumps({k:result[k] for k in ('status','selected_variant','controls_valid')}))
    return code

if __name__=='__main__':raise SystemExit(main())
