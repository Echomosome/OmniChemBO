"""Bounded, read-only v12 factorial evidence audit. No model imports or runs.

Reuse independently checked rectangle-union metrics and five-dimensional
Gaussian calibration from prior auditors. No v11 candidate selection applies.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from prebench.audit_records import Audit, TIMES, ELECTRODES, checked_path, close, digest, read_json
from v11bench.audit import V11Audit, covariance_valid, independent_calibration, finite

FAMILIES=['fast_plateau','slow_high_yield','transient_degradation','induction_regime']
MODELS=('ordinary','role_mix','signed','joint_time')
ARMS={f'{m}_{suffix}240':(m,p,128,240,'adam',0)
      for m in MODELS for suffix,p in [('curve','curve_nehvi'),('qlognehvi','pareto')]}
ARMS.update({f'{m}_endpoint240':(m,'endpoint',128,240,'adam',0) for m in ('ordinary','role_mix')})
ARMS['random']=('random','curve_nehvi',128,240,'adam',0)
BASELINE='ordinary_curve240'
NAMESPACE='v12-20261005'


def seed_for(split,wid,replicate):
    raw='\0'.join((NAMESPACE,split,wid,str(replicate))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')%(2**31)


class V12Audit(V11Audit):
    def forecast_checks(self,forecast,event,spec,rid):
        # Every v12 GP has independent observation noise; changing the kernel
        # does not imply the correlated tube likelihood tested in v11.
        self.require(spec.get('model') in MODELS,rid,'registered_forecast_gp')
        super().forecast_checks(forecast,event,dict(spec,model='ordinary'),rid)

    def source_checks(self,plan):
        for category in ('scientific','analysis'):
            registry=plan.get(category+'_source_sha256',{})
            self.require(bool(registry),'source','nonempty_'+category+'_registry')
            for relative,expected in registry.items():
                self.require(self.file_hash(checked_path(self.source_root,relative))==expected,relative,'frozen_'+category+'_source_hash')
        self.require({'v12bench/audit.py','v12bench/report.py'}<=set(plan.get('analysis_source_sha256',{})),'source','analysis_frozen_before_results')
        self.require({'v12opt/strategy.py','v12bench/runner.py','v11opt/strategy.py','v11opt/forecast.py','v11opt/fitting.py','v11bench/calibration.py'}<=set(plan.get('scientific_source_sha256',{})),'source','complete_shared_science_registry')
        self.require(self.file_hash(self.source_root/'docs/V12_PROTOCOL.md')==plan.get('protocol_sha256'),'source','frozen_protocol_hash')
        # Exact historical identity is independently compared with the copied
        # original plan, rather than accepting a new caller-written hash alone.
        old_path=checked_path(self.source_root,plan['original_v11_plan_file'])
        old,raw=read_json(old_path)
        self.require(hashlib.sha256(raw).hexdigest()==plan.get('original_v11_plan_file_sha256'),'source','original_v11_plan_file_hash')
        self.require(digest({k:v for k,v in old.items() if k!='manifest_sha256'})==old.get('manifest_sha256')==plan.get('original_v11_manifest_sha256'),'source','original_v11_manifest_identity')
        for category in ('scientific','analysis'):
            registry=old[category+'_source_sha256']
            self.require(registry==plan.get('original_v11_'+category+'_source_sha256'),'source','original_v11_'+category+'_registry_identity')
            for relative,expected in registry.items():
                self.require(self.file_hash(checked_path(self.source_root,relative))==expected,relative,'original_v11_'+category+'_unchanged')
                self.require(plan[category+'_source_sha256'].get(relative)==expected,relative,'old_'+category+'_included_in_v12_freeze')
        runner=ast.parse((self.source_root/'v12bench/runner.py').read_text(encoding='utf-8'))
        assignments=[n for n in ast.walk(runner) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='train_y' for x in n.targets)]
        self.require(len(assignments)==1,'source','single_training_target_assignment')
        if len(assignments)==1:
            self.require(ast.unparse(assignments[0].value)=='observed_table[selected].reshape(-1).copy()','source','training_targets_selected_noisy_only')
        calls=[n for n in ast.walk(runner) if isinstance(n,ast.Call)]
        forecasts=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_forecast_checkpoint']
        reveals=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='dict' and any(k.arg=='kind' and isinstance(k.value,ast.Constant) and k.value.value=='reveal' for k in n.keywords)]
        self.require(len(forecasts)==1 and len(reveals)==1 and forecasts[0].lineno<reveals[0].lineno,'source','forecast_persist_call_precedes_reveal')
        proposals=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='propose_batch']
        self.require(len(proposals)==1,'source','single_shared_optimizer_boundary')
        if len(proposals)==1:
            kw={k.arg:k.value for k in proposals[0].keywords}
            expected={'train_X':'all_x[selected].reshape(-1, 7)','train_y':'train_y','tube_ids':'tube_ids','candidate_X':'all_x[remaining]','X_baseline':'all_x[selected].reshape(-1, 7)'}
            for key,value in expected.items():self.require(key in kw and ast.unparse(kw[key])==value,'source','shared_boundary_'+key)
            names={n.id for n in ast.walk(proposals[0]) if isinstance(n,ast.Name)}
            self.require(not(names&{'truth','observed_table','world','record'}),'source','adapter_receives_no_oracle_tables')
        imports={(n.module,a.name) for n in ast.walk(runner) if isinstance(n,ast.ImportFrom) for a in n.names}
        self.require(('v12opt.strategy','propose_batch') in imports,'source','shared_strategy_import')
        adapter=ast.parse((self.source_root/'v12opt/strategy.py').read_text(encoding='utf-8'))
        funcs=[n for n in adapter.body if isinstance(n,ast.FunctionDef) and n.name=='propose_batch']
        self.require(len(funcs)==1,'source','adapter_definition_unique')
        if funcs:
            args={x.arg for x in funcs[0].args.args+funcs[0].args.kwonlyargs}
            self.require(not(args&{'truth','observed_table','world','record','goal'}),'source','adapter_signature_no_oracle')
        imports={(n.module,a.name) for n in ast.walk(adapter) if isinstance(n,ast.ImportFrom) for a in n.names}
        self.require(('v11opt.strategy','propose_batch') in imports,'source','frozen_v11_delegation_present')
        if plan.get('split')=='heldout':
            gate,graw=read_json(checked_path(self.root,plan['gate_receipt_file']))
            development,draw=read_json(checked_path(self.root,plan['development_plan_file']))
            self.require(hashlib.sha256(graw).hexdigest()==plan.get('gate_receipt_sha256') and gate==plan.get('gate_receipt'),'source','gate_exact_identity')
            self.require(gate.get('schema')=='v12-development-gate-v1' and gate.get('status')=='proceed','source','resource_gate_proceeded')
            self.require(hashlib.sha256(draw).hexdigest()==plan.get('development_plan_file_sha256'),'source','development_plan_exact_copy')
            self.require(digest({k:v for k,v in development.items() if k!='manifest_sha256'})==development.get('manifest_sha256')==plan.get('development_manifest_sha256')==gate.get('development_manifest_sha256'),'source','development_gate_manifest_link')
            rows=gate.get('timing_rows',[])
            expected_ids={j['run_id']:j['spec']['variant'] for j in development['runs']}
            self.require(len(rows)==44 and len({r.get('run_id') for r in rows})==44 and {r.get('run_id') for r in rows}==set(expected_ids),'source','gate_complete_development_timing_matrix')
            timings={a:[] for a in ARMS}
            dev_root=checked_path(self.source_root,gate['development_root_relative'])
            for row in rows:
                rid=row['run_id'];arm=expected_ids.get(rid)
                self.require(arm==row.get('variant') and row.get('status')=='completed' and row.get('valid') is True and finite(row.get('wall_seconds')) and row['wall_seconds']>=0,rid,'gate_valid_runtime_row')
                if arm in timings:timings[arm].append(row['wall_seconds'])
                outcome,_=read_json(checked_path(dev_root,'outcomes/'+rid+'.json'))
                self.require(row.get('wall_seconds')==outcome.get('wall_seconds') and row.get('status')==outcome.get('status'),rid,'gate_runtime_from_original_outcome')
            maxima={a:max(v) if v else None for a,v in timings.items()}
            self.require(all(len(v)==4 for v in timings.values()) and close(gate.get('arm_max_seconds'),maxima),'source','gate_maximum_of_four_world_times')
            estimate=1.5*48*sum(maxima.values())/6+600
            self.require(estimate<14400 and close(gate.get('resource_estimate_seconds'),estimate) and gate.get('performance_selection') is False and gate.get('performance_values_read') is False and gate.get('selected_variants')==list(ARMS),'source','gate_runtime_only_no_arm_pruning')
            for relative,expected in gate['input_file_sha256'].items():
                self.require(self.file_hash(checked_path(dev_root,relative))==expected,relative,'gate_development_input_unchanged')
            self.require(self.file_hash(checked_path(dev_root,gate['audit_report_file']))==gate.get('audit_report_sha256'),'source','gate_prior_audit_identity')

    def design_checks(self,plan):
        self.current_plan=plan;split=plan.get('split');dev=split=='development'
        self.require(plan.get('schema')=='v12-paired-campaign-v1' and split in {'development','heldout'},'design','v12_split_schema')
        per_family,repeats,base=(1,1,611001) if dev else (4,3,711001)
        expected={f'{f}_w{base+1000*i+j}':(f,base+1000*i+j) for i,f in enumerate(FAMILIES) for j in range(per_family)}
        worlds=plan['world_ids'];metadata=plan['world_metadata']
        self.require(len(worlds)==4*per_family and set(worlds)==set(expected) and set(metadata)==set(expected),'design','exact_new_worlds')
        for wid,(family,seed) in expected.items():
            self.require(metadata.get(wid,{}).get('family')==family and metadata.get(wid,{}).get('world_seed')==seed and metadata.get(wid,{}).get('split')==split,wid,'world_metadata_matches_split')
        reps=list(range(1,repeats+1));by_world={w:[seed_for(split,w,r) for r in reps] for w in worlds};seeds=[s for w in worlds for s in by_world[w]]
        self.require(plan.get('replicates')==reps and plan.get('seed_namespace')==NAMESPACE,'design','frozen_namespace_repeats')
        self.require(plan.get('seeds_by_world')==by_world and plan.get('seeds')==seeds and len(seeds)==len(set(seeds)),'design','paired_world_specific_sha_seeds')
        self.require(not(set(seeds)&set(plan.get('excluded_optimization_seeds',[]))),'design','no_declared_old_seeds')
        variants=plan['variants'];self.require(set(variants)==set(ARMS),'design','all_eleven_arms_no_performance_selection')
        common=dict(initial_n=12,initialization='coverage_maximin',batch_size=10,rounds=4,domain='free',noise='moderate',tau_pp=.5,chunk_size=32,settings={})
        for arm,spec in variants.items():
            self.require(tuple(spec.get(k) for k in ('model','policy','mc_samples','fit_steps','fit_method','polish_evals'))==ARMS.get(arm),arm,'matched_model_policy_training_mc')
            self.require(spec.get('variant')==arm and all(spec.get(k)==v for k,v in common.items()),arm,'fixed_experimental_budget')
        grid=[(j['world_id'],j['replicate'],j['spec']['variant']) for j in plan['runs']]
        target={(w,r,a) for w in worlds for r in reps for a in ARMS}
        self.require(len(grid)==len(set(grid)) and set(grid)==target and len(grid)==(44 if dev else 528),'design','complete_world_repeat_arm_matrix')
        for job in plan['runs']:
            spec=job['spec'];wid=job['world_id'];rep=job['replicate'];arm=spec['variant']
            self.require(spec.get('seed')==seed_for(split,wid,rep),job['run_id'],'matched_pair_seed')
            self.require(all(spec.get(k)==v for k,v in variants[arm].items() if k!='seed'),job['run_id'],'job_matches_frozen_arm')
            self.require(job.get('timeout_seconds')==1200,job['run_id'],'run_timeout')
        self.require(plan.get('shared_optimizer')=='v12opt.strategy.propose_batch','design','shared_optimizer')
        self.require(plan.get('max_workers')==6 and plan.get('hard_timeout_seconds')==1200 and plan.get('stage_max_seconds')==(5400 if dev else 14400),'design','fixed_worker_and_run_caps')
        core=[a for a in ARMS if ARMS[a][0]!='random' and ARMS[a][1]!='endpoint']
        expected_primary=dict(metric='hvr',round=4,baseline=BASELINE,variants=[a for a in core if a!=BASELINE],multiplicity='Holm seven two-sided tests',alpha=.05,superiority='adjusted_p<0.05 and negative mean difference')
        self.require(plan.get('primary')==expected_primary,'design','frozen_seven_primary_contrasts')
        self.require(plan.get('core_variants')==core and plan.get('diagnostic_variants')==[a for a in ARMS if a not in core],'design','endpoint_random_are_diagnostic_controls')
        if not dev:
            dp,_=read_json(checked_path(self.root,plan['development_plan_file']))
            self.require(not(set(worlds)&set(dp['world_ids'])) and not(set(seeds)&set(dp['seeds'])),'design','development_heldout_disjoint')
            self.require(dp['scientific_source_sha256']==plan['scientific_source_sha256'] and dp.get('analysis_source_sha256')==plan.get('analysis_source_sha256'),'design','science_analysis_frozen_across_gate')
            for arm,spec in variants.items():self.require({k:v for k,v in spec.items() if k!='seed'}=={k:v for k,v in dp['variants'][arm].items() if k!='seed'},arm,'all_arms_unchanged_after_development')
        self.design=dict(split=split,worlds=len(worlds),families=4,worlds_per_family=per_family,replicates_per_world=repeats,variants=len(variants),expected_runs=len(grid),statistical_unit='independent parameter world',selection='none; all eleven frozen arms retained')

    def audit_run(self,record,job,world,manifest_hash):
        Audit.audit_run(self,record,job,world,manifest_hash)
        rid,spec=job['run_id'],job['spec'];self.variant_records[spec['variant']]+=1
        self.require(record.get('runner_version')=='v12-factorial-strategy' and record.get('schema')=='curve-run-v12',rid,'v12_runner_identity')
        initial=record.get('initial_indices',[])
        if initial:self.require(Counter(record['conditions'][i]['electrode'] for i in initial)==Counter({e:3 for e in ELECTRODES}),rid,'initial_three_per_electrode')
        for event in record.get('events',[]):
            if event.get('kind')!='propose' or event.get('round')==1:continue
            diag=event['diagnostics']['acquisition'];model=event['diagnostics']['model']
            if spec['model']=='random':
                self.require(diag.get('policy')=='random' and not model.get('loss_history') and not model.get('fit_steps_requested',0),rid,'random_has_no_gp_fit')
                self.require(event['diagnostics'].get('forecast') is None and event.get('forecast_checkpoint') is None,rid,'random_no_fabricated_forecast')
                continue
            self.require(diag.get('policy')==spec['policy'] and diag.get('mc_samples')==128,rid,'acquisition_policy_and_samples')
            self.require(model.get('kind')==spec['model'],rid,'recorded_model_matches_arm')
            self.fit_checks(model,spec,rid)
            self.require(model.get('numerical_failure') is None,rid,'no_silent_numerical_fallback')
            if spec['model']=='joint_time':self.require(model.get('lengthscale_count')==10 and model.get('kernel_scale_layers')==1,rid,'joint_time_kernel_dimensions')
            for step in diag.get('steps',[]):self.require(finite(step.get('log_acquisition')) and 1<=step.get('max_score_ties',0)<=step.get('eligible_candidates',0),rid,'finite_acquisition_scores')
        truth,observed=record.get('truth'),record.get('observations_table')
        if truth and observed:
            for metric,reveal in zip(record.get('metrics',[]),[e for e in record.get('events',[]) if e.get('kind')=='reveal']):
                indices=reveal['observed_indices']
                _,_,i,t=max(((observed[i][t],-p*5-t,i,t) for p,i in enumerate(indices) for t in range(5)),key=lambda x:(x[0],x[1]))
                expected={'observed_argmax_recipe_id':record['conditions'][i]['recipe_id'],'observed_argmax_time_min':TIMES[t],'observed_argmax_latent_yield':truth[i][t],'identified_yield_gap':max(max(row) for row in truth)-truth[i][t]}
                self.require(close(metric,expected),rid,'independent_observed_argmax_evaluation')

    def persistence_checks(self, record, raw, run_path):
        rid = record['run_id']
        checkpoints = record.get('round_checkpoints', [])
        metrics = record.get('metrics', [])
        proposals=[e for e in record.get('events',[]) if e.get('kind')=='propose' and e.get('round',0)>1 and record['config']['model']!='random']
        forecasts=record.get('forecast_checkpoints',[])
        self.require(len(forecasts)==len(proposals),rid,'one_immutable_forecast_per_adaptive_proposal')
        for event,item in zip(proposals,forecasts):
            path=checked_path(run_path.parent,item['path']);proof,proof_raw=read_json(path)
            self.require(hashlib.sha256(proof_raw).hexdigest()==item.get('sha256') and item.get('round')==event['round'],rid,'forecast_proof_exact_hash')
            self.require(proof.get('schema')=='curve-v12-forecast-proof-v1' and proof.get('current_round')==event['round'],rid,'forecast_proof_schema')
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
            self.require(proof.get('schema') == 'curve-v12-round-proof-v1' and proof.get('phase') == 'revealed', rid, 'round_proof_schema')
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
            self.require(terminal.get('schema') == 'curve-v12-terminal-proof-v1', rid, 'terminal_proof_schema')
            self.require(terminal.get('record_file') == run_path.name and terminal.get('record_bytes') == len(raw) and
                         terminal.get('record_sha256') == hashlib.sha256(raw).hexdigest(), rid, 'terminal_raw_byte_proof')
            for k in ('run_id', 'config', 'world_id', 'manifest_sha256', 'status', 'phase', 'finished_utc',
                      'elapsed_seconds', 'selected_indices', 'last_checkpoint_sha256', 'error'):
                self.require(terminal.get(k) == record.get(k), rid, 'terminal_metadata_identity', k)
            self.require(terminal.get('rounds_completed') == len(metrics) and terminal.get('events_count') == len(record['events']) and
                         terminal.get('final_metric') == (metrics[-1] if metrics else None), rid, 'terminal_final_metric_identity')
            self.proofs['terminal'] += 1

    def run(self):
        result=super().run()
        result['schema']='v12-readonly-audit-v1'
        result['limitations'].append('Development is a correctness/runtime gate; this audit does not select a performance winner.')
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['audit'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args(argv)
    if args.output.exists():parser.error('Refusing to overwrite an existing audit report')
    if not math.isfinite(args.max_seconds) or not 1<=args.max_seconds<=180:parser.error('Single audit deadline must be 1..180 seconds')
    if any(args.output.resolve().is_relative_to(args.root.resolve()/d) for d in ('runs','worlds','logs','specs','outcomes','provenance')):parser.error('Output must be outside raw evidence directories')
    result=V12Audit(args.root,args.source_root,args.max_seconds).run()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('result','exit_code','planned_records','visited_records','status_counts','error_count')}))
    return result['exit_code']

if __name__=='__main__':raise SystemExit(main())
