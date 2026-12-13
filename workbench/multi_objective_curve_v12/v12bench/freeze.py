"""Freeze the V12 complete GP x acquisition matrix before any performance run.

Metadata builders are pure stdlib. Development gates only technical completeness
and bounded runtime; it never filters, ranks, tunes, or selects by performance.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

FAMILIES = ('fast_plateau', 'slow_high_yield', 'transient_degradation', 'induction_regime')
MODELS = ('ordinary', 'role_mix', 'signed', 'joint_time')
NAMESPACE = 'v12-20261005'
PROTOCOL_FILE = 'docs/V12_PROTOCOL.md'
V11_PLAN_FILE = 'provenance/v11_reference/development/frozen_plan.json'
BASELINE = 'ordinary_curve240'
COMMON = dict(initial_n=12, initialization='coverage_maximin', batch_size=10,
              rounds=4, domain='free', noise='moderate', tau_pp=.5,
              chunk_size=32, settings={})
# model, policy, MC samples, Adam steps, fit method, polish evaluations.
VARIANTS = {}
for _model in MODELS:
    VARIANTS[_model+'_curve240'] = (_model, 'curve_nehvi', 128, 240, 'adam', 0)
    VARIANTS[_model+'_qlognehvi240'] = (_model, 'pareto', 128, 240, 'adam', 0)
CORE_VARIANTS = tuple(VARIANTS)
VARIANTS.update(ordinary_endpoint240=('ordinary', 'endpoint', 128, 240, 'adam', 0),
                role_mix_endpoint240=('role_mix', 'endpoint', 128, 240, 'adam', 0),
                random=('random', 'curve_nehvi', 128, 240, 'adam', 0))
DIAGNOSTIC_VARIANTS = tuple(k for k in VARIANTS if k not in CORE_VARIANTS)
PRIMARY_VARIANTS = tuple(k for k in CORE_VARIANTS if k != BASELINE)
NEW_SOURCES = ('v12opt/__init__.py', 'v12opt/strategy.py', 'v12bench/__init__.py',
               'v12bench/runner.py', 'v12bench/freeze.py', 'v12bench/orchestrate.py', PROTOCOL_FILE)
ANALYSIS_SOURCES = ('v12bench/audit.py', 'v12bench/report.py')
STAGE_SECONDS = {'development': 5400, 'heldout': 14400}
REPETITIONS = {'development': 1, 'heldout': 3}
WORLD_COUNTS_PER_FAMILY = {'development': 1, 'heldout': 4}
HARD_TIMEOUT_SECONDS = 1200
SEED_RULE = "int.from_bytes(SHA256(('\\0'.join((namespace,split,world_id,str(replicate)))).encode('utf-8')).digest()[:8], 'big') % 2**31"
RESOURCE_RULE = dict(safety_factor=1.5, heldout_runs_per_arm=48, workers=6,
                     fixed_overhead_seconds=600, strict_upper_seconds=14400,
                     timing_aggregation='maximum of four development world outcome wall_seconds per arm',
                     timing_source='outer orchestrator outcome wall_seconds')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _relative(value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe relative path: '+str(value))
    return path


def _verified_plan(path):
    raw = Path(path).read_bytes(); plan = json.loads(raw)
    if canonical({k:v for k,v in plan.items() if k != 'manifest_sha256'}) != plan.get('manifest_sha256'):
        raise ValueError('Plan manifest content mismatch: '+str(path))
    return plan, raw


def original_sources(source_root):
    """Verify every inherited V11 scientific/analysis byte before adding V12."""
    root = Path(source_root)
    from v11bench.freeze import original_sources as verify_v10
    verify_v10(root)
    old, raw = _verified_plan(root/V11_PLAN_FILE)
    if old.get('schema') != 'v11-paired-campaign-v1' or old.get('split') != 'development':
        raise ValueError('Expected the original completed V11 development freeze')
    for registry in ('scientific_source_sha256', 'analysis_source_sha256'):
        if not old.get(registry): raise ValueError('V11 source registry missing: '+registry)
        for relative, expected in old[registry].items():
            if sha(root/_relative(relative)) != expected:
                raise ValueError('Original frozen V11 source changed: '+relative)
    return old, raw


def world_metadata(split):
    if split not in STAGE_SECONDS: raise ValueError('Unknown split')
    base = 611001 if split == 'development' else 711001
    return {f'{family}_w{base+1000*i+j}':dict(family=family, world_seed=base+1000*i+j, split=split)
            for i,family in enumerate(FAMILIES) for j in range(WORLD_COUNTS_PER_FAMILY[split])}


def seed_for(split, world_id, replicate):
    if split not in REPETITIONS: raise ValueError('Unknown split')
    if not isinstance(world_id,str) or not world_id or '\0' in world_id: raise ValueError('Invalid world ID')
    if isinstance(replicate,bool) or not isinstance(replicate,int) or not 1 <= replicate <= REPETITIONS[split]:
        raise ValueError('Replicate is outside frozen budget')
    raw = '\0'.join((NAMESPACE,split,world_id,str(replicate))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % (2**31)


def previous_optimization_seeds():
    from v11bench.freeze import previous_optimization_seeds as previous, all_seed_registries as older
    result = set(previous())
    result.update(s for mapping in older().values() for values in mapping.values() for s in values)
    return result


def excluded_world_ids():
    from v11bench.freeze import excluded_world_ids as previous, world_metadata as older
    return sorted(set(previous())|set(older('development'))|set(older('heldout')))


def all_seed_registries():
    result = {split:{wid:[seed_for(split,wid,r) for r in range(1,REPETITIONS[split]+1)]
                     for wid in world_metadata(split)} for split in STAGE_SECONDS}
    seeds = [s for mapping in result.values() for values in mapping.values() for s in values]
    if len(set(seeds)) != len(seeds) or set(seeds)&previous_optimization_seeds():
        raise ValueError('Seed collision; redraw is forbidden')
    worlds = [wid for mapping in result.values() for wid in mapping]
    if len(set(worlds)) != len(worlds) or set(worlds)&set(excluded_world_ids()):
        raise ValueError('World collision; relabeling is forbidden')
    return result


def build_design(split):
    """Pure registry construction; all eleven arms are identical in both stages."""
    if split not in STAGE_SECONDS: raise ValueError('Unknown split')
    metadata=world_metadata(split); by_world=all_seed_registries()[split]
    seeds=[s for wid in metadata for s in by_world[wid]]
    templates={}
    for arm,(model,policy,samples,steps,method,polish) in VARIANTS.items():
        templates[arm]=dict(deepcopy(COMMON), variant=arm, model=model, policy=policy,
            mc_samples=samples,fit_steps=steps,fit_method=method,polish_evals=polish,seed=seeds[0])
    jobs=[]
    for wid in metadata:
        for rep,seed in enumerate(by_world[wid],1):
            for arm,template in templates.items():
                jobs.append(dict(run_id=f'{wid}__{arm}__rep{rep:02d}__s{seed}',world_id=wid,
                    replicate=rep,spec=dict(deepcopy(template),seed=seed),
                    comparisons=['technical_resource_only' if split=='development' else 'full_factorial_confirmatory'],
                    timeout_seconds=HARD_TIMEOUT_SECONDS))
    return dict(world_ids=list(metadata),worlds=list(metadata),world_metadata=metadata,seeds=seeds,
                seeds_by_world=by_world,replicates=list(range(1,REPETITIONS[split]+1)),variants=templates,runs=jobs)


def _fixed_metadata(split):
    return dict(protocol_file=PROTOCOL_FILE,seed_namespace=NAMESPACE,
        core_variants=list(CORE_VARIANTS),diagnostic_variants=list(DIAGNOSTIC_VARIANTS),
        baseline=BASELINE,shared_optimizer='v12opt.strategy.propose_batch',max_workers=6,
        hard_timeout_seconds=HARD_TIMEOUT_SECONDS,stage_max_seconds=STAGE_SECONDS[split],
        primary=dict(metric='hvr',round=4,baseline=BASELINE,variants=list(PRIMARY_VARIANTS),
                     multiplicity='Holm seven two-sided tests',alpha=.05,superiority='adjusted_p<0.05 and negative mean difference'),
        development_gate_rule=deepcopy(RESOURCE_RULE),
        excluded_optimization_seeds=sorted(previous_optimization_seeds()),excluded_world_ids=excluded_world_ids())


def validate_plan(plan):
    if not isinstance(plan,dict) or plan.get('schema')!='v12-paired-campaign-v1':
        raise ValueError('Expected actual V12 plan')
    split=plan.get('split')
    for key,value in {**build_design(split),**_fixed_metadata(split)}.items():
        if plan.get(key)!=value: raise ValueError('Frozen V12 metadata differs: '+key)
    if plan.get('manifest_sha256')!=canonical({k:v for k,v in plan.items() if k!='manifest_sha256'}):
        raise ValueError('V12 manifest mismatch')
    if split=='heldout':
        receipt=plan.get('gate_receipt',{}); validate_gate_receipt(receipt)
        if receipt.get('status')!='proceed': raise ValueError('All-arm technical/resource gate did not pass')
        if receipt.get('development_manifest_sha256')!=plan.get('development_manifest_sha256'):
            raise ValueError('Heldout gate manifest mismatch')
    return True


def gate_summary(rows):
    """No objective values accepted: gate is only complete matrix and wall time."""
    if not isinstance(rows,list): raise ValueError('Expected timing row list')
    design=build_design('development')
    by_id={r.get('run_id'):r for r in rows}
    if len(by_id)!=len(rows): raise ValueError('Duplicate timing run ID')
    if set(by_id)!={r['run_id'] for r in design['runs']}: raise ValueError('Timing row registry differs')
    timings={arm:[] for arm in VARIANTS}; invalid=[]
    for job in design['runs']:
        row=by_id[job['run_id']]
        valid=(row.get('variant')==job['spec']['variant'] and row.get('status')=='completed' and row.get('valid') is True
               and isinstance(row.get('wall_seconds'),(int,float)) and not isinstance(row.get('wall_seconds'),bool)
               and math.isfinite(row['wall_seconds']) and row['wall_seconds']>=0)
        if valid: timings[row['variant']].append(float(row['wall_seconds']))
        else: invalid.append(job['run_id'])
    all_complete=not invalid
    maxima={arm:max(values) if len(values)==4 else None for arm,values in timings.items()}
    estimate=(1.5*48*sum(maxima.values())/6+600) if all_complete else None
    within=bool(all_complete and estimate<14400)
    return dict(status='proceed' if within else 'stop',all_arms_complete=all_complete,
        resource_gate_pass=within,invalid_runs=invalid,arm_max_seconds=maxima,
        resource_estimate_seconds=estimate,resource_rule=deepcopy(RESOURCE_RULE),
        reason='complete_matrix_and_runtime_gate_pass' if within else 'incomplete_or_invalid_development' if not all_complete else 'full_matrix_exceeds_runtime_gate',
        performance_selection=False,selected_variants=list(VARIANTS) if within else [],timing_rows=rows)


def validate_gate_receipt(receipt):
    if not isinstance(receipt,dict) or receipt.get('schema')!='v12-development-gate-v1':
        raise ValueError('Expected V12 technical/resource gate receipt')
    expected=gate_summary(receipt.get('timing_rows'))
    for key,value in expected.items():
        if receipt.get(key)!=value: raise ValueError('Gate receipt differs from prespecified rule: '+key)
    if not receipt.get('development_manifest_sha256') or not receipt.get('input_file_sha256'):
        raise ValueError('Gate requires audited source identities')
    if receipt.get('benchmark_runs')!=0 or receipt.get('model_fits')!=0 or receipt.get('performance_values_read') is not False:
        raise ValueError('Gate must be read-only and independent of objective performance')
    return True


def development_gate(root,audit_path=None,source_root=None,max_seconds=180):
    """Read a completed once-only audit and derive runtime gate without metrics."""
    started=time.monotonic();root=Path(root).resolve()
    source_root=Path(source_root or Path(__file__).resolve().parents[1]).resolve()
    audit_path=Path(audit_path or root/'final_record_audit.json').resolve()
    def deadline():
        if time.monotonic()-started>max_seconds: raise TimeoutError('Gate read deadline reached; no retries')
    plan,plan_raw=_verified_plan(root/'frozen_plan.json');validate_plan(plan)
    if plan['split']!='development': raise ValueError('Gate applies only to development')
    audit_raw=audit_path.read_bytes(); audit=json.loads(audit_raw)
    if audit.get('schema')!='v12-readonly-audit-v1' or audit.get('manifest_sha256')!=plan['manifest_sha256'] or audit.get('error_count')!=0:
        raise ValueError('Need an integrity-clean V12 prior audit')
    if audit.get('execution',{}).get('deadline_exceeded') or audit.get('visited_records',0)+len(audit.get('missing_records',[]))!=44:
        raise ValueError('Prior audit did not finish the planned evidence')
    if audit.get('analysis_source_sha256')!=plan['analysis_source_sha256']: raise ValueError('Audit analysis registry differs')
    for registry in ('scientific_source_sha256','analysis_source_sha256'):
        for rel,expected in plan[registry].items():
            deadline()
            if sha(source_root/_relative(rel))!=expected: raise ValueError('Frozen source changed: '+rel)
    snapshot=audit.get('input_file_sha256',{})
    if not snapshot: raise ValueError('Audit lacks exact input hash snapshot')
    for rel,expected in snapshot.items():
        deadline()
        if sha(root/_relative(rel))!=expected: raise ValueError('Audited input changed: '+rel)
    rows=[]
    # Only parse outer status/timing and terminal proof; never load scientific metric values.
    for job in plan['runs']:
        deadline();rid=job['run_id']; op=root/'outcomes'/(rid+'.json');tp=root/'runs'/(rid+'.terminal.json');rp=root/'runs'/(rid+'.json')
        row=dict(run_id=rid,variant=job['spec']['variant'],status='missing',valid=False,wall_seconds=None)
        if op.exists():
            outer=json.loads(op.read_bytes());row.update(status=outer.get('status'),wall_seconds=outer.get('wall_seconds'))
            if snapshot.get(str(op.relative_to(root)))!=sha(op): raise ValueError('Outcome not audited: '+rid)
            if outer.get('status')=='completed' and outer.get('exit_code')==0 and tp.exists() and rp.exists():
                terminal=json.loads(tp.read_bytes())
                if snapshot.get(str(tp.relative_to(root)))!=sha(tp) or snapshot.get(str(rp.relative_to(root)))!=sha(rp):
                    raise ValueError('Terminal or raw record not audited: '+rid)
                row['valid']=(terminal.get('record_sha256')==sha(rp) and terminal.get('status')=='completed' and terminal.get('rounds_completed')==4)
        rows.append(row)
    result=gate_summary(rows)
    result.update(schema='v12-development-gate-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        development_manifest_sha256=plan['manifest_sha256'],development_plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
        development_root_relative=str(root.relative_to(source_root)),audit_report_file=str(audit_path.relative_to(root)),
        audit_report_sha256=hashlib.sha256(audit_raw).hexdigest(),protocol_sha256=plan['protocol_sha256'],
        scientific_source_sha256=plan['scientific_source_sha256'],analysis_source_sha256=plan['analysis_source_sha256'],
        input_file_sha256=snapshot,model_fits=0,benchmark_runs=0,performance_values_read=False,
        noise_generation=False,world_generation=False)
    validate_gate_receipt(result);return result


def _gate_inputs(source_root,development_root,receipt_path,hashes,analysis_hashes):
    if development_root is None or receipt_path is None: raise ValueError('Heldout needs development root and gate receipt')
    development_root=Path(development_root);receipt_path=Path(receipt_path)
    development,dev_raw=_verified_plan(development_root/'frozen_plan.json');validate_plan(development)
    receipt_raw=receipt_path.read_bytes();receipt=json.loads(receipt_raw);validate_gate_receipt(receipt)
    if development['split']!='development' or receipt['status']!='proceed': raise ValueError('Development did not authorize full matrix')
    if development['scientific_source_sha256']!=hashes or development['analysis_source_sha256']!=analysis_hashes:
        raise ValueError('Source changed after development freeze')
    for key,expected in (('development_manifest_sha256',development['manifest_sha256']),('development_plan_sha256',hashlib.sha256(dev_raw).hexdigest()),
                         ('protocol_sha256',hashes[PROTOCOL_FILE]),('scientific_source_sha256',hashes),('analysis_source_sha256',analysis_hashes)):
        if receipt.get(key)!=expected: raise ValueError('Gate identity mismatch: '+key)
    audit_path=development_root/_relative(receipt['audit_report_file'])
    if sha(audit_path)!=receipt['audit_report_sha256']: raise ValueError('Gate audit changed')
    # Reconstruct only the pure timing/status summary from the audited outcome bytes.
    for rel,expected in receipt['input_file_sha256'].items():
        if sha(development_root/_relative(rel))!=expected: raise ValueError('Audited gate input changed: '+rel)
    for row in receipt['timing_rows']:
        actual=json.loads((development_root/'outcomes'/(row['run_id']+'.json')).read_bytes())
        if actual.get('wall_seconds')!=row['wall_seconds'] or actual.get('status')!=row['status']:
            raise ValueError('Gate timing differs from audited outcome: '+row['run_id'])
    return development,dev_raw,receipt,receipt_raw


def _write_new(path,raw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream: stream.write(raw);stream.flush();os.fsync(stream.fileno())
    if path.read_bytes()!=raw: raise OSError('Frozen file readback mismatch: '+str(path))


def freeze(root,split,source_root=None,development_root=None,gate_receipt=None):
    source_root=Path(source_root or Path(__file__).resolve().parents[1]);root=Path(root)
    if root.exists(): raise FileExistsError('Refusing to overwrite existing campaign: '+str(root))
    old,old_raw=original_sources(source_root)
    hashes=deepcopy(old['scientific_source_sha256'])
    hashes.update({rel:sha(source_root/rel) for rel in NEW_SOURCES})
    hashes.update({str(p.relative_to(source_root)):sha(p) for p in sorted((source_root/'v12opt').glob('*.py'))})
    analysis_hashes=deepcopy(old['analysis_source_sha256'])
    analysis_hashes.update({rel:sha(source_root/rel) for rel in ANALYSIS_SOURCES})
    dev=dev_raw=receipt=receipt_raw=None
    if split=='heldout': dev,dev_raw,receipt,receipt_raw=_gate_inputs(source_root,development_root,gate_receipt,hashes,analysis_hashes)
    design=build_design(split)
    from v12bench.runner import validate_spec
    for job in design['runs']:
        if validate_spec(job['spec'])!=job['spec']: raise ValueError('Spec needs implicit defaults; make fields explicit')
    from prebench.worlds import make_world
    worlds={wid:make_world(meta['family'],meta['world_seed']) for wid,meta in design['world_metadata'].items()}
    world_bytes={wid:(json.dumps(world,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8') for wid,world in worlds.items()}
    app_files=list(sorted((source_root/'v12workbench').glob('*.py')))
    app_files.extend(p for p in (source_root/'workbench_v12.py',source_root/'START_V12_WINDOWS.bat',source_root/'SETUP_V12_WINDOWS.bat') if p.is_file())
    plan=dict(schema='v12-paired-campaign-v1',created_utc=datetime.now(timezone.utc).isoformat(),split=split,**design,**_fixed_metadata(split),
        scientific_source_sha256=hashes,analysis_source_sha256=analysis_hashes,
        application_source_sha256={str(p.relative_to(source_root)):sha(p) for p in app_files},
        worlds_sha256={wid:hashlib.sha256(raw).hexdigest() for wid,raw in world_bytes.items()},
        original_v11_plan_file=V11_PLAN_FILE,original_v11_plan_file_sha256=hashlib.sha256(old_raw).hexdigest(),
        original_v11_manifest_sha256=old['manifest_sha256'],original_v11_scientific_source_sha256=deepcopy(old['scientific_source_sha256']),
        original_v11_analysis_source_sha256=deepcopy(old['analysis_source_sha256']),
        original_v9_scientific_source_sha256=deepcopy(old['original_v9_scientific_source_sha256']),
        original_v7_source_sha256=deepcopy(old['original_v7_source_sha256']),baseline_registry=deepcopy(old['baseline_registry']),
        protocol_sha256=hashes[PROTOCOL_FILE],seed_formula=SEED_RULE,
        seed_design='World-specific paired repetitions; seeds is their union, not Cartesian global grid',
        initial_set_audit='Paired ordered equality, realized unique sorted sets counted; no redraws',
        distinct_seeds_do_not_guarantee_distinct_initial_sets=True,
        superiority_rule='Seven core-vs-baseline two-sided family-stratified Welch tests; Holm adjustment across all seven; claim better only negative difference and adjusted p<.05',
        inference_protocol=dict(unit='world mean after averaging three paired repetitions',
            main='four known analytic families, four fresh parameter worlds per family; equal family weights; family-stratified Welch t',
            development='technical completeness and all-arm runtime gate only; objective values never used to tune, rank, prune or select',
            scope='known analytic parameter distributions; neither real chemical validation nor unseen mechanisms',
            failure_policy='retain every failure and stop; no retries, imputation, seed replacement or selective arm removal; incomplete matrix prevents confirmatory inference'),
        provenance='SYNTHETIC NEW PARAMETER WORLDS; fixed reactants; operating factors and electrode categories; NO DFT; no real measurements',
        same_rounds_and_tubes='initial12 is round1; q10 rounds2-4;42 tubes and210 samples; no post-initial quotas',
        calibration_role='prospective on-policy selected-tube diagnostic; not common fixed test set, selection criterion or acquisition input',
        endpoint_role='qLogNEI120min terminal-yield diagnostic; different objective from time-yield Pareto; no universal inferiority claim',
        frozen_before_development=dict(variants=list(VARIANTS),performance_tuning=False,performance_pruning=False,
            mc_samples=128,adam_steps=240,fit_method='adam',polish_evals=0,noise='moderate',full_pool=True))
    if split=='heldout':
        plan.update(development_manifest_sha256=dev['manifest_sha256'],development_plan_file='provenance/development_frozen_plan.json',
            development_plan_file_sha256=hashlib.sha256(dev_raw).hexdigest(),gate_receipt_file='provenance/development_gate.json',
            gate_receipt_sha256=hashlib.sha256(receipt_raw).hexdigest(),gate_receipt=receipt)
    plan['manifest_sha256']=canonical(plan);validate_plan(plan)
    root.mkdir(parents=True)
    for wid,raw in world_bytes.items(): _write_new(root/'worlds'/(wid+'.json'),raw)
    if split=='heldout': _write_new(root/plan['development_plan_file'],dev_raw);_write_new(root/plan['gate_receipt_file'],receipt_raw)
    _write_new(root/'frozen_plan.json',(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    print(json.dumps(dict(root=str(root),split=split,runs=len(plan['runs']),worlds=len(plan['world_ids']),manifest_sha256=plan['manifest_sha256'])))
    return plan


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--split',choices=list(STAGE_SECONDS))
    parser.add_argument('--development-root');parser.add_argument('--gate-receipt')
    parser.add_argument('--make-gate',action='store_true');parser.add_argument('--audit-report');parser.add_argument('--output')
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args(argv)
    if args.make_gate:
        result=development_gate(args.root,args.audit_report,max_seconds=args.max_seconds)
        output=Path(args.output or Path(args.root)/'development_gate.json')
        _write_new(output,(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
        print(json.dumps({k:result[k] for k in ('status','reason','resource_estimate_seconds','all_arms_complete')}))
        return 0 if result['status']=='proceed' else 2
    if args.split is None: parser.error('--split is required unless --make-gate')
    freeze(args.root,args.split,development_root=args.development_root,gate_receipt=args.gate_receipt)
    return 0


if __name__=='__main__': raise SystemExit(main())
