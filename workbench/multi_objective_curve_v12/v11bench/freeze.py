"""Freeze the V11 training-optimizer experiment; imports never generate worlds.

Pure metadata builders are callable before scientific modules are ready. Explicit
freeze() verifies restored V10 bytes, the complete V11 source/analysis registry,
and the audited development selection before writing a new immutable campaign.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

FAMILIES = ('fast_plateau', 'slow_high_yield', 'transient_degradation', 'induction_regime')
NAMESPACE = 'v11-20261005'
PROTOCOL_FILE = 'docs/V11_PROTOCOL.md'
ORIGINAL_PLAN_FILE = 'provenance/v9_reference/frozen_plan.json'
V10_PLAN_FILE = 'v10_results/development/frozen_plan.json'
BASELINE = 'ordinary_legacy240'
COMPUTE_CONTROL = 'ordinary_mc512_240'
CANDIDATES = ('ordinary_hybrid240_120', 'tube_noise_hybrid240_120')
COMMON = dict(initial_n=12, initialization='coverage_maximin', batch_size=10,
              rounds=4, domain='free', noise='moderate', tau_pp=.5,
              chunk_size=32, settings={})
# model, policy, MC samples, Adam steps, training method, polish evaluations.
VARIANTS = {
    BASELINE: ('ordinary', 'curve_nehvi', 128, 240, 'adam', 0),
    'ordinary_adam360': ('ordinary', 'curve_nehvi', 128, 360, 'adam', 0),
    'ordinary_hybrid240_120': ('ordinary', 'curve_nehvi', 128, 240, 'adam_lbfgs', 120),
    'tube_noise240': ('tube_noise', 'curve_nehvi', 128, 240, 'adam', 0),
    'tube_noise_adam360': ('tube_noise', 'curve_nehvi', 128, 360, 'adam', 0),
    'tube_noise_hybrid240_120': ('tube_noise', 'curve_nehvi', 128, 240, 'adam_lbfgs', 120),
    COMPUTE_CONTROL: ('ordinary', 'curve_nehvi', 512, 240, 'adam', 0),
}
CONTROLS = tuple(arm for arm in VARIANTS if arm not in CANDIDATES)
MATCHED_SHORT = {'ordinary_hybrid240_120': BASELINE,
                 'tube_noise_hybrid240_120': 'tube_noise240'}
MATCHED_LONG = {'ordinary_hybrid240_120': 'ordinary_adam360',
                'tube_noise_hybrid240_120': 'tube_noise_adam360'}
NEW_SOURCES = ('v11opt/__init__.py', 'v11opt/models.py', 'v11opt/fitting.py',
               'v11opt/strategy.py', 'v11opt/forecast.py', 'v11bench/__init__.py', 'v11bench/runner.py',
               'v11bench/calibration.py', 'v11bench/orchestrate.py',
               'v11bench/freeze.py', PROTOCOL_FILE)
ANALYSIS_SOURCES = ('v11bench/audit.py', 'v11bench/report.py',
                    'v10bench/audit.py', 'v10bench/report.py',
                    'v9bench/report.py', 'prebench/audit_records.py',
                    'prebench/report.py', 'prebench/recover_record.py')
STAGE_SECONDS = {'development': 5400, 'heldout': 10800}
REPETITIONS = {'development': 3, 'heldout': 4}
WORLD_COUNTS_PER_FAMILY = {'development': 2, 'heldout': 6}
SEED_RULE = "int.from_bytes(SHA256(('\\0'.join((namespace,split,world_id,str(replicate)))).encode('utf-8')).digest()[:8], 'big') % 2**31"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _verified_plan(path):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    if canonical({k:v for k,v in plan.items() if k != 'manifest_sha256'}) != plan.get('manifest_sha256'):
        raise ValueError('Plan manifest content mismatch: ' + str(path))
    return plan, raw


def _relative(value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe source path: ' + str(value))
    return path


def original_sources(source_root):
    """Validate restored V10 code, without claiming recovery of its final runs."""
    root = Path(source_root)
    original, raw = _verified_plan(root / ORIGINAL_PLAN_FILE)
    v10, v10_raw = _verified_plan(root / V10_PLAN_FILE)
    if len(original.get('scientific_source_sha256', {})) != 13 or original.get('split') != 'heldout':
        raise ValueError('Expected original V9 thirteen-source heldout registry')
    if v10.get('schema') != 'v10-paired-campaign-v1' or v10.get('split') != 'development':
        raise ValueError('Expected restored V10 development freeze, not a final-result surrogate')
    for label, plan in (('V9', original), ('V10', v10)):
        for relative, expected in plan['scientific_source_sha256'].items():
            if sha(root / _relative(relative)) != expected:
                raise ValueError(f'Original frozen {label} scientific source changed: ' + relative)
    for relative, expected in v10['analysis_source_sha256'].items():
        if sha(root / _relative(relative)) != expected:
            raise ValueError('Restored V10 analysis source changed: ' + relative)
    if sha(root / 'docs/V9_FROZEN_DESIGN.md') != original['protocol_sha256']:
        raise ValueError('Original V9 protocol changed')
    if any(v10['scientific_source_sha256'].get(k) != v for k,v in original['scientific_source_sha256'].items()):
        raise ValueError('V10 recovery does not preserve the original V9 registry')
    return original, raw, v10, v10_raw


def world_metadata(split):
    if split not in STAGE_SECONDS:
        raise ValueError('split must be development or heldout')
    base = 411001 if split == 'development' else 511001
    return {f'{family}_w{base+1000*i+offset}':
            dict(family=family, world_seed=base+1000*i+offset, split=split)
            for i,family in enumerate(FAMILIES)
            for offset in range(WORLD_COUNTS_PER_FAMILY[split])}


def seed_for(split, world_id, replicate):
    if split not in REPETITIONS:
        raise ValueError('Unknown split')
    if not isinstance(world_id, str) or not world_id or '\0' in world_id:
        raise ValueError('Invalid world ID')
    if isinstance(replicate, bool) or not isinstance(replicate, int) or not 1 <= replicate <= REPETITIONS[split]:
        raise ValueError('Replicate is outside the frozen split budget')
    raw = '\0'.join((NAMESPACE, split, world_id, str(replicate))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % (2**31)


def previous_optimization_seeds():
    """V10 metadata imports have no world-generation side effects."""
    from v10bench.freeze import previous_optimization_seeds as previous, all_seed_registries
    excluded = set(previous())
    excluded.update(seed for by_world in all_seed_registries().values()
                    for values in by_world.values() for seed in values)
    return excluded


def excluded_world_ids():
    # Both prior V10 stages count as seen even though only development HTML was restored.
    from v10bench.freeze import world_metadata as v10_world_metadata
    result = set(v10_world_metadata('development')) | set(v10_world_metadata('heldout'))
    result.update(f'{family}_w{101001+1000*i+j}' for i,family in enumerate(FAMILIES) for j in range(2))
    return sorted(result)


def all_seed_registries():
    maps = {split: {wid: [seed_for(split,wid,r) for r in range(1,REPETITIONS[split]+1)]
                    for wid in world_metadata(split)} for split in STAGE_SECONDS}
    flat = [seed for by_world in maps.values() for values in by_world.values() for seed in values]
    if len(set(flat)) != len(flat) or set(flat) & previous_optimization_seeds():
        raise ValueError('Frozen seed collision with another or prior run; no redraw is permitted')
    new_worlds = [wid for by_world in maps.values() for wid in by_world]
    if len(set(new_worlds)) != len(new_worlds) or set(new_worlds) & set(excluded_world_ids()):
        raise ValueError('New parameter-world registries overlap; no relabeling is permitted')
    return maps


def heldout_controls(candidate):
    if candidate not in CANDIDATES:
        raise ValueError('Candidate must be one of the two prespecified hybrids')
    return tuple(dict.fromkeys((BASELINE, COMPUTE_CONTROL, MATCHED_SHORT[candidate], MATCHED_LONG[candidate])))


def build_design(split, selected_variant=None):
    """Pure registry construction: no GP imports, noise tables or simulations."""
    if split not in STAGE_SECONDS:
        raise ValueError('Unknown split')
    if split == 'heldout' and selected_variant not in CANDIDATES:
        raise ValueError('Heldout requires an audited selected hybrid')
    if split == 'development' and selected_variant is not None:
        raise ValueError('Development cannot preselect a candidate')
    metadata = world_metadata(split)
    by_world = all_seed_registries()[split]
    seeds = [s for wid in metadata for s in by_world[wid]]
    arms = list(VARIANTS) if split == 'development' else [*heldout_controls(selected_variant), selected_variant]
    templates = {}
    for arm in arms:
        model, policy, samples, steps, method, polish = VARIANTS[arm]
        templates[arm] = dict(deepcopy(COMMON), variant=arm, model=model, policy=policy,
            mc_samples=samples, fit_steps=steps, fit_method=method, polish_evals=polish, seed=seeds[0])
    jobs = []
    for wid in metadata:
        for rep, seed in enumerate(by_world[wid], 1):
            for arm, template in templates.items():
                spec = dict(deepcopy(template), seed=seed)
                rid = f'{wid}__{arm}__rep{rep:02d}__s{seed}'
                jobs.append(dict(run_id=rid, world_id=wid, replicate=rep, spec=spec,
                    comparisons=['development_selection' if split == 'development' else 'heldout_primary_and_training'],
                    timeout_seconds=600))
    return dict(world_ids=list(metadata), worlds=list(metadata), world_metadata=metadata,
        seeds=seeds, seeds_by_world=by_world, replicates=list(range(1,REPETITIONS[split]+1)),
        variants=templates, runs=jobs)


def validate_plan(plan):
    """Strict metadata-only contract, called before launching any worker."""
    if not isinstance(plan, dict) or plan.get('schema') != 'v11-paired-campaign-v1':
        raise ValueError('Expected an actual V11 plan, not a relabeled inherited campaign')
    split = plan.get('split')
    selected = plan.get('primary', {}).get('candidate') if split == 'heldout' else None
    expected = build_design(split, selected)
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError('Frozen V11 design differs from registry: ' + key)
    candidate = selected or 'selected_after_development'
    checks = dict(protocol_file=PROTOCOL_FILE, seed_namespace=NAMESPACE,
        candidate_variants=list(CANDIDATES), compute_control=COMPUTE_CONTROL,
        shared_optimizer='v11opt.strategy.propose_batch', max_workers=6,
        hard_timeout_seconds=600, stage_max_seconds=STAGE_SECONDS[split],
        primary=dict(metric='hvr', round=4, candidate=candidate, baseline=BASELINE),
        key_confirmatory=dict(metric='hvr', round=4, candidate=candidate,
                              baseline=MATCHED_LONG[selected] if selected else 'matched_after_development'),
        matched_short_control=MATCHED_SHORT[selected] if selected else 'matched_after_development',
        matched_training_control=MATCHED_LONG[selected] if selected else 'matched_after_development',
        excluded_optimization_seeds=sorted(previous_optimization_seeds()),
        excluded_world_ids=excluded_world_ids())
    for key,value in checks.items():
        if plan.get(key) != value:
            raise ValueError('Frozen V11 metadata differs from protocol: ' + key)
    if plan.get('manifest_sha256') != canonical({k:v for k,v in plan.items() if k != 'manifest_sha256'}):
        raise ValueError('Frozen V11 manifest content mismatch')
    if split == 'heldout':
        receipt = plan.get('selection_receipt', {})
        if receipt.get('schema') != 'v11-selection-v1' or receipt.get('status') != 'selected' or receipt.get('selected_variant') != selected:
            raise ValueError('Heldout requires its audited V11 selection receipt')
    return True


def _selection_inputs(source_root, development_root, receipt_path, current_hashes, analysis_hashes):
    if development_root is None or receipt_path is None:
        raise ValueError('Heldout requires the new V11 development root and selection receipt')
    development_root, receipt_path = Path(development_root), Path(receipt_path)
    development, dev_raw = _verified_plan(development_root / 'frozen_plan.json')
    validate_plan(development)
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if development.get('split') != 'development' or development.get('scientific_source_sha256') != current_hashes:
        raise ValueError('Heldout science must exactly match the V11 development freeze')
    if development.get('analysis_source_sha256') != analysis_hashes or receipt.get('analysis_source_sha256') != analysis_hashes:
        raise ValueError('Analysis sources changed after development freeze')
    if receipt.get('schema') != 'v11-selection-v1' or receipt.get('status') != 'selected':
        raise ValueError('No eligible candidate: formal heldout is not authorized by this protocol')
    if receipt.get('development_manifest_sha256') != development['manifest_sha256']:
        raise ValueError('Receipt belongs to a different development plan')
    if receipt.get('protocol_sha256') != current_hashes[PROTOCOL_FILE] or receipt.get('scientific_source_sha256') != current_hashes:
        raise ValueError('Selection receipt protocol/scientific hashes differ')
    selected = receipt.get('selected_variant')
    if selected not in CANDIDATES:
        raise ValueError('Unregistered selected candidate')
    supplied = receipt.get('selected_spec', {})
    expected = development['variants'][selected]
    if {k:v for k,v in supplied.items() if k != 'seed'} != {k:v for k,v in expected.items() if k != 'seed'}:
        raise ValueError('Selected spec differs from the frozen development candidate')
    if receipt.get('candidates', {}).get(selected, {}).get('eligible') is not True:
        raise ValueError('Selected candidate failed the prespecified gates')
    # Pure receipt validation must check performance and compute gates independently.
    from v11bench.audit import validate_selection_receipt
    validate_selection_receipt(receipt)
    return development, dev_raw, receipt, receipt_raw


def _write_new(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    if path.read_bytes() != raw:
        raise OSError('Frozen file readback mismatch: ' + str(path))


def freeze(root, split, source_root=None, development_root=None, selection_receipt=None):
    source_root = Path(source_root) if source_root else Path(__file__).resolve().parents[1]
    root = Path(root)
    if root.exists():
        raise FileExistsError('Refusing to overwrite or adopt any existing campaign: ' + str(root))
    original, old_raw, v10, v10_raw = original_sources(source_root)
    old_hashes = deepcopy(original['scientific_source_sha256'])
    hashes = deepcopy(v10['scientific_source_sha256'])
    hashes.update({rel:sha(source_root/rel) for rel in NEW_SOURCES})
    # Any future helper imported from v11opt is also frozen, never silently omitted.
    hashes.update({str(p.relative_to(source_root)):sha(p) for p in sorted((source_root/'v11opt').glob('*.py'))})
    analysis_hashes = {rel:sha(source_root/rel) for rel in ANALYSIS_SOURCES}
    selected, receipt, receipt_raw, development, dev_raw = None, None, None, None, None
    if split == 'heldout':
        development, dev_raw, receipt, receipt_raw = _selection_inputs(
            source_root, development_root, selection_receipt, hashes, analysis_hashes)
        selected = receipt['selected_variant']
    design = build_design(split, selected)
    from v11bench.runner import validate_spec
    for job in design['runs']:
        if validate_spec(job['spec']) != job['spec']:
            raise ValueError('Frozen spec requires implicit defaults: make every field explicit')
    from prebench.worlds import make_world
    worlds = {wid:make_world(meta['family'],meta['world_seed']) for wid,meta in design['world_metadata'].items()}
    world_bytes = {wid:(json.dumps(world,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8') for wid,world in worlds.items()}
    candidate = selected or 'selected_after_development'
    app_files = [*sorted((source_root/'v11workbench').glob('*.py'))]
    app_files.extend(p for p in (source_root/'workbench_v11.py', source_root/'START_V11_WINDOWS.bat', source_root/'SETUP_V11_WINDOWS.bat') if p.is_file())
    plan = dict(schema='v11-paired-campaign-v1', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        split=split, **design, worlds_sha256={wid:hashlib.sha256(raw).hexdigest() for wid,raw in world_bytes.items()},
        scientific_source_sha256=hashes, analysis_source_sha256=analysis_hashes,
        application_source_sha256={str(p.relative_to(source_root)):sha(p) for p in app_files},
        original_v9_scientific_source_sha256=old_hashes, original_v9_plan_file=ORIGINAL_PLAN_FILE,
        original_v9_plan_file_sha256=hashlib.sha256(old_raw).hexdigest(), original_v9_manifest_sha256=original['manifest_sha256'],
        original_v9_protocol_sha256=original['protocol_sha256'], original_v7_source_sha256=deepcopy(original['original_v7_source_sha256']),
        baseline_registry=original['baseline_registry'], restored_v10_plan_file=V10_PLAN_FILE,
        restored_v10_plan_file_sha256=hashlib.sha256(v10_raw).hexdigest(), restored_v10_manifest_sha256=v10['manifest_sha256'],
        restored_v10_scientific_source_sha256=deepcopy(v10['scientific_source_sha256']),
        restored_v10_analysis_source_sha256=deepcopy(v10['analysis_source_sha256']),
        recovery_scope='Restored V10 pre-development code and seen development HTML; final V10 raw heldout evidence not recovered or re-audited',
        protocol_file=PROTOCOL_FILE, protocol_sha256=hashes[PROTOCOL_FILE], seed_namespace=NAMESPACE,
        seed_formula=SEED_RULE, seed_design='World-specific paired repetitions; seeds is their union, not a Cartesian global seed grid',
        excluded_optimization_seeds=sorted(previous_optimization_seeds()), excluded_world_ids=excluded_world_ids(),
        distinct_seeds_do_not_guarantee_distinct_initial_sets=True,
        initial_set_audit='Verify ordered paired equality; count realized unique sorted initial sets; never redraw duplicates',
        primary=dict(metric='hvr',round=4,candidate=candidate,baseline=BASELINE),
        key_confirmatory=dict(metric='hvr',round=4,candidate=candidate,baseline=MATCHED_LONG[selected] if selected else 'matched_after_development'),
        matched_short_control=MATCHED_SHORT[selected] if selected else 'matched_after_development',
        matched_training_control=MATCHED_LONG[selected] if selected else 'matched_after_development',
        compute_control=COMPUTE_CONTROL,candidate_variants=list(CANDIDATES),
        superiority_rule='Conjunction: both primary and key_confirmatory 95% upper bounds below zero; never select whichever comparison passes',
        hard_timeout_seconds=600,stage_max_seconds=STAGE_SECONDS[split],max_workers=6,
        shared_optimizer='v11opt.strategy.propose_batch',
        inference_protocol=dict(unit='world mean after averaging four paired repetitions',
            main='four fixed analytic families, six new parameter worlds per family; family-stratified Welch t interval',
            development='selection/resource gates only; strict mean improvement is not a significance claim',
            scope='four known analytic parameter distributions, not real chemical generalization',
            failure_policy='all failures/stops retained; no retry/imputation/seed replacement; incomplete matrix prevents confirmatory inference'),
        provenance='SYNTHETIC NEW PARAMETER WORLDS; fixed reactants; no DFT; no real chemical measurements',
        same_rounds_and_tubes='initial12 is round1; q10 rounds2-4;42tubes/210samples; no post-initial electrode quotas',
        calibration_role='pre-reveal diagnostics only; excluded from development selection and acquisition decisions',
        frozen_before_development=dict(candidate_ids=list(CANDIDATES),tuning=False,mc_samples=[128,512],
            adam_steps=[240,360],hybrid_adam_steps=240,hybrid_hard_polish_evals=120,
            hybrid_numerical_fallback_disqualifies_candidate=True,noise='moderate'))
    if split == 'heldout':
        plan.update(development_manifest_sha256=development['manifest_sha256'],
            development_plan_file='provenance/development_frozen_plan.json',development_plan_file_sha256=hashlib.sha256(dev_raw).hexdigest(),
            selection_receipt_file='provenance/selection_receipt.json',selection_receipt_sha256=hashlib.sha256(receipt_raw).hexdigest(),selection_receipt=receipt)
    plan['manifest_sha256'] = canonical(plan)
    validate_plan(plan)
    root.mkdir(parents=True)
    for wid,raw in world_bytes.items(): _write_new(root/'worlds'/(wid+'.json'),raw)
    if split == 'heldout':
        _write_new(root/plan['development_plan_file'],dev_raw)
        _write_new(root/plan['selection_receipt_file'],receipt_raw)
    _write_new(root/'frozen_plan.json',(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    print(json.dumps(dict(root=str(root),split=split,runs=len(plan['runs']),worlds=len(plan['world_ids']),selected_candidate=selected,manifest_sha256=plan['manifest_sha256'])))
    return plan


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--split',choices=list(STAGE_SECONDS),required=True)
    parser.add_argument('--development-root')
    parser.add_argument('--selection-receipt')
    args=parser.parse_args(argv)
    freeze(args.root,args.split,development_root=args.development_root,selection_receipt=args.selection_receipt)


if __name__=='__main__': main()
