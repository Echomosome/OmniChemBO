"""Freeze v10 development or post-selection heldout execution, without fitting.

The code and parameter registry are fixed before development. A heldout freeze
reads the audited selection receipt instead of changing this module or tuning
parameters. World generation is explicit in freeze(), never during import.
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
NAMESPACE = 'v10-20261004'
PROTOCOL_FILE = 'docs/V10_PROTOCOL.md'
ORIGINAL_PLAN_FILE = 'provenance/v9_reference/frozen_plan.json'
CANDIDATES = ('ordinary_rb240', 'tube_noise240', 'tube_noise_rb240')
CONTROLS = ('ordinary_legacy240', 'ordinary_mc512_240')
COMMON = dict(initial_n=12, initialization='coverage_maximin', batch_size=10,
              rounds=4, fit_steps=240, domain='free', noise='moderate',
              tau_pp=.5, chunk_size=32, settings={})
VARIANTS = {
    'ordinary_legacy240': ('ordinary', 'curve_nehvi', 128),
    'ordinary_mc512_240': ('ordinary', 'curve_nehvi', 512),
    'ordinary_rb240': ('ordinary', 'curve_rb', 128),
    'tube_noise240': ('tube_noise', 'curve_nehvi', 128),
    'tube_noise_rb240': ('tube_noise', 'curve_rb', 128),
}
NEW_SOURCES = ('v10opt/__init__.py', 'v10opt/models.py', 'v10opt/acquisition.py',
               'v10opt/strategy.py', 'v10bench/__init__.py', 'v10bench/runner.py',
               'v10bench/orchestrate.py', 'v10bench/freeze.py', PROTOCOL_FILE)
ANALYSIS_SOURCES = ('v10bench/audit.py', 'v10bench/report.py',
                    'v9bench/report.py', 'prebench/audit_records.py',
                    'prebench/report.py', 'prebench/recover_record.py')
STAGE_SECONDS = {'development': 5400, 'heldout': 10800}
REPETITIONS = {'development': 4, 'heldout': 8}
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
    root = Path(source_root)
    original, raw = _verified_plan(root / ORIGINAL_PLAN_FILE)
    hashes = original['scientific_source_sha256']
    if len(hashes) != 13 or original.get('split') != 'heldout':
        raise ValueError('Expected original v9 thirteen-source heldout registry')
    for relative, expected in hashes.items():
        if sha(root / _relative(relative)) != expected:
            raise ValueError('Original frozen v9 scientific source changed: ' + relative)
    if sha(root / 'docs/V9_FROZEN_DESIGN.md') != original['protocol_sha256']:
        raise ValueError('Original v9 protocol changed')
    return original, raw


def world_metadata(split):
    if split not in STAGE_SECONDS:
        raise ValueError('split must be development or heldout')
    base = 211001 if split == 'development' else 311001
    result = {}
    for family_index, family in enumerate(FAMILIES):
        for offset in range(WORLD_COUNTS_PER_FAMILY[split]):
            seed = base + 1000*family_index + offset
            wid = f'{family}_w{seed}'
            result[wid] = dict(family=family, world_seed=seed, split=split)
    return result


def seed_for(split, world_id, replicate):
    if split not in REPETITIONS:
        raise ValueError('Unknown split')
    if not isinstance(world_id, str) or not world_id or '\0' in world_id:
        raise ValueError('Invalid world ID')
    if isinstance(replicate, bool) or not isinstance(replicate, int) or not 1 <= replicate <= REPETITIONS[split]:
        raise ValueError('Replicate is outside the frozen split budget')
    message = '\0'.join((NAMESPACE, split, world_id, str(replicate))).encode('utf-8')
    return int.from_bytes(hashlib.sha256(message).digest()[:8], 'big') % (2**31)


def previous_optimization_seeds():
    excluded = set(range(6100,6110)) | {7300,7400,7401,7402,9300,9400,9401,9402}
    for family_index, family in enumerate(FAMILIES):
        for offset in range(2):
            wid = f'{family}_w{101001+1000*family_index+offset}'
            for rep in range(1,21):
                raw = '\0'.join(('v9-repeatability20-20261004',wid,str(rep))).encode('utf-8')
                excluded.add(int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % (2**31))
    return excluded


def all_seed_registries():
    maps = {split: {wid: [seed_for(split,wid,r) for r in range(1,REPETITIONS[split]+1)]
                    for wid in world_metadata(split)} for split in STAGE_SECONDS}
    flat = [seed for by_world in maps.values() for values in by_world.values() for seed in values]
    if len(set(flat)) != len(flat):
        raise ValueError('Frozen seed collision across worlds/stages; no redraw is permitted')
    if set(flat) & previous_optimization_seeds():
        raise ValueError('Frozen seed equals a prior optimization seed; no redraw is permitted')
    return maps


def build_design(split, selected_variant=None):
    """Construct only metadata and specs; no world generation or GP import."""
    if split not in STAGE_SECONDS:
        raise ValueError('Unknown split')
    if split == 'heldout' and selected_variant not in CANDIDATES:
        raise ValueError('Heldout requires one of the three prespecified candidates')
    metadata = world_metadata(split)
    by_world = all_seed_registries()[split]
    seeds = [s for wid in metadata for s in by_world[wid]]
    arms = list(VARIANTS) if split == 'development' else [*CONTROLS, selected_variant]
    templates = {}
    for arm in arms:
        model, policy, samples = VARIANTS[arm]
        templates[arm] = dict(deepcopy(COMMON), variant=arm, model=model, policy=policy,
                              mc_samples=samples, seed=seeds[0])
    jobs = []
    for wid in metadata:
        for rep, seed in enumerate(by_world[wid], 1):
            for arm, template in templates.items():
                spec = dict(deepcopy(template), seed=seed)
                rid = f'{wid}__{arm}__rep{rep:02d}__s{seed}'
                jobs.append(dict(run_id=rid, world_id=wid, replicate=rep, spec=spec,
                                 comparisons=['development_selection' if split == 'development' else 'heldout_primary'],
                                 timeout_seconds=600))
    return dict(world_ids=list(metadata), worlds=list(metadata), world_metadata=metadata,
                seeds=seeds, seeds_by_world=by_world, replicates=list(range(1,REPETITIONS[split]+1)),
                variants=templates, runs=jobs)


def _selection_inputs(source_root, development_root, receipt_path, current_hashes, analysis_hashes):
    if development_root is None or receipt_path is None:
        raise ValueError('Heldout requires development_root and selection_receipt paths')
    development_root, receipt_path = Path(development_root), Path(receipt_path)
    development, dev_raw = _verified_plan(development_root / 'frozen_plan.json')
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if development.get('split') != 'development' or development.get('scientific_source_sha256') != current_hashes:
        raise ValueError('Heldout scientific sources must exactly match the development freeze')
    if development.get('analysis_source_sha256') != analysis_hashes:
        raise ValueError('Heldout analysis sources must exactly match the development freeze')
    if receipt.get('analysis_source_sha256') != analysis_hashes:
        raise ValueError('Selection receipt analysis sources differ from the frozen chain')
    if receipt.get('schema') != 'v10-selection-v1' or receipt.get('status') != 'selected':
        raise ValueError('Selection receipt must declare a successful audited selection')
    if receipt.get('development_manifest_sha256') != development['manifest_sha256']:
        raise ValueError('Selection receipt belongs to a different development plan')
    if receipt.get('protocol_sha256') != current_hashes[PROTOCOL_FILE] or receipt.get('scientific_source_sha256') != current_hashes:
        raise ValueError('Selection receipt protocol/scientific hashes differ from frozen code')
    selected = receipt.get('selected_variant')
    if selected not in CANDIDATES:
        raise ValueError('Selection is not a prespecified candidate')
    expected = development['variants'][selected]
    supplied = receipt.get('selected_spec', {})
    if {k:v for k,v in supplied.items() if k != 'seed'} != {k:v for k,v in expected.items() if k != 'seed'}:
        raise ValueError('Selected spec differs from the frozen development candidate')
    candidates = receipt.get('candidates', {})
    if not isinstance(candidates, dict) or candidates.get(selected, {}).get('eligible') is not True:
        raise ValueError('Selected candidate did not pass the predeclared validity/resource gate')
    return development, dev_raw, receipt, receipt_raw


def _write_new(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    if path.read_bytes() != raw:
        raise OSError('Frozen file readback mismatch: ' + str(path))


def freeze(root, split, source_root=None, development_root=None, selection_receipt=None):
    source_root = Path(source_root) if source_root else Path(__file__).resolve().parents[1]
    root = Path(root)
    if root.exists():
        raise FileExistsError('Refusing to overwrite frozen campaign: ' + str(root))
    original, old_raw = original_sources(source_root)
    old_hashes = deepcopy(original['scientific_source_sha256'])
    hashes = dict(old_hashes)
    hashes.update({rel:sha(source_root/rel) for rel in NEW_SOURCES})
    analysis_hashes = {rel:sha(source_root/rel) for rel in ANALYSIS_SOURCES}
    selected, receipt, receipt_raw, development, dev_raw = None, None, None, None, None
    if split == 'heldout':
        development, dev_raw, receipt, receipt_raw = _selection_inputs(
            source_root, development_root, selection_receipt, hashes, analysis_hashes)
        selected = receipt['selected_variant']
    design = build_design(split, selected)
    from v10bench.runner import validate_spec
    for job in design['runs']:
        if validate_spec(job['spec']) != job['spec']:
            raise ValueError('Frozen spec requires implicit defaults; make them explicit before freeze')
    from prebench.worlds import make_world
    worlds = {wid: make_world(meta['family'], meta['world_seed']) for wid,meta in design['world_metadata'].items()}
    world_bytes = {wid:(json.dumps(world,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
                   for wid,world in worlds.items()}
    plan = dict(schema='v10-paired-campaign-v1',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), split=split,
        **design, worlds_sha256={wid:hashlib.sha256(raw).hexdigest() for wid,raw in world_bytes.items()},
        scientific_source_sha256=hashes, analysis_source_sha256=analysis_hashes,
        original_v9_scientific_source_sha256=old_hashes,
        original_v9_plan_file=ORIGINAL_PLAN_FILE, original_v9_plan_file_sha256=hashlib.sha256(old_raw).hexdigest(),
        original_v9_manifest_sha256=original['manifest_sha256'],
        original_v9_protocol_sha256=original['protocol_sha256'],
        original_v7_source_sha256=deepcopy(original['original_v7_source_sha256']),
        baseline_registry=original['baseline_registry'],
        protocol_file=PROTOCOL_FILE, protocol_sha256=hashes[PROTOCOL_FILE],
        seed_namespace=NAMESPACE, seed_formula=SEED_RULE,
        seed_design='World-specific paired repetitions; seeds is their union, not a global Cartesian grid',
        excluded_optimization_seeds=sorted(previous_optimization_seeds()),
        distinct_seeds_do_not_guarantee_distinct_initial_sets=True,
        initial_set_audit='Verify ordered paired equality; count realized unique sorted initial sets, never redraw duplicates',
        primary=dict(metric='hvr', round=4, candidate=selected or 'selected_after_development', baseline=CONTROLS[0]),
        compute_control=CONTROLS[1], candidate_variants=list(CANDIDATES),
        hard_timeout_seconds=600, stage_max_seconds=STAGE_SECONDS[split], max_workers=6,
        shared_optimizer='v10opt.strategy.propose_batch',
        inference_protocol=dict(unit='world mean after averaging paired repetitions',
            main='heldout family-stratified world-level t interval; four fixed families with six independent parameter worlds each',
            development='candidate selection and resource feasibility only, not independent final evidence',
            scope='four known analytic family parameter distributions, not real chemical generalization',
            failure_policy='preserve every failed/stopped run; no retry, no imputation, incomplete primary if required matrix incomplete'),
        provenance='SYNTHETIC NEW PARAMETER WORLDS; no DFT or real chemical measurements; old ordinary baseline bytes retained',
        same_rounds_and_tubes='initial12 counts as round1; q10 rounds2-4; 42tubes and210samples',
        frozen_before_development=dict(candidate_ids=list(CANDIDATES), tuning=False,
                                      mc_samples=[128,512], fit_steps=240, noise='moderate'),
    )
    if split == 'heldout':
        plan.update(development_manifest_sha256=development['manifest_sha256'],
                    development_plan_file='provenance/development_frozen_plan.json',
                    development_plan_file_sha256=hashlib.sha256(dev_raw).hexdigest(),
                    selection_receipt_file='provenance/selection_receipt.json',
                    selection_receipt_sha256=hashlib.sha256(receipt_raw).hexdigest(),
                    selection_receipt=receipt)
    plan['manifest_sha256'] = canonical(plan)
    # All configuration and unchanged-source checks precede creation.
    root.mkdir(parents=True)
    for wid,raw in world_bytes.items():
        _write_new(root/'worlds'/(wid+'.json'),raw)
    if split == 'heldout':
        _write_new(root/plan['development_plan_file'],dev_raw)
        _write_new(root/plan['selection_receipt_file'],receipt_raw)
    _write_new(root/'frozen_plan.json',(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    print(json.dumps(dict(root=str(root), split=split, runs=len(plan['runs']), worlds=len(plan['world_ids']),
                         selected_candidate=selected, manifest_sha256=plan['manifest_sha256'])))
    return plan


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--split',choices=list(STAGE_SECONDS),required=True)
    parser.add_argument('--development-root')
    parser.add_argument('--selection-receipt')
    args=parser.parse_args(argv)
    freeze(args.root,args.split,development_root=args.development_root,selection_receipt=args.selection_receipt)


if __name__=='__main__':
    main()
