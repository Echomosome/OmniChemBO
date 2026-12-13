"""Freeze declared v9 development/heldout matrices before their model runs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

FAMILIES = ['fast_plateau', 'slow_high_yield', 'transient_degradation', 'induction_regime']
WORLD_SEEDS = {
    'development': {f: [91001+i] for i, f in enumerate(FAMILIES)},
    'heldout': {f: [101001+1000*i, 101002+1000*i] for i, f in enumerate(FAMILIES)},
}
SEEDS = {'development': [9300], 'heldout': [9400, 9401, 9402]}
VARIANTS = {
    'random': ('random', 'curve_nehvi', 60),
    'ordinary_legacy60': ('ordinary', 'curve_nehvi', 60),
    'ordinary_legacy240': ('ordinary', 'curve_nehvi', 240),
    'joint_time240': ('joint_time', 'curve_nehvi', 240),
    'rolemix_legacy60': ('role_mix', 'curve_nehvi', 60),
    'rolemix_legacy240': ('role_mix', 'curve_nehvi', 240),
    'rolemix_smooth240': ('role_mix', 'curve_log_softplus', 240),
    'fusion240': ('time_fusion', 'curve_nehvi', 240),
}
SOURCES = ['prebench/worlds.py', 'prebench/runner.py', 'curve_opt/runner.py',
           'curve_opt/models.py', 'curve_opt/acquisition.py', 'curve_opt/space.py',
           'curve_opt/metrics.py', 'v8opt/acquisition.py',
           'v9opt/models.py', 'v9opt/strategy.py', 'v9bench/runner.py',
           'v9bench/orchestrate.py', 'v9bench/freeze.py']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def write_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

def freeze(root, split):
    from prebench.worlds import make_world
    from v9bench.runner import validate_spec
    source = Path(__file__).resolve().parents[1]
    root = Path(root)
    if root.exists():
        raise FileExistsError('Refusing to overwrite a frozen campaign: '+str(root))
    registry = json.loads((source/'provenance/v7_baseline_sources.json').read_text())
    for rel, expected in registry['sha256'].items():
        if sha(source/rel) != expected or sha(source/registry['reference_root']/rel) != expected:
            raise ValueError('Original v7 baseline bytes changed: '+rel)
    hashes = {rel: sha(source/rel) for rel in SOURCES}
    root.mkdir(parents=True)
    (root/'worlds').mkdir()
    world_hashes, metadata = {}, {}
    for family in FAMILIES:
        for world_seed in WORLD_SEEDS[split][family]:
            world = make_world(family, world_seed)
            wid = world['world_id']
            path = root/'worlds'/(wid+'.json')
            write_new(path, world)
            world_hashes[wid] = sha(path)
            metadata[wid] = dict(family=family, world_seed=world_seed, split=split)
    specs = {}
    for variant, (model, policy, steps) in VARIANTS.items():
        specs[variant] = validate_spec(dict(variant=variant, model=model, policy=policy,
            fit_steps=steps, tau_pp=0.5, mc_samples=128, initial_n=12,
            initialization='coverage_maximin', batch_size=10, rounds=4,
            domain='free', noise='moderate', settings={}, seed=SEEDS[split][0]))
    jobs = []
    # Paired blocks interleaved by world/repetition, never by outcome.
    for wid in metadata:
        for seed in SEEDS[split]:
            for variant, template in specs.items():
                spec = dict(template, seed=seed)
                rid = f'{wid}__{variant}__s{seed}'
                jobs.append(dict(run_id=rid, world_id=wid, spec=spec,
                                 comparisons=['variants'], timeout_seconds=600))
    plan = dict(schema='v9-synthetic-paired-campaign-v1',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), split=split,
        worlds=list(metadata), world_ids=list(metadata), world_metadata=metadata,
        worlds_sha256=world_hashes, seeds=SEEDS[split], variants=specs, runs=jobs,
        scientific_source_sha256=hashes, hard_timeout_seconds=600,
        baseline_registry='provenance/v7_baseline_sources.json',
        original_v7_source_sha256=registry['sha256'],
        protocol_sha256=sha(source/'docs/V9_FROZEN_DESIGN.md'),
        primary=dict(metric='hvr', round=4, candidate='joint_time240',baseline='ordinary_legacy240'),
        inference_protocol=dict(unit='independent parameter world',
            within_world='average all three paired replicate differences for heldout',
            between_world='equal mean across eight worlds, paired t95 interval; four fixed families, two worlds each',
            scope='approximate uncertainty in the finite synthetic design; not real chemistry generalization',
            exploratory='all other comparisons unadjusted',
            failure_policy='show every failure; strict common complete panel; never impute zero or silently retry'),
        fixed_before_development_performance=dict(tau_pp=0.5, fit_steps=[60,240], mc_samples=128, new_kernels=['joint_time','time_fusion'],
            tuning=False, dev_use='correctness and resource feasibility only'),
        provenance='Synthetic new analytic parameter worlds; no DFT or chemical measurements; unchanged v7/v8 components rerun as paired controls',
        same_rounds_and_tubes='initial12 counts as round1; q10 rounds2-4; 42tubes and210samples',
        unchanged_fields=['baseline kernel architectures','priors','likelihood','Adam lr0.05','five nominal times','noise generator','initialization','candidate pool'],
        shared_optimizer='v9opt.strategy.propose_batch',
        secondary_contrasts=[['ordinary_legacy240','ordinary_legacy60'], ['rolemix_legacy240','rolemix_legacy60'], ['rolemix_smooth240','rolemix_legacy240'], ['fusion240','rolemix_legacy240'], ['joint_time240','random']])
    plan['manifest_sha256'] = canonical(plan)
    write_new(root/'frozen_plan.json', plan)
    print(json.dumps(dict(root=str(root), split=split, runs=len(jobs), worlds=len(metadata),
                         manifest_sha256=plan['manifest_sha256'])))
    return plan

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--split',choices=list(SEEDS),required=True)
    args=parser.parse_args()
    freeze(args.root,args.split)

if __name__=='__main__':
    main()
