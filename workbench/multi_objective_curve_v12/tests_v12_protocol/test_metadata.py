"""Pure metadata and fake-process contracts; no world generation or GP fitting."""
from copy import deepcopy
import ast
import json
from pathlib import Path
import pytest
from v12bench import freeze as f


def _rows(seconds=1.):
    return [dict(run_id=j['run_id'],variant=j['spec']['variant'],status='completed',valid=True,wall_seconds=seconds)
            for j in f.build_design('development')['runs']]


def test_complete_matrix_and_pairing():
    for split,n,nw,nrep in [('development',44,4,1),('heldout',528,16,3)]:
        p=f.build_design(split)
        assert len(p['runs'])==n and len(p['world_ids'])==nw
        assert p['replicates']==list(range(1,nrep+1))
        assert list(p['variants'])==list(f.VARIANTS) and len(f.CORE_VARIANTS)==8
        for wid in p['world_ids']:
            for rep in p['replicates']:
                rows=[r for r in p['runs'] if r['world_id']==wid and r['replicate']==rep]
                assert len(rows)==11 and len({r['spec']['seed'] for r in rows})==1


def test_exact_arm_components_and_budget():
    for p in f.build_design('development')['variants'].values():
        assert (p['initial_n'],p['batch_size'],p['rounds'],p['domain'])==(12,10,4,'free')
        assert (p['mc_samples'],p['fit_steps'],p['fit_method'],p['polish_evals'])==(128,240,'adam',0)
    assert f.VARIANTS['role_mix_qlognehvi240'][:2]==('role_mix','pareto')
    assert f.VARIANTS['role_mix_endpoint240'][:2]==('role_mix','endpoint')
    assert f.VARIANTS['random'][:2]==('random','curve_nehvi')


def test_fresh_seed_world_registries():
    maps=f.all_seed_registries()
    seeds=[s for p in maps.values() for values in p.values() for s in values]
    assert len(seeds)==52 and len(set(seeds))==52 and not(set(seeds)&f.previous_optimization_seeds())
    worlds={w for p in maps.values() for w in p}
    assert len(worlds)==20 and not(worlds&set(f.excluded_world_ids()))
    assert f.world_metadata('development')['fast_plateau_w611001']['world_seed']==611001
    assert 'induction_regime_w714004' in f.world_metadata('heldout')


def test_bad_replicate_rejected():
    for value in [0,2,True,1.5]:
        with pytest.raises(ValueError): f.seed_for('development','world',value)


def test_gate_all_arms_not_performance_selection():
    r=f.gate_summary(_rows(2.))
    assert r['status']=='proceed' and r['selected_variants']==list(f.VARIANTS)
    assert r['resource_estimate_seconds']==1.5*48*22/6+600
    assert r['performance_selection'] is False


def test_gate_uses_each_arm_maximum():
    rows=_rows(2.);rows[0]['wall_seconds']=7.
    r=f.gate_summary(rows)
    assert r['arm_max_seconds'][f.BASELINE]==7
    assert r['resource_estimate_seconds']==1.5*48*27/6+600


def test_gate_incomplete_and_runtime_stop_no_pruning():
    rows=_rows();rows[0].update(status='timeout',valid=False)
    result=f.gate_summary(rows)
    assert result['status']=='stop' and result['selected_variants']==[] and result['resource_estimate_seconds'] is None
    rows=_rows(200)
    result=f.gate_summary(rows)
    assert result['status']=='stop' and result['all_arms_complete'] and result['selected_variants']==[]


def test_gate_strict_boundary():
    t=(14400-600)/(1.5*48*11/6)
    assert f.gate_summary(_rows(t))['status']=='stop'
    assert f.gate_summary(_rows(t-.001))['status']=='proceed'


def test_gate_rejects_missing_duplicate_nonfinite_and_forged_summary():
    rows=_rows()
    with pytest.raises(ValueError): f.gate_summary(rows[:-1])
    with pytest.raises(ValueError): f.gate_summary(rows+[rows[0]])
    for value in [float('inf'),float('nan'),True,-1]:
        bad=deepcopy(rows);bad[0]['wall_seconds']=value
        assert f.gate_summary(bad)['status']=='stop'
    receipt=dict(f.gate_summary(rows),schema='v12-development-gate-v1',development_manifest_sha256='x',
                 input_file_sha256={'x':'y'},model_fits=0,benchmark_runs=0,performance_values_read=False)
    assert f.validate_gate_receipt(receipt)
    receipt['resource_estimate_seconds']=0
    with pytest.raises(ValueError): f.validate_gate_receipt(receipt)


def test_plan_mutation_and_original_source_hashes():
    p=dict(schema='v12-paired-campaign-v1',split='development',**f.build_design('development'),**f._fixed_metadata('development'))
    p['manifest_sha256']=f.canonical(p)
    assert f.validate_plan(p)
    p['variants'][f.BASELINE]['mc_samples']=32
    p['manifest_sha256']=f.canonical({k:v for k,v in p.items() if k!='manifest_sha256'})
    with pytest.raises(ValueError): f.validate_plan(p)
    original,_=f.original_sources(Path(__file__).resolve().parents[1])
    assert original['schema']=='v11-paired-campaign-v1'


def test_orchestrator_bounded_helpers_without_importing_runner():
    path=Path(__file__).resolve().parents[1]/'v12bench/orchestrate.py'
    tree=ast.parse(path.read_text())
    names={'_budget_reason','_remaining_limit','_relative_path'}
    subset=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    import time
    env={'Path':Path,'time':time}
    exec(compile(subset,str(path),'exec'),env)
    assert env['_remaining_limit'](100,1200,now=70)==30
    assert env['_remaining_limit'](100,1200,now=101)==0
    assert env['_budget_reason'](Path('/nonexistent'),100,now=101)=='stage_budget'
    with pytest.raises(ValueError): env['_relative_path']('../unsafe')


def test_gate_does_not_parse_performance_or_allow_partial_launch():
    source=Path(f.__file__).read_text(); tree=ast.parse(source)
    gate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='development_gate')
    strings=[n.value for n in ast.walk(gate) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    assert not any(s in ('hvr','metrics','events','observed_y','latent_y') for s in strings)
    orchestrator=(Path(f.__file__).parent/'orchestrate.py').read_text()
    assert 'automatic_retries=0' in orchestrator and "'-m', 'v12bench.runner'" in orchestrator
    assert 'hard_limit != 1200' in orchestrator and 'refusing automatic resume or retry' in orchestrator
