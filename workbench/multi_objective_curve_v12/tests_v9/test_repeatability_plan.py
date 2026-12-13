"""Read-only plan checks: no GP fitting, world generation, benchmark or freeze."""
import hashlib
from pathlib import Path
from collections import Counter

import pytest

from v9repeat import freeze as module

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'v9_results/heldout'


@pytest.fixture
def plan():
    return module.build_plan(ROOT, ORIGINAL, created_utc='2026-10-04T00:00:00Z')


def test_deterministic_seeds_are_global_unique_fresh_and_paired(plan):
    all_seeds = [seed for values in plan['seeds_by_world'].values() for seed in values]
    assert len(all_seeds) == len(set(all_seeds)) == 160
    assert not set(all_seeds) & module.EXCLUDED_OLD_SEEDS
    assert all(0 <= seed < 2**31 for seed in all_seeds)
    pairs = {}
    for job in plan['runs']:
        key = job['world_id'], job['replicate']
        pairs.setdefault(key, []).append(job)
        raw = (module.NAMESPACE + '\0' + job['world_id'] + '\0' + str(job['replicate'])).encode('utf-8')
        assert job['spec']['seed'] == int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % 2**31
    assert len(pairs) == 160
    for jobs in pairs.values():
        assert len(jobs) == 2
        assert {job['spec']['variant'] for job in jobs} == set(module.ARMS)
        assert len({job['spec']['seed'] for job in jobs}) == 1
    assert plan['distinct_seeds_do_not_guarantee_distinct_initial_sets'] is True


def test_matrix_preserves_algorithm_and_budget_without_old_outcomes(plan):
    original, _ = module.read_original(ROOT, ORIGINAL)
    assert len(plan['runs']) == 320 and len(plan['world_ids']) == 8
    assert Counter(job['world_id'] for job in plan['runs']) == Counter({wid:40 for wid in plan['world_ids']})
    assert len({job['run_id'] for job in plan['runs']}) == 320
    for job in plan['runs']:
        arm = job['spec']['variant']
        assert {k:v for k,v in job['spec'].items() if k!='seed'} == {
            k:v for k,v in original['variants'][arm].items() if k!='seed'}
        assert all(job['spec'][k] == value for k,value in module.COMMON.items())
        assert job['timeout_seconds'] == 600
    assert plan['worlds_sha256'] == original['worlds_sha256']
    assert 'not a new blind-world holdout' in plan['inference_protocol']['scope']
    assert 'Do not pool' in plan['inference_protocol']['old_repetitions']
    assert not {'results', 'old_results', 'scores'} & set(plan)


def test_all_original_sources_and_world_bytes_match_frozen_hashes(plan):
    original, raw = module.read_original(ROOT, ORIGINAL)
    assert len(plan['original_v9_scientific_source_sha256']) == 13
    assert len(plan['scientific_source_sha256']) == 15
    assert plan['original_v9_scientific_source_sha256'] == original['scientific_source_sha256']
    for rel, expected in plan['scientific_source_sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == expected
    for wid, expected in plan['worlds_sha256'].items():
        assert hashlib.sha256((ORIGINAL/'worlds'/(wid+'.json')).read_bytes()).hexdigest() == expected
    assert plan['original_v9_plan_file_sha256'] == hashlib.sha256(raw).hexdigest()
    assert plan['manifest_sha256'] == module.canonical({k:v for k,v in plan.items() if k!='manifest_sha256'})


def test_changed_original_source_is_refused_before_any_freeze(monkeypatch):
    real_sha = module.sha
    monkeypatch.setattr(module, 'sha', lambda path: '0'*64 if Path(path) == ROOT/'v9opt/models.py' else real_sha(path))
    with pytest.raises(ValueError, match='scientific source changed'):
        module.build_plan(ROOT, ORIGINAL)


def test_seed_collisions_and_old_seed_do_not_trigger_redraw(monkeypatch):
    calls=[]
    def repeated(wid, rep):
        calls.append((wid,rep))
        return 42
    monkeypatch.setattr(module,'seed_for', repeated)
    with pytest.raises(ValueError, match='collision'):
        module.seed_map(['a'])
    assert len(calls) == 20
    monkeypatch.setattr(module, 'seed_for', lambda wid, rep: 9400 if rep == 1 else rep)
    with pytest.raises(ValueError, match='excluded old seed'):
        module.seed_map(['a'])
