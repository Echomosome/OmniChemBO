"""Finite correctness fixtures, never benchmark performance evidence."""
import hashlib
import json

import numpy as np
import pytest

from curve_opt.space import make_space
from prebench.runner import run_one as legacy_run
from v9bench import runner
from v9bench.orchestrate import _validate_terminal


@pytest.fixture
def world():
    frame = make_space()
    row = np.arange(len(frame), dtype=float)
    truth = 10 + 30 * (1 + np.sin(row[:, None] / 127)) / 2 + np.arange(5)[None] * 8
    return dict(schema='synthetic-curve-world-v1', world_id='runner_fixture',
                family='fixture', world_seed=0, conditions=frame.to_dict('records'),
                times=[40, 60, 80, 100, 120], truth=truth.tolist())


def _science_metrics(value):
    if isinstance(value, dict):
        return {key: _science_metrics(item) for key, item in value.items()
                if not key.endswith('_seconds') and key != 'peak_rss_mb'}
    if isinstance(value, list):
        return [_science_metrics(item) for item in value]
    return value


def test_old_control_exact_selection_and_metrics(tmp_path, world):
    spec = dict(model='ordinary', policy='curve_nehvi', variant='control_fixture',
                rounds=2, batch_size=1, seed=9000, fit_steps=0, mc_samples=8,
                initialization='coverage_maximin', initial_n=12, noise='moderate')
    old = legacy_run(world, spec, tmp_path / 'old.json', 'a' * 64)
    new = runner.run_one(world, spec, tmp_path / 'new.json', 'a' * 64)
    assert old['status'] == new['status'] == 'completed', new.get('traceback')
    assert old['initial_indices'] == new['initial_indices']
    assert old['selected_indices'] == new['selected_indices']
    assert old['observation_table_sha256'] == new['observation_table_sha256']
    assert _science_metrics(old['metrics']) == _science_metrics(new['metrics'])
    assert new['events'][2]['diagnostics']['candidate_pool_size'] == 2148
    assert new['events'][2]['diagnostics']['acquisition']['candidate_subsampling'] is False
    previous = None
    for item in new['round_checkpoints']:
        proofpath = tmp_path / item['path']
        assert hashlib.sha256(proofpath.read_bytes()).hexdigest() == item['sha256']
        proof = json.loads(proofpath.read_text())
        assert proof['schema'] == 'curve-v9-round-proof-v1'
        assert proof['previous_checkpoint_sha256'] == previous
        assert len(proof['events']) == 2 * item['round']
        assert len(proof['metrics']) == item['round']
        assert 'truth' not in proof and 'observations_table' not in proof
        previous = item['sha256']
    assert _validate_terminal(tmp_path / 'new.json')['status'] == 'completed'
    with pytest.raises(FileExistsError):
        runner.run_one(world, spec, tmp_path / 'new.json', 'a' * 64)


def test_shared_dispatch_receives_only_revealed_targets(monkeypatch, tmp_path, world):
    from v9opt import strategy
    captured = {}
    def fake(**kwargs):
        captured.update(kwargs)
        return list(range(kwargs['q'])), {'fit': {'mock': True}, 'acquisition': {'steps': []},
             'fit_seconds': 0.0, 'acquisition_seconds': 0.0, 'strategy': kwargs['settings']}
    monkeypatch.setattr(strategy, 'propose_batch', fake)
    result = runner.run_one(world, dict(model='joint_time', policy='curve_nehvi',
                            variant='joint_fixture', fit_steps=240, batch_size=1,
                            rounds=2, seed=9000), tmp_path / 'shared.json', 'b' * 64)
    assert result['status'] == 'completed', result.get('traceback')
    assert captured['settings']['model'] == 'joint_time'
    assert captured['settings']['fit_steps'] == 240
    assert captured['seed'] == (9000 + 100003 * 2) % (2**31 - 1)
    assert len(captured['candidate_X']) == 2160 - 12
    observations = np.asarray(result['observations_table'])
    assert np.array_equal(captured['train_y'], observations[result['initial_indices']].reshape(-1))
    assert captured['train_X'].shape == (60, 7)
    assert len(captured['tube_ids']) == 60
    assert not {'truth', 'world', 'observations_table'} & set(captured)


def test_measured_replay_preserves_values_and_provenance(monkeypatch, tmp_path, world):
    from v9opt import strategy
    frame = make_space().groupby('electrode', sort=False).head(5).reset_index(drop=True)
    table = np.linspace(5, 85, len(frame)*5).reshape(len(frame), 5)
    measured = dict(schema='measured-curve-world-v1', world_id='measured_fixture',
                    conditions=frame.to_dict('records'), times=world['times'], truth=table.tolist())
    def fake(**kwargs):
        return list(range(kwargs['q'])), {'fit': {}, 'acquisition': {'steps': []},
             'fit_seconds': 0.0, 'acquisition_seconds': 0.0, 'strategy': kwargs['settings']}
    monkeypatch.setattr(strategy, 'propose_batch', fake)
    result = runner.run_one(measured, dict(model='joint_time', initial_n=4, batch_size=3,
                             rounds=2, noise='none'), tmp_path / 'measured.json', 'c'*64)
    assert result['status'] == 'completed', result.get('traceback')
    assert result['reference_kind'] == 'measured_lookup'
    assert np.array_equal(result['observations_table'], table)
    assert len(result['selected_indices']) == 7
    assert result['metrics'][-1]['reference_kind'] == 'measured_lookup'
    assert 'observed_argmax_latent_yield' not in result['metrics'][-1]
    for event in result['events']:
        if event['kind'] == 'reveal':
            assert 'latent_yields' not in event
            assert event['diagnostics']['yield_semantics'] == 'supplied measured values'
    bad = runner.run_one(measured, dict(noise='moderate'), tmp_path / 'bad.json', 'c'*64)
    assert bad['status'] == 'failed'
    assert 'noise=none' in bad['error']


def test_stop_creates_terminal_cancelled_without_fitting(tmp_path, world):
    (tmp_path / 'STOP').touch()
    result = runner.run_one(world, dict(model='random'), tmp_path / 'stop.json', 'd'*64)
    assert result['status'] == 'cancelled'
    assert result['metrics'] == []
    proof = json.loads((tmp_path / 'stop.terminal.json').read_text())
    assert proof['status'] == 'cancelled'
    assert proof['schema'] == 'curve-v9-terminal-proof-v1'


def test_write_failure_bounded_and_retains_tmp(monkeypatch, tmp_path):
    attempts=[]
    def fail(*args):
        attempts.append(args)
        raise PermissionError('fixture failure')
    monkeypatch.setattr(runner.os, 'replace', fail)
    with pytest.raises(PermissionError):
        runner._atomic_json(tmp_path / 'state.json', {'value': 1})
    assert len(attempts) == 3
    files = list(tmp_path.glob('state.json.*.tmp'))
    assert len(files) == 1 and json.loads(files[0].read_text()) == {'value': 1}


def test_snapshot_rejects_modified_plan_or_world_before_execution(tmp_path):
    from v9bench.orchestrate import _snapshot_plan
    from v9bench.freeze import canonical
    worlddir = tmp_path / 'worlds'
    worlddir.mkdir()
    (worlddir/'example.json').write_text('{"value":1}')
    code = tmp_path / 'code'
    code.mkdir()
    (code/'scientific.py').write_text('VALUE=1\n')
    plan = {'world_ids': ['example'],
            'worlds_sha256': {'example': hashlib.sha256((worlddir/'example.json').read_bytes()).hexdigest()},
            'scientific_source_sha256': {'scientific.py': hashlib.sha256((code/'scientific.py').read_bytes()).hexdigest()}}
    plan['manifest_sha256'] = canonical(plan)
    (tmp_path/'frozen_plan.json').write_text(json.dumps(plan))
    changed = dict(plan, extra='altered after freeze')
    with pytest.raises(ValueError, match='manifest'):
        _snapshot_plan(tmp_path, changed, code)
    (worlddir/'example.json').write_text('{"value":2}')
    with pytest.raises(ValueError, match='world bytes changed'):
        _snapshot_plan(tmp_path, plan, code)
    assert not (tmp_path/'execution_snapshot').exists()
