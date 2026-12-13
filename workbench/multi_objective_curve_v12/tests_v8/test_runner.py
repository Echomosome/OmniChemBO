"""Bounded correctness fixtures; these are not performance benchmark results."""
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from curve_opt.space import make_space
from prebench.runner import run_one as legacy_run
from v8bench import runner
from v8bench.orchestrate import _validate_terminal


@pytest.fixture
def world():
    frame = make_space()
    row = np.arange(len(frame), dtype=float)
    # Full legal pool but deliberately simple synthetic correctness fixture.
    truth = 10 + 30 * (1 + np.sin(row[:, None] / 127)) / 2 + np.arange(5)[None] * 8
    return dict(schema='synthetic-curve-world-v1', world_id='runner_fixture',
                family='fixture', world_seed=0, conditions=frame.to_dict('records'),
                times=[40, 60, 80, 100, 120], truth=truth.tolist())


def _science(value):
    if isinstance(value, dict):
        return {key: _science(item) for key, item in value.items()
                if not key.endswith('_seconds') and key != 'peak_rss_mb'}
    if isinstance(value, list):
        return [_science(item) for item in value]
    return value


def test_exact_v7_control_parity_full_pool(tmp_path, world):
    spec = dict(model='ordinary', policy='curve_nehvi', variant='v7_control',
                rounds=2, batch_size=1, seed=7000, fit_steps=0, mc_samples=8,
                initialization='coverage_maximin', initial_n=12, noise='moderate')
    legacy = legacy_run(world, spec, tmp_path / 'old.json', 'a' * 64)
    current = runner.run_one(world, spec, tmp_path / 'new.json', 'a' * 64)
    assert legacy['status'] == current['status'] == 'completed'
    assert legacy['initial_indices'] == current['initial_indices']
    assert legacy['selected_indices'] == current['selected_indices']
    assert legacy['observation_table_sha256'] == current['observation_table_sha256']
    assert _science(legacy['metrics']) == _science(current['metrics'])
    assert _science(legacy['events']) == _science(current['events'])
    assert current['events'][2]['diagnostics']['candidate_pool_size'] == 2148
    assert current['events'][2]['diagnostics']['acquisition']['candidate_subsampling'] is False
    assert len(current['round_checkpoints']) == 2
    previous = None
    for item in current['round_checkpoints']:
        path = tmp_path / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        checkpoint = json.loads(path.read_text())
        assert checkpoint['previous_checkpoint_sha256'] == previous
        assert len(checkpoint['events']) == 2 * item['round']
        assert len(checkpoint['metrics']) == item['round']
        assert 'truth' not in checkpoint and 'observations_table' not in checkpoint
        previous = item['sha256']
    assert _validate_terminal(tmp_path / 'new.json')['status'] == 'completed'
    with pytest.raises(FileExistsError):
        runner.run_one(world, spec, tmp_path / 'new.json', 'a' * 64)


def test_new_policy_dispatch_keeps_observed_only_targets(monkeypatch, tmp_path, world):
    captured = {}
    observed = np.asarray(world['truth']) + 1.5
    monkeypatch.setitem(sys.modules, 'prebench.worlds', SimpleNamespace(
        noise_table=lambda *args, **kwargs: observed.copy()))

    class GP:
        def __init__(self, **kwargs):
            captured['gp_kwargs'] = kwargs
            self.diagnostics = {'mock': True}
        def fit(self, X, y, tube_ids=None):
            captured.update(X=X, y=y, tube_ids=tube_ids)
            return self

    def suggest(gp, X, q, X_baseline, **kwargs):
        captured.update(candidate_count=len(X), baseline=X_baseline, options=kwargs)
        return list(range(q)), {'steps': []}

    monkeypatch.setitem(sys.modules, 'curve_opt.models', SimpleNamespace(CurveGP=GP))
    monkeypatch.setitem(sys.modules, 'v8opt.acquisition', SimpleNamespace(suggest=suggest))
    result = runner.run_one(world, dict(model='ordinary', policy='curve_log_softplus',
                            variant='smooth_240', tau_pp=.5, fit_steps=240,
                            batch_size=1, rounds=2, seed=7000), tmp_path / 'new.json', 'b' * 64)
    assert result['status'] == 'completed', result.get('traceback')
    assert captured['gp_kwargs']['steps'] == 240
    assert captured['gp_kwargs']['seed'] == (7000 + 100003 * 2) % (2**31 - 1)
    assert captured['options']['tau_pp'] == .5
    assert captured['options']['policy'] == 'curve_log_softplus'
    assert captured['candidate_count'] == 2160 - 12
    assert np.array_equal(captured['y'], observed[result['initial_indices']].reshape(-1))
    assert captured['X'].shape == (60, 7)
    assert len(captured['tube_ids']) == 60


def test_checkpoint_write_error_is_terminal_failure(monkeypatch, tmp_path, world):
    def fail(*args, **kwargs):
        raise OSError('injected disk failure')
    monkeypatch.setattr(runner, '_round_checkpoint', fail)
    result = runner.run_one(world, dict(model='random', rounds=1), tmp_path / 'fail.json', 'c' * 64)
    assert result['status'] == 'failed'
    assert 'injected disk failure' in result['error']
    proof = json.loads((tmp_path / 'fail.terminal.json').read_text())
    assert proof['status'] == 'failed'
    assert proof['rounds_completed'] == 1


def test_atomic_replace_is_bounded_and_preserves_failed_temp(monkeypatch, tmp_path):
    calls = []
    def fail(*args):
        calls.append(args)
        raise PermissionError('injected permission failure')
    monkeypatch.setattr(runner.os, 'replace', fail)
    with pytest.raises(PermissionError):
        runner._atomic_json(tmp_path / 'state.json', {'value': 1})
    assert len(calls) == 3
    retained = list(tmp_path.glob('state.json.*.tmp'))
    assert len(retained) == 1
    assert json.loads(retained[0].read_text()) == {'value': 1}


def test_completed_flag_requires_independent_proof(tmp_path):
    out = tmp_path / 'run.json'
    out.write_text(json.dumps({'status': 'completed', 'metrics': []}))
    with pytest.raises(ValueError, match='lacks terminal proof'):
        _validate_terminal(out)
