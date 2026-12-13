"""Literal UI fixtures only: no GP fit, synthetic world or optimizer is run."""
import copy

import numpy as np
import pytest

from curve_opt.dashboard import normalize_run, paired_comparison, progress_frame, replay_state
from curve_opt.space import make_space


def fixture(model='ordinary', seed=31):
    return {
        'schema': 'curve-run-v7-rebuilt', 'status': 'completed',
        'manifest_sha256': 'frozen-fixture', 'reference_kind': 'synthetic_latent',
        'world_id': 'literal-ui-fixture', 'seed': seed,
        'conditions': make_space().iloc[:2].to_dict('records'),
        'truth': [[10., 20., 30., 40., 50.], [60., 70., 80., 90., 95.]],
        'observations_table': [[11., 19., 33., 41., 47.], [61., 69., 83., 91., 92.]],
        'config': {'mode': 'models', 'model': model, 'rounds': 1, 'seed': seed,
                   'policy': 'curve_nehvi', 'noise': 'moderate'},
        'events': [{'kind': 'propose', 'round': 1, 'indices': [0]},
                   {'kind': 'reveal', 'round': 1, 'indices': [0]}],
    }


def test_noisy_replay_does_not_reveal_latent_or_unselected_values():
    run = fixture()
    original = copy.deepcopy(run)
    assert np.isnan(replay_state(run, 0)['known']).all()
    state = replay_state(run, 1)
    np.testing.assert_array_equal(state['known'][0], run['observations_table'][0])
    assert np.isnan(state['known'][1]).all()
    assert progress_frame(run).iloc[-1]['best_yield'] == 47.
    assert progress_frame(run, evaluator=True).iloc[-1]['best_yield'] == 50.
    assert run == original


def test_missing_noisy_table_fails_closed_and_legacy_is_unchanged():
    run = fixture()
    del run['observations_table']
    with pytest.raises(ValueError, match='observations_table'):
        normalize_run(run)
    del run['reference_kind']
    np.testing.assert_array_equal(replay_state(run, 1)['known'][0], run['truth'][0])
    assert progress_frame(run).iloc[-1]['best_yield'] == 50.


def test_paired_metrics_use_latent_and_require_matched_noise():
    runs = [fixture(), fixture('signed')]
    rows, info = paired_comparison(runs)
    assert info['synthetic'] and info['goal_yield'] == 95.
    assert rows['best_yield'].tolist() == [50., 50.]
    runs[1]['observations_table'][0][0] += 1
    with pytest.raises(ValueError, match='观测 / 噪声表不一致'):
        paired_comparison(runs)


def test_independent_seeds_may_use_different_matched_noise():
    runs = [fixture('ordinary', 31), fixture('signed', 31),
            fixture('ordinary', 32), fixture('signed', 32)]
    for run in runs[2:]:
        run['observations_table'][0][0] += 1
    rows, info = paired_comparison(runs)
    assert info['common_seeds'] == [31, 32]
    assert len(rows) == 4
