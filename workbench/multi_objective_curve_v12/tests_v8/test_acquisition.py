"""Finite algebra / API fixtures; no performance benchmark or kinetic world."""
import inspect
import math

import numpy as np
import pytest
import torch

from curve_opt.acquisition import _PosteriorCache, _envelope, _grid_hv, _normal_samples
from curve_opt.models import CurveGP
from v8opt.acquisition import (
    _SmoothPosteriorCache, log_softplus_positive, score_envelopes, suggest,
)


def fixture_curves():
    x = np.zeros((5, 5, 7))
    for i in range(5):
        x[i, :, :5] = np.array([i / 4., .25 + i / 8., .5, .5, .25])
        x[i, :, 5] = np.linspace(0., 1., 5)
        x[i, :, 6] = i % 4
    return x


@pytest.fixture(scope="module")
def tiny_gp():
    torch.set_num_threads(1)
    x = fixture_curves()
    # The zero-update model initializes a genuine exact GP but does not run an
    # optimizer. The handwritten outcomes are not a synthetic reaction study.
    return CurveGP(steps=0).fit(x[:2].reshape(-1, 7),
                              [10., 25., 35., 37., 36., 15., 30., 33., 40., 38.])


def test_hard_grid_gain_matches_union_hypervolume():
    base = torch.tensor([[[50., 20., 30., 20., 10.]],
                         [[10., 20., 30., 40., 50.]]], dtype=torch.double)
    candidates = torch.tensor([[[10., 60., 20., 80., 20.]],
                               [[60., 10., 5., 5., 5.]]], dtype=torch.double)
    base_env = _envelope(base)
    candidate_env = candidates.clamp_min(0.).cummax(-1).values / 100.
    _, hard = score_envelopes(base_env, candidate_env)
    union_gain = _grid_hv(torch.cat([base, candidates], dim=1)) - _grid_hv(base)
    # Draw1: .2*.1+.2*.1+.2*.3+.1*.3=.13; draw2: .29.
    assert torch.allclose(union_gain, torch.tensor([.13, .29], dtype=torch.double), atol=1e-14)
    assert hard.item() == pytest.approx(union_gain.mean().item(), abs=1e-14)


def test_softplus_hv_bound_and_sharp_temperature_limit():
    base_env = torch.tensor([[0., .2, .5, .5, .8], [.1, .3, .5, .7, .9]], dtype=torch.double)
    candidate_env = torch.tensor([
        [[0., .2, .5, .5, .8], [0., .1, .2, .3, .4], [.2, .4, .6, .8, 1.]],
        [[.1, .3, .5, .7, .9], [.0, .0, .1, .1, .2], [.2, .4, .6, .8, 1.]],
    ], dtype=torch.double)
    log_score, hard = score_envelopes(base_env, candidate_env, tau_pp=.5)
    excess = log_score.exp() - hard
    bound = .9 * .005 * math.log(2.)
    assert bool((excess >= -1e-14).all())
    assert bool((excess <= bound + 1e-14).all())
    assert excess[0].item() == pytest.approx(bound, abs=1e-14)
    sharp, _ = score_envelopes(base_env, candidate_env, tau_pp=1e-7)
    assert torch.allclose(sharp.exp(), hard, atol=.9e-9 * math.log(2.) + 1e-14, rtol=0)


def test_extreme_negative_log_scores_remain_finite_and_ordered():
    margin = torch.tensor([-10000., -1000., -100., -10., -1., 0., 1., 10000.], dtype=torch.double)
    result = log_softplus_positive(margin, tau_pp=.5)
    assert bool(torch.isfinite(result).all())
    assert bool((result.diff() > 0).all())
    assert result[0].item() == pytest.approx(-2000000. + math.log(.005))
    # A hard-zero MC fixture can still be ranked by its smooth approximation.
    base = torch.ones((2, 5), dtype=torch.double)
    candidate = torch.tensor([[[0.] * 5, [.1] * 5]] * 2, dtype=torch.double)
    smooth, hard = score_envelopes(base, candidate)
    assert bool((hard == 0).all())
    assert bool(torch.isfinite(smooth).all())
    assert smooth[1] > smooth[0]


def test_chunk_invariance_and_hard_diagnostics_match_v7(tiny_gp):
    x = torch.tensor(fixture_curves(), dtype=torch.double)
    with torch.no_grad():
        a = _SmoothPosteriorCache(tiny_gp.model, x[2:], chunk_size=1)
        b = _SmoothPosteriorCache(tiny_gp.model, x[2:], chunk_size=3)
        baseline = x[:2].reshape(-1, 7)
        sa, za = a.score([1, 2], baseline, [0], 32, 901)
        sb, zb = b.score([1, 2], baseline, [0], 32, 901)
        assert np.allclose(sa, sb, atol=1e-8, rtol=1e-8)
        assert za == zb
        old = _PosteriorCache(tiny_gp.model, x[2:], chunk_size=2)
        _, z_old = old.score([1, 2], baseline, [0], 32, 901)
        assert za == z_old


def test_joint_baseline_pending_samples_match_full_posterior(tiny_gp):
    """Exact Cholesky block conditioning agrees with one full joint GP draw."""
    x = torch.tensor(fixture_curves(), dtype=torch.double)
    baseline, candidates = x[:2].reshape(-1, 7), x[2:]
    with torch.no_grad():
        cache = _SmoothPosteriorCache(tiny_gp.model, candidates, chunk_size=2)
        values, zeros = cache.score([1], baseline, [0], 32, 121)
        joint_x = torch.cat([baseline, candidates[0], candidates[1]], dim=0)
        posterior = tiny_gp.model.posterior(joint_x)
        # Ordering is baseline followed by whole pending curve followed by
        # candidate, exactly as the conditional sampler constructs its blocks.
        mean = posterior.mean.squeeze(-1)
        root = torch.linalg.cholesky(posterior.mvn.covariance_matrix)
        z = _normal_samples(32, len(joint_x), 121)
        draws = mean + z @ root.T
        base_env = _envelope(draws[:, :-5].reshape(32, -1, 5))
        cand_env = draws[:, None, -5:].clamp_min(0.).cummax(-1).values / 100.
        expected, hard = score_envelopes(base_env, cand_env)
        assert values[0] == pytest.approx(expected[0].item(), abs=1e-7)
        assert zeros == int((hard == 0).sum())


def test_whole_pool_feasibility_diagnostics_and_no_truth_input(tiny_gp):
    x = fixture_curves()
    calls = []
    def allowed(indices):
        calls.append(indices.copy())
        return 1 not in indices
    indices, diagnostics = suggest(tiny_gp, x[2:], 3, x[:2].reshape(-1, 7),
                                   seed=7, mc_samples=8, allowed_callback=allowed, chunk_size=2)
    assert set(indices) == {0, 2}
    assert diagnostics["selected_tubes"] == 2
    assert diagnostics["candidate_pool_size"] == 3
    assert diagnostics["candidate_subsampling"] is False
    assert any(len(call) == 2 for call in calls)
    assert diagnostics["tau_pp"] == .5
    assert diagnostics["tau_normalized"] == .005
    assert diagnostics["raw_hard_mc_zero_count"] == diagnostics["all_mc_zero_count"]
    for step in diagnostics["steps"]:
        assert step["log_score_spread"] >= 0
        assert 1 <= step["exact_max_score_ties"] <= step["max_score_ties"]
        assert step["raw_hard_all_candidates_zero"] == (step["all_mc_zero_count"] == step["eligible_candidates"])
    params = set(inspect.signature(suggest).parameters)
    assert params == {"gp", "candidate_X", "q", "X_baseline", "seed", "mc_samples", "policy", "allowed_callback", "chunk_size", "tau_pp"}


@pytest.mark.parametrize("tau", [0, -.5, float("nan"), float("inf"), True])
def test_invalid_temperature_rejected(tau):
    with pytest.raises(ValueError, match="tau_pp"):
        log_softplus_positive(torch.tensor([0.], dtype=torch.double), tau)
