"""Bounded conditional-Gaussian arithmetic fixtures, not SMBO benchmarks."""
import inspect
import math

import numpy as np
import pytest
import torch

from curve_opt.models import CurveGP as LegacyGP
from curve_opt.acquisition import _PosteriorCache as LegacyCache
from v10opt.acquisition import _PosteriorCache, coordinate_rb_log_gain, suggest


def curves():
    x = np.zeros((6, 5, 7))
    for i in range(6):
        x[i, :, :5] = [i / 5., .1 + i / 8., .6, .3, .2 + i / 10.]
        x[i, :, 5] = np.linspace(0, 1, 5)
        x[i, :, 6] = i % 4
    return torch.tensor(x, dtype=torch.double)


Y = [10., 25., 35., 37., 36., 15., 30., 33., 40., 38.]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def tiny_gp():
    x = curves()
    return LegacyGP(steps=0, seed=11).fit(x[:2].reshape(-1, 7), Y)


def test_single_active_coordinate_reduces_to_analytic_ei_mixture():
    # Only coordinate 0 has meaningful uncertainty; the other four are far
    # below threshold with negligible variance. Averaging five conditional
    # expectations yields 1/5 analytic EI + 4/5 the original finite MC average.
    draws = torch.full((3, 1, 5), -100., dtype=torch.double)
    draws[:, 0, 0] = torch.tensor([.2, .6, .3], dtype=torch.double)
    means = torch.full_like(draws, -100.)
    means[..., 0] = .4
    root = torch.diag(torch.tensor([.2, 1e-8, 1e-8, 1e-8, 1e-8], dtype=torch.double))[None]
    log_gain, hard = coordinate_rb_log_gain(torch.full((3, 5), .5), draws, means, root)
    u = (.4 - .5) / .2
    ei = (.4 - .5) * .5 * math.erfc(-u / math.sqrt(2)) + .2 * math.exp(-u*u/2) / math.sqrt(2*math.pi)
    expected = .9 * (ei / 5 + 4 / 5 * (.1 / 3))
    assert log_gain.exp().item() == pytest.approx(expected, abs=1e-12)
    assert hard.item() == pytest.approx(.9 * .1 / 3, abs=1e-12)


def test_conditional_identity_matches_large_direct_gaussian_fixture():
    # One static two-candidate Gaussian integral with a fixed baseline. No GP,
    # synthetic chemistry world, optimization loop, or performance study.
    m = 32768
    generator = torch.Generator().manual_seed(1703)
    z = torch.randn((m, 2, 5), generator=generator, dtype=torch.double)
    correlation = torch.full((5, 5), .3, dtype=torch.double) + .7 * torch.eye(5, dtype=torch.double)
    sigma = torch.tensor([.12, .08, .1, .07, .09], dtype=torch.double)
    covariance = correlation * sigma[:, None] * sigma[None, :]
    root = torch.linalg.cholesky(covariance).repeat(2, 1, 1)
    means = torch.tensor([[.1, .4, .45, .6, .7], [-.1, .1, .3, .4, .5]], dtype=torch.double)[None].expand(m, -1, -1)
    draws = means + torch.einsum("mbi,bji->mbj", z, root)
    baseline = torch.tensor([.2, .3, .4, .5, .6], dtype=torch.double)[None].expand(m, -1)
    rb, hard = coordinate_rb_log_gain(baseline, draws, means, root)
    assert torch.allclose(rb.exp(), hard, atol=.0015, rtol=0)
    # The diagnostic hard estimator uses exactly the original, unsmoothed max.
    direct = ((draws.clamp_min(0).cummax(-1).values - baseline[:, None]).clamp_min(0)
              * draws.new_tensor([.2, .2, .2, .2, .1])).sum(-1).mean(0)
    assert torch.equal(hard, direct)


def test_extreme_tail_rank_is_finite_without_utility_smoothing():
    means = torch.tensor([[[-100.] * 5, [-99.] * 5]], dtype=torch.double).expand(8, -1, -1)
    roots = (torch.eye(5, dtype=torch.double) * .001).repeat(2, 1, 1)
    rb, hard = coordinate_rb_log_gain(torch.ones(8, 5, dtype=torch.double), means, means, roots)
    assert bool(torch.isfinite(rb).all())
    assert rb[1] > rb[0]
    assert bool((hard == 0).all())
    assert float(rb.max()) < -1e6


def test_legacy_cache_and_hard_path_are_unchanged(tiny_gp):
    x = curves()
    with torch.no_grad():
        new = _PosteriorCache(tiny_gp.model, x[2:], chunk_size=2)
        old = LegacyCache(tiny_gp.model, x[2:], chunk_size=2)
        assert torch.equal(new.means, old.means)
        assert torch.equal(new.covs, old.covs)
        assert new.score([1, 2, 3], x[:2].reshape(-1, 7), [0], 16, 719) == old.score(
            [1, 2, 3], x[:2].reshape(-1, 7), [0], 16, 719)


def test_full_training_noise_cache_matches_manual_conditioning(monkeypatch, tiny_gp):
    x = curves()
    train = tiny_gp.model.train_inputs[0]
    # Deliberate matrix contract fixture: only the custom cache is compared to
    # direct conditioning here; this legacy likelihood still represents iid R.
    group = torch.tensor([0] * 5 + [1] * 5)
    noise = .02 * torch.eye(10, dtype=torch.double) + .03 * group[:, None].eq(group[None]).double()
    monkeypatch.setattr(tiny_gp.model, "training_noise_covariance", lambda: noise, raising=False)
    with torch.no_grad():
        cache = _PosteriorCache(tiny_gp.model, x[2:], chunk_size=2)
        covariance = tiny_gp.model.covar_module(train).to_dense() + noise
        kxt = tiny_gp.model.covar_module(train, x[2:]).to_dense()
        residual = tiny_gp.model.train_targets - tiny_gp.model.mean_module(train)
        expected_mean = tiny_gp.model.mean_module(x[2:]) + (kxt.transpose(-1, -2)
                        @ torch.linalg.solve(covariance, residual[:, None])).squeeze(-1)
        expected_cov = tiny_gp.model.covar_module(x[2:]).to_dense() - kxt.transpose(-1, -2) @ torch.linalg.solve(covariance, kxt)
        assert torch.allclose(cache.means, expected_mean, atol=1e-10, rtol=1e-10)
        assert torch.allclose(cache.covs, expected_cov, atol=1e-10, rtol=1e-10)
        assert cache.noise_covariance_kind == "full_training_covariance"


def test_tube_noise_cache_agrees_with_botorch_latent_posterior():
    from v10opt.models import CurveGP
    x = curves()
    gp = CurveGP("tube_noise", steps=0, seed=21).fit(x[:2].reshape(-1, 7), Y,
                                                  tube_ids=["tube_a"] * 5 + ["tube_b"] * 5)
    with torch.no_grad():
        cache = _PosteriorCache(gp.model, x[2:], chunk_size=2)
        posterior = gp.model.posterior(x[2:])
        assert torch.allclose(cache.means * cache.std + cache.mean_shift,
                              posterior.mean.squeeze(-1), atol=1e-8, rtol=1e-8)
        assert torch.allclose(cache.covs * cache.std.square(), posterior.mvn.covariance_matrix,
                              atol=1e-8, rtol=1e-8)
        scores, _ = cache.score_rb([1], x[:2].reshape(-1, 7), [0], 16, 53)
        assert np.isfinite(scores).all()


def test_rb_chunk_and_candidate_order_invariance(tiny_gp):
    x = curves()
    base, candidate = x[:2].reshape(-1, 7), x[2:]
    with torch.no_grad():
        one = _PosteriorCache(tiny_gp.model, candidate, chunk_size=1)
        four = _PosteriorCache(tiny_gp.model, candidate, chunk_size=4)
        a, za = one.score_rb([1, 2, 3], base, [0], 32, 90)
        b, zb = four.score_rb([1, 2, 3], base, [0], 32, 90)
        c, zc = four.score_rb([3, 1, 2], base, [0], 32, 90)
        assert np.allclose(a, b, atol=1e-8, rtol=1e-8)
        assert np.allclose(np.asarray(a)[[2, 0, 1]], c, atol=1e-8, rtol=1e-8)
        assert za == zb == zc


def test_full_pool_prefix_feasibility_seed_repeatability_no_oracle(tiny_gp):
    x = curves()
    calls = []
    def allowed(indices):
        calls.append(indices.copy())
        return 1 not in indices
    first, diag = suggest(tiny_gp, x[2:], 4, x[:2].reshape(-1, 7), seed=67,
                          mc_samples=8, allowed_callback=allowed, chunk_size=2)
    repeated, again = suggest(tiny_gp, x[2:], 4, x[:2].reshape(-1, 7), seed=67,
                              mc_samples=8, allowed_callback=allowed, chunk_size=2)
    assert first == repeated and diag == again
    assert set(first) == {0, 2, 3}
    assert any(len(call) == 3 for call in calls)
    assert diag['candidate_pool_size'] == 4 and diag['candidate_subsampling'] is False
    assert diag['objective_smoothing'] is False and diag['rb_coordinate_count'] == 5
    assert diag['raw_hard_mc_zero_count'] == diag['all_mc_zero_count']
    assert set(inspect.signature(suggest).parameters) == {
        'gp', 'candidate_X', 'q', 'X_baseline', 'seed', 'mc_samples', 'policy', 'allowed_callback', 'chunk_size'}


def test_invalid_covariance_input_rejected():
    means = torch.zeros(3, 2, 5, dtype=torch.double)
    root = torch.eye(5, dtype=torch.double).repeat(2, 1, 1)
    root[:, 0, 1] = 1.
    with pytest.raises(ValueError, match='lower Cholesky'):
        coordinate_rb_log_gain(torch.ones(3, 5), means, means, root)
