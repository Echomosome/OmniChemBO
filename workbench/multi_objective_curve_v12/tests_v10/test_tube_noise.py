"""Small deterministic correctness checks; no optimization benchmark."""
import math

import pytest
import torch
from gpytorch.mlls import ExactMarginalLogLikelihood

from curve_opt.models import CurveGP as LegacyCurveGP
from v10opt.models import CurveGP, RhoBetaPrior, RHO_UPPER


def observations():
    x = torch.tensor([
        [.2, .3, .4, .5, .6, .0, 0],
        [.2, .3, .4, .5, .6, 1., 0],
        [.2, .3, .4, .5, .6, .0, 0],
        [.2, .3, .4, .5, .6, 1., 0],
        [.8, .4, .2, .6, .3, .0, 2],
        [.8, .4, .2, .6, .3, 1., 2],
    ], dtype=torch.double)
    y = torch.tensor([20., 30., 22., 34., 65., 80.], dtype=torch.double)
    return x, y, ["replicate-a", "replicate-a", "replicate-b", "replicate-b", "tube-c", "tube-c"]


@pytest.fixture(scope="module")
def fitted():
    return CurveGP(steps=0).fit(*observations())


def test_full_noise_covariance_duplicate_conditions_and_psd(fitted):
    r = fitted.training_noise_covariance()
    sigma2 = fitted.model.likelihood.noise
    rho = fitted.model.likelihood.rho
    assert r.shape == (6, 6)
    torch.testing.assert_close(r.diagonal(), sigma2.expand(6))
    torch.testing.assert_close(r[0, 1], (sigma2 * rho).squeeze())
    # Exactly the same reaction conditions in two physical tubes do not share bias.
    assert r[0, 2] == 0
    assert r[1, 3] == 0
    assert torch.linalg.eigvalsh(r).min() > 0
    torch.testing.assert_close(r, fitted.model.training_noise_covariance())


def test_noise_covariance_remains_differentiable(fitted):
    noise_covar = fitted.model.likelihood.noise_covar
    grads = torch.autograd.grad(fitted.training_noise_covariance().sum(),
                                (noise_covar.raw_noise, noise_covar.raw_rho))
    assert all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in grads)


def test_dense_manual_posterior_matches_botorch(fitted):
    model = fitted.model
    train_x = model.train_inputs[0]
    test_x = torch.tensor([[.4, .3, .4, .5, .6, .3, 0],
                           [.8, .4, .2, .6, .3, .6, 2]], dtype=torch.double)
    with torch.no_grad():
        k = model.covar_module(train_x).to_dense()
        cross = model.covar_module(test_x, train_x).to_dense()
        test_prior = model.covar_module(test_x).to_dense()
        system = k + fitted.training_noise_covariance()
        centered = model.train_targets - model.mean_module(train_x)
        expected_mean_std = model.mean_module(test_x) + cross @ torch.linalg.solve(system, centered)
        expected_cov_std = test_prior - cross @ torch.linalg.solve(system, cross.T)
        scale = model.outcome_transform.stdvs.squeeze()
        offset = model.outcome_transform.means.squeeze()
        posterior = model.posterior(test_x)
        torch.testing.assert_close(posterior.mean.squeeze(-1), offset + scale * expected_mean_std,
                                   rtol=1e-8, atol=1e-8)
        torch.testing.assert_close(posterior.mvn.covariance_matrix, scale.square() * expected_cov_std,
                                   rtol=1e-8, atol=1e-8)
        # A diagonal-noise solve must not accidentally pass this fixture.
        diagonal_mean = model.mean_module(test_x) + cross @ torch.linalg.solve(
            k + model.likelihood.noise * torch.eye(len(k), dtype=k.dtype), centered)
        assert (diagonal_mean - expected_mean_std).abs().max() > 1e-6


def test_exact_mll_uses_joint_noise_and_registered_priors(fitted):
    model = fitted.model
    x = model.train_inputs[0]
    prior = model.forward(x)
    marginal = model.likelihood(prior)
    torch.testing.assert_close(marginal.covariance_matrix,
                               prior.covariance_matrix + model.training_noise_covariance())
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    actual = mll(prior, model.train_targets)
    prior_sum = torch.zeros((), dtype=x.dtype)
    prior_names = []
    for name, module, distribution, closure, _ in model.named_priors():
        prior_names.append(name)
        prior_sum = prior_sum + distribution.log_prob(closure(module)).sum()
    expected = (marginal.log_prob(model.train_targets) + prior_sum) / len(x)
    torch.testing.assert_close(actual, expected)
    assert any(name.endswith("rho_prior") for name in prior_names)


def test_rho_zero_limit_and_near_upper_remain_psd():
    gp = CurveGP(steps=0).fit(*observations())
    gp.model.likelihood.rho = 1e-12
    r = gp.training_noise_covariance()
    torch.testing.assert_close(r, gp.model.likelihood.noise * torch.eye(6, dtype=torch.double),
                               rtol=0, atol=1e-12)
    gp.model.likelihood.rho = RHO_UPPER - 1e-5
    assert torch.linalg.eigvalsh(gp.training_noise_covariance()).min() > 0


@pytest.mark.parametrize("ids", [None, ["a"], "abcdef", [None] * 6, [""] * 6,
                                     [float("nan")] * 6, [True] * 6, [["a"]] * 6])
def test_invalid_tube_ids_rejected(ids):
    x, y, _ = observations()
    with pytest.raises(ValueError):
        CurveGP(steps=0).fit(x, y, ids)


def test_same_tube_cannot_have_conflicting_conditions():
    x, y, _ = observations()
    with pytest.raises(ValueError, match="more than one set"):
        CurveGP(steps=0).fit(x, y, ["a"] * 6)


def test_integer_and_string_tube_ids_do_not_collide():
    x, y, _ = observations()
    gp = CurveGP(steps=0).fit(x, y, [1, 1, "1", "1", 3, 3])
    assert gp.diagnostics["unique_tubes"] == 3
    assert gp.training_noise_covariance()[0, 2] == 0


def test_unsupported_prediction_noise_and_fantasies_rejected(fitted):
    x, _, _ = observations()
    for observation_noise in (True, torch.ones(2, 1, dtype=torch.double)):
        with pytest.raises(NotImplementedError, match="latent chemical"):
            fitted.model.posterior(x[:2], observation_noise=observation_noise)
    with pytest.raises(NotImplementedError):
        fitted.model.condition_on_observations(X=x[:2], Y=torch.zeros(2, 1))
    with pytest.raises(NotImplementedError):
        fitted.model.fantasize(x[:2], sampler=None)
    with pytest.raises(ValueError, match="registered"):
        fitted.model.likelihood(fitted.model.forward(x[:2]), x[:2])


def test_rho_prior_is_exact_beta_1_4():
    values = torch.tensor([0.1, 0.2, 0.5, 0.9], dtype=torch.double, requires_grad=True)
    actual = RhoBetaPrior().log_prob(values)
    expected = torch.distributions.Beta(torch.tensor(1., dtype=torch.double),
                                       torch.tensor(4., dtype=torch.double)).log_prob(values)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), values)[0], -3 / (1 - values))


def test_minimal_fit_preserves_best_iterate_and_diagnostics():
    gp = CurveGP(steps=3, seed=19).fit(*observations())
    diag = gp.diagnostics
    assert len(diag["loss_history"]) == 4
    assert diag["best_negative_log_marginal_likelihood"] == min(diag["loss_history"])
    assert diag["best_step"] == diag["loss_history"].index(min(diag["loss_history"]))
    assert 0 <= diag["rho"] < 1
    assert diag["rho"] != pytest.approx(0.1, abs=1e-10)
    assert math.isfinite(diag["noise_variance_standardized"])
    assert diag["trainable_parameter_count"] == 14
    assert "tube_ids" in diag["noise_correlation_source"]
    assert gp.training_noise_covariance().shape == (6, 6)


def test_historical_factory_returns_unchanged_original_class():
    old = CurveGP(kind="ordinary", steps=3, seed=19)
    assert type(old) is LegacyCurveGP
    assert old.steps == 3 and old.seed == 19
