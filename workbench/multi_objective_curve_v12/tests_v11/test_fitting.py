"""Bounded implementation correctness checks, not a model-performance benchmark."""
from copy import deepcopy
import math

import numpy as np
import pytest
import torch
from gpytorch.mlls import ExactMarginalLogLikelihood

from v10opt.models import CurveGP as HistoricalGP
from v10opt.strategy import propose_batch as historical_propose
from v11opt.fitting import polish
from v11opt.models import CurveGP
from v11opt.forecast import predict_selected
from v11opt.strategy import propose_batch, validate_strategy


def fixture_data():
    rows = []
    for a, electrode in ((.2, 0), (.8, 2)):
        rows.append([[a, .3, .4, .5, .6, t, electrode] for t in (0., .25, .5, .75, 1.)])
    x = torch.tensor(rows, dtype=torch.double)
    y = torch.tensor([20., 29., 37., 40., 42., 35., 45., 58., 65., 66.], dtype=torch.double)
    return x, y, ["a"]*5 + ["b"]*5


@pytest.mark.parametrize("kind", ["ordinary", "tube_noise"])
def test_adam_delegates_exact_state(kind):
    x, y, ids = fixture_data()
    old = HistoricalGP(kind=kind, steps=1, seed=9).fit(x.reshape(-1, 7), y, ids)
    new = CurveGP(kind=kind, steps=1, seed=9, fit_method="adam", polish_evals=0).fit(x.reshape(-1, 7), y, ids)
    assert type(new) is type(old)
    assert new.diagnostics == old.diagnostics
    for key, value in old.model.state_dict().items():
        torch.testing.assert_close(new.model.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["ordinary", "tube_noise"])
def test_adam_dispatch_selection_parity_and_forecast(kind):
    x, y, ids = fixture_data()
    candidates = x.clone()
    candidates[:, :, 0] += .05
    config = dict(model=kind, policy="curve_nehvi", fit_steps=1, mc_samples=8, chunk_size=2, tau_pp=.5)
    old, old_diag = historical_propose(x.reshape(-1, 7), y, ids, candidates, x.reshape(-1, 7), 1, config, 19)
    new, new_diag = propose_batch(x.reshape(-1, 7), y, ids, candidates, x.reshape(-1, 7), 1, config, 19)
    assert new == old
    assert new_diag["acquisition"] == old_diag["acquisition"]
    assert new_diag["fit"]["loss_history"] == old_diag["fit"]["loss_history"]
    assert new_diag["selected_forecast"]["selected_positions"] == new
    assert new_diag["selected_forecast"]["truth_used"] is False


class Quadratic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x = torch.nn.Parameter(torch.tensor([2., -3.], dtype=torch.double))
    def objective(self):
        return self.x[0].square() + 10 * self.x[1].square()


def test_actual_lbfgs_strict_cap_and_best_restore():
    model = Quadratic()
    initial = float(model.objective().detach())
    result = polish(model, model.objective, initial, evaluation_cap=5)
    assert result["polish_objective_evaluations"] <= 5
    assert result["optimizer_iterations"] <= 60
    assert result["extra_diagnostic_evaluations"] == 0
    assert float(model.objective().detach()) == pytest.approx(result["best_objective"])
    assert result["best_objective"] <= initial


def test_closure_cap_cannot_be_exceeded_by_line_search(monkeypatch):
    class Overrun:
        def __init__(self, parameters, **kwargs):
            self.parameters = parameters
            self.state = {parameters[0]: {"n_iter": 1}}
        def zero_grad(self, **kwargs):
            for p in self.parameters:
                p.grad = None
        def step(self, closure):
            for _ in range(10):
                closure()
                with torch.no_grad():
                    self.parameters[0].mul_(.5)
    monkeypatch.setattr(torch.optim, "LBFGS", Overrun)
    model = Quadratic()
    result = polish(model, model.objective, float(model.objective().detach()), evaluation_cap=2)
    assert result["polish_objective_evaluations"] == 2
    assert result["polish_gradient_evaluations"] == 2
    assert result["termination_reason"] == "evaluation_budget_exhausted"
    # Third trial was not evaluated and must not survive as the final model.
    torch.testing.assert_close(model.x, torch.tensor([1., -1.5], dtype=torch.double))


def test_nonfinite_trial_is_explicit_and_restores_best():
    model = Quadratic()
    initial_state = deepcopy(model.state_dict())
    calls = 0
    def objective():
        nonlocal calls
        calls += 1
        return model.objective() if calls == 1 else model.objective() * float("nan")
    result = polish(model, objective, float(model.objective().detach()), evaluation_cap=5)
    assert result["termination_reason"] == "numerical_failure_restored_best"
    assert result["invalid_evaluation_indices"] == [2]
    assert result["polish_evaluation_outcomes"][1]["objective"] is None
    torch.testing.assert_close(model.x, initial_state["x"], rtol=0, atol=0)


def test_programming_error_propagates_with_state_restored():
    model = Quadratic()
    state = deepcopy(model.state_dict())
    def wrong():
        with torch.no_grad():
            model.x.add_(1.)
        raise KeyError("implementation defect")
    with pytest.raises(KeyError, match="implementation defect"):
        polish(model, wrong, float(model.objective().detach()), evaluation_cap=2)
    torch.testing.assert_close(model.x, state["x"], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["ordinary", "tube_noise"])
def test_hybrid_objective_and_forecast_match_dense_covariance(kind):
    x, y, ids = fixture_data()
    gp = CurveGP(kind=kind, steps=2, seed=3, fit_method="adam_lbfgs", polish_evals=4).fit(x.reshape(-1, 7), y, ids)
    diag = gp.diagnostics
    assert diag["best_negative_log_marginal_likelihood"] <= diag["warmup_best_objective"]
    assert diag["polish_objective_evaluations"] <= 4
    assert diag["total_objective_evaluations"] == 3 + diag["polish_objective_evaluations"]
    assert diag["extra_diagnostic_evaluations"] == 0
    model = gp.model
    torch.testing.assert_close(model.outcome_transform.means.squeeze(), y.mean())
    torch.testing.assert_close(model.outcome_transform.stdvs.squeeze(), y.std())
    train = model.train_inputs[0]
    prior = model.forward(train)
    marginal = model.likelihood(prior)
    priors = sum(distribution.log_prob(closure(module)).sum()
                 for _, module, distribution, closure, _ in model.named_priors())
    manual_objective = -(marginal.log_prob(model.train_targets) + priors) / len(train)
    assert float(manual_objective.detach()) == pytest.approx(diag["best_negative_log_marginal_likelihood"], abs=1e-10)
    assert diag["best_negative_log_marginal_likelihood"] == min(diag["loss_history"])
    selected = x[:1].clone()
    selected[:, :, 0] += .1
    forecast = predict_selected(gp, selected, selected_positions=[7])
    row = forecast["tubes"][0]
    latent, observed = torch.tensor(row["latent_covariance"]), torch.tensor(row["observation_covariance"])
    delta = forecast["point_noise_variance_pp2"] * torch.eye(5) + forecast["tube_noise_variance_pp2"] * torch.ones(5, 5)
    torch.testing.assert_close(observed - latent, delta, rtol=2e-5, atol=2e-5)
    with torch.no_grad():
        posterior = model.posterior(selected[0])
    torch.testing.assert_close(torch.tensor(row["mean"], dtype=torch.double), posterior.mean.squeeze(-1), rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(latent.double(), posterior.mvn.covariance_matrix, rtol=1e-6, atol=1e-6)
    assert torch.linalg.eigvalsh(latent).min() > -1e-7
    assert row["selected_position"] == 7
    if kind == "ordinary":
        assert forecast["tube_noise_variance_pp2"] == 0
    else:
        assert forecast["tube_noise_variance_pp2"] > 0


@pytest.mark.parametrize("settings", [dict(fit_method="adam", polish_evals=1),
    dict(fit_method="adam_lbfgs", polish_evals=0),
    dict(model="signed", fit_method="adam_lbfgs", polish_evals=120),
    dict(policy="curve_rb", fit_method="adam_lbfgs", polish_evals=120),
    dict(fit_method="adam_lbfgs", polish_evals=121)])
def test_invalid_refinement_settings_rejected(settings):
    with pytest.raises(ValueError):
        validate_strategy(settings)
