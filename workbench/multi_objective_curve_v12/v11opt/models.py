"""Historical construction plus an optional, fresh-state bounded GP polish."""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral
import time

import torch
from gpytorch.mlls import ExactMarginalLogLikelihood

from v10opt.models import CurveGP as HistoricalCurveGP, KINDS
from .fitting import polish

FIT_METHODS = ("adam", "adam_lbfgs")
OBJECTIVE = "negative (log marginal likelihood + registered log priors) / observations"


def validate_fit(kind, fit_method, polish_evals):
    if fit_method not in FIT_METHODS:
        raise ValueError(f"fit_method must be one of {FIT_METHODS}.")
    if isinstance(polish_evals, bool) or not isinstance(polish_evals, Integral):
        raise ValueError("polish_evals must be an integer.")
    if fit_method == "adam":
        if polish_evals != 0:
            raise ValueError("Adam requires polish_evals=0.")
    elif kind not in {"ordinary", "tube_noise"} or not 1 <= polish_evals <= 120:
        raise ValueError("adam_lbfgs supports ordinary/tube_noise and 1..120 polish evaluations only.")


class CurveGP:
    """Adam returns the exact historical object; refinement wraps one fit only."""

    def __new__(cls, kind="ordinary", steps=240, seed=0, fit_method="adam", polish_evals=0):
        validate_fit(kind, fit_method, polish_evals)
        if fit_method == "adam":
            return HistoricalCurveGP(kind=kind, steps=steps, seed=seed)
        return super().__new__(cls)

    def __init__(self, kind="ordinary", steps=240, seed=0, fit_method="adam", polish_evals=0):
        self.kind, self.steps, self.seed = kind, steps, seed
        self.fit_method, self.polish_evals = fit_method, int(polish_evals)
        self.model, self.diagnostics = None, {}

    def fit(self, X, y, tube_ids=None):
        start = time.monotonic()
        warmup = HistoricalCurveGP(kind=self.kind, steps=self.steps, seed=self.seed).fit(X, y, tube_ids=tube_ids)
        warmup_seconds = time.monotonic() - start
        model = warmup.model
        before = deepcopy(warmup.diagnostics)
        model.train()
        model.likelihood.train()
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        train_x = model.train_inputs[0]
        start = time.monotonic()
        try:
            result = polish(model, lambda: -mll(model(train_x), model.train_targets),
                            before["best_negative_log_marginal_likelihood"], self.polish_evals)
        finally:
            model.eval()
            model.likelihood.eval()
        polish_seconds = time.monotonic() - start
        self.model = model
        history = before["loss_history"] + result["polish_loss_history"]
        improved = result["best_polish_evaluation"] is not None
        best_eval = (len(before["loss_history"]) + result["best_polish_evaluation"] - 1
                     if improved else before["best_step"])
        self.diagnostics = {
            **before, **result, "source": "v11opt.models.CurveGP", "fit_method": "adam_lbfgs",
            "polish_evals": self.polish_evals, "objective_definition": OBJECTIVE,
            "warmup_steps_requested": self.steps, "warmup_loss_history": before["loss_history"],
            "warmup_best_step": before["best_step"], "best_step": before["best_step"],
            "best_step_semantics": "historical warmup index only; use best_evaluation and best_stage for final fit",
            "warmup_objective_evaluations": len(before["loss_history"]),
            "warmup_gradient_evaluations": self.steps,
            "total_objective_evaluations": len(before["loss_history"]) + result["polish_objective_evaluations"],
            "total_gradient_evaluations": self.steps + result["polish_gradient_evaluations"],
            "loss_evaluations": len(before["loss_history"]) + result["polish_objective_evaluations"],
            "loss_history": history, "best_evaluation": best_eval,
            "best_stage": "lbfgs" if improved else "adam",
            "best_negative_log_marginal_likelihood": result["best_objective"],
            "warmup_seconds": warmup_seconds, "polish_seconds": polish_seconds,
            "initialization": "from_scratch Adam; fresh L-BFGS state at restored warmup best",
            "warnings": list(before.get("warnings", [])),
        }
        self._refresh_parameters()
        if result["numerical_failure"] is not None:
            self.diagnostics["warnings"].append("L-BFGS numerical failure; best finite warmup/polish state restored.")
        return self

    def _refresh_parameters(self):
        std = float(self.model.outcome_transform.stdvs.reshape(-1)[0])
        noise = float(self.model.likelihood.noise.detach().reshape(-1)[0])
        self.diagnostics.update(noise_variance_standardized=noise,
                                noise_sd_percentage_points=math.sqrt(noise) * std)
        if self.kind == "tube_noise":
            rho = float(self.model.likelihood.rho.detach().reshape(-1)[0])
            self.diagnostics.update(rho=rho, tube_noise_variance_standardized=noise * rho,
                point_noise_variance_standardized=noise * (1-rho),
                tube_noise_sd_percentage_points=math.sqrt(noise*rho)*std,
                point_noise_sd_percentage_points=math.sqrt(noise*(1-rho))*std)
        self.diagnostics["raw_parameters"] = {name: p.detach().cpu().reshape(-1).tolist()
                                               for name, p in self.model.named_parameters()}
        self.diagnostics["lengthscales"] = {name: module.lengthscale.detach().cpu().reshape(-1).tolist()
            for name, module in self.model.named_modules() if getattr(module, "has_lengthscale", False)}
        self.diagnostics["outputscale"] = float(self.model.covar_module.outputscale.detach())
        self.diagnostics["mean_standardized"] = float(self.model.mean_module.constant.detach())

    def training_noise_covariance(self):
        if self.model is None:
            raise RuntimeError("Fit the GP first.")
        full = getattr(self.model, "training_noise_covariance", None)
        if callable(full):
            return full()
        return self.model.likelihood.noise * torch.eye(len(self.model.train_targets), dtype=torch.double)


def fit_diagnostics(gp, config):
    """Annotate copied Adam diagnostics without mutating its historical object."""
    result = deepcopy(gp.diagnostics)
    if config["fit_method"] == "adam":
        steps = config["fit_steps"]
        result.update(fit_method="adam", polish_evals=0, objective_definition=OBJECTIVE,
            warmup_steps_requested=steps, warmup_objective_evaluations=steps+1,
            warmup_gradient_evaluations=steps, polish_evaluation_cap=0,
            polish_objective_evaluations=0, polish_gradient_evaluations=0,
            total_objective_evaluations=steps+1, total_gradient_evaluations=steps,
            optimizer_iterations=steps, optimizer_iteration_cap=steps,
            termination_reason="fixed_adam_budget", best_stage="adam",
            best_evaluation=result.get("best_step"), best_gradient_inf=None,
            warmup_best_objective=result["best_negative_log_marginal_likelihood"],
            global_convergence_proven=False, extra_diagnostic_evaluations=0)
    return result
