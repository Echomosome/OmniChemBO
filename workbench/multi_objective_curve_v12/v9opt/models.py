"""Matched-parameter joint time GP and an exploratory PSD time fusion GP.

The five historical model kinds return the actual unchanged CurveGP class.
Only the two new kinds use the construction below. Inputs remain the six
normalized continuous coordinates (five conditions plus time) and one category
label; the category is expanded to one-hot, never treated as an ordered number.
"""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch.nn import Parameter
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior

from curve_opt.models import (
    CurveGP as LegacyCurveGP, KINDS as LEGACY_KINDS, TrajectoryKernel,
    _matern, electrode_onehot, validate_X,
)

NEW_KINDS = ("joint_time", "time_fusion")
KINDS = (*LEGACY_KINDS, *NEW_KINDS)


class JointTimeKernel(Kernel):
    """One Matérn-5/2 ARD kernel over six numeric plus four one-hot coordinates.

    Ten lengthscales, matching the nine condition plus one time lengthscales of
    the original ordinary product kernel. Outputscale is supplied externally.
    """

    def __init__(self):
        super().__init__()
        self.joint = _matern(10)

    def forward(self, x1, x2, diag=False, **params):
        z1 = torch.cat([x1[..., :6], electrode_onehot(x1)], dim=-1)
        z2 = torch.cat([x2[..., :6], electrode_onehot(x2)], dim=-1)
        return self.joint(z1, z2, diag=diag, **params)


class TimeFusionKernel(Kernel):
    """Learned convex mixture of separable Role Mix and joint-time kernels.

    Both components have unit marginal variance; one outer ScaleKernel is used
    by CurveGP. This model has twenty lengthscales and two learned mixture
    weights, so its extra capacity is explicitly not a matched-complexity test.
    """

    def __init__(self):
        super().__init__()
        self.separable = TrajectoryKernel("role_mix")
        self.joint_time = JointTimeKernel()
        self.raw_weight = Parameter(torch.zeros((), dtype=torch.double))

    def forward(self, x1, x2, diag=False, **params):
        weight = self.raw_weight.sigmoid()
        return (weight * self.separable(x1, x2, diag=diag, **params)
                + (1.0 - weight) * self.joint_time(x1, x2, diag=diag, **params))


class CurveGP:
    """Factory compatible with the legacy CurveGP constructor and fit API.

    Historical kinds return a LegacyCurveGP instance, preserving its exact
    fitting behavior and diagnostics. New models retain the same optimizer,
    priors, independent noise, standardization and best-iterate rule.
    """

    def __new__(cls, kind="ordinary", steps=60, seed=0):
        if kind in LEGACY_KINDS:
            return LegacyCurveGP(kind=kind, steps=steps, seed=seed)
        return super().__new__(cls)

    def __init__(self, kind="joint_time", steps=60, seed=0):
        if kind not in NEW_KINDS:
            raise ValueError(f"Unknown GP kind {kind!r}; expected {KINDS}.")
        if isinstance(steps, bool) or int(steps) != steps or not 0 <= int(steps) <= 2000:
            raise ValueError("steps must be an integer from 0 through 2000.")
        self.kind, self.steps, self.seed = kind, int(steps), int(seed)
        self.model = None
        self.diagnostics = {}

    def fit(self, X, y, tube_ids=None):
        x = validate_X(X)
        target = torch.as_tensor(y, dtype=torch.double).reshape(-1, 1)
        if len(x) < 2 or len(target) != len(x) or not bool(torch.isfinite(target).all()):
            raise ValueError("At least two finite paired observations are required.")
        if tube_ids is not None and len(tube_ids) != len(x):
            raise ValueError("tube_ids must align with every observation.")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            likelihood = GaussianLikelihood(noise_prior=GammaPrior(2., 40.),
                                            noise_constraint=GreaterThan(1e-6))
            likelihood.initialize(noise=0.05)
            base = JointTimeKernel() if self.kind == "joint_time" else TimeFusionKernel()
            kernel = ScaleKernel(base, outputscale_prior=GammaPrior(2., 2.))
            kernel.initialize(outputscale=1.)
            model = SingleTaskGP(x, target, likelihood=likelihood, covar_module=kernel,
                                 mean_module=ConstantMean(), outcome_transform=Standardize(m=1)).double()
            model.train()
            likelihood.train()
            mll = ExactMarginalLogLikelihood(likelihood, model)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
            history, best_loss, best_state, best_step = [], math.inf, None, None
            for step in range(self.steps + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = -mll(model(x), model.train_targets)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Nonfinite GP fitting loss at step {step}.")
                value = float(loss.detach())
                history.append(value)
                if value < best_loss:
                    best_loss, best_state, best_step = value, deepcopy(model.state_dict()), step
                if step == self.steps:
                    break
                loss.backward()
                optimizer.step()
            model.load_state_dict(best_state)
            model.eval()
            model.likelihood.eval()
        self.model = model
        std = float(model.outcome_transform.stdvs.reshape(-1)[0])
        noise = float(model.likelihood.noise.detach().reshape(-1)[0])
        self.diagnostics = {
            "kind": self.kind, "observations": len(x),
            "unique_tubes": len(set(map(str, tube_ids))) if tube_ids is not None else None,
            "fit_steps_requested": self.steps, "loss_evaluations": len(history),
            "best_step": best_step, "best_negative_log_marginal_likelihood": best_loss,
            "loss_history": history, "noise_variance_standardized": noise,
            "noise_sd_percentage_points": math.sqrt(noise) * std,
            "dtype": "float64", "device": "cpu", "initialization": "from_scratch",
            "measurement_noise": "homoscedastic independent; no tube-level residual term",
            "lengthscale_count": 10 if self.kind == "joint_time" else 20,
            "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "kernel_scale_layers": 1, "warnings": [],
        }
        if float(target.std()) < 1e-8:
            self.diagnostics["warnings"].append("All observed yields are effectively identical; information is limited.")
        if self.kind == "time_fusion":
            self.diagnostics["separable_weight"] = float(base.raw_weight.sigmoid().detach())
            self.diagnostics["additive_weight"] = float(base.separable.conditions.raw_weight.sigmoid().detach())
            self.diagnostics["matched_complexity_control"] = False
        else:
            self.diagnostics["matched_complexity_control"] = "ordinary: ten lengthscales, one mean, one scale, one noise"
        return self
