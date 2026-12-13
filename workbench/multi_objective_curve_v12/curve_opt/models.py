"""Small-data trajectory GPs. Rebuilt source; not a restoration of old v7 runs.

Input order is five scaled numeric conditions, scaled time, electrode label.
The last column is a category index, never an ordinal distance.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np
import torch
from torch.nn import Parameter
from torch.nn import functional as F
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior

KINDS = ("ordinary", "signed", "role_mix", "role_add", "role_product")


def _matern(dims: int) -> MaternKernel:
    kernel = MaternKernel(nu=2.5, ard_num_dims=dims,
                          lengthscale_prior=GammaPrior(3.0, 6.0))
    kernel.initialize(lengthscale=0.5)
    return kernel


def validate_X(X) -> torch.Tensor:
    x = torch.as_tensor(X, dtype=torch.double, device="cpu")
    if x.ndim != 2 or x.shape[1] != 7 or not bool(torch.isfinite(x).all()):
        raise ValueError("X must be a finite (observations, 7) matrix.")
    if bool(((x[:, :6] < -1e-9) | (x[:, :6] > 1 + 1e-9)).any()):
        raise ValueError("Numeric conditions and time must be scaled to [0, 1].")
    e = x[:, 6]
    if bool(((e < 0) | (e > 3) | (e != e.round())).any()):
        raise ValueError("Electrode must be an integer category 0, 1, 2, or 3.")
    return x


def electrode_onehot(x: torch.Tensor) -> torch.Tensor:
    return F.one_hot(x[..., 6].long(), num_classes=4).to(x) / math.sqrt(2.0)


class ConditionKernel(Kernel):
    """PSD numeric/category kernels; signed correlations remain PSD by construction."""

    def __init__(self, kind="ordinary"):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown GP kind {kind!r}; expected {KINDS}.")
        self.kind = kind
        if kind == "ordinary":
            self.joint = _matern(9)
        elif kind == "signed":
            self.numeric = _matern(5)
            angles = torch.tensor([-0.30, -0.10, 0.10, 0.30], dtype=torch.double)
            self.embedding = Parameter(torch.stack([angles.cos(), angles.sin()], -1))
            self.raw_rho = Parameter(torch.tensor(math.log(0.2 / 0.8), dtype=torch.double))
        else:
            self.blocks = torch.nn.ModuleList([_matern(1) for _ in range(5)] + [_matern(4)])
            if kind == "role_mix":
                self.raw_weight = Parameter(torch.zeros((), dtype=torch.double))

    def electrode_correlation(self) -> torch.Tensor:
        if self.kind != "signed":
            raise ValueError("Only the signed kernel has a learned electrode matrix.")
        u = F.normalize(self.embedding, p=2, dim=-1, eps=1e-12)
        rho = 0.001 + 0.998 * self.raw_rho.sigmoid()
        return (1 - rho) * (u @ u.transpose(-1, -2)) + rho * torch.eye(4, dtype=u.dtype, device=u.device)

    def forward(self, x1, x2, diag=False, **params):
        if self.kind == "ordinary":
            z1 = torch.cat([x1[..., :5], electrode_onehot(x1)], dim=-1)
            z2 = torch.cat([x2[..., :5], electrode_onehot(x2)], dim=-1)
            return self.joint(z1, z2, diag=diag, **params)
        if self.kind == "signed":
            corr = self.electrode_correlation()
            e1, e2 = x1[..., 6].long(), x2[..., 6].long()
            categorical = corr[e1, e2] if diag else corr[e1.unsqueeze(-1), e2.unsqueeze(-2)]
            return self.numeric(x1[..., :5], x2[..., :5], diag=diag, **params) * categorical
        parts = [self.blocks[j](x1[..., j:j + 1], x2[..., j:j + 1], diag=diag, **params) for j in range(5)]
        parts.append(self.blocks[5](electrode_onehot(x1), electrode_onehot(x2), diag=diag, **params))
        add = parts[0]
        product = parts[0]
        for p in parts[1:]:
            add = add + p
            product = product * p
        add = add / 6.0
        if self.kind == "role_add":
            return add
        if self.kind == "role_product":
            return product
        weight = self.raw_weight.sigmoid()
        return weight * add + (1 - weight) * product


class TrajectoryKernel(Kernel):
    def __init__(self, kind="ordinary"):
        super().__init__()
        self.conditions = ConditionKernel(kind)
        self.time = _matern(1)

    def forward(self, x1, x2, diag=False, **params):
        return self.conditions(x1, x2, diag=diag, **params) * self.time(
            x1[..., 5:6], x2[..., 5:6], diag=diag, **params)


class CurveGP:
    """Exact GP refitted from scratch at each round with a bounded Adam budget.

    ``tube_ids`` retains provenance. It does not introduce correlated measurement
    errors within a tube; the shared latent curve provides signal correlation.
    """

    def __init__(self, kind="ordinary", steps=60, seed=0):
        if kind not in KINDS:
            raise ValueError(f"Unknown GP kind: {kind}")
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
        # No global RNG side effects in a workbench hosting several projects.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            likelihood = GaussianLikelihood(noise_prior=GammaPrior(2., 40.),
                                            noise_constraint=GreaterThan(1e-6))
            likelihood.initialize(noise=0.05)
            kernel = ScaleKernel(TrajectoryKernel(self.kind), outputscale_prior=GammaPrior(2., 2.))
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
        transform = model.outcome_transform
        std = float(transform.stdvs.reshape(-1)[0])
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
            "warnings": [],
        }
        if float(target.std()) < 1e-8:
            self.diagnostics["warnings"].append("All observed yields are effectively identical; information is limited.")
        conditions = model.covar_module.base_kernel.conditions
        if self.kind == "signed":
            self.diagnostics["electrode_correlation"] = conditions.electrode_correlation().detach().tolist()
        if self.kind == "role_mix":
            self.diagnostics["additive_weight"] = float(conditions.raw_weight.sigmoid().detach())
        return self
