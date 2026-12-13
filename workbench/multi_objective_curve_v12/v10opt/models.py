"""Exact trajectory GP with a tube-specific *measurement* random intercept.

The historical model factory is delegated unchanged.  The new ``tube_noise``
kind changes only the likelihood: same-tube residuals can be correlated, while
all posterior/acquisition targets remain the reusable latent chemical signal.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral

import torch
from torch.nn import Parameter
from torch.distributions import Distribution, constraints
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan, Interval
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import ScaleKernel
from gpytorch.likelihoods import _GaussianLikelihoodBase
from gpytorch.likelihoods.noise_models import Noise
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior, Prior
from linear_operator.operators import DenseLinearOperator

from curve_opt.models import TrajectoryKernel, validate_X
from v9opt.models import CurveGP as HistoricalCurveGP, KINDS as HISTORICAL_KINDS

KINDS = (*HISTORICAL_KINDS, "tube_noise")
RHO_UPPER = 1.0 - 1e-6


class RhoBetaPrior(Prior):
    """Fixed Beta(1, 4), implemented explicitly for GPyTorch 1.14.

    That pinned GPyTorch release does not provide ``BetaPrior``.  Its exact
    density is 4(1-rho)^3; this is a prior on rho, not on its raw logit.
    """

    arg_constraints = {}
    support = constraints.unit_interval

    def __init__(self):
        torch.nn.Module.__init__(self)
        Distribution.__init__(self, validate_args=False)
        self._transform = None

    def log_prob(self, value):
        value = self.transform(value)
        density = math.log(4.0) + 3.0 * torch.log1p(-value)
        return torch.where((value >= 0) & (value < 1), density,
                           torch.full_like(value, -math.inf))

    def sample(self, sample_shape=torch.Size()):
        return torch.distributions.Beta(1.0, 4.0).sample(sample_shape)


def validate_tube_ids(tube_ids, x):
    """Validate identities without merging different physical replicates.

    String and integer labels are supported; ``1`` and ``"1"`` are distinct.
    All rows assigned one tube must share its five conditions and electrode.
    Time is allowed to vary.  Identical conditions in different tubes stay
    independent in the residual covariance.
    """
    if tube_ids is None or isinstance(tube_ids, (str, bytes)):
        raise ValueError("tube_ids is mandatory and must identify every observed row.")
    try:
        ids = list(tube_ids)
    except TypeError as exc:
        raise ValueError("tube_ids must be an aligned sequence of strings or integers.") from exc
    if len(ids) != len(x):
        raise ValueError("tube_ids must align with every observation.")
    keys, labels, index, encoded = [], [], {}, []
    for ident in ids:
        if isinstance(ident, str) and ident.strip():
            key = ("str", ident)
        elif isinstance(ident, Integral) and not isinstance(ident, bool):
            key = ("int", int(ident))
        else:
            raise ValueError("Each tube ID must be a nonempty string or an integer; missing, boolean and float IDs are invalid.")
        if key not in index:
            index[key] = len(index)
            keys.append(key)
            labels.append(key[1])
        encoded.append(index[key])
    codes = torch.tensor(encoded, dtype=torch.long, device=x.device)
    condition_columns = [0, 1, 2, 3, 4, 6]
    for code, key in enumerate(keys):
        condition_rows = x[codes == code][:, condition_columns]
        if not bool(torch.allclose(condition_rows, condition_rows[:1].expand_as(condition_rows),
                                   rtol=0, atol=1e-12)):
            raise ValueError(f"Tube ID {key[1]!r} refers to more than one set of reaction conditions.")
    return codes, tuple(labels)


class TubeCorrelatedNoise(Noise):
    """Registered training-row noise R = sigma2 ((1-rho) I + rho ZZ')."""

    def __init__(self, train_x, tube_codes):
        super().__init__()
        self.register_buffer("registered_train_x", train_x.detach().clone())
        self.register_buffer("tube_codes", tube_codes.detach().clone())
        self.register_buffer("same_tube", (tube_codes[:, None] == tube_codes[None, :]).to(train_x))
        self.register_parameter("raw_noise", Parameter(torch.zeros(1, dtype=train_x.dtype)))
        self.register_constraint("raw_noise", GreaterThan(1e-6))
        self.register_parameter("raw_rho", Parameter(torch.zeros(1, dtype=train_x.dtype)))
        self.register_constraint("raw_rho", Interval(0.0, RHO_UPPER))
        self.register_prior("noise_prior", GammaPrior(2.0, 40.0),
                            lambda module: module.noise,
                            lambda module, value: module._set_noise(value))
        self.register_prior("rho_prior", RhoBetaPrior(),
                            lambda module: module.rho,
                            lambda module, value: module._set_rho(value))
        self.initialize(noise=0.05, rho=0.1)

    @property
    def noise(self):
        return self.raw_noise_constraint.transform(self.raw_noise)

    @noise.setter
    def noise(self, value):
        self._set_noise(value)

    def _set_noise(self, value):
        value = torch.as_tensor(value, dtype=self.raw_noise.dtype, device=self.raw_noise.device)
        if not bool(torch.isfinite(value).all()) or bool((value <= 1e-6).any()):
            raise ValueError("The total standardized residual variance must exceed 1e-6.")
        self.initialize(raw_noise=self.raw_noise_constraint.inverse_transform(value))

    @property
    def rho(self):
        return self.raw_rho_constraint.transform(self.raw_rho)

    @rho.setter
    def rho(self, value):
        self._set_rho(value)

    def _set_rho(self, value):
        value = torch.as_tensor(value, dtype=self.raw_rho.dtype, device=self.raw_rho.device)
        if not bool(torch.isfinite(value).all()) or bool(((value < 0) | (value >= RHO_UPPER)).any()):
            raise ValueError(f"rho must lie in [0, {RHO_UPPER}).")
        self.initialize(raw_rho=self.raw_rho_constraint.inverse_transform(value))

    def training_noise_covariance(self):
        identity = torch.eye(len(self.tube_codes), dtype=self.same_tube.dtype, device=self.same_tube.device)
        return self.noise * ((1.0 - self.rho) * identity + self.rho * self.same_tube)

    def forward(self, *params, shape=None, **kwargs):
        if "noise" in kwargs:
            raise NotImplementedError("Overriding correlated tube noise with pointwise prediction noise is unsupported.")
        if params:
            candidate = params[0]
            if isinstance(candidate, (tuple, list)):
                if len(candidate) != 1:
                    raise ValueError("Tube-noise GP expects one registered training input matrix.")
                candidate = candidate[0]
            if not isinstance(candidate, torch.Tensor) or candidate.shape != self.registered_train_x.shape or not torch.equal(candidate, self.registered_train_x):
                raise ValueError("Correlated noise is registered only for the exact training rows and tube IDs; refit for new observations.")
        if shape is None:
            shape = self.registered_train_x.shape[:-1]
        if shape[-1] != len(self.tube_codes):
            raise ValueError("Requested noise shape does not match registered training rows.")
        covariance = self.training_noise_covariance()
        if len(shape) > 1:
            covariance = covariance.expand(*shape[:-1], *covariance.shape)
        return DenseLinearOperator(covariance)


class TubeGaussianLikelihood(_GaussianLikelihoodBase):
    """Analytic *joint* Gaussian training likelihood, never a diagonal proxy."""

    def __init__(self, train_x, tube_codes):
        super().__init__(TubeCorrelatedNoise(train_x, tube_codes))

    @property
    def noise(self):
        return self.noise_covar.noise

    @noise.setter
    def noise(self, value):
        self.noise_covar.noise = value

    @property
    def rho(self):
        return self.noise_covar.rho

    @rho.setter
    def rho(self, value):
        self.noise_covar.rho = value

    def forward(self, function_samples, *params, **kwargs):
        covariance = self._shaped_noise_covar(function_samples.shape, *params, **kwargs)
        return MultivariateNormal(function_samples, covariance)

    def expected_log_prob(self, *args, **kwargs):
        raise NotImplementedError("Use exact joint marginal likelihood; pointwise variational likelihood is unsupported.")

    def log_marginal(self, *args, **kwargs):
        raise NotImplementedError("Use likelihood(function_dist).log_prob(y) for the exact joint marginal; pointwise log_marginal is unsupported.")


class TubeNoiseSingleTaskGP(SingleTaskGP):
    def training_noise_covariance(self):
        """Differentiable standardized covariance used by MLL and posterior."""
        return self.likelihood.noise_covar.training_noise_covariance()

    def posterior(self, X, observation_noise=False, posterior_transform=None, **kwargs):
        if observation_noise is not False:
            raise NotImplementedError("Only latent chemical-signal posterior is supported; future measurement noise requires explicit new tube identities.")
        return super().posterior(X, observation_noise=False,
                                 posterior_transform=posterior_transform, **kwargs)

    def condition_on_observations(self, *args, **kwargs):
        raise NotImplementedError("Refit CurveGP with complete observations and aligned physical tube_ids.")

    def fantasize(self, *args, **kwargs):
        raise NotImplementedError("Use the v10 latent acquisition cache; fantasy observations require explicit tube identities.")


class CurveGP:
    """Compatible factory; historical kinds return their original objects."""

    def __new__(cls, kind="tube_noise", steps=240, seed=0):
        if kind in HISTORICAL_KINDS:
            return HistoricalCurveGP(kind=kind, steps=steps, seed=seed)
        return super().__new__(cls)

    def __init__(self, kind="tube_noise", steps=240, seed=0):
        if kind != "tube_noise":
            raise ValueError(f"Unknown GP kind {kind!r}; expected {KINDS}.")
        if isinstance(steps, bool) or int(steps) != steps or not 0 <= int(steps) <= 2000:
            raise ValueError("steps must be an integer from 0 through 2000.")
        self.kind, self.steps, self.seed = kind, int(steps), int(seed)
        self.model, self.diagnostics = None, {}

    def training_noise_covariance(self):
        if self.model is None:
            raise RuntimeError("Fit the GP before requesting its training noise covariance.")
        return self.model.training_noise_covariance()

    def fit(self, X, y, tube_ids=None):
        x = validate_X(X)
        target = torch.as_tensor(y, dtype=torch.double).reshape(-1, 1)
        if len(x) < 2 or len(target) != len(x) or not bool(torch.isfinite(target).all()):
            raise ValueError("At least two finite paired observations are required.")
        codes, labels = validate_tube_ids(tube_ids, x)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            likelihood = TubeGaussianLikelihood(x, codes)
            kernel = ScaleKernel(TrajectoryKernel("ordinary"), outputscale_prior=GammaPrior(2.0, 2.0))
            kernel.initialize(outputscale=1.0)
            model = TubeNoiseSingleTaskGP(x, target, likelihood=likelihood, covar_module=kernel,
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
        rho = float(model.likelihood.rho.detach().reshape(-1)[0])
        self.diagnostics = {
            "kind": self.kind, "source": "v10opt.models.CurveGP", "observations": len(x),
            "unique_tubes": len(labels), "fit_steps_requested": self.steps,
            "loss_evaluations": len(history), "best_step": best_step,
            "best_negative_log_marginal_likelihood": best_loss, "loss_history": history,
            "noise_variance_standardized": noise, "rho": rho,
            "tube_noise_variance_standardized": noise * rho,
            "point_noise_variance_standardized": noise * (1 - rho),
            "noise_sd_percentage_points": math.sqrt(noise) * std,
            "tube_noise_sd_percentage_points": math.sqrt(noise * rho) * std,
            "point_noise_sd_percentage_points": math.sqrt(noise * (1 - rho)) * std,
            "noise_prior": "Gamma(concentration=2, rate=40)", "rho_prior": "Beta(1,4)",
            "noise_initial_standardized": 0.05, "rho_initial": 0.1,
            "noise_correlation_source": "observed tube_ids only; learned by exact joint MLL",
            "measurement_noise": "tube random intercept plus independent point residual",
            "posterior_target": "latent chemical signal, excluding tube measurement bias",
            "dtype": "float64", "device": "cpu", "initialization": "from_scratch",
            "lengthscale_count": 10, "kernel_scale_layers": 1,
            "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "matched_complexity_control": "ordinary covariance; one additional likelihood rho parameter",
            "warnings": [],
        }
        if float(target.std()) < 1e-8:
            self.diagnostics["warnings"].append("All observed yields are effectively identical; information is limited.")
        if all(int((codes == code).sum()) == 1 for code in range(len(labels))):
            self.diagnostics["warnings"].append("One observation per tube: likelihood cannot identify rho separately; its prior governs this parameter.")
        return self
