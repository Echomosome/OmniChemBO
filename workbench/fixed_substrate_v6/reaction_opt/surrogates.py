"""Surrogate models. All fit calls receive revealed observations only."""
from __future__ import annotations
from dataclasses import dataclass
import math
import os
from pathlib import Path
import warnings
import hashlib
from functools import lru_cache
import numpy as np
import torch
import gpytorch
from botorch.models import SingleTaskGP
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.priors import GammaPrior
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from .data import ROOT, Space

@lru_cache(maxsize=4)
def verify_tabpfn_checkpoint(path,mtime_ns):
    expected='2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736'
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise ValueError('Unexpected TabPFN checkpoint; use the pinned download in tools/fetch_tabpfn.py')

@dataclass
class Prediction:
    mean: np.ndarray
    variance: np.ndarray
    noise: np.ndarray
    covariance: np.ndarray | None = None
    expected_improvement: np.ndarray | None = None

    @property
    def observation_variance(self):
        return self.variance + self.noise

class FactorKernel(Kernel):
    """Positive definite main-effect + pairwise interaction Matérn kernel."""
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.register_parameter('raw_group_scale', torch.nn.Parameter(torch.zeros(len(groups))))
        self.register_constraint('raw_group_scale', GreaterThan(.05))
        self.register_prior('group_scale_prior', GammaPrior(2., 2.),
                            lambda m: m.group_scale, lambda m,v: m._set_group_scale(v))
        self._set_group_scale(torch.ones(len(groups)))
    @property
    def group_scale(self):
        return self.raw_group_scale_constraint.transform(self.raw_group_scale)
    def _set_group_scale(self, value):
        self.initialize(raw_group_scale=self.raw_group_scale_constraint.inverse_transform(value))
    def forward(self, x1, x2, diag=False, **params):
        vals = []
        for j, g in enumerate(self.groups):
            a, b = x1[..., g] / self.group_scale[j], x2[..., g] / self.group_scale[j]
            if diag:
                dist = ((a - b).square().sum(-1) + 1e-20).sqrt()
            else:
                dist = torch.cdist(a, b).clamp_min(1e-10)
            z = math.sqrt(5.) * dist
            vals.append((1 + z + z.square() / 3) * (-z).exp())
        stack = torch.stack(vals)
        total = stack.sum(0)
        d = len(vals)
        main = total / d
        pair = (total.square() - stack.square().sum(0)) / (d * (d - 1)) if d > 1 else main
        return .5 * main + .5 * pair

class GPSurrogate:
    def __init__(self, space: Space, *, structure=False, nature=False, iterations=100, seed=0):
        self.space, self.structure, self.nature = space, structure, nature
        self.iterations, self.seed = iterations, seed
        self.dtype = torch.float32 if nature else torch.float64
        self.device = torch.device('cpu')
        self.diagnostics = {}

    def fit(self, indices, y):
        self.indices = np.asarray(indices, int)
        y = np.asarray(y, float)
        self.center = float(y.mean())
        self.scale = float(y.std()) or 1e-6
        x = torch.as_tensor(self.space.x[self.indices], dtype=self.dtype)
        target = torch.as_tensor((y - self.center) / self.scale, dtype=self.dtype)
        if self.structure:
            kernel = FactorKernel(self.space.groups)
            covariance = ScaleKernel(kernel, outputscale_prior=GammaPrior(2., .5))
            covariance.outputscale = 2.
            likelihood = GaussianLikelihood(noise_prior=GammaPrior(1.1, 2.),
                                            noise_constraint=GreaterThan(1e-5))
            likelihood.noise = .1
        else:
            kernel = MaternKernel(nu=2.5, ard_num_dims=x.shape[1], lengthscale_prior=GammaPrior(2., .2))
            kernel.lengthscale = 5.
            covariance = ScaleKernel(kernel, outputscale_prior=GammaPrior(5., .5))
            covariance.outputscale = 8.
            likelihood = GaussianLikelihood(noise_prior=GammaPrior(1.5, .5))
            likelihood.noise = 1.
            # Match author order: initialize first, then replace the lower bound.
            likelihood.noise_covar.register_constraint('raw_noise', GreaterThan(1e-5))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.model = SingleTaskGP(x, target[:, None], likelihood=likelihood,
                                     covar_module=covariance, mean_module=ConstantMean(),
                                     outcome_transform=None).to(dtype=self.dtype)
        self._train(x, target)
        return self

    def _train(self, x, target):
        self.model.set_train_data(inputs=x, targets=target, strict=False)
        self.model.prediction_strategy = None
        self.model.train()
        self.model.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.1)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        with gpytorch.settings.max_cholesky_size(100000), warnings.catch_warnings():
            warnings.simplefilter('ignore', gpytorch.utils.warnings.GPInputWarning)
            for _ in range(self.iterations):
                optimizer.zero_grad()
                loss = -mll(self.model(x), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite GP marginal likelihood')
                loss.backward()
                optimizer.step()
        self.model.eval()
        self.model.likelihood.eval()
        self.model.prediction_strategy = None
        self.diagnostics = {'loss':float(loss.detach()), 'noise_standardized':float(self.model.likelihood.noise.item()),
                            'outputscale':float(self.model.covar_module.outputscale.item())}

    def predict(self, indices, joint=False):
        indices = np.asarray(indices, int)
        x = torch.as_tensor(self.space.x[indices], dtype=self.dtype)
        self.model.eval()
        self.model.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(100000), gpytorch.settings.fast_pred_var(False):
            if joint:
                p = self.model(x)
                means = p.mean.cpu().numpy()
                cov = p.covariance_matrix.cpu().numpy() * self.scale**2
                var = np.diag(cov).copy()
            else:
                means, variances = [], []
                for chunk in x.split(len(x) if self.nature else 512):
                    p = self.model(chunk)
                    means.append(p.mean.cpu().numpy())
                    variances.append(p.variance.cpu().numpy())
                means, var = np.concatenate(means), np.concatenate(variances) * self.scale**2
                cov = None
        noise = float(self.model.likelihood.noise.item()) * self.scale**2
        return Prediction(means * self.scale + self.center, np.maximum(var,1e-12),
                          np.full(len(indices),noise),cov)

    def predict_standardized(self,indices):
        self.model.eval()
        x=torch.as_tensor(self.space.x[indices],dtype=self.dtype)
        with torch.no_grad(),gpytorch.settings.fast_pred_var(False),gpytorch.settings.max_cholesky_size(100000):
            p=self.model(x)
            return p.mean.cpu().numpy(),p.variance.cpu().numpy()

    def add_belief_and_refit(self, index, standardized_belief):
        """Author's KB updates: keep outcome scaling and warm GP parameters fixed initially,
        append a posterior mean, then run another 100 Adam steps."""
        x = torch.cat([self.model.train_inputs[0], torch.as_tensor(self.space.x[[index]], dtype=self.dtype)])
        target = torch.cat([self.model.train_targets, torch.tensor([standardized_belief], dtype=self.dtype)])
        self._train(x, target)

class TreeSurrogate:
    def __init__(self, space, *, variant='rf', seed=0):
        self.space, self.variant, self.seed = space, variant, seed
        self.diagnostics = {}
    def fit(self, indices, y):
        cls = RandomForestRegressor if self.variant == 'rf' else ExtraTreesRegressor
        self.model = cls(n_estimators=128, min_samples_leaf=1,
                         max_features=1.0 if self.variant=='rf' else .7,
                         bootstrap=self.variant=='rf', n_jobs=1, random_state=self.seed)
        self.model.fit(self.space.x[indices], np.asarray(y))
        self.noise = max(2., .08 * np.std(y)) ** 2
        return self
    def predict(self, indices, joint=False):
        x = self.space.x[indices]
        draws = np.array([tree.predict(x) for tree in self.model.estimators_])
        means = draws.mean(0)
        centered = draws - means
        cov = centered.T @ centered / (len(draws)-1) if joint else None
        return Prediction(means, np.maximum(draws.var(0,ddof=1), 1e-6), np.full(len(indices),self.noise),cov)

class TabPFNSurrogate:
    """TabPFN-v2 marginal predictive distribution; no invented joint covariance."""
    def __init__(self, space, *, seed=0, estimators=4, exact_ei=False):
        self.space, self.seed, self.estimators = space, seed, estimators
        self.exact_ei=exact_ei
        self.diagnostics = {}
    def fit(self, indices, y):
        from tabpfn import TabPFNRegressor
        checkpoint = ROOT / 'weights' / 'tabpfn-v2-regressor.ckpt'
        if not checkpoint.exists():
            raise FileNotFoundError('TabPFN weights missing. Run tools/fetch_tabpfn.py first.')
        verify_tabpfn_checkpoint(str(checkpoint),checkpoint.stat().st_mtime_ns)
        self.model = TabPFNRegressor(n_estimators=self.estimators, device=os.getenv('REACTION_TABPFN_DEVICE','cpu'),
                                    model_path=checkpoint, random_state=self.seed, n_jobs=1,
                                    categorical_features_indices=self.space.categorical_indices,
                                    fit_mode='fit_with_cache')
        self.model.fit(self.space.raw_x[indices], np.asarray(y))
        self.best_y=float(np.max(y))
        return self
    def predict(self, indices, joint=False):
        if joint:
            raise NotImplementedError('TabPFN adapter supplies marginal distributions only')
        means, variances, improvements = [], [], []
        for chunk in np.array_split(np.asarray(indices), max(1, math.ceil(len(indices)/512))):
            out = self.model.predict(self.space.raw_x[chunk], output_type='full')
            logits = out['logits']
            criterion = out['criterion']
            means.append(np.asarray(out['mean']))
            variances.append(criterion.variance(logits).detach().cpu().numpy())
            if self.exact_ei:
                improvements.append(criterion.ei(logits,best_f=self.best_y).detach().cpu().numpy())
        mean, var = np.concatenate(means), np.concatenate(variances)
        return Prediction(mean, np.maximum(var,1e-6),np.zeros(len(indices)),
                          expected_improvement=np.concatenate(improvements) if improvements else None)
