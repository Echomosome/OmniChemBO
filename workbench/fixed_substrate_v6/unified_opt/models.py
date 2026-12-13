"""Small-sample, role-balanced descriptor GP; no new chemical labels.

Each molecular role gets one lengthscale on RMS descriptor distance.
Compare product interactions against a learned additive/product mixture.
"""
import math
import warnings
import numpy as np
import torch
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior, NormalPrior
from gpytorch.means import ConstantMean
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.constraints import GreaterThan
from botorch.models import SingleTaskGP
from lab_opt.models import GP


class RoleKernel(Kernel):
    has_lengthscale = False

    def __init__(self, groups, mixture=False, length_profile='local'):
        super().__init__()
        if length_profile not in ['local', 'smooth']: raise ValueError('Unknown role length profile')
        self.groups, self.mixture = groups, mixture
        self.parts = torch.nn.ModuleList()
        for dims in groups:
            if not dims: raise ValueError('Empty descriptor role')
            k = MaternKernel(nu=2.5, lengthscale_prior=GammaPrior(3., 6. if length_profile == 'local' else 2.))
            k.lengthscale = .5 if length_profile == 'local' else 1.5
            self.parts.append(k)
        if mixture:
            self.register_parameter('raw_interaction', torch.nn.Parameter(torch.zeros(())))
            self.register_prior('interaction_prior', NormalPrior(0., 1.5), 'raw_interaction')

    @property
    def interaction_weight(self):
        return self.raw_interaction.sigmoid() if self.mixture else 1.

    def forward(self, x1, x2, diag=False, **kwargs):
        vals = []
        for dims, kernel in zip(self.groups, self.parts):
            a, b = x1[..., dims] / math.sqrt(len(dims)), x2[..., dims] / math.sqrt(len(dims))
            v = kernel(a, b, diag=diag, **kwargs)
            vals.append(v if diag else v.to_dense())
        v = torch.stack(vals)
        interaction = v.prod(dim=0)
        if not self.mixture: return interaction
        w = self.interaction_weight
        return w * interaction + (1 - w) * v.mean(dim=0)


class RoleGP(GP):
    def __init__(self, space, mixture=False, steps=100, length_profile='local'):
        super().__init__(space, 'onehot', steps)
        self.mixture = mixture
        self.role_length_profile = length_profile

    def fit(self, indices, y, se=None):
        self.indices = list(indices)
        y = np.asarray(y, float)
        self.center, self.scale = float(y.mean()), max(float(y.std()), 1e-6)
        xx = self.x[self.indices]
        yy = torch.tensor((y - self.center) / self.scale, dtype=torch.float64)[:, None]
        kernel = RoleKernel(self.space.role_dims, self.mixture, self.role_length_profile)
        cov = ScaleKernel(kernel, outputscale_prior=GammaPrior(5., .5))
        cov.outputscale = 8.
        kwargs = {}
        if se is not None:
            kwargs['train_Yvar'] = torch.tensor((np.asarray(se) / self.scale)**2, dtype=torch.float64)[:, None].clamp_min(1e-8)
        else:
            likelihood = GaussianLikelihood(noise_prior=GammaPrior(1.5, .5))
            likelihood.noise = 1.
            likelihood.noise_covar.register_constraint('raw_noise', GreaterThan(1e-5))
            kwargs['likelihood'] = likelihood
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.model = SingleTaskGP(xx, yy, covar_module=cov, mean_module=ConstantMean(),
                                      outcome_transform=None, **kwargs).double()
        self._train()
        self.diagnostics.update(role_lengthscales=[float(k.lengthscale.detach()) for k in self.model.covar_module.base_kernel.parts],
                                role_sizes=[len(g) for g in self.space.role_dims],
                                interaction_weight=float(torch.as_tensor(self.model.covar_module.base_kernel.interaction_weight).detach()),
                                trainable_parameter_count=sum(p.numel() for p in self.model.parameters()))
        return self
