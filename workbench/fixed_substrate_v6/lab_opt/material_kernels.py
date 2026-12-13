"""Small-sample material structure: offsets, gated residuals, signed correlations.

All categories are lookup indices; no Euclidean distance between labels is used.
The constructions are PSD by sums/products of PSD kernels with positive weights.
"""
import torch
from gpytorch.kernels import Kernel
from gpytorch.means import Mean
from gpytorch.priors import NormalPrior

class MaterialMean(Mean):
    def __init__(self,num_materials,material_dim):
        super().__init__();self.material_dim=material_dim
        self.register_parameter('constant',torch.nn.Parameter(torch.zeros(())))
        self.register_parameter('raw_offsets',torch.nn.Parameter(torch.zeros(num_materials)))
        self.register_prior('offset_prior',NormalPrior(0.,1.),'raw_offsets')
    @property
    def offsets(self):return self.raw_offsets-self.raw_offsets.mean()
    def forward(self,x):
        return self.constant+self.offsets[x[...,self.material_dim].long()]

class SignedCorrelationKernel(Kernel):
    """C = D^-1/2 (w w^T + I) D^-1/2, rank-one factor plus identity.

    Positive, negative and near-zero cross-material correlations are possible.
    Fixing the diagonal addition to 1 removes a redundant covariance scale.
    Equal initial weights ensure label-permutation equivariance at initialization.
    """
    has_lengthscale=False
    def __init__(self,num_materials,**kwargs):
        super().__init__(**kwargs)
        self.register_parameter('weights',torch.nn.Parameter(torch.full((num_materials,),.5)))
        self.register_prior('weight_prior',NormalPrior(0.,1.),'weights')
    @property
    def correlation(self):
        w=self.weights;b=w[:,None]*w[None,:]+torch.eye(len(w),device=w.device,dtype=w.dtype)
        sd=b.diag().sqrt();return b/(sd[:,None]*sd[None,:])
    def forward(self,x1,x2,diag=False,**kwargs):
        i=x1[...,0].long();j=x2[...,0].long();c=self.correlation
        return c[i,j] if diag else c[i.unsqueeze(-1),j.unsqueeze(-2)]

class GatedMaterialKernel(Kernel):
    """One total scale outside; rho selects shared/correlated vs private structure."""
    has_lengthscale=False
    def __init__(self,shared,private):
        super().__init__();self.shared=shared;self.private=private
        self.register_parameter('raw_gate',torch.nn.Parameter(torch.zeros(())))
        self.register_prior('gate_prior',NormalPrior(0.,1.5),'raw_gate')
    @property
    def rho(self):return self.raw_gate.sigmoid()
    def forward(self,x1,x2,diag=False,**kwargs):
        return self.rho*self.shared(x1,x2,diag=diag,**kwargs)+(1-self.rho)*self.private(x1,x2,diag=diag,**kwargs)
