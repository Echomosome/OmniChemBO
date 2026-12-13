"""Exact finite-pool latent GP posterior cache; no candidate pruning or truth access."""
import torch
from botorch.models.gpytorch import GPyTorchModel
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator

class FinitePoolPosterior(GPyTorchModel):
    _num_outputs=1
    def __init__(self,gp):
        super().__init__()
        with torch.no_grad():
            posterior=gp.model.posterior(gp.x)
            self.register_buffer('means',posterior.mean.squeeze(-1).detach())
            self.register_buffer('covariance',posterior.mvn.covariance_matrix.detach())
        self.x=torch.arange(len(gp.x),dtype=gp.x.dtype,device=gp.x.device)[:,None]
        self.train_inputs=(self.x[gp.indices],)

    @property
    def batch_shape(self):return torch.Size()

    def posterior(self,X,output_indices=None,observation_noise=False,posterior_transform=None,**kwargs):
        if observation_noise is not False:raise ValueError('Cache represents latent posterior only')
        if output_indices not in (None,[0]):raise ValueError('Single-output cache')
        index=X[...,0].long()
        if X.shape[-1]!=1 or not torch.equal(index.to(X.dtype),X[...,0]) or bool((index<0).any()) or bool((index>=len(self.means)).any()):
            raise ValueError('Cache accepts integer candidate indices, not physical descriptors')
        mean=self.means[index]
        covariance=self.covariance[index.unsqueeze(-1),index.unsqueeze(-2)]
        post=GPyTorchPosterior(MultivariateNormal(mean,DenseLinearOperator(covariance)))
        return posterior_transform(post) if posterior_transform is not None else post
