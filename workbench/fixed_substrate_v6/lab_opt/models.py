"""All new comparisons use float64 and identical fitting/likelihood settings."""
import copy, warnings
import numpy as np
import torch
from gpytorch.kernels import Kernel,MaternKernel,ScaleKernel
from gpytorch.priors import GammaPrior
from gpytorch.constraints import GreaterThan
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.models import SingleTaskGP
from .material_kernels import MaterialMean,SignedCorrelationKernel,GatedMaterialKernel

class EqualityKernel(Kernel):
    has_lengthscale=False
    def forward(self,x1,x2,diag=False,**kwargs):
        if diag: return (x1[...,0]==x2[...,0]).to(x1.dtype)
        return (x1[..., :,None,0]==x2[...,None,:,0]).to(x1.dtype)

class GP:
    def __init__(self,space,architecture='onehot',steps=100,length_profile='legacy'):
        self.space,self.architecture,self.steps=space,architecture,steps
        if length_profile not in ["legacy","local"]:raise ValueError("Unknown length profile")
        self.length_profile=length_profile
        self.x=torch.tensor(space.onehot if architecture=='onehot' else space.mixed,dtype=torch.float64)
    def fit(self,indices,y,se=None):
        self.indices=list(indices); y=np.asarray(y,float)
        self.center=float(y.mean()); self.scale=max(float(y.std()),1e-6)
        xx=self.x[self.indices]; yy=torch.tensor((y-self.center)/self.scale,dtype=torch.float64)[:,None]
        d=self.space.z.shape[1]
        def matern(dims,profile=None):
            profile=profile or self.length_profile
            k=MaternKernel(nu=2.5,ard_num_dims=len(dims),active_dims=dims,lengthscale_prior=GammaPrior(3.,6.) if profile=='local' else GammaPrior(2.,.2))
            k.lengthscale=.5 if profile=='local' else 5.;return k
        def scaled(k,initial=8.):
            k=ScaleKernel(k,outputscale_prior=GammaPrior(5.,.5));k.outputscale=initial;return k
        eq=lambda:EqualityKernel(active_dims=[d])
        if self.architecture=='onehot': cov=scaled(matern(list(range(xx.shape[1]))))
        elif self.architecture=='independent': cov=scaled(eq()*matern(list(range(d))))
        elif self.architecture in ['shared','offset_shared']:
            cov=scaled(matern(list(range(d))),4.)+scaled(eq()*matern(list(range(d))),4.)
        elif self.architecture in ['gated','signed','signed_smooth']:
            shared=matern(list(range(d)))
            if self.architecture.startswith('signed'):
                shared=SignedCorrelationKernel(len(self.space.levels),active_dims=[d])*shared
            local_profile='legacy' if self.architecture=='signed_smooth' else 'local'
            private=eq()*matern(list(range(d)),local_profile)
            cov=scaled(GatedMaterialKernel(shared,private))
        else: raise ValueError(self.architecture)
        mean=MaterialMean(len(self.space.levels),d) if self.architecture in ['offset_shared','gated','signed','signed_smooth'] else ConstantMean()
        kwargs={}
        if se is not None:
            kwargs['train_Yvar']=torch.tensor((np.asarray(se)/self.scale)**2,dtype=torch.float64)[:,None].clamp_min(1e-8)
        else:
            likelihood=GaussianLikelihood(noise_prior=GammaPrior(1.5,.5))
            likelihood.noise=1.;likelihood.noise_covar.register_constraint('raw_noise',GreaterThan(1e-5))
            kwargs['likelihood']=likelihood
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.model=SingleTaskGP(xx,yy,covar_module=cov,mean_module=mean,outcome_transform=None,**kwargs).double()
        self._train();return self
    def _train(self):
        self.model.train();self.model.likelihood.train()
        opt=torch.optim.Adam(self.model.parameters(),lr=.1)
        mll=ExactMarginalLogLikelihood(self.model.likelihood,self.model)
        for _ in range(self.steps):
            opt.zero_grad();loss=-mll(self.model(self.model.train_inputs[0]),self.model.train_targets)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite GP loss')
            loss.backward();opt.step()
        self.model.eval();self.model.likelihood.eval()
        self.diagnostics={'negative_log_posterior_per_point':float(loss.detach()),'center':self.center,'scale':self.scale,
            'parameters':{n:p.detach().cpu().tolist() for n,p in self.model.named_parameters()}}
        from .material_kernels import MaterialMean,SignedCorrelationKernel,GatedMaterialKernel
        for module in self.model.modules():
            if isinstance(module,GatedMaterialKernel):self.diagnostics['shared_fraction']=float(module.rho.detach())
            if isinstance(module,SignedCorrelationKernel):self.diagnostics['material_correlation']=module.correlation.detach().tolist()
            if isinstance(module,MaterialMean):self.diagnostics['material_offsets_pp']=(module.offsets.detach()*self.scale).tolist()
    def predict(self,indices):
        with torch.no_grad():
            p=self.model.posterior(self.x[list(indices)])
            return p.mean.squeeze(-1).numpy()*self.scale+self.center, p.variance.squeeze(-1).numpy()*self.scale**2
    def believer(self,index):
        """KB warm refit at unchanged outcome scale; no real label is used."""
        with torch.no_grad():
            pred=self.model.posterior(self.x[[index]]).mean.flatten()
        x=torch.cat([self.model.train_inputs[0],self.x[[index]]]);y=torch.cat([self.model.train_targets,pred])
        if hasattr(self.model.likelihood,'noise_covar') and self.model.likelihood.noise_covar.noise.numel()>1:
            old=self.model.likelihood.noise_covar.noise
            self.model.likelihood.noise_covar.noise=torch.cat([old,old.mean().reshape(1)])
        self.model.set_train_data(x,y,strict=False);self.model.prediction_strategy=None;self._train()
