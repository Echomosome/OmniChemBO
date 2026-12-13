"""Free-pool optimizer. No substrate outcomes or benchmark goal accepted here."""
import numpy as np
import torch
from scipy.special import ndtr
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from unified_opt.optimizer import UnifiedOptimizer
from .initialization import initial_ids
from .finite_pool import FinitePoolPosterior

class WeeklyOptimizer(UnifiedOptimizer):
    def __init__(self,space,method,config,seed,initial):
        super().__init__(space,method,config,seed)
        self.initial=list(initial)
        if len(set(initial))!=len(initial) or not set(initial)<=set(space.ids): raise ValueError('Invalid initial IDs')

    def suggest(self,q=None):
        if self.pending: raise ValueError('Reveal complete pending batch first')
        q=int(q or self.config['batch_size'])
        available=self.available
        if len(available)<q: raise ValueError('Not enough unmeasured candidates for full weekly batch')
        if not self.observations:
            if len(self.initial)!=q: raise ValueError('Initialization must occupy exactly week one')
            self.pending=self.initial.copy();return self.pending.copy()
        if self.method=='random':
            rng=np.random.default_rng(self.seed+1009*self.round)
            chosen=rng.choice(available,size=q,replace=False).tolist()
        else:
            gp=self.fit();chosen=[]
            use_cache=self.method!="onehot_eikb" and self.config.get("finite_pool_cache",True)
            acq_model=FinitePoolPosterior(gp) if use_cache else gp.model
            acq_x=acq_model.x if use_cache else gp.x
            best=(max(r['yield'] for r in self.observations)-gp.center)/gp.scale
            for step in range(q):
                if self.method=='onehot_eikb':
                    with torch.no_grad():
                        post=gp.model.posterior(gp.x[available]);mu=post.mean.flatten().numpy();sd=post.variance.flatten().sqrt().numpy()
                    delta=mu-best-.01;z=delta/np.maximum(sd,1e-12)
                    scores=delta*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
                else:
                    sampler=SobolQMCNormalSampler(torch.Size([self.config.get('mc_samples',64)]),seed=self.seed+1009*self.round+step)
                    acq=qLogNoisyExpectedImprovement(acq_model,X_baseline=acq_x[gp.indices],sampler=sampler,
                         X_pending=acq_x[chosen] if chosen else None,prune_baseline=False,cache_root=True)
                    # Score full candidate pool in bounded chunks; same sampler/base draws across chunks.
                    with torch.no_grad():
                        n_joint=len(gp.model.train_inputs[0])+len(chosen)+1
                        # Bound temporary ARD pairwise-distance storage on high-dimensional pools.
                        safe_chunk=128 if use_cache else max(1,min(64,16_000_000//(gp.x.shape[-1]*n_joint*n_joint)))
                        chunk_size=self.config.get("acq_chunk_size",safe_chunk)
                        chunks=[acq(acq_x[available[j:j+chunk_size]].unsqueeze(-2)).detach().cpu().numpy() for j in range(0,len(available),chunk_size)]
                    scores=np.concatenate(chunks)
                if not np.isfinite(scores).all(): raise FloatingPointError('Nonfinite acquisition')
                pos=min(range(len(available)),key=lambda j:(-float(scores[j]),self.space.ids[available[j]]))
                index=available.pop(pos);chosen.append(index)
                if self.method=='onehot_eikb' and step<q-1: gp.believer(index)
        self.pending=[self.space.ids[i] for i in chosen]
        return self.pending.copy()
