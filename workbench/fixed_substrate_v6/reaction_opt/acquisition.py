"""Batch policies. Fantasy outcomes stay inside these functions."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr, logsumexp
from scipy.stats import norm
from scipy.stats import rankdata
import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.acquisition.max_value_entropy_search import qLowerBoundMaxValueEntropy

def ei(mean, variance, best, jitter=0.):
    std = np.sqrt(np.maximum(variance,1e-16))
    improvement = np.asarray(mean) - best - jitter
    z = improvement / std
    return np.maximum(improvement * ndtr(z) + std * np.exp(-.5*z*z)/np.sqrt(2*np.pi), 0.)

def feature_distance(space, indices, point):
    x, z = space.x[indices], space.x[point]
    return sum(((x[:,g]-z[g])**2).sum(1) / (2 if len(g)>1 else 1) for g in space.groups)/len(space.groups)

def diverse_top(space, available, scores, q, strength=.08):
    available = np.asarray(available, int)
    work = np.asarray(scores,float).copy()
    selected = []
    for _ in range(q):
        j = int(np.argmax(work))
        selected.append(int(available[j]))
        if strength:
            valid=np.isfinite(work)
            work[valid] *= (1-np.exp(-feature_distance(space, available, available[j])/strength))[valid]
        work[j] = -np.inf
    return selected

def nature_kb(gp, available, q, best):
    """Matérn-ARD / author EI(delta=.01) / refitting KB, in standardized yield units."""
    available = list(map(int, available))
    selected = []
    standardized_best = (best - gp.center)/gp.scale
    for k in range(q):
        # The reference computes predictions on the full domain before excluding IDs.
        # Preserve this, and pandas' reference tie ordering, in the float32 baseline.
        full_mean,full_var = gp.predict_standardized(np.arange(len(gp.space.frame)))
        mean=full_mean[available]
        stdev=np.sqrt(full_var[available])+1e-6
        improvement=mean-standardized_best-.01
        z=improvement/stdev
        scores=improvement*norm.cdf(z)+stdev*norm.pdf(z)
        scores[stdev < .01] = 0.
        j = int(pd.Series(scores).sort_values(ascending=False).index[0])
        index = available.pop(j)
        selected.append(index)
        if k + 1 < q:
            gp.add_belief_and_refit(index,float(mean[j]))
    return selected

def qlog_batch(gp, available, q, seed=0, mc_samples=64):
    """Full finite candidate enumeration, greedy joint qLogNEI; no prefilter."""
    remaining = np.asarray(available,int)
    selected = []
    baseline = gp.model.train_inputs[0]
    for step in range(q):
        sampler = SobolQMCNormalSampler(torch.Size([mc_samples]),seed=seed+step)
        pending = torch.as_tensor(gp.space.x[selected],dtype=gp.dtype) if selected else None
        acq = qLogNoisyExpectedImprovement(gp.model,X_baseline=baseline,sampler=sampler,
                                          X_pending=pending,prune_baseline=False,cache_root=True)
        scores = []
        with torch.no_grad():
            for chunk in np.array_split(remaining,max(1,math.ceil(len(remaining)/128))):
                x = torch.as_tensor(gp.space.x[chunk],dtype=gp.dtype).unsqueeze(1)
                scores.append(acq(x).cpu().numpy())
        score = np.concatenate(scores)
        if not np.isfinite(score).all():
            raise FloatingPointError('Nonfinite qLogNEI score')
        j = int(np.argmax(score))
        selected.append(int(remaining[j]))
        remaining = np.delete(remaining,j)
    return selected

def gibbon_batch(gp,available,q,seed=0):
    """BoTorch's GIBBON lower-bound information acquisition, greedy finite batches."""
    torch.manual_seed(seed)
    remaining=np.asarray(available,int)
    xall=torch.as_tensor(gp.space.x[remaining],dtype=gp.dtype)
    acq=qLowerBoundMaxValueEntropy(gp.model,candidate_set=xall,num_mv_samples=10,use_gumbel=True)
    selected=[]
    for _ in range(q):
        scores=[]
        with torch.no_grad():
            for chunk in np.array_split(remaining,max(1,math.ceil(len(remaining)/128))):
                scores.append(acq(torch.as_tensor(gp.space.x[chunk],dtype=gp.dtype).unsqueeze(1)).cpu().numpy())
        score=np.concatenate(scores)
        if not np.isfinite(score).all():raise FloatingPointError('Nonfinite GIBBON score')
        j=int(np.argmax(score));selected.append(int(remaining[j]));remaining=np.delete(remaining,j)
        acq.set_X_pending(torch.as_tensor(gp.space.x[selected],dtype=gp.dtype))
    return selected

def mixture_ei(predictions,weights,best):
    return sum(w*(p.expected_improvement if p.expected_improvement is not None else ei(p.mean,p.variance,best))
               for w,p in zip(weights,predictions))

def rank_mixture(predictions,weights,best):
    """Fuse acquisition ranks rather than their potentially miscalibrated magnitudes."""
    return sum(w*rankdata(p.expected_improvement if p.expected_improvement is not None else ei(p.mean,p.variance,best),
                         method='average')/len(p.mean) for w,p in zip(weights,predictions))

def pool_qnei_batch(models,weights,available,observed,y_observed,q,rng,pool_size=192,paths=256):
    """Joint Monte-Carlo qNEI for a finite mixture, with a documented candidate shortlist."""
    predictions=[m.predict(available) for m in models]
    pool=shortlist(available,predictions,weights,max(y_observed),rng,pool_size)
    all_indices=np.r_[np.asarray(observed,int),pool]
    components=rng.choice(len(models),size=paths,p=weights)
    samples=np.empty((paths,len(all_indices)))
    for k,model in enumerate(models):
        loc=np.flatnonzero(components==k)
        if len(loc):
            p=model.predict(all_indices,joint=True)
            samples[loc]=p.mean+rng.standard_normal((len(loc),len(all_indices)))@stable_cholesky(p.covariance).T
    n0=len(observed)
    incumbent=samples[:,:n0].max(axis=1)
    latent=samples[:,n0:]
    selected=[]
    for _ in range(q):
        improvement=np.maximum(latent-incumbent[:,None],0.).mean(0)
        improvement[selected]=-np.inf
        j=int(np.argmax(improvement));selected.append(j)
        incumbent=np.maximum(incumbent,latent[:,j])
    return pool[selected].tolist()

def shortlist(available,predictions,weights,best,rng,size=192):
    available = np.asarray(available,int)
    if len(available)<=size:
        return available
    mean=sum(w*p.mean for w,p in zip(weights,predictions))
    var=sum(w*(p.variance+p.mean**2) for w,p in zip(weights,predictions))-mean**2
    scores=mixture_ei(predictions,weights,best)
    chosen=[]
    for score,k in [(scores,size//3),(var,size//6),(mean,size//6)]:
        for i in np.argsort(-score,kind='stable')[:k]:
            if i not in chosen:chosen.append(int(i))
    missing=np.setdiff1d(np.arange(len(available)),chosen)
    chosen.extend(rng.choice(missing,size-len(chosen),replace=False).tolist())
    return available[chosen]

def stable_cholesky(cov):
    cov=(cov+cov.T)/2
    for extra in [1e-8,1e-6,1e-4,1e-2]:
        try:return np.linalg.cholesky(cov+np.eye(len(cov))*extra)
        except np.linalg.LinAlgError:pass
    vals,vec=np.linalg.eigh(cov)
    return vec @ np.diag(np.sqrt(np.maximum(vals,1e-8)))

def rollout_batch(space,models,weights,available,observed,y_observed,q,rng,remaining_budget,
                  pool_size=192,paths=16):
    """Finite two-batch Monte-Carlo rollout, with a cheap diversity-EI continuation.

    The continuation gets only fantasy observations at B and conditioned model
    predictions. The evaluator reads the sampled function at C AFTER C is chosen.
    It never gives the continuation the unobserved sampled response surface.
    """
    full_preds=[m.predict(available) for m in models]
    if remaining_budget<=q:
        return diverse_top(space,available,mixture_ei(full_preds,weights,max(y_observed)),q,.08)
    pool=shortlist(available,full_preds,weights,max(y_observed),rng,size=pool_size)
    all_indices=np.r_[np.asarray(observed,int),pool]
    predictions=[m.predict(all_indices,joint=True) for m in models]
    n0=len(observed)
    means=np.array([p.mean[n0:] for p in predictions])
    covs=np.array([p.covariance[n0:,n0:] for p in predictions])
    noises=np.array([p.noise[n0:] for p in predictions])
    score=sum(w*ei(mu,np.diag(cov),max(y_observed)) for w,mu,cov in zip(weights,means,covs))
    banks=[]
    def append(batch):
        batch=tuple(sorted(map(int,batch)))
        if batch not in banks:banks.append(batch)
    # Bank is built entirely from predictions; no truth table is visible.
    lookup={int(v):i for i,v in enumerate(pool)}
    append([lookup[i] for i in diverse_top(space,pool,score,q,.08)])
    for mu,cov in zip(means,covs):
        append([lookup[i] for i in diverse_top(space,pool,ei(mu,np.diag(cov),max(y_observed)),q,.08)])
    components=rng.choice(len(models),size=paths,p=weights)
    draws=np.empty((paths,len(all_indices)))
    for k,p in enumerate(predictions):
        ix=np.flatnonzero(components==k)
        if len(ix):
            draws[ix]=p.mean+rng.standard_normal((len(ix),len(all_indices)))@stable_cholesky(p.covariance).T
    for row in draws[:4,n0:]:
        append(np.argsort(-row,kind='stable')[:q])
    eps=rng.standard_normal((paths,q))
    distance=np.array([feature_distance(space,pool,index) for index in pool])
    continuation_q=min(q,remaining_budget-q)
    utilities=[]
    for batch in banks:
        b=np.asarray(batch,int)
        conditioned_covs=[]
        gains=[]
        factors=[]
        for k in range(len(models)):
            S=covs[k][np.ix_(b,b)]+np.diag(noises[k,b])+np.eye(q)*1e-7
            cf=cho_factor(S,lower=True)
            gain=cho_solve(cf,covs[k][:,b].T).T
            conditioned_covs.append(covs[k]-gain@covs[k][b,:])
            gains.append(gain)
            factors.append(cf)
        var=np.maximum(np.array([np.diag(c) for c in conditioned_covs]),1e-10)
        scores=[]
        for r in range(paths):
            sampled=draws[r,n0:]
            fantasy=sampled[b]+eps[r]*np.sqrt(noises[components[r],b])
            conditional_means=[]
            logweights=[]
            for k in range(len(models)):
                residual=fantasy-means[k,b]
                conditional_means.append(means[k]+gains[k]@residual)
                logdet=2*np.log(np.diag(factors[k][0])).sum()
                logweights.append(np.log(max(weights[k],1e-12))-.5*(residual@cho_solve(factors[k],residual)+logdet))
            conditional_means=np.array(conditional_means)
            posterior_weights=np.exp(logweights-logsumexp(logweights))
            incumbent=max(max(y_observed),max(fantasy))
            merit=sum(w*ei(mu,v,incumbent) for w,mu,v in zip(posterior_weights,conditional_means,var))
            merit[b]=-np.inf
            continuation=[]
            for _ in range(continuation_q):
                c=int(np.argmax(merit))
                continuation.append(c)
                valid=np.isfinite(merit)
                merit[valid]*=1-np.exp(-distance[c,valid]/.08)
                merit[c]=-np.inf
            scores.append(max(draws[r,:n0].max(),sampled[b].max(),sampled[continuation].max()))
        utilities.append(float(np.mean(scores)))
    best=banks[int(np.argmax(utilities))]
    return pool[list(best)].tolist()
