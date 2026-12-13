"""Compare MLP surrogates with archived GP runs on the same EDBO tasks."""
from __future__ import annotations
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

from batch10_core import BATCH, WEEKS, OBS_SD, SCALE, initial_batch, expected_improvement, suggest
from run_week_matrix import hashed_seed, independent_label_noise, posterior
from storage import get_picks
import numpy as np
from scipy.linalg import cholesky, solve_triangular

BASE=Path(__file__).resolve().parent
ARCHIVE=BASE.parent/"00_Archive"
TASKS=json.loads((BASE/"tasks"/"catalog.json").read_text())
SEEDS=list(range(6200,6232))
INITS=["random","kmeans"]
SIGMAS=[5,10,15,20,25,30,35,40,50,100]
PULSES=[("clean",[0]*7)]
for sd in SIGMAS:
    PULSES.extend((f"w{w+1}_{sd}",[sd if j==w else 0 for j in range(7)]) for w in range(7))
FOCUSED=[PULSES[0],*[(name,week) for name,week in PULSES if name in ["w2_20","w2_50","w4_20"]],("all20",[20]*7)]
POLICIES=["keep","exclude","defer","keep_once"]
ACQ=["ei","qnei","qlognei","mean","variance"]
GP_AXIS=["ordinary","role_mix"]
LIB=BASE/("choose.dll" if os.name=="nt" else "choose.so")

def random_weights(x, seed):
    rng=np.random.default_rng(seed)
    return rng.normal(size=(x.shape[1],32))/np.sqrt(x.shape[1]), rng.normal(size=(32,48))/np.sqrt(32)

def embedding(x, weights, idx=None, labels=None):
    """Fixed random MLP, or fit hidden layers to the observed labels with limited Adam steps."""
    first,second=weights
    if idx is not None:
        train=x[idx]
        center=labels.mean()
        targets=(labels-center)/SCALE
        params=[first.copy(),second.copy(),np.zeros(48)]
        momentum=[np.zeros_like(p) for p in params]
        square=[np.zeros_like(p) for p in params]
        a,b,head=params
        for step in range(1,33):
            hidden=np.tanh(train@a)
            h=np.tanh(hidden@b)
            error=(h@head-targets)/len(train)
            layer2=error[:,None]*head[None,:]*(1-h*h)
            layer1=(layer2@b.T)*(1-hidden*hidden)
            gradients=[train.T@layer1+0.002*(a-first),hidden.T@layer2+0.002*(b-second),
                       h.T@error+0.02*head]
            for j,g in enumerate(gradients):
                momentum[j]=.9*momentum[j]+.1*g
                square[j]=.999*square[j]+.001*g*g
                params[j]-=.012*(momentum[j]/(1-.9**step))/(np.sqrt(square[j]/(1-.999**step))+1e-8)
        first,second,_=params
    vectors=np.tanh(np.tanh(x@first)@second)
    return SCALE*vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)

def content(name):
    path=ARCHIVE/name
    return path if path.exists() else BASE/name

def loads(z, path):
    return np.load(io.BytesIO(z.read(path)))

def fields(task):
    with np.load(BASE/"tasks"/f"{task}.npz") as f:
        return f["ids"],f["truth"],f["initialization"],f["dft"]

def mc_draw(fn,phi,points,labels,observations,mu,proj,chol,weight_draw,error,blocked,order,smooth):
    prior=weight_draw@phi.T
    residual=solve_triangular(chol,(prior[:,points]+error[:,points]).T,lower=True,check_finite=False)
    samples=np.ascontiguousarray(prior-residual.T@proj+mu)
    incumbent=np.ascontiguousarray(samples[:,points].max(axis=1))
    mask=np.ascontiguousarray(blocked.astype(np.uint8))
    out=np.empty(BATCH,np.int32)
    fn(samples.ctypes.data,incumbent.ctypes.data,mask.ctypes.data,order.ctypes.data,
       len(samples),len(mu),BATCH,int(smooth),out.ctypes.data)
    if (out<0).any():
        raise ValueError("Acquisition exhausted eligible candidates.")
    return out

def variance_choice(k,var,proj,blocked,order):
    mask=blocked.copy()
    variance=var.copy()
    chosen=[]
    corrections=[]
    for _ in range(BATCH):
        j=order[np.argmax(np.where(mask,-np.inf,variance)[order])]
        chosen.append(j)
        mask[j]=True
        delta=k[j]-proj[:,j]@proj
        for earlier in corrections:
            delta-=earlier[j]*earlier
        delta/=np.sqrt(max(variance[j],0.)+OBS_SD**2)
        variance-=delta*delta
        corrections.append(delta)
    return np.asarray(chosen)

class FeatureKernel:
    """Materialize only the kernel rows needed for a selection."""
    def __init__(self,features):
        self.features=features
    def __getitem__(self,key):
        if isinstance(key,tuple):
            row,col=key
            return self.features[row]@self.features[col].T
        return self.features[key]@self.features.T

def feature_posterior(phi,points,y):
    train=phi[points]
    cov=train@train.T
    cov.flat[::len(points)+1]+=OBS_SD**2
    chol=cholesky(cov,lower=True,check_finite=False)
    proj=solve_triangular(chol,train@phi.T,lower=True,check_finite=False)
    center=y[:BATCH].mean()
    alpha=solve_triangular(chol,y-center,lower=True,check_finite=False)
    mu=center+alpha@proj
    variance=np.maximum(SCALE**2-np.einsum("ij,ij->j",proj,proj),0.)
    return mu,variance,proj,chol

class Replay:
    def __init__(self,task,ids,truth,init,x,seed,starts,wide=True):
        self.ids,self.truth=ids,truth
        self.x=x
        self.order=np.argsort(ids).astype(np.int32)
        self.read_error=independent_label_noise(task,seed,ids)
        self.starts=starts
        self.weights=random_weights(x,hashed_seed(f"mlp/{task}/{seed}"))
        self.phi=embedding(x,self.weights)
        self.k=self.phi@self.phi.T
        self.backups=[]
        for mode,start in zip(INITS,starts):
            left=np.setdiff1d(np.arange(len(ids)),start)
            self.backups.append(left[initial_batch(task,ids[left],init[left],mode,seed+100000)])
        self.cached={}
        self.kept_final={}
        self.draws={}
        if not wide:
            for week in range(1,7):
                rng=np.random.default_rng(hashed_seed(f"mlp-mc/{task}/{seed}/{week}"))
                self.draws[week]=(rng.standard_normal((64,self.phi.shape[1])),
                                  OBS_SD*rng.standard_normal((64,len(self.ids))))
            self.fn=ctypes.CDLL(str(LIB)).choose
            self.fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4+[ctypes.c_void_p]
            self.fn.restype=None

    def read(self,indices,levels):
        return self.truth[indices]+self.read_error[indices]*np.repeat(levels,BATCH)

    def recommend(self,ii,path,levels,excluded,method,trained,diagnose):
        week=len(path)
        trusted=[j for j in range(week) if j!=excluded]
        if not trusted:
            return self.backups[ii],(np.nan,np.nan)
        points=path[trusted].ravel()
        observed=self.read(points,np.asarray(levels)[trusted])
        cache_key=(ii,method,trained,tuple(path.ravel()),tuple(np.asarray(levels)[trusted]),excluded,diagnose)
        if cache_key in self.cached:return self.cached[cache_key]
        blocked=np.zeros(len(self.ids),bool)
        blocked[path.ravel()]=True
        phi,k=self.phi,self.k
        if trained:
            phi=embedding(self.x,self.weights,points,observed)
            k=FeatureKernel(phi)
            mu,var,proj,chol=feature_posterior(phi,points,observed)
        else:
            mu,var,proj,chol=posterior(k,points,observed,observed[:BATCH].mean())
        diag=(np.nan,np.nan)
        if method=="ei":
            chosen=suggest(k,mu,var,proj,observed.max(),blocked,self.order)
            if diagnose:
                moments=var.copy()
                updates=[]
                per_step=[]
                for j in chosen:
                    per_step.append(((mu[~blocked]>mu[j]+1e-10).sum()<5,
                                     (moments[~blocked]>moments[j]+1e-9).sum()<5))
                    blocked[j]=True
                    delta=k[j]-proj[:,j]@proj
                    for old in updates:delta-=old[j]*old
                    delta/=np.sqrt(max(moments[j],0.)+OBS_SD**2)
                    moments-=delta*delta
                    updates.append(delta)
                diag=np.mean(per_step,axis=0)
        elif method=="mean":
            chosen=self.order[np.argsort(-np.where(blocked,-np.inf,mu)[self.order],kind="stable")[:BATCH]]
        elif method=="variance":
            chosen=variance_choice(k,var,proj,blocked,self.order)
        else:
            weight,sample_error=self.draws[week]
            chosen=mc_draw(self.fn,phi,points,observed,None,mu,proj,chol,weight,sample_error,blocked,self.order,method=="qlognei")
        answer=(chosen,diag)
        self.cached[cache_key]=answer
        return answer

    def final(self,path,levels,excluded,trained):
        trusted=[i for i in range(WEEKS) if i!=excluded]
        indices=path[trusted].ravel()
        labels=self.read(indices,np.asarray(levels)[trusted])
        key=(tuple(indices),tuple(np.asarray(levels)[trusted]),trained)
        if key in self.kept_final:return self.kept_final[key]
        phi=self.phi[indices]
        if trained: phi=embedding(self.x,self.weights,indices,labels)[indices]
        mu=posterior(phi@phi.T,np.arange(len(indices)),labels,labels[:10].mean())[0]
        result=(indices[labels.argmax()],indices[mu.argmax()])
        self.kept_final[key]=result
        return result

    def replay(self,ii,levels,policy="keep",method="ei",trained=False,clean=None,diagnose=False):
        pulse=np.flatnonzero(levels)
        marked=int(pulse[0]) if len(pulse)==1 else None
        path=np.empty((WEEKS,BATCH),np.int16)
        path[0]=self.starts[ii]
        diag=np.full((WEEKS,2),np.nan)
        for w in range(1,WEEKS):
            if clean is not None and marked is not None and w<=marked and not diagnose:
                path[w]=clean[w]
                continue
            exclude_now=marked is not None and w>marked and (
               policy=="exclude" or (policy=="defer" and w==marked+1) or (policy=="keep_once" and w>marked+1))
            path[w],diag[w]=self.recommend(ii,path[:w],levels[:w],marked if exclude_now else None,
                                          method,trained,diagnose)
        excluded=marked if policy in ["exclude","keep_once"] else None
        final=self.final(path,levels,excluded,trained)
        return path,diag,final

def work(spec):
    task,start,mode=spec
    name=task["task"]
    ids,truth,init,x=fields(name)
    x=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),.12)
    with ZipFile(content("SMBO_Weekly_Noise_Gradient.zip")) as z, loads(z,f"raw/{name}_{start}.npz") as f:
        baseline=get_picks(f)
    count=len(baseline)
    if mode=="wide": shape=(count,2,len(PULSES),len(POLICIES))
    else: shape=(count,2,len(FOCUSED),2,len(ACQ))
    picks=np.empty((*shape,WEEKS,BATCH),np.int16)
    diagnostics=np.full((*shape,WEEKS,2),np.nan,np.float32)
    final=np.empty((*shape,2),np.int16)
    for s in range(count):
        runner=Replay(name,ids,truth,init,x,start+s,baseline[s,:,0,0,0,0],wide=mode=="wide")
        for ii in range(2):
            if mode=="wide":
                for ci,(_,levels) in enumerate(PULSES):
                    for pi,policy in enumerate(POLICIES):
                        k=(s,ii,ci,pi)
                        if ci==0 and pi:
                            picks[k],diagnostics[k],final[k]=picks[s,ii,0,0],diagnostics[s,ii,0,0],final[s,ii,0,0]
                            continue
                        picks[k],diagnostics[k],final[k]=runner.replay(ii,levels,policy,clean=picks[s,ii,0,0] if ci else None,
                                                                     diagnose=pi==0)
            else:
                for ci,(_,levels) in enumerate(FOCUSED):
                    for variant in range(2):
                        for mi,method in enumerate(ACQ):
                            k=(s,ii,ci,variant,mi)
                            picks[k],diagnostics[k],final[k]=runner.replay(ii,levels,method=method,trained=bool(variant),
                                                                         diagnose=method=="ei")
    batches,idx=np.unique(picks.reshape(-1,BATCH),axis=0,return_inverse=True)
    idx=idx.reshape(picks.shape[:-1]).astype(np.uint16 if len(batches)<65536 else np.uint32)
    path=BASE/mode/f"{name}_{start}.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,batches=batches,batch_index=idx,diag=diagnostics,final=final)
    tmp.replace(path)
    return name,start

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["wide","focused"])
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--task")
    args=parser.parse_args()
    if args.mode=="focused":
        subprocess.run(["g++","-O3","-shared","-fPIC","-static-libgcc","-static-libstdc++",str(BASE/"choose.cpp"),"-o",str(LIB)],check=True)
    (BASE/args.mode).mkdir(exist_ok=True)
    specs=[(t,s,args.mode) for t in sorted(TASKS,key=lambda t:-t["n"]) for s in SEEDS[::4]
           if (not args.task or t["task"]==args.task) and not (BASE/args.mode/f"{t['task']}_{s}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(work,spec) for spec in specs]
        for n,future in enumerate(as_completed(jobs),1):
            future.result()
            if n%8==0 or n==len(jobs):print(f"{n}/{len(jobs)} {args.mode}",flush=True)
