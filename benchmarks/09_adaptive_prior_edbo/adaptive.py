"""Compare fixed and target-adaptive MLP prior weights on paired EDBO replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
from pathlib import Path
from zipfile import ZipFile

from batch10_core import BATCH, WEEKS, covariance_matrices, suggest
from run_week_matrix import independent_label_noise, posterior
import numpy as np
from scipy.linalg import solve_triangular

BASE = Path(__file__).resolve().parent
TASKS = [t for t in json.loads((BASE/"tasks"/"catalog.json").read_text()) if t["family"]!="direct_arylation"]
SEEDS = range(6200,6232)
FOLDS = ["task_holdout","substrate_holdout"]
CASES = ["clean","week2_sd20"]
INITS = ["random","kmeans"]
KERNELS = ["ordinary","role_mix"]
POLICIES = ["constant","half_mlp","full_mlp","fit_first10","fit_each_week"]
METRICS = ["gap","hit1","rmse_unseen","coverage90_unseen"]
ARCHIVE = "SMBO_Pretrained_Prior_Pilot.zip"
RAW = BASE/"raw"

def fit_weight(chol, profile, observed):
    """Constrained MAP for alpha after eliminating a free intercept via GLS."""
    a,p,y = solve_triangular(chol,np.stack([np.ones(len(observed)),profile,observed],axis=1),
                             lower=True,check_finite=False).T
    pp = p - a*(a@p)/(a@a)
    yy = y - a*(a@y)/(a@a)
    # alpha has a truncated N(0.5, 0.5²) regularizer, identical across folds.
    return float(np.clip((pp@yy+2.)/(pp@pp+4.),0,1))

def replay(kernel, truth, z, scenario, start, prior, order, strategy):
    labels = truth.copy()
    center = labels[start].mean()
    profile = prior-prior[start].mean()
    visited = start.copy()
    blocked = np.zeros(len(truth),np.bool_)
    blocked[start] = True
    optimum = truth.max()
    path = np.empty((WEEKS,BATCH),np.int16)
    scores = np.empty((WEEKS,len(METRICS)))
    weights = np.empty(WEEKS)
    path[0] = start
    for w in range(WEEKS):
        selected = labels[visited]
        mu,var,projection,chol = posterior(kernel,visited,selected,center)
        if w==0 or strategy=="fit_each_week":
            alpha=fit_weight(chol,profile[visited],selected)
        weights[w]=alpha
        inverse = solve_triangular(chol,profile[visited],lower=True,check_finite=False)
        mu += alpha*(profile-inverse@projection)
        error = truth[~blocked]-mu[~blocked]
        gap = optimum-truth[visited].max()
        scores[w] = (gap,gap<=1,np.sqrt(np.mean(error**2)),
                     np.mean(np.abs(error)<=1.6448536269514722*np.sqrt(var[~blocked])))
        if w+1<WEEKS:
            picked = suggest(kernel,mu,var,projection,selected.max(),blocked,order)
            path[w+1] = picked
            blocked[picked] = True
            if scenario and w==0:
                labels[picked] += 20*z[picked]
            visited = np.r_[visited,picked]
    return path,scores,weights

def work(task):
    name=task["task"]
    with np.load(BASE/"tasks"/f"{name}.npz") as d:
        ids,truth,x=d["ids"],d["truth"],d["dft"]
        groups=json.loads(str(d["groups"]))
    source=BASE/ARCHIVE
    if not source.exists():
        source=BASE.parent/"00_Archive"/ARCHIVE
    with ZipFile(source) as z, np.load(io.BytesIO(z.read(f"raw/{name}.npz"))) as data:
        prior=data["priors"][:,2]
        picks=data["picks"][:,:,:,:,:,[0,3,2]].copy()
        reference=data["scores"][:,:,:,:,:,[0,3,2]].copy()
    assert picks.shape==(32,2,2,2,2,3,7,10)
    kernels=covariance_matrices(x,groups)
    extra=np.empty((*picks.shape[:5],2,WEEKS,BATCH),np.int16)
    metrics=np.empty((*picks.shape[:5],2,WEEKS,len(METRICS)))
    weights=np.empty((*picks.shape[:5],2,WEEKS))
    order=np.argsort(ids)
    for si,seed in enumerate(SEEDS):
        noise=independent_label_noise(name,seed,ids)
        for ii in range(len(INITS)):
            for ki,kernel in enumerate(kernels.values()):
                for fi in range(len(FOLDS)):
                    start=picks[si,ii,ki,0,fi,0,0]
                    for mi,mode in enumerate(POLICIES[3:]):
                        for ci in range(len(CASES)):
                            key=(si,ii,ki,ci,fi,mi)
                            extra[key],metrics[key],weights[key]=replay(kernel,truth,noise,ci,start,prior[fi],order,mode)
    all_picks=np.concatenate([picks,extra],axis=5)
    assert (all_picks[...,0,:]==all_picks[:,:,:1,:1,:1,:1,0,:]).all()
    assert (np.diff(np.sort(all_picks.reshape(*all_picks.shape[:-2],70),axis=-1),axis=-1)>0).all()
    assert np.array_equal(extra[:,:,:,0,:,:,:2],extra[:,:,:,1,:,:,:2])
    assert (weights>=0).all() and (weights<=1).all()
    # With identical histories the policies must choose the same pre-pulse batch.
    assert np.array_equal(extra[:,:,:,:,:,0,:2],extra[:,:,:,:,:,1,:2])
    target=RAW/f"{name}.npz"
    tmp=target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,picks=all_picks,scores=np.concatenate([reference,metrics],axis=5),
                        weights=weights,priors=prior)
    tmp.replace(target)
    return name

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    RAW.mkdir(exist_ok=True)
    pending=[t for t in TASKS if not (RAW/f"{t['task']}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(work,t) for t in pending]
        for n,f in enumerate(as_completed(futures),1):
            print(n,f.result(),flush=True)
