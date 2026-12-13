from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

from batch10_core import (BATCH, WEEKS, OBS_SD, SCALE, LENGTH, INITS, initial_batch,
                          covariance_matrices, suggest)

SIGMAS = (2.5, 5, 10, 20)
METHODS = ("ei", "posterior_ei", "ucb", "qnei", "role_mix", "random")
LABELS = {
    "ei": "普通 GP + EI + KB",
    "posterior_ei": "普通 GP + 后验基准 EI + KB",
    "ucb": "普通 GP + UCB + KB",
    "qnei": "普通 GP + 贪心 qNEI",
    "role_mix": "组分混合 GP + EI + KB",
    "random": "随机搜索",
}
MC_DRAWS, UCB_K = 64, 2.0
SEED_START, N_SEEDS = 6200, 10


def scenarios():
    yield dict(name="clean", timing="clean", sd=0., levels=(0.,)*WEEKS)
    for sigma in SIGMAS:
        for week in range(1,WEEKS+1):
            yield dict(name=f"w{week}_{sigma}",timing=f"w{week}",sd=sigma,
                       levels=tuple(sigma if i==week else 0. for i in range(1,WEEKS+1)))
        yield dict(name=f"all_{sigma}",timing="all",sd=sigma,levels=(sigma,)*WEEKS)
        yield dict(name=f"w2plus_{sigma}",timing="w2plus",sd=sigma,levels=(0.,)+(sigma,)*(WEEKS-1))


def hashed_seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:16],16)


def independent_label_noise(task, seed, ids):
    return np.array([np.random.default_rng(hashed_seed(f"{task}/{seed}/{i}")).standard_normal()
                     for i in ids])


def posterior(kernel, visited, labels, mean0):
    system=kernel[np.ix_(visited,visited)].copy()
    system[np.diag_indices_from(system)] += OBS_SD**2
    chol=cholesky(system,lower=True,check_finite=False)
    projection=solve_triangular(chol,kernel[visited,:],lower=True,check_finite=False)
    weights=solve_triangular(chol,labels-mean0,lower=True,check_finite=False)
    mu=mean0+projection.T@weights
    variance=np.maximum(SCALE**2-np.einsum("ij,ij->j",projection,projection),0.0)
    return mu,variance,projection,chol


def select_ucb(kernel, mu, variance, projection, blocked, tie_order):
    variance=variance.copy()
    blocked=blocked.copy()
    selected, updates=[],[]
    for _ in range(BATCH):
        ucb=mu+UCB_K*np.sqrt(np.maximum(variance,0.0))
        ucb[blocked]=-np.inf
        pick=tie_order[np.argmax(ucb[tie_order])]
        blocked[pick]=True
        selected.append(pick)
        if len(selected)==BATCH:
            break
        update=kernel[pick,:]-projection[:,pick]@projection
        for earlier in updates:
            update-=earlier[pick]*earlier
        update/=np.sqrt(max(variance[pick],0.)+OBS_SD**2)
        updates.append(update)
        variance-=update*update
    return np.array(selected)


def qnei_draws(task, seed, root):
    # Common Monte Carlo random numbers across noise timing and initialization arms.
    # Draw a full latent prior path and independent likelihood noise per path.
    for week in range(2,WEEKS+1):
        rng=np.random.default_rng(hashed_seed(f"qnei/{task}/{seed}/{week}"))
        latent=(root@rng.standard_normal((len(root),MC_DRAWS))).T.copy()
        error=OBS_SD*rng.standard_normal(latent.shape)
        yield week,(latent,error)


def select_qnei(mu, chol, projection, visited, blocked, tie_order, draws):
    # Matheron's rule samples the joint latent posterior conditional on noisy data.
    # Within a batch the sampled optimum includes the latent value of each pending point.
    prior_samples, noise_samples=draws
    projected=solve_triangular(chol,(prior_samples[:,visited]+noise_samples[:,visited]).T,
                               lower=True,check_finite=False).T
    samples=prior_samples-projected@projection+mu
    incumbent=samples[:,visited].max(axis=1)
    selected=[]
    blocked=blocked.copy()
    excess=np.empty_like(samples)
    for _ in range(BATCH):
        np.subtract(samples,incumbent[:,None],out=excess)
        np.maximum(excess,0.,out=excess)
        improvement=excess.mean(axis=0)
        improvement[blocked]=-np.inf
        pick=tie_order[np.argmax(improvement[tie_order])]
        selected.append(pick)
        blocked[pick]=True
        incumbent=np.maximum(incumbent,samples[:,pick])
    return np.asarray(selected)


@dataclass
class State:
    picks: np.ndarray
    visited: np.ndarray
    labels: np.ndarray


def simulate(truth, label_z, start, order, kernel, method, seed, draws, plans):
    # Exactly identical noise histories share both recommendations and feedback.
    history={():State(np.empty(0,dtype=int),np.empty(0,dtype=int),np.empty(0))}
    next_batch={():start}
    visits=np.empty((len(plans),WEEKS,BATCH),dtype=np.int16)
    values=np.empty(visits.shape,dtype=float)
    for a,design in enumerate(plans):
        prefix=()
        for week,noise_sd in enumerate(design["levels"],1):
            state=history[prefix]
            path=prefix+(noise_sd,)
            if path not in history:
                if prefix not in next_batch:
                    blocked=np.zeros(len(truth),dtype=bool)
                    blocked[state.visited]=True
                    if method=="random":
                        picked=np.random.default_rng(seed+1009*(week-1)).choice(np.flatnonzero(~blocked),BATCH,
                                                                                 replace=False)
                    else:
                        mean0=state.labels[:BATCH].mean()
                        mu,variance,projection,chol=posterior(kernel,state.visited,state.labels,mean0)
                        if method=="qnei":
                            picked=select_qnei(mu,chol,projection,state.visited,blocked,order,draws[week])
                        elif method=="ucb":
                            picked=select_ucb(kernel,mu,variance,projection,blocked,order)
                        else:
                            incumbent=mu[state.visited].max() if method=="posterior_ei" else state.labels.max()
                            picked=suggest(kernel,mu,variance,projection,incumbent,blocked,order)
                    if len(set(picked))!=BATCH or blocked[picked].any():
                        raise ValueError("Invalid next batch")
                    next_batch[prefix]=picked
                picked=next_batch[prefix]
                feedback=truth[picked]+noise_sd*label_z[picked]
                history[path]=State(picked,np.r_[state.visited,picked],np.r_[state.labels,feedback])
            state=history[path]
            visits[a,week-1]=state.picks
            values[a,week-1]=state.labels[-BATCH:]
            prefix=path
    return visits,values


def work(job):
    path,destination,seeds,methods,plans=job
    with threadpool_limits(limits=1):
        with np.load(path,allow_pickle=False) as data:
            ids, truth, dft, init=(data[key] for key in ("ids","truth","dft","initialization"))
            groups=json.loads(str(data["groups"]))
        if len(ids)>np.iinfo(np.int16).max or np.ptp(truth)<=0:
            raise ValueError(f"Invalid task {path.stem}")
        mats=covariance_matrices(dft,groups)
        if "qnei" in methods:
            covariance=mats["ordinary"].copy()
            covariance[np.diag_indices_from(covariance)] += 1e-7
            root=cholesky(covariance,lower=True,check_finite=False)
        shape=(len(seeds),len(INITS),len(methods),len(plans),WEEKS,BATCH)
        picks=np.empty(shape,dtype=np.int16)
        outcomes=np.empty(shape,dtype=float)
        order=np.argsort(ids)
        for k,seed in enumerate(seeds):
            noise=independent_label_noise(path.stem,seed,ids)
            draws=dict(qnei_draws(path.stem,seed,root)) if "qnei" in methods else {}
            for j,kind in enumerate(INITS):
                start=initial_batch(path.stem,ids,init,kind,seed)
                for i,method in enumerate(methods):
                    kernel=mats["role_mix" if method=="role_mix" else "ordinary"]
                    picks[k,j,i],outcomes[k,j,i]=simulate(truth,noise,start,order,kernel,method,seed,draws,plans)
        target=destination/(path.stem+".npz")
        np.savez_compressed(target,picks=picks,outcomes=outcomes)
    return path.stem, int(np.prod(shape[:-2])), target.stat().st_size


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tasks",type=Path,default=Path("tasks"))
    p.add_argument("--out",type=Path,default=Path("raw"))
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--seeds",type=int,default=N_SEEDS)
    p.add_argument("--limit",type=int)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    p.add_argument("--only-task")
    args=p.parse_args()
    all_tasks=sorted(args.tasks.glob("*.npz"))
    paths=[p for p in all_tasks if args.only_task is None or p.stem==args.only_task][:args.limit]
    if not paths or min(args.workers,args.seeds)<1 or len(set(args.methods))!=len(args.methods):
        raise ValueError("Invalid tasks, workers, seeds or methods")
    args.out.mkdir(parents=True,exist_ok=False)
    seeds=list(range(SEED_START,SEED_START+args.seeds))
    designs=list(scenarios())
    scope=dict(tasks=[p.stem for p in paths],methods=args.methods,seeds=seeds,initializations=INITS,
               scenarios=designs,batch=BATCH,weeks=WEEKS,obs_sd=OBS_SD,prior_sd=SCALE,rms_length=LENGTH,
               ucb_multiplier=UCB_K,qnei_draws=MC_DRAWS,python=platform.python_version(),numpy=np.__version__,
               incumbent="raw max except posterior_ei and qnei",qnei_estimator="greedy multivariate latent Monte Carlo",
               original_yield_used_for_feedback_and_scoring_only=True,
               catalog_sha256=hashlib.sha256((args.tasks/"catalog.json").read_bytes()).hexdigest(),
               source_files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                             (Path(__file__),Path(__file__).with_name("batch10_core.py"))})
    (args.out/"protocol.json").write_text(json.dumps(scope,indent=2),encoding="utf-8")
    tasks=[(path,args.out,seeds,args.methods,designs) for path in paths]
    if args.workers==1:
        for task in tasks:
            print(*work(task),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(work,tasks):
                print(*result,flush=True)

if __name__=="__main__":
    main()


