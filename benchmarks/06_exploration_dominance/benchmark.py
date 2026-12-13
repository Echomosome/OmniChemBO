"""Ablate EI on a common batch prefix and measure consequences in closed-loop replay."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import argparse
import io
import json
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from batch10_core import BATCH, WEEKS, OBS_SD, covariance_matrices, expected_improvement
from run_week_matrix import independent_label_noise
from storage import get_picks

BASE = Path(__file__).resolve().parent
NOISE = [(0,0),(2,10),(2,20),(2,50),(4,20)]
POLICIES = ["EI", "mean", "variance", "random", "EI_posterior_incumbent"]
METRICS = ["gap", "hit1", "batch_best", "batch_diversity", "coverage_radius",
           "latent_sd_after", "mean_top1", "variance_top1", "mean_top5", "variance_top5",
           "median_incumbent_top1", "posterior_incumbent_top1", "delta_mean", "delta_variance",
           "both", "neither", "incumbent_gap", "noise_mean_flip", "noise_incumbent_flip",
           "noise_joint_flip", "incumbent_bias", "archive_match"]
TASKS = json.loads((BASE/"tasks/catalog.json").read_text())

def gp(kernel, points, labels, diag, amplitude):
    cov = kernel[np.ix_(points,points)].copy()
    cov.flat[::len(points)+1] += diag**2
    lower = cholesky(cov, lower=True, check_finite=False)
    projection = solve_triangular(lower,kernel[points,:],lower=True,check_finite=False)
    prior = labels[:BATCH].mean()
    whitened = solve_triangular(lower, labels-prior,lower=True,check_finite=False)
    mean = prior+whitened@projection
    variance = np.maximum(amplitude-projection.__pow__(2).sum(axis=0),0)
    return mean,variance,projection,lower

def batch(kernel, mu, variance, projection, visited, incumbent, policy, size=BATCH,
          obs_sd=OBS_SD, mean_weight=1., forced=None, alternate=None, noise_comparison=None):
    variance=variance.copy()
    allowed=np.ones(len(mu),bool)
    allowed[visited]=False
    pending=[]
    chosen=[]
    diagnostics=[]
    if policy=="mean" and forced is None:
        return np.argsort(np.where(allowed,-mu,np.inf),kind="stable")[:size],None
    for i in range(size):
        sd=np.sqrt(np.maximum(variance,0.))
        diff=mean_weight*(mu-incumbent)
        # The historical EI+KB reruns below use this weighted advantage as a documented proxy.
        score=sd if policy=="variance" else expected_improvement(diff,sd,0)
        j=int(np.argmax(np.where(allowed,score,-np.inf))) if forced is None else int(forced[i])
        chosen.append(j)
        if alternate is not None:
            em=np.argmax(np.where(allowed,mu,-np.inf))
            ev=np.argmax(np.where(allowed,sd,-np.inf))
            n5_mu=(mu[allowed]>mu[j]+1e-10).sum()<5
            n5_sd=(sd[allowed]>sd[j]+1e-10).sum()<5
            n1_mu=int(j==em)
            n1_sd=int(j==ev)
            mid,denoised=alternate
            find=lambda mean,b: int(np.argmax(np.where(allowed,expected_improvement(mean_weight*(mean-b),sd,0),-np.inf)))
            ctr=[float(j==find(mu,b)) for b in (mid,denoised)]
            flip=[np.nan]*3
            if noise_comparison is not None:
                clean_mu,clean_b=noise_comparison
                flip=[float(j!=find(clean_mu,incumbent)),float(j!=find(mu,clean_b)),
                      float(j!=find(clean_mu,clean_b))]
            diagnostics.append([n1_mu,n1_sd,float(n5_mu),float(n5_sd),*ctr,
                                float(n1_mu and not n1_sd),float(n1_sd and not n1_mu),
                                float(n1_mu and n1_sd),float(not n1_mu and not n1_sd),
                                incumbent-mu[j],*flip])
        allowed[j]=False
        update=kernel[j,:]-projection[:,j]@projection
        for old in pending:
            update-=old[j]*old
        update/=np.sqrt(max(variance[j],0.)+obs_sd**2)
        pending.append(update)
        variance-=update*update
    return np.asarray(chosen), np.asarray(diagnostics) if diagnostics else None

def run_task(task):
    name=task["task"]
    with np.load(BASE/"tasks"/f"{name}.npz") as data:
        ids,truth,features=data["ids"],data["truth"],data["dft"]
        kernels=covariance_matrices(features,json.loads(str(data["groups"])))
    order=np.argsort(ids)
    truth,ids=truth[order],ids[order]
    kernels=[k[np.ix_(order,order)] for k in kernels.values()]
    optimum=truth.max()
    source = BASE / "SMBO_Weekly_Noise_Gradient.zip"
    if not source.is_file():
        source = BASE.parent / "00_Archive" / source.name
    with ZipFile(source) as archive:
        stored={}
        for start in range(6200,6232,4):
            with np.load(io.BytesIO(archive.read(f"raw/{name}_{start}.npz"))) as data:
                stored[start]=get_picks(data)[:,:,:,0]
    reverse=np.argsort(order)
    result=np.full((32,2,2,len(NOISE),len(POLICIES),WEEKS,len(METRICS)),np.nan)
    for s in range(32):
        seed=6200+s
        z=independent_label_noise(name,seed,ids)
        archived=stored[6200+(s//4)*4][s%4]
        for ii in range(2):
            start=reverse[archived[ii,0,0,0]]
            for gi,k in enumerate(kernels):
                amp=k[0,0]
                distance=np.sqrt(np.maximum(0,2*(1-k/amp)))
                for si,(pulse,noise) in enumerate(NOISE):
                    cases=[5,10,15,20,25,30,35,40,50,100]
                    source_case=0 if not noise else 1+7*cases.index(noise)+(pulse-1)
                    noise_by_week=np.repeat([noise if w==pulse else 0 for w in range(1,8)],10)
                    for pi,policy in enumerate(POLICIES):
                        path=start.copy()
                        for w in range(7):
                            if w==0:
                                selection=start
                            else:
                                y=truth[path]+noise_by_week[:len(path)]*z[path]
                                mu,var,proj,lower=gp(k,path,y,OBS_SD,amp)
                                incumbent=y.max()
                                chosen_incumbent=mu[path].max() if policy=="EI_posterior_incumbent" else incumbent
                                next_mode="EI" if policy=="EI_posterior_incumbent" else policy
                                if policy=="random":
                                    selection=np.random.default_rng(seed+19001*(w+1)).choice(np.setdiff1d(np.arange(len(ids)),path),10,replace=False)
                                    diag=None
                                else:
                                    alt=(np.median(y),mu[path].max()) if policy=="EI" else None
                                    noise_test=None
                                    if policy=="EI" and noise and w==pulse:
                                        clean_y=truth[path]
                                        alpha=solve_triangular(lower,clean_y-clean_y[:BATCH].mean(),lower=True,check_finite=False)
                                        noise_test=(clean_y[:BATCH].mean()+alpha@proj,clean_y.max())
                                    selection,diag=batch(k,mu,var,proj,path,chosen_incumbent,next_mode,alternate=alt,noise_comparison=noise_test)
                                path=np.r_[path,selection]
                            row=result[s,ii,gi,si,pi,w]
                            row[0:5]=[optimum-truth[path].max(),optimum-truth[path].max()<=1,
                                      truth[selection].max(),distance[np.ix_(selection,selection)][np.triu_indices(10,1)].mean(),
                                      distance[:,path].min(axis=1).mean()]
                            _,post,_,_=gp(k,path,truth[path],OBS_SD,amp)
                            row[5]=np.sqrt(post).mean()
                            if w>0 and policy=="EI":
                                row[6:20]=np.nanmean(diag,axis=0) if noise and w==pulse else np.r_[diag[:,:11].mean(axis=0),[np.nan]*3]
                                row[20]=(truth[path[:-10]]+noise_by_week[:len(path)-10]*z[path[:-10]]).max()-truth[path[:-10]].max()
                                row[21]=np.array_equal(selection,reverse[archived[ii,gi,source_case,w]])
    return name,result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    (BASE/"raw").mkdir(exist_ok=True)
    pending=[t for t in TASKS if not (BASE/"raw"/(t["task"]+".npz")).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for name,data in pool.map(run_task,pending):
            np.savez_compressed(BASE/"raw"/f"{name}.npz",data=data)
            print(name,flush=True)
