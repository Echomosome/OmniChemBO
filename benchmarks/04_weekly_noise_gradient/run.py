"""Run the paired factorial benchmark from this directory; Python 3, see requirements.txt."""
import argparse
import ctypes
import io
import zipfile
from storage import get_picks
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits
import run_week_matrix as wm
from batch10_core import covariance_matrices, initial_batch, suggest, OBS_SD

BASE=Path(__file__).resolve().parent
os.chdir(BASE)
SIGMAS=[5,10,15,20,25,30,35,40,50,100]
CASES=["clean"]+[f"w{w}_{sd}" for sd in SIGMAS for w in range(1,8)]
PLANS=[dict(levels=[0]*7)]+[dict(levels=[sd if w==t else 0 for t in range(1,8)]) for sd in SIGMAS for w in range(1,8)]
OLD_CASES=[p["name"] for p in wm.scenarios()]
SOURCE_PATH = BASE.parent / "SMBO_Factorial_32Seeds.zip"
ARCHIVE_PATH = BASE.parent / "00_Archive" / SOURCE_PATH.name
SOURCE = Path(os.environ.get("PULSE_SOURCE", str(ARCHIVE_PATH if ARCHIVE_PATH.is_file() else SOURCE_PATH)))
GPS=["ordinary","role_mix"]
METHODS=["ei","qnei","qlognei"]
INITS=["random","kmeans"]
SEEDS=list(range(6200,6232))
LIB=BASE/("choose.dll" if os.name=="nt" else "choose.so")

def prepare():
    subprocess.run(["g++","-O3","-shared","-fPIC","-static-libgcc","-static-libstdc++","choose.cpp","-o",str(LIB)],check=True)
    Path("cache").mkdir(exist_ok=True)
    Path("raw").mkdir(exist_ok=True)
    for task in sorted(Path("tasks").glob("*.npz")):
        with np.load(task) as d:
            kernels=covariance_matrices(d["dft"],json.loads(str(d["groups"])))
        for gp,k in kernels.items():
            prefix=Path("cache")/(task.stem+"_"+gp)
            np.save(str(prefix)+"_kernel.npy",k)
            np.fill_diagonal(k,k.diagonal()+1e-7)
            np.save(str(prefix)+"_root.npy",cholesky(k,lower=True))

def run(task,first):
    lib=ctypes.CDLL(str(LIB)).choose
    lib.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4+[ctypes.c_void_p]
    lib.restype=None
    with np.load(Path("tasks")/(task+".npz")) as d:
        ids,truth,features=(d[k] for k in ("ids","truth","initialization"))
    order=np.argsort(ids).astype(np.int32)
    seeds=SEEDS[first:first+4]
    shape=(len(seeds),2,2,3,len(CASES),7,10)
    picks=np.empty(shape,dtype=np.int16)
    with zipfile.ZipFile(SOURCE) as archive:
        chunk=f"raw/{task}_{seeds[0]}.npz"
        with np.load(io.BytesIO(archive.read(chunk))) as d:
            old=get_picks(d)
            old_final=d["posterior_choice"]
    final=np.empty(shape[:-2],dtype=np.int16)
    for si,seed in enumerate(seeds):
        z=wm.independent_label_noise(task,seed,ids)
        starts=old[si,:,0,0,0,0]
        for gi,gp in enumerate(GPS):
            prefix=Path("cache")/(task+"_"+gp)
            k=np.load(str(prefix)+"_kernel.npy",mmap_mode="r")
            root=np.load(str(prefix)+"_root.npy",mmap_mode="r")
            draws=dict(wm.qnei_draws(task,seed,root))
            for ii,start in enumerate(starts):
                for mi,method in enumerate(METHODS):
                    histories={}
                    for ci,plan in enumerate(PLANS):
                        if CASES[ci] in OLD_CASES:
                            j=OLD_CASES.index(CASES[ci])
                            picks[si,ii,gi,mi,ci]=old[si,ii,gi,mi,j]
                            final[si,ii,gi,mi,ci]=old_final[si,ii,gi,mi,j]
                            continue
                        visited=np.array([],dtype=int)
                        labels=np.array([],dtype=float)
                        for w,sd in enumerate(plan["levels"]):
                            prefix_sd=tuple(plan["levels"][:w])
                            if prefix_sd not in histories:
                                if not any(prefix_sd):
                                    chosen=old[si,ii,gi,mi,0,w]
                                else:
                                    mu,var,proj,chol=wm.posterior(k,visited,labels,labels[:10].mean())
                                    blocked=np.zeros(len(ids),dtype=np.uint8)
                                    blocked[visited]=1
                                    if method=="ei":
                                        chosen=suggest(k,mu,var,proj,labels.max(),blocked.astype(bool),order)
                                    else:
                                        prior,err=draws[w+1]
                                        correction=solve_triangular(chol,(prior[:,visited]+err[:,visited]).T,lower=True,check_finite=False)
                                        paths=np.ascontiguousarray(prior-correction.T@proj+mu)
                                        best=np.ascontiguousarray(paths[:,visited].max(axis=1))
                                        chosen=np.empty(10,np.int32)
                                        lib(paths.ctypes.data,best.ctypes.data,blocked.ctypes.data,order.ctypes.data,len(paths),len(ids),10,int(method=="qlognei"),chosen.ctypes.data)
                                        if np.any(chosen<0):
                                            raise ValueError("No eligible candidate with a finite acquisition score.")
                                histories[prefix_sd]=chosen
                            chosen=histories[prefix_sd]
                            feedback=truth[chosen]+sd*z[chosen]
                            idx=(si,ii,gi,mi,ci,w)
                            picks[idx]=chosen
                            visited=np.r_[visited,chosen]
                            labels=np.r_[labels,feedback]
                        sub=k[np.ix_(visited,visited)]
                        mu=wm.posterior(sub,np.arange(70),labels,labels[:10].mean())[0]
                        final[si,ii,gi,mi,ci]=visited[mu.argmax()]
    dest=Path("raw")/(task+"_"+str(seeds[0])+".npz")
    temp=dest.with_suffix(".tmp.npz")
    batches,index=np.unique(picks.reshape(-1,10),axis=0,return_inverse=True)
    index=index.reshape(picks.shape[:-1]).astype(np.uint16 if len(batches)<65536 else np.uint32)
    assert np.array_equal(batches[index],picks)
    np.savez_compressed(temp,batches=batches,batch_index=index,posterior_choice=final)
    temp.replace(dest)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    with threadpool_limits(1): prepare()
    tasks=[r["task"] for r in json.loads(Path("tasks/catalog.json").read_text())]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(run,t,i) for t in tasks for i in range(0,len(SEEDS),4) if not (Path("raw")/(t+"_"+str(SEEDS[i])+".npz")).exists()]
        for count,job in enumerate(as_completed(jobs),1):
            job.result()
            if count%16==0: print(f"{count}/{len(jobs)} chunks",flush=True)
