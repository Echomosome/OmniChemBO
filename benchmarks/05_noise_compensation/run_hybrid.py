"""Use the post-noise recommendation once, then refit with the noisy responses excluded."""
import argparse
import ctypes
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from zipfile import ZipFile

from run_compensation import BASE, SOURCE, RAW, LIB, SEEDS, GPS, WEEKS, BATCH, STARTS_PER_FILE
from run_compensation import follow_branch, recommend
from run_week_matrix import qnei_draws
from storage import get_picks
import numpy as np

HYBRID = BASE/"hybrid_raw"

def job(task, first):
    seeds = SEEDS[first:first+STARTS_PER_FILE]
    name = f"{task}_{seeds[0]}.npz"
    chooser = ctypes.CDLL(str(LIB)).choose
    chooser.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    chooser.restype = None
    with np.load(BASE/"tasks"/f"{task}.npz") as data:
        ids, truth = data["ids"], data["truth"]
    order = np.argsort(ids).astype(np.int32)
    with ZipFile(SOURCE) as archive, np.load(io.BytesIO(archive.read("raw/"+name))) as data:
        kept = get_picks(data)[...,1:,:,:]
    with np.load(RAW/name) as data:
        excluded = data["batches"][data["exclude_index"]]
        excluded_final = data["exclude_final"]
        revised = data["keep_then_exclude"]
    hybrid = np.empty_like(kept)
    final = np.empty(kept.shape[:-2], dtype=np.int16)
    masks = np.repeat(np.arange(WEEKS)[None,:]!=np.arange(WEEKS)[:,None],BATCH,axis=1)
    from run import METHODS
    for gi,gp in enumerate(GPS):
        prefix = BASE/"cache"/(task+"_"+gp)
        kernel = np.load(str(prefix)+"_kernel.npy",mmap_mode="r")
        root = np.load(str(prefix)+"_root.npy",mmap_mode="r")
        for si,seed in enumerate(seeds):
            draws = dict(qnei_draws(task,seed,root))
            for ii in range(2):
                for mi,method in enumerate(METHODS):
                    index = (si,ii,gi,mi)
                    # Many pulse strengths produce identical first post-noise batches.
                    followups = {}
                    for c in range(kept.shape[-3]):
                        w = c%WEEKS
                        prev = kept[index+(c,)]
                        if w>=WEEKS-2:
                            path = prev
                            winner = revised[index+(c,)]
                        elif np.array_equal(prev[w+1],excluded[index+(w,w+1)]):
                            path = excluded[index+(w,)]
                            winner = excluded_final[index+(w,)]
                        else:
                            cache_key = (w,tuple(prev[w+1]))
                            if cache_key not in followups:
                                path = follow_branch(prev,prev[w+1],w,kernel,truth,method,
                                                     order,draws,chooser,read_pulse=None)
                                trusted = path.ravel()[masks[w]]
                                winner = recommend(kernel,trusted,truth[trusted])
                                followups[cache_key] = (path,winner)
                            path,winner = followups[cache_key]
                        hybrid[index+(c,)] = path
                        final[index+(c,)] = winner
    batches,index = np.unique(hybrid.reshape(-1,BATCH),axis=0,return_inverse=True)
    index = index.reshape(hybrid.shape[:-1]).astype(np.uint16 if len(batches)<65536 else np.uint32)
    path = HYBRID/name
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,batches=batches,batch_index=index,final=final)
    temp.replace(path)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    args = p.parse_args()
    HYBRID.mkdir(exist_ok=True)
    if not LIB.exists():
        from run import prepare
        prepare()
    tasks = json.loads((BASE/"tasks"/"catalog.json").read_text())
    specs = [(t["task"],i) for t in tasks for i in range(0,len(SEEDS),STARTS_PER_FILE)
             if not (HYBRID/f"{t['task']}_{SEEDS[i]}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(job,*spec) for spec in specs]
        for n,f in enumerate(as_completed(jobs),1):
            f.result()
            if n%16==0 or n==len(jobs):
                print(f"{n}/{len(jobs)} chunks",flush=True)
