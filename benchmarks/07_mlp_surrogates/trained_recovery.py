"""Test compensation with the label-trained MLP at representative noise levels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from zipfile import ZipFile

from replay import BASE, TASKS, SEEDS, PULSES, FOCUSED, POLICIES, Replay, fields
from storage import get_picks
import numpy as np
import pandas as pd

CASES=[next(p for p in PULSES if p[0]==case) for case in ["w2_20","w2_50","w4_20","w7_20"]]
RAW=BASE/"trained_recovery"

def case_job(task,first):
    name=task["task"]
    ids,truth,init,x=fields(name)
    x=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),.12)
    path=RAW/f"{name}_{first}.npz"
    with np.load(BASE/"focused"/path.name) as d:
        old=get_picks(d)[:,:,:,1,0]
        finals=d["final"][:,:,:,1,0]
    ranks=np.empty((len(old),2,len(CASES),len(POLICIES),7,10),np.int16)
    choices=np.empty((*ranks.shape[:4],2),np.int16)
    for si in range(len(old)):
        runner=Replay(name,ids,truth,init,x,first+si,old[si,:,0,0],wide=True)
        for ii in range(2):
            for ci,(case,levels) in enumerate(CASES):
                archived=[j for j,(n,_) in enumerate(FOCUSED) if n==case]
                if archived:
                    j=archived[0]
                    ranks[si,ii,ci,0]=old[si,ii,j]
                    choices[si,ii,ci,0]=finals[si,ii,j]
                else:
                    ranks[si,ii,ci,0],_,choices[si,ii,ci,0]=runner.replay(ii,levels,trained=True,clean=old[si,ii,0])
                pulse=int(np.argmax(levels))
                for pi in range(1,len(POLICIES)):
                    ranks[si,ii,ci,pi],_,choices[si,ii,ci,pi]=runner.replay(ii,levels,POLICIES[pi],trained=True,clean=old[si,ii,0])
                end=min(pulse+2,7)
                np.testing.assert_array_equal(ranks[si,ii,ci,0,:end],ranks[si,ii,ci,3,:end])
                np.testing.assert_array_equal(ranks[si,ii,ci,1,:end],ranks[si,ii,ci,2,:end])
    vals=truth[ranks]
    gap=truth.max()-np.maximum.accumulate(vals.max(axis=-1),axis=-1)
    final_gap=truth.max()-truth[choices]
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,picks=ranks,choice=choices,gap=gap,final_gap=final_gap)
    temp.replace(path)
    return name,first

def summarize():
    numbers={}
    for task in TASKS:
        family=task["family"]
        scores=[]
        for s in SEEDS[::4]:
            with np.load(RAW/f"{task['task']}_{s}.npz") as d:
                scores.append(np.concatenate([d["gap"],d["final_gap"]],axis=-1))
        numbers.setdefault(family,[]).append(np.concatenate(scores))
    by=[(f,np.mean(a,axis=0)) for f,a in sorted(numbers.items())]
    groups=[("overall",np.mean([g for _,g in by],axis=0)),*by]
    boot=np.random.default_rng(20261130).multinomial(32,np.full(32,1/32),size=5000)/32
    rows=[]
    for label,g in groups:
        g=g.mean(axis=1)
        for ci,(case,lv) in enumerate(CASES):
            for pi,policy in enumerate(POLICIES):
                for j,metric in enumerate([*(f"gap_w{i}" for i in range(1,8)),"final_raw_gap","final_posterior_gap"]):
                    vals=g[:,ci,pi,j]
                    delta=vals-g[:,ci,0,j]
                    lo,hi=np.quantile(boot@delta,[.025,.975])
                    rows.append((label,case,policy,metric,vals.mean(),delta.mean(),lo,hi))
    pd.DataFrame(rows,columns=["group","case","policy","metric","value","delta_vs_keep","lo","hi"]).to_csv(
        BASE/"report"/"trained_compensation.csv",index=False,float_format="%.8g")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    RAW.mkdir(exist_ok=True)
    jobs=[(task,s) for task in TASKS for s in SEEDS[::4] if not (RAW/f"{task['task']}_{s}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(case_job,*j) for j in jobs]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%32==0 or n==len(jobs):print(f"{n}/{len(jobs)} trained recovery",flush=True)
    summarize()
