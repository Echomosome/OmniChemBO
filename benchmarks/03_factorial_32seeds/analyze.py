"""Summarise trajectories and paired contrasts, preserving invariant family weights."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from storage import get_picks
import matplotlib.pyplot as plt
from run import BASE,CASES,GPS,METHODS,INITS,SEEDS,PLANS
from run_week_matrix import independent_label_noise
OUT=BASE/"report"
OUT.mkdir(exist_ok=True)
catalog=json.loads((BASE/"tasks/catalog.json").read_text())
B=5000
boot=np.random.default_rng(20261128).integers(0,len(SEEDS),(B,len(SEEDS)))
frames=[]
matched=total=0
for task in catalog:
    name=task["task"]
    with np.load(BASE/"tasks"/(name+".npz")) as data:
        truth,ids=data["truth"],data["ids"]
    for first in range(0,len(SEEDS),4):
        with np.load(BASE/"raw"/f"{name}_{SEEDS[first]}.npz") as raw:
            p=get_picks(raw).reshape(4,2,2,3,len(CASES),70)
            y=raw["outcomes"].reshape(p.shape) if "outcomes" in raw.files else None
            choice=raw["posterior_choice"]
        levels=np.array([np.repeat(plan["levels"],10) for plan in PLANS])
        feedback=np.empty(p.shape,dtype=float)
        for i in range(4):
            z=independent_label_noise(name,SEEDS[first+i],ids)
            feedback[i]=truth[p[i]]+levels*z[p[i]]
        if y is not None:
            assert np.allclose(y,feedback,rtol=0,atol=1e-10)
        y=feedback
        assert p.min()>=0 and p.max()<len(ids)
        assert (np.diff(np.sort(p,axis=-1),axis=-1)>0).all()
        assert (p[...,:10]==p[:,:,:1,:1,:1,:10]).all()
        for sigma in ("2.5","5","10","20"):
            assert (p[:,:,:,:,0]==p[:,:,:,:,CASES.index("w7_"+sigma)]).all()
        assert np.any(choice[...,None]==p,axis=-1).all()
        diff=np.any(p[:,:,:,1]!=p[:,:,:,2],axis=-1)
        total+=diff.size
        matched+=np.sum(~diff)
        ix=pd.MultiIndex.from_product([SEEDS[first:first+4],INITS,GPS,METHODS,CASES],names=["seed","init","gp","acq","case"])
        f=ix.to_frame(index=False)
        f["family"]=task["family"]
        f["task"]=name
        for week in (4,7):
            n=week*10
            f[f"gap_w{week}"]=(truth.max()-truth[p[...,:n]].max(axis=-1)).ravel()
        f["hit1"]=(f.gap_w7<=1).astype(float)
        best_reading=np.take_along_axis(p,y.argmax(axis=-1)[...,None],axis=-1)[...,0]
        f["observed_gap"]=(truth.max()-truth[best_reading]).ravel()
        f["posterior_gap"]=(truth.max()-truth[choice]).ravel()
        frames.append(f)
rows=pd.concat(frames,ignore_index=True)
assert len(rows)==28*32*2*2*3*len(CASES) and not rows.duplicated(["task","seed","init","gp","acq","case"]).any()
rows.to_csv(OUT/"per_run.csv.gz",index=False)
metrics=["gap_w4","gap_w7","hit1","observed_gap","posterior_gap"]
keys=["init","gp","acq","case"]
fam=rows.groupby(keys+["family","seed"])[metrics].mean()
fam.groupby(keys+["family"]).mean().to_csv(OUT/"by_family.csv")
paired=fam.groupby(keys+["seed"]).mean()
def ci(x):
    return np.quantile(x[boot].mean(axis=1),[.025,.975])
summaries=[]
for key,g in paired.groupby(level=keys):
    g=g.sort_index(level="seed")
    record=dict(zip(keys,key))
    for col in metrics:
        x=g[col].to_numpy()
        record[col]=x.mean()
        record[col+"_lo"],record[col+"_hi"]=ci(x)
    record["trajectories"]=28*32
    summaries.append(record)
summary=pd.DataFrame(summaries)
summary.to_csv(OUT/"summary.csv",index=False)
effects=[]
for factor,left,right in [("init","kmeans","random"),("gp","role_mix","ordinary"),("acq","qnei","ei"),("acq","qlognei","ei"),("acq","qlognei","qnei")]:
    delta=paired.xs(left,level=factor)-paired.xs(right,level=factor)
    remaining=[k for k in keys if k!=factor]
    for levels,frame in [(remaining,delta),(["case"],delta.groupby(["case","seed"]).mean())]:
        for key,g in frame.groupby(level=levels):
            if not isinstance(key,tuple): key=(key,)
            result=dict(zip(levels,key),factor=factor,left=left,right=right,scope="marginal" if len(levels)==1 else "conditional")
            for c in metrics:
                x=g.sort_index(level="seed")[c].to_numpy()
                result[c]=x.mean()
                result[c+"_lo"],result[c+"_hi"]=ci(x)
            effects.append(result)
pd.DataFrame(effects).to_csv(OUT/"paired_effects.csv",index=False)
factor_order=[(g,a,i) for g in GPS for a in METHODS for i in INITS]
fig,axs=plt.subplots(1,2,figsize=(11.5,6.4),sharey=True)
for ax,col,title in zip(axs,["gap_w7","posterior_gap"],["Best condition tested","Condition selected by GP mean"]):
    for case,color,dy,label in [("clean","#247063",-.13,"Clean"),("all_20","#a24524",.13,"Noise SD 20 pp, all weeks")]:
        sc=summary[summary.case==case].set_index(["gp","acq","init"]).loc[factor_order]
        x=sc[col].to_numpy()
        ax.errorbar(x,np.arange(12)+dy,xerr=[x-sc[col+"_lo"],sc[col+"_hi"]-x],fmt="o",ms=4,capsize=2,color=color,label=label)
    ax.set_title(title)
    ax.grid(axis="x",alpha=.25)
    ax.set_xlabel("Yield gap to task optimum (percentage points)")
axs[0].set_yticks(range(12),[f"{g}  /  {a}  /  {i}" for g,a,i in factor_order])
axs[0].invert_yaxis()
axs[1].legend(frameon=False,fontsize=8)
fig.tight_layout()
fig.savefig(OUT/"week7.png",dpi=190)
(OUT/"audit.json").write_text(json.dumps(dict(trajectories=len(rows),tasks=len(catalog),seeds=len(SEEDS),same_qnei_qlognei=int(matched),compared=int(total),bootstrap=B),indent=2))
