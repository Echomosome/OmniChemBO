"""Summarize held-out transfer by family, with paired seed bootstrap intervals."""
from pathlib import Path
from itertools import product
import csv
import json
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pilot import TARGETS, SEEDS, FOLDS, POLICIES, KERNELS, INITS, SCENARIOS, METRICS

BASE=Path(__file__).resolve().parent
OUT=BASE/"report"
OUT.mkdir(exist_ok=True)
by_task=[]
details=[]
manifests=[]
cases=list(product(INITS,KERNELS,SCENARIOS,FOLDS,POLICIES,range(1,8)))
quantities=list(METRICS)
for t in TARGETS:
    name=t["task"]
    with np.load(BASE/"raw"/f"{name}.npz") as f:
        scores=f["scores"]
        picks=f["picks"]
        means=f["prior_spearman"]
        manifest=json.loads(str(f["manifest"]))
    assert scores.shape==(32,2,2,2,2,5,7,4)
    assert (np.diff(np.sort(picks.reshape(*picks.shape[:-2],70),axis=-1),axis=-1)>0).all()
    assert (picks[...,0,:]==picks[:,:,:1,:1,:1,:1,0,:]).all()
    assert np.array_equal(scores[...,0,0,:,:],scores[...,1,0,:,:])
    task_score=scores.mean(axis=0)
    for i,key in enumerate(cases):
        details.append((name,t["family"],*key,*task_score.reshape(-1,4)[i]))
    for j,fold in enumerate(FOLDS):
        manifest.setdefault("metrics",{})[fold]={p:None if not np.isfinite(r) else float(r)
                                                 for p,r in zip(POLICIES,means[j])}
    manifests.append(manifest)
    by_task.append(scores.mean(axis=(1,2)))
(OUT/"splits_and_zero_shot.json").write_text(json.dumps(manifests,indent=2))
pd.DataFrame(details,columns=["task","family","initialization","kernel","scenario","split","policy","week",*METRICS]).to_csv(OUT/"by_task_kernel_init.csv",index=False,float_format="%.8g")
values=np.stack(by_task)
families=np.array([t["family"] for t in TARGETS])
main=[("overall",np.mean([values[families==f].mean(axis=0) for f in np.unique(families)],axis=0))]
main.extend((f,values[families==f].mean(axis=0)) for f in np.unique(families))
rng=np.random.default_rng(20261130)
boot=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=5000)/len(SEEDS)
rows=[]
comparisons=[]
for group,arr in main:
    for a,b,c,w in product(range(2),range(2),range(len(POLICIES)),range(7)):
        samples=arr[:,a,b,c,w,:]
        diff=samples-arr[:,a,b,0,w,:]
        losing=(values[:,:,a,b,c,w,0]-values[:,:,a,b,0,w,0]).mean(axis=1)
        losing=losing if group=="overall" else losing[families==group]
        lo,hi=np.quantile(boot@diff,[.025,.975],axis=0)
        item=dict(group=group,scenario=SCENARIOS[a],split=FOLDS[b],policy=POLICIES[c],week=w+1,
                  tasks_better=int((losing<-1e-8).sum()),tasks_worse=int((losing>1e-8).sum()))
        for i,m in enumerate(METRICS):
            item.update({m:samples[:,i].mean(),m+"_delta":diff[:,i].mean(),
                         m+"_lo":lo[i],m+"_hi":hi[i]})
        rows.append(item)
    for a,b,w in product(range(2),range(2),range(7)):
        for left,right in [(2,1),(2,4),(3,2)]:
            diff=arr[:,a,b,left,w,0]-arr[:,a,b,right,w,0]
            lo,hi=np.quantile(boot@diff,[.025,.975])
            comparisons.append(dict(group=group,scenario=SCENARIOS[a],split=FOLDS[b],
                week=w+1,left=POLICIES[left],right=POLICIES[right],gap_delta=diff.mean(),lo=lo,hi=hi))
frame=pd.DataFrame(rows)
frame.to_csv(OUT/"summary.csv",index=False,float_format="%.8g")
pd.DataFrame(comparisons).to_csv(OUT/"paired_model_contrasts.csv",index=False,float_format="%.8g")
audit={"targets":len(TARGETS),"families":dict(Counter(families.tolist())),"seeds":len(SEEDS),
       "policies":len(POLICIES),"setups":len(SCENARIOS)*len(FOLDS)*len(INITS)*len(KERNELS),
       "trajectory_count":len(TARGETS)*len(SEEDS)*len(POLICIES)*len(SCENARIOS)*len(FOLDS)*len(INITS)*len(KERNELS),
       "verified_reference_batches":len(TARGETS)*len(SEEDS)*len(INITS)*len(KERNELS)*len(SCENARIOS)*(7-1),
       "paired_bootstraps":len(boot)}
(OUT/"audit.json").write_text(json.dumps(audit,indent=2))
fig,axes=plt.subplots(2,2,figsize=(11.8,7.2),layout="constrained")
colors=["#173f5f","#df9a30","#228772","#4783b8","#858585"]
labels=["Constant GP","Ridge prior","MLP prior","Half-weight MLP prior","Shuffled-label MLP prior"]
for row,split in enumerate(FOLDS):
    for col,scenario in enumerate(SCENARIOS):
        ax=axes[row,col]
        view=frame[(frame.group=="overall")&(frame.scenario==scenario)&(frame.split==split)]
        for label,policy,color in zip(labels,POLICIES,colors):
            part=view[view.policy==policy]
            ax.plot(10*part.week,part.gap,label=label,color=color,marker="o",ms=3)
        ax.set(xlabel="Number of experiments",ylabel="Gap to table optimum (pp)",
               title=f'{["Target task held out","Substrate structures held out"][row]}  |  {["Clean","Week 2 noise SD 20 pp"][col]}')
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.25)
axes[0,0].legend(frameon=False,fontsize=8)
fig.savefig(OUT/"learning_curves.png",dpi=175)
print(json.dumps(audit))
