"""Report paired effects of learning the MLP prior amplitude."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from adaptive import BASE,TASKS,SEEDS,FOLDS,CASES,INITS,KERNELS,POLICIES,METRICS

OUT=BASE/"report"
OUT.mkdir(exist_ok=True)
scores=[]
alphas=[]
task_rows=[]
for task in TASKS:
    with np.load(BASE/"raw"/f"{task['task']}.npz") as d:
        score,alpha=d["scores"],d["weights"]
    assert score.shape==(32,2,2,2,2,5,7,4)
    assert alpha.shape==(32,2,2,2,2,2,7)
    scores.append(score.mean(axis=(1,2)))
    alphas.append(alpha)
    avg=score.mean(axis=(0,1,2))
    for ca,fo,po,we in product(range(2),range(2),range(5),range(7)):
        task_rows.append([task["task"],task["family"],CASES[ca],FOLDS[fo],POLICIES[po],10*(we+1),
                          *avg[ca,fo,po,we,:]])
by_task=pd.DataFrame(task_rows,columns=["task","family","case","split","strategy","budget",*METRICS])
by_task.to_csv(OUT/"by_task.csv",index=False,float_format="%.8g")
score=np.stack(scores)
alpha=np.stack(alphas)
families=np.array([t["family"] for t in TASKS])
rng=np.random.default_rng(20261130)
boot=rng.multinomial(32,np.full(32,1/32),size=5000)/32

def family_groups(data):
    components=[(f,data[families==f].mean(axis=0)) for f in sorted(set(families))]
    return [("overall",np.stack([d for _,d in components]).mean(axis=0)),*components]
rows=[]
pairs=[]
for gr,g in family_groups(score):
    for ca,fo,po,we in product(range(2),range(2),range(5),range(7)):
        v=g[:,ca,fo,po,we,:]
        rows.append([gr,CASES[ca],FOLDS[fo],POLICIES[po],10*(we+1),*v.mean(axis=0)])
        refs=[0,1,2] if po in [3,4] else [0]
        for ri in refs:
            if ri==po: continue
            diff=v-g[:,ca,fo,ri,we,:]
            left,right=np.quantile(boot@diff,[.025,.975],axis=0)
            for i,m in enumerate(METRICS):
                pairs.append([gr,CASES[ca],FOLDS[fo],POLICIES[po],POLICIES[ri],10*(we+1),
                              m,diff[:,i].mean(),left[i],right[i]])
overview=pd.DataFrame(rows,columns=["group","case","split","strategy","budget",*METRICS])
overview.to_csv(OUT/"summary.csv",index=False,float_format="%.8g")
pd.DataFrame(pairs,columns=["group","case","split","strategy","reference","budget","metric","delta","lo","hi"]).to_csv(
    OUT/"paired_effects.csv",index=False,float_format="%.8g")
weight_rows=[]
for gr in ["overall",*sorted(set(families))]:
    for ca,fo,po,we in product(range(2),range(2),range(2),range(7)):
        v=alpha[:,:,:,:,ca,fo,po,we]
        groups=[v[families==f].ravel() for f in sorted(set(families))] if gr=="overall" else [v[families==gr].ravel()]
        weight_rows.append([gr,CASES[ca],FOLDS[fo],POLICIES[po+3],10*(we+1),np.mean([s.mean() for s in groups]),
                            np.mean([(s==0).mean() for s in groups]),np.mean([(s==1).mean() for s in groups])])
pd.DataFrame(weight_rows,columns=["group","case","split","strategy","labels_available","alpha_mean","alpha_zero_share","alpha_one_share"]).to_csv(
    OUT/"weights.csv",index=False,float_format="%.8g")
(OUT/"audit.json").write_text(json.dumps(dict(targets=len(TASKS),seeds=len(SEEDS),folds=len(FOLDS),scenarios=len(CASES),
                                            initializations=len(INITS),kernels=len(KERNELS),
                                            adaptive_trajectories=len(TASKS)*len(SEEDS)*2**5,
                                            archived_control_trajectories=len(TASKS)*len(SEEDS)*3*2**4,
                                            bootstrap_replicates=5000),indent=2))
fig,axs=plt.subplots(2,2,figsize=(12,7.6),layout="constrained")
labels=["Constant GP","Fixed at 0.5","Fixed at 1","Fit first 10","Refit every 10"]
colors=["#173f5f","#21816c","#98939b","#df9624","#bd5b3d"]
for row,fo in enumerate(FOLDS):
    for col,ca in enumerate(CASES):
        ax=axs[row,col]
        for po,label,color in zip(POLICIES,labels,colors):
            t=overview.query("group=='overall' and case==@ca and split==@fo and strategy==@po")
            ax.plot(t.budget,t.gap,label=label,color=color,marker="o",ms=3)
        ax.set(title=f"{['Task holdout','Strict substrate holdout'][row]} | {['Clean','Week 2 noise SD 20 pp'][col]}",
               xlabel="Number of experiments",ylabel="Gap to table optimum (pp)")
        ax.set_xticks(range(10,71,10))
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
axs[0,0].legend(frameon=False,fontsize=8)
fig.savefig(OUT/"adaptive_learning_curves.png",dpi=175)
print((OUT/"audit.json").read_text())
