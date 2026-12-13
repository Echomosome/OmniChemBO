"""Aggregate full-table ablations by reaction family and bootstrap paired seed effects."""
from benchmark import BASE, TASKS, POLICIES, METRICS, NOISE
from pathlib import Path
import json
from itertools import product
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

report=BASE/"report"
report.mkdir(exist_ok=True)
families=sorted({x["family"] for x in TASKS})
by_family={}
for family in families:
    samples=[]
    for task in (x for x in TASKS if x["family"]==family):
        with np.load(BASE/"raw"/f"{task['task']}.npz") as d:
            samples.append(d["data"])
    by_family[family]=np.mean(samples,axis=0)
family_means=np.stack(list(by_family.values()))
all_data=family_means.mean(axis=0)
average=all_data.mean(axis=(1,2))
axis=np.array(NOISE)
scenario=["clean" if not n else f"w{w}_{n}" for w,n in NOISE]
rows=[]
contrasts=[]
boot=np.random.default_rng(20261130).multinomial(32,np.full(32,1/32),size=5000)/32
for family,group in [("all",all_data),*by_family.items()]:
    for init,gp,noise,policy,week in product(range(3),range(3),range(len(NOISE)),range(len(POLICIES)),range(7)):
        view=group[:,init:init+1,gp:gp+1] if init<2 and gp<2 else group[:,[init] if init<2 else slice(None),[gp] if gp<2 else slice(None)]
        cell=view[...,noise,policy,week,:].mean(axis=(1,2))
        ref=view[...,noise,0,week,:].mean(axis=(1,2))
        key=dict(family=family,init=("random","kmeans","pooled")[init],gp=("ordinary","role_mix","pooled")[gp],
                 scenario=scenario[noise],pulse_week=NOISE[noise][0],noise_sd=NOISE[noise][1],
                 policy=POLICIES[policy],week=week+1)
        rows.append(dict(**key,**dict(zip(METRICS,cell.mean(axis=0)))))
        if family=="all" and init==gp==2:
            delta=cell[:,:6]-ref[:,:6]
            lo,hi=np.quantile(boot@delta,[.025,.975],axis=0)
            for i,m in enumerate(METRICS[:6]):
                contrasts.append(dict(**key,metric=m,delta=delta[:,i].mean(),lo=lo[i],hi=hi[i]))
df=pd.DataFrame(rows)
df.to_csv(report/"benchmark_summary.csv",index=False,float_format="%.8g")
pd.DataFrame(contrasts).to_csv(report/"benchmark_paired_effects.csv",index=False,float_format="%.8g")
np.savez_compressed(report/"family_weighted_seed_results.npz",data=all_data,scenarios=scenario,
                    policy=POLICIES,metrics=METRICS,seeds=list(range(6200,6232)),
                    initializations=["random","kmeans"],kernels=["ordinary","role_mix"])
match=all_data[:,:,:,:,0,1:,METRICS.index("archive_match")]
audit=dict(tasks=len(TASKS),seeds=32,gps=2,initializations=2,noise_settings=len(NOISE),policies=len(POLICIES),
           trajectory_count=32*len(TASKS)*2*2*len(NOISE)*len(POLICIES),ordered_batch_fidelity=float(match.mean()))
(report/"benchmark_audit.json").write_text(json.dumps(audit,indent=2))
sel=df[(df.family=="all")&(df.init=="pooled")&(df.gp=="pooled")]
fig,axes=plt.subplots(1,3,figsize=(14.5,4.3),layout="constrained")
palette=["#163e57","#ca512b","#258972","#858585","#8953ad"]
for p,color in zip(POLICIES,palette):
    for ax,case in zip(axes[:2],["clean","w2_20"]):
        f=sel[(sel.scenario==case)&(sel.policy==p)]
        ax.plot(f.week,f.gap,marker="o",color=color,ms=3.5,label=p.replace("EI_posterior_incumbent","EI, posterior incumbent"))
        ax.set(xlabel="Week",ylabel="Gap to highest table yield (pp)",title="A  Clean feedback" if case=="clean" else "B  Noise SD 20 in week 2")
for sc in ["clean","w2_20"]:
    f=sel[(sel.policy=="EI")&(sel.scenario==sc)&(sel.week>1)]
    for col,color,label in [("mean_top5",palette[1],"Posterior mean"),("variance_top5",palette[2],"Posterior SD")]:
        axes[2].plot(f.week,100*f[col],marker="o",color=color,ls="-" if sc=="clean" else "--",ms=3.5,
                     label=label+(" · clean" if sc=="clean" else " · noise"))
axes[2].set(title="C  Full EI winner in top 5 of mean vs. SD",xlabel="Week",ylabel="Conditional steps (%)",ylim=(0,102))
for ax in axes.flat:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
axes[0].legend(frameon=False,fontsize=8)
axes[2].legend(frameon=False,fontsize=8)
fig.savefig(report/"dominance_public.png",dpi=180)
print(json.dumps(audit))
