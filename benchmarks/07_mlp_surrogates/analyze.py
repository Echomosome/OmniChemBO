"""Score stored MLP and archived GP trajectories with the published evaluation metrics."""
from collections import defaultdict
from itertools import product
import json
import os
from pathlib import Path
from zipfile import ZipFile

from replay import BASE,TASKS,INITS,SEEDS,PULSES,FOCUSED,POLICIES,ACQ,content,loads
from run_week_matrix import independent_label_noise
from storage import get_picks
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT=BASE/"report"
OUT.mkdir(exist_ok=True)
WIDE_MODELS=["random_feature_mlp","ordinary_gp","role_mix_gp"]
MODELS=["random_feature_mlp","trained_hidden_mlp","ordinary_gp","role_mix_gp"]
FOCUSED_ARMS=ACQ
METRICS=[f"gap_w{w}" for w in range(1,8)]+["hit1_w7","next_batch_overlap","through_next_gap",
           "final_raw_gap","final_posterior_gap"]
BOOT=np.random.default_rng(20261201).multinomial(32,np.full(32,1/32),size=5000)/32
wide_levels=np.asarray([x[1] for x in PULSES])
focus_levels=np.asarray([x[1] for x in FOCUSED])
week_of_case=np.tile(np.arange(7),10)
sum_wide=defaultdict(list)
sum_focus=defaultdict(list)
sum_diag=defaultdict(list)
task_rows=[]
source_batches=0

def score(paths,final,truth,noise,level,calc_overlap):
    """Input axes seed, initialization, case, model or policy, week, trial."""
    optimum=truth.max()
    vals=truth[paths]
    best=optimum-np.maximum.accumulate(vals.max(axis=-1),axis=-1)
    result=np.full((*best.shape[:-1],len(METRICS)),np.nan)
    result[...,:7]=best
    result[...,7]=best[...,-1]<=1
    if calc_overlap:
        for c,w in enumerate(week_of_case,1):
            # Within each policy and model the pulse and clean path share the full pre-feedback prefix.
            assert np.array_equal(paths[:,:,c,:,:w+1,:],paths[:,:,0,:,:w+1,:])
            if w<6:
                a=paths[:,:,c,:,w+1]
                b=paths[:,:,0,:,w+1]
                result[:,:,c,:,8]=(a[...,None]==b[...,None,:]).any(axis=-1).sum(axis=-1)
                result[:,:,c,:,9]=best[:,:,c,:,w+1]
    result[...,10:12]=optimum-truth[final]
    return result

def read_wide_sources(z,comp,name,ids,truth,seeds):
    with loads(z,"raw/"+name) as data:
        pk=get_picks(data)[:,:,:,0]
        end=data["posterior_choice"][:,:,:,0]
    with loads(comp,"comp_raw/"+name) as data:
        batches=data["batches"]
        exc=batches[data["exclude_index"]][:,:,:,0][...,week_of_case,:,:]
        defer=batches[data["defer_index"]][:,:,:,0]
        exc_end=data["exclude_final"][:,:,:,0][...,week_of_case]
        defer_end=data["defer_final"][:,:,:,0]
    with loads(comp,"hybrid_raw/"+name) as data:
        hybrid=get_picks(data)[:,:,:,0]
        hybrid_end=data["final"][:,:,:,0]
    make=lambda x:np.concatenate([pk[...,0:1,:,:],x],axis=-3)
    paths=np.stack([pk,make(exc),make(defer),make(hybrid)],axis=-3)
    end=np.stack([end,*[np.concatenate([end[...,0:1],a],axis=-1) for a in (exc_end,defer_end,hybrid_end)]],axis=-1)
    obs=truth[paths]+seeds[:,None,None,None,None,None,None]*0.
    for i,seed in enumerate(seeds):
        zz=independent_label_noise(name.rsplit("_",1)[0],int(seed),ids)
        obs[i]=truth[paths[i]]+zz[paths[i]]*wide_levels[None,None,:,None,:,None]
    for pi in (1,3):
        obs[:,:,:,:,pi]=np.where(wide_levels[None,None,None,:,:,None]!=0,-np.inf,obs[:,:,:,:,pi])
    flat=paths.reshape(*paths.shape[:-2],70)
    raw=np.take_along_axis(flat,obs.reshape(flat.shape).argmax(axis=-1)[...,None],axis=-1)[...,0]
    return paths,np.stack([raw,end],axis=-1)

def load_mlp(path):
    with np.load(path) as f:return get_picks(f),f["diag"],f["final"]

def aggregate_rows(arrays,models,scenarios,quantities,axes,filename,task_map=False):
    rows=[]
    for group,data in arrays:
        # data: seed, initialization, model, scenario, policy, metric
        data=data.mean(axis=1)
        for mi,ci,pi in product(range(len(models)),range(len(scenarios)),range(len(axes))):
            values=data[:,mi,ci,pi,:]
            row=dict(group=group,model=models[mi],case=scenarios[ci],policy=axes[pi])
            row.update(zip(quantities,values.mean(axis=0)))
            if mi<models.index("ordinary_gp") and pi<3:
                ref=data[:,models.index("ordinary_gp"),ci,pi,:]
                diff=values-ref
                for metric in ["gap_w3","gap_w7","final_posterior_gap"]:
                    j=quantities.index(metric)
                    if np.isfinite(diff[:,j]).all():
                        lo,hi=np.quantile(BOOT@diff[:,j],[.025,.975])
                        row.update({metric+"_delta":diff[:,j].mean(),metric+"_lo":lo,metric+"_hi":hi})
            rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/filename,index=False,float_format="%.8g")
    return frame

def group_weights(acc):
    by=[(family,np.mean(vals,axis=0)) for family,vals in sorted(acc.items())]
    return [("overall",np.mean([v for _,v in by],axis=0)),*by]

def main():
    global source_batches
    with ZipFile(content("SMBO_Weekly_Noise_Gradient.zip")) as z, ZipFile(content("SMBO_Noise_Compensation.zip")) as comp,          ZipFile(content("SMBO_Factorial_32Seeds.zip")) as fact, ZipFile(content("SMBO_Exploration_Dominance.zip")) as dom:
        for t in TASKS:
            task=t["task"]
            with np.load(BASE/"tasks"/f"{task}.npz") as f:
                truth,ids=f["truth"],f["ids"]
            wide_list=[]
            focus_list=[]
            diag_list=[]
            with loads(dom,"raw/"+task+".npz") as d:
                gp_dominance=d["data"]
            for first in SEEDS[::4]:
                seed=np.arange(first,first+4)
                fn=f"{task}_{first}.npz"
                wp,wd,wf=load_mlp(BASE/"wide"/fn)
                fp,fd,ff=load_mlp(BASE/"focused"/fn)
                gp,gpf=read_wide_sources(z,comp,fn,ids,truth,seed)
                assert (wp[...,0,:]==gp[:,:,0,:,0:1,0,:]).all()
                for w in range(7):
                    slots=[1+7*i+w for i in range(10)]
                    end=min(w+2,7)
                    np.testing.assert_array_equal(wp[:,:,slots,0,:end],wp[:,:,slots,3,:end])
                    np.testing.assert_array_equal(wp[:,:,slots,1,:end],wp[:,:,slots,2,:end])
                assert (np.diff(np.sort(wp.reshape(*wp.shape[:-2],70),axis=-1),axis=-1)>0).all()
                assert (np.diff(np.sort(fp.reshape(*fp.shape[:-2],70),axis=-1),axis=-1)>0).all()
                ww=[score(wp,wf,truth,seed,wide_levels,True)]
                for gi in range(2):ww.append(score(gp[:,:,gi],gpf[:,:,gi],truth,seed,wide_levels,True))
                wide_list.append(np.stack(ww,axis=2))
                # Slice each folded MLP to score the acquisition policies on equal axes.
                fs=[score(fp[:,:,:,j],ff[:,:,:,j],truth,seed,focus_levels,False) for j in range(2)]
                f_d=[fd[:,:,:,j,0] for j in range(2)]
                with loads(z,"raw/"+fn) as d:
                    week_gp=get_picks(d)
                    week_end=d["posterior_choice"]
                with loads(fact,"raw/"+fn) as d:
                    factorial=get_picks(d)
                    factend=d["posterior_choice"]
                src=[next(i for i,(n,_) in enumerate(PULSES) if n==f[0]) for f in FOCUSED[:-1]]
                for gi in range(2):
                    arrange=lambda a: np.swapaxes(a,2,3)
                    rawgp=arrange(np.concatenate([week_gp[:,:,gi][:,:,:,src],factorial[:,:,gi][:,:,:,[35]]],axis=3))
                    pred=arrange(np.concatenate([week_end[:,:,gi][:,:,:,src],factend[:,:,gi][:,:,:,[35]]],axis=3))
                    obs=truth[rawgp].copy()
                    for i,s in enumerate(seed):
                        zz=independent_label_noise(task,int(s),ids)
                        obs[i]+=zz[rawgp[i]]*focus_levels[None,:,None,:,None]
                    flat=rawgp.reshape(*rawgp.shape[:-2],70)
                    choice=np.take_along_axis(flat,obs.reshape(flat.shape).argmax(axis=-1)[...,None],axis=-1)[...,0]
                    opts=score(rawgp,np.stack([choice,pred],axis=-1),truth,seed,focus_levels,False)
                    start=first-SEEDS[0]
                    gd=gp_dominance[start:start+4,:,gi]
                    more=np.full((*opts.shape[:3],2,opts.shape[-1]),np.nan)
                    for ci,ix in enumerate([0,2,3,4]):
                        more[:,:,ci,:,:7]=gd[:,:,ix,1:3,:,0]
                        more[:,:,ci,:,7]=gd[:,:,ix,1:3,6,1]
                    fs.append(np.concatenate([opts,more],axis=3))
                    gdiag=np.full((*fd.shape[:3],7,2),np.nan)
                    gdiag[:,:,:4]=gd[:,:,[0,2,3,4],0,:][:,:,:,:,[8,9]]
                    f_d.append(gdiag)
                np.testing.assert_array_equal(fp[:,:,:,0,0,0],rawgp[:,:,:,0,0])
                source_batches+=fp.shape[0]*fp.shape[1]*fp.shape[2]
                focus_list.append(np.stack(fs,axis=2))
                diag_list.append(np.stack(f_d,axis=2))
            ws=np.concatenate(wide_list)
            fs=np.concatenate(focus_list)
            ds=np.concatenate(diag_list)
            sum_wide[t["family"]].append(ws)
            sum_focus[t["family"]].append(fs)
            sum_diag[t["family"]].append(ds)
            for mi,ci,pi in product(range(len(MODELS)),range(len(FOCUSED)),range(len(ACQ))):
                r=fs[:,:,mi,ci,pi,:].mean(axis=(0,1))
                task_rows.append((task,t["family"],MODELS[mi],FOCUSED[ci][0],ACQ[pi],*r))
            print(task,flush=True)
    wide=aggregate_rows(group_weights(sum_wide),WIDE_MODELS,[n for n,_ in PULSES],METRICS,POLICIES,"weekly_and_compensation.csv")
    focus=aggregate_rows(group_weights(sum_focus),MODELS,[n for n,_ in FOCUSED],METRICS,ACQ,"surrogate_acquisition_grid.csv")
    pd.DataFrame(task_rows,columns=["task","family","model","case","policy",*METRICS]).to_csv(OUT/"focused_by_task.csv",index=False)
    dia=[]
    for group,g in group_weights(sum_diag):
        # data: seed, init, model, case, week, ranking fraction
        for mi,ci,w in product(range(len(MODELS)),range(len(FOCUSED)),range(1,7)):
            y=g[:,:,mi,ci,w].mean(axis=(0,1))
            dia.append((group,MODELS[mi],FOCUSED[ci][0],w+1,*y))
    pd.DataFrame(dia,columns=["group","model","case","week","mean_top5","sd_top5"]).to_csv(OUT/"dominance.csv",index=False)
    effects=[]
    for group,g in group_weights(sum_wide):
        g=g.mean(axis=1)
        for mi,ci,pi in product(range(len(WIDE_MODELS)),range(1,len(PULSES)),range(len(POLICIES))):
            for metric in ["gap_w3","gap_w7","final_raw_gap","final_posterior_gap","through_next_gap"]:
                j=METRICS.index(metric)
                series=g[:,mi,ci,pi,j]
                ref=g[:,mi,ci,0,j] if pi else g[:,mi,0,0,j]
                diff=series-ref
                if np.isfinite(diff).all():
                    lo,hi=np.quantile(BOOT@diff,[.025,.975])
                    effects.append((group,WIDE_MODELS[mi],PULSES[ci][0],POLICIES[pi],metric,diff.mean(),lo,hi,
                                    "vs_keep" if pi else "vs_clean"))
    pd.DataFrame(effects,columns=["group","model","case","policy","metric","delta","lo","hi","reference"]).to_csv(OUT/"within_surrogate_effects.csv",index=False)
    audit=dict(tasks=len(TASKS),seeds=len(SEEDS),initializations=len(INITS),wide_cases=len(PULSES),
               wide_policies=len(POLICIES),focused_cases=len(FOCUSED),focused_surrogates=2,acquisitions=len(ACQ),
               reference_start_checks=source_batches,paired_seed_bootstraps=len(BOOT))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    plot(wide,focus)

def plot(wide,focus):
    colors=dict(zip(MODELS,["#363f49","#4878a8","#168779","#d56539"]))
    labels=dict(zip(MODELS,["Fixed-hidden MLP","Refit-hidden MLP","Ordinary GP","Role-mix GP"]))
    fig,axes=plt.subplots(2,2,figsize=(12.2,8.5),layout="constrained")
    for m in MODELS:
        for ax,case,title in zip(axes[0],["clean","w2_20"],["Clean feedback","Week 2 noise SD 20 pp"]):
            row=focus.query("group=='overall' and policy=='ei' and model==@m and case==@case").iloc[0]
            ax.plot(range(10,71,10),row[[f"gap_w{w}" for w in range(1,8)]],marker="o",ms=3,
                    color=colors[m],label=labels[m])
            ax.set(xlabel="Experiments",ylabel="Gap to table optimum (pp)",title=title)
    axes[0,0].legend(frameon=False,fontsize=8)
    for model in WIDE_MODELS:
        r=wide.query("group=='overall' and model==@model and policy=='keep'").set_index("case")
        axes[1,0].plot([5,10,15,20,25,30,35,40,50,100],r.loc[[f"w2_{s}" for s in [5,10,15,20,25,30,35,40,50,100]],"gap_w7"],
                       marker="o",ms=3,color=colors[model],label=labels[model])
    axes[1,0].set(title="Only week 2 noisy",xlabel="Noise SD (pp)",ylabel="Week 7 gap (pp)")
    axes[1,0].legend(frameon=False,fontsize=8)
    vr=wide.query("group=='overall' and case=='w2_20'").set_index(["model","policy"])
    recovery={m:vr.loc[m,"final_posterior_gap"].reindex(POLICIES) for m in WIDE_MODELS}
    if (OUT/"trained_compensation.csv").exists():
        tr=pd.read_csv(OUT/"trained_compensation.csv")
        recovery["trained_hidden_mlp"]=tr.query("group=='overall' and case=='w2_20' and metric=='final_posterior_gap'").set_index("policy").value.reindex(POLICIES)
    for i,m in enumerate(m for m in MODELS if m in recovery):
        axes[1,1].bar(np.arange(4)+(i-(len(recovery)-1)/2)*.19,recovery[m],width=.18,color=colors[m],label=labels[m])
    axes[1,1].set(xticks=range(4),xticklabels=["Keep","Exclude","Defer","Keep once"],ylabel="Final reported gap (pp)",title="Week 2 noise SD 20 pp")
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"comparison.png",dpi=180)
if __name__=="__main__":main()
