from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from run_week_matrix import BATCH, LABELS, SIGMAS, WEEKS, independent_label_noise

METRICS=("gap_pp","hit_1pp","hit_2pp","hit_5pp","reported_gap_pp","same_as_clean")
PRIMARY=("gap_pp","hit_1pp","reported_gap_pp","same_as_clean")
SHORT={"ei":"普通 EI+KB","posterior_ei":"后验基准 EI+KB","ucb":"UCB+KB",
       "qnei":"贪心 qNEI","role_mix":"组分混合 EI+KB","random":"随机"}
TIMES={f"w{i}":f"仅第 {i} 周" for i in range(1,WEEKS+1)}
TIMES.update(all="第 1–7 周",w2plus="第 2–7 周",clean="无额外噪声")
COLORS={"ei":"#143f73","posterior_ei":"#a44e76","ucb":"#e07832",
        "qnei":"#27836c","role_mix":"#7563af","random":"#9aa4b3"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_original(meta, ids, picks, outcomes, legacy):
    if not legacy.exists():
        return 0
    source=pd.read_csv(legacy)
    prior={("clean",0.):"clean"}
    for sigma in (5.,10.,20.):
        prior[("w2",sigma)]=f"pulse_{int(sigma)}"
        prior[("w2plus",sigma)]=f"persistent_{int(sigma)}"
    methods={"ei":"ordinary","role_mix":"role_mix","random":"random"}
    checked=0
    for i,scenario in enumerate(meta["scenarios"]):
        previous=prior.get((scenario["timing"],scenario["sd"]))
        if previous is None:
            continue
        for j,method in enumerate(meta["methods"]):
            if method not in methods:
                continue
            compare=source[(source.scenario==previous)&(source.model==methods[method])&
                           (source.policy=="keep")]
            compare=compare.set_index(["seed","initialization","week"])
            keys=list(product(meta["seeds"],meta["initializations"],range(1,WEEKS+1)))
            rows=compare.loc[keys]
            selected=np.array(rows.batch_ids.str.split("|").tolist(),dtype=str).reshape(
                              len(meta["seeds"]),len(meta["initializations"]),WEEKS,BATCH)
            archived=np.array(rows.observed_yields.str.split("|").tolist(),dtype=float).reshape(
                              len(meta["seeds"]),len(meta["initializations"]),WEEKS,BATCH)
            assert np.array_equal(ids[picks[:,:,j,i]],selected), (legacy.name,method,scenario)
            assert np.allclose(outcomes[:,:,j,i],archived,rtol=0,atol=1e-9)
            checked+=len(keys)
    return checked


def inspect_task(task, metadata, catalog, inputs, raw, legacy):
    path=inputs/(task+".npz")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==catalog[task]["prepared_sha256"]
    with np.load(path,allow_pickle=False) as data:
        ids,truth=data["ids"],data["truth"]
    with np.load(raw/(task+".npz"),allow_pickle=False) as data:
        picks,observed=data["picks"],data["outcomes"]
    ns,ni,nm,nc = (len(metadata[k]) for k in ("seeds","initializations","methods","scenarios"))
    assert picks.shape==observed.shape==(ns,ni,nm,nc,WEEKS,BATCH)
    assert picks.min()>=0 and picks.max()<len(truth)
    unique=np.sort(picks.reshape(-1,WEEKS*BATCH),axis=-1)
    assert (np.diff(unique,axis=-1)!=0).all()
    levels=np.array([c["levels"] for c in metadata["scenarios"]])
    label_z=np.stack([independent_label_noise(task,s,ids) for s in metadata["seeds"]])
    clean=truth[picks]
    noisy=clean+levels[None,None,None,:,:,None]*label_z[np.arange(ns)[:,None,None,None,None,None],picks]
    assert np.array_equal(noisy,observed)
    init=picks[:,:,:,:,0,:]
    assert np.array_equal(init,np.broadcast_to(init[:,:,:1,:1],init.shape))
    if "random" in metadata["methods"]:
        rand=picks[:,:,metadata["methods"].index("random")]
        assert np.array_equal(rand,np.broadcast_to(rand[:,:,:1],rand.shape))
    for w in range(WEEKS):
        anchors={}
        for c,sequence in enumerate(levels):
            past=tuple(sequence[:w])
            ref=anchors.setdefault(past,c)
            assert np.array_equal(picks[:,:,:,c,w],picks[:,:,:,ref,w])
    flat_reference=clean.reshape(ns,ni,nm,nc,-1)
    flat_feedback=observed.reshape(ns,ni,nm,nc,-1)
    best=np.maximum.accumulate(flat_reference,axis=-1)[...,BATCH-1::BATCH]
    gap=truth.max()-best
    reported=np.empty_like(gap)
    for j in range(WEEKS):
        leader=flat_feedback[...,:BATCH*(j+1)].argmax(axis=-1)
        reported[...,j]=truth.max()-np.take_along_axis(flat_reference,leader[...,None],axis=-1)[...,0]
    assert (reported>=gap-1e-10).all()
    overlap=(picks[...,None]==picks[:,:,:,:1,:,None,:]).any(axis=-1).sum(axis=-1)
    matrix=np.stack((gap,gap<=1,gap<=2,gap<=5,reported,overlap),axis=-1)
    # Metrics are ordered identically to MultiIndex iteration.
    keys=pd.MultiIndex.from_product([metadata["seeds"],metadata["initializations"],
                 metadata["methods"],[x["name"] for x in metadata["scenarios"]],
                 range(1,WEEKS+1)],names=["seed","initialization","method","scenario","week"])
    table=pd.DataFrame(matrix.reshape(-1,len(METRICS)),index=keys,columns=METRICS).reset_index()
    table["family"]=catalog[task]["family"]
    table["task"]=task
    checked=0 if legacy is None else verify_original(metadata,ids,picks,observed,legacy/(task+".csv"))
    return table,checked


def metadata_columns(frame, designs):
    return frame.merge(designs,on="scenario",how="left",validate="many_to_one")


def effects(blocks, mode):
    if mode=="noise":
        group=["method","week","seed"]
        reference=blocks[blocks.scenario=="clean"].set_index(group)
        ref=reference.reindex(pd.MultiIndex.from_frame(blocks[group]))[list(PRIMARY)].to_numpy()
    else:
        group=["scenario","week","seed"]
        reference=blocks[blocks.method=="ei"].set_index(group)
        ref=reference.reindex(pd.MultiIndex.from_frame(blocks[group]))[list(PRIMARY)].to_numpy()
    changes=blocks.copy()
    changes.loc[:,list(PRIMARY)]=blocks[list(PRIMARY)].to_numpy()-ref
    rng=np.random.default_rng(261128)
    num=blocks.seed.nunique()
    bootstrap=rng.integers(num,size=(5000,num))
    output=[]
    for (method,scenario,week),part in changes.groupby(["method","scenario","week"],sort=False):
        matrix=part.sort_values("seed")[list(PRIMARY)].to_numpy()
        assert matrix.shape[0]==num and np.isfinite(matrix).all()
        ci=np.quantile(matrix[bootstrap].mean(axis=1),[.025,.975],axis=0)
        for i,metric in enumerate(PRIMARY):
            output.append((method,scenario,week,metric,matrix[:,i].mean(),ci[0,i],ci[1,i]))
    return pd.DataFrame(output,columns=["method","scenario","week","metric","delta","ci_low","ci_high"])


def heat(ax, matrix, cmap, vmin, vmax, decimals=2, center=None):
    img=ax.imshow(matrix,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    for j,i in product(range(matrix.shape[0]),range(matrix.shape[1])):
        value=matrix[j,i]
        shade=(value-vmin)/(vmax-vmin)
        dark=shade>.78 if center is None else abs(shade-.5)>.30
        display=0.0 if abs(value)<0.5*10**(-decimals) else value
        ax.text(i,j,format(display,f".{decimals}f"),ha="center",va="center",
                color="white" if dark else "#182638",fontweight="normal",fontsize=10)
    return img


def figures(summary, noise, output):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":190})
    time=[f"w{i}" for i in range(1,WEEKS+1)]+["all","w2plus"]
    baseline=noise[(noise.method=="ei") & noise.timing.isin(time)]
    panels=[(4,"gap_pp","第 4 周 · 发现的最好条件"),
            (7,"gap_pp","第 7 周 · 发现的最好条件"),
            (7,"reported_gap_pp","第 7 周 · 按读数选出的条件")]
    arrays=[baseline[(baseline.week==week)&(baseline.metric==metric)].pivot(
        index="timing",columns="sigma",values="delta").loc[time,list(SIGMAS)].to_numpy()
        for week,metric,_ in panels]
    fig,axes=plt.subplots(1,3,figsize=(12.6,5.3),sharey=True)
    for i,(ax,matrix,(_,_,title)) in enumerate(zip(axes,arrays,panels)):
        ceiling=max(1.0,float(np.max(np.abs(matrix))))
        img=heat(ax,matrix,"RdBu_r",-ceiling,ceiling,center=0)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=11)
        ax.set_xticks(range(len(SIGMAS)),[f"{v:g}" for v in SIGMAS])
        ax.set_xlabel("高斯噪声标准差（pp）")
        ax.set_yticks(range(len(time)),[TIMES[t] for t in time])
        fig.colorbar(img,ax=ax,shrink=.86,pad=.035)
    fig.suptitle("噪声出现在不同周时，GP + EI + KB 的产率差距变化",fontsize=15,fontweight="bold")
    fig.text(.51,.035,"与同一方法的无额外噪声对照相比。正值表示距表内最优更远，单位为百分点。",ha="center")
    fig.subplots_adjust(left=.13,right=.97,bottom=.18,top=.84,wspace=.34)
    fig.savefig(output/"01_timing_heatmap.png",facecolor="white")
    plt.close(fig)

    points=summary[summary.timing.isin(["clean","all"])]
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.4))
    for ax,(w,metric,title) in zip(axes,[(4,"gap_pp","第 4 周 gap"),(7,"gap_pp","第 7 周 gap"),
                                          (7,"hit_1pp","第 7 周 1 pp 达标率")]):
        data=points[points.week==w]
        for method,color in COLORS.items():
            rows=data[data.method==method].sort_values("sigma")
            values=rows[metric]*(100 if metric=="hit_1pp" else 1)
            ax.plot(rows.sigma,values,color=color,marker="o",markersize=4,linewidth=2,
                    label=SHORT[method],linestyle="--" if method=="random" else "-")
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_ylabel("产率百分点" if metric=="gap_pp" else "达标率（%）")
        ax.set_xticks((0,*SIGMAS))
        ax.set_xlabel("高斯噪声标准差（pp）")
        ax.grid(axis="y",alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.suptitle("七周全部加噪时，各 SMBO 方法的表现",fontsize=15,fontweight="bold")
    fig.subplots_adjust(left=.08,right=.98,bottom=.30,top=.81,wspace=.33)
    fig.savefig(output/"02_method_comparison.png",facecolor="white")
    plt.close(fig)

    pulse=summary[summary.timing.isin(time[:6])].copy()
    pulse=pulse[pulse.week==pulse.timing.str.slice(1).astype(int)+1]
    fig,axes=plt.subplots(2,2,figsize=(8.7,6.7),sharex=True,sharey=True)
    names=("ei","posterior_ei","ucb","qnei")
    for ax,method in zip(axes.flat,names):
        entries=pulse[pulse.method==method].pivot(index="timing",columns="sigma",values="same_as_clean")
        im=heat(ax,entries.loc[time[:6],list(SIGMAS)].to_numpy(),"YlGnBu",0,10,1)
        ax.set_title(SHORT[method],loc="left",fontweight="bold")
        ax.set_xticks(range(len(SIGMAS)),[f"{s:g}" for s in SIGMAS])
        ax.set_yticks(range(6),[TIMES[t] for t in time[:6]])
    fig.suptitle("单周加噪后，下一批与无噪声推荐的平均重合数",fontsize=15,fontweight="bold")
    fig.supxlabel("高斯噪声标准差（pp）",y=.04)
    fig.subplots_adjust(left=.15,right=.88,bottom=.13,top=.86,hspace=.28,wspace=.22)
    scale=fig.add_axes([.90,.18,.022,.64])
    fig.colorbar(im,cax=scale)
    fig.savefig(output/"03_next_batch_overlap.png",facecolor="white")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tasks",type=Path,default=Path("tasks"))
    p.add_argument("--raw",type=Path,default=Path("raw"))
    p.add_argument("--out",type=Path,default=Path("report"))
    p.add_argument("--legacy",type=Path)
    args=p.parse_args()
    meta=load_json(args.raw/"protocol.json")
    catalog_path=args.tasks/"catalog.json"
    assert hashlib.sha256(catalog_path.read_bytes()).hexdigest()==meta["catalog_sha256"]
    for name,sha in meta["source_files"].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==sha
    catalog={row["task"]:row for row in load_json(catalog_path)}
    table=[]
    archived=0
    for task in meta["tasks"]:
        result,reused=inspect_task(task,meta,catalog,args.tasks,args.raw,args.legacy)
        table.append(result)
        archived+=reused
    frame=pd.concat(table,ignore_index=True)
    designs=pd.DataFrame([(r["name"],r["timing"],r["sd"]) for r in meta["scenarios"]],
                         columns=["scenario","timing","sigma"])
    by_family=frame.groupby(["method","scenario","week","seed","initialization","family"])[list(METRICS)].mean()
    blocks=by_family.groupby(["method","scenario","week","seed"]).mean().reset_index()
    summary=blocks.groupby(["method","scenario","week"])[list(METRICS)].mean().reset_index()
    summary=metadata_columns(summary,designs)
    noise=metadata_columns(effects(blocks,"noise"),designs)
    vs_ei=metadata_columns(effects(blocks,"method"),designs)
    split=by_family.groupby(["method","scenario","week","initialization","family"]).mean().reset_index()
    args.out.mkdir(parents=True,exist_ok=False)
    for name,table in [("summary",summary),("noise_vs_clean",noise),("method_vs_ei",vs_ei),
                       ("by_family_and_initialization",metadata_columns(split,designs))]:
        table.to_csv(args.out/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.9g")
    figures(summary,noise,args.out)
    audit={"tasks":len(meta["tasks"]),"pool_conditions":sum(catalog[t]["n"] for t in meta["tasks"]),
           "scenarios":len(meta["scenarios"]),"methods":len(meta["methods"]),
           "matched_starts":len(meta["tasks"])*len(meta["seeds"])*len(meta["initializations"]),
           "trajectories":len(frame)//WEEKS,"checkpoints":len(frame),
           "legacy_checkpoints_identical":archived,
           "checked":["NPZ and source hashes","no repeated experiments","exact injected feedback",
                      "shared initial batches","common histories give identical recommendations",
                      "random choices invariant to noise","best-found gap <= identified gap"]}
    (args.out/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit))
    print(summary[summary.timing.isin(["clean","w1","w2","w7","all"])&
                  summary.sigma.isin([0.,10.,20.])&summary.week.isin([4,7])].round(3).to_string(index=False))

if __name__=="__main__":
    main()

