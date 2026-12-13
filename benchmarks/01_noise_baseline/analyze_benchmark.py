from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from run_benchmark import BATCH, WEEKS, SCENARIOS, MODELS, INITS, RECOVERY_POLICIES, RECOVERY_SCENARIOS

KEYS = ["initialization", "seed", "model", "scenario", "policy"]
METRICS = ["gap_pp", "identified_gap_pp", "normalized_gap", "hit_1pp", "hit_2pp", "hit_5pp"]
ROUNDS = (4, 7)


def verify_task(rows, diag, data_path, info, seeds):
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert digest == info["prepared_sha256"]
    with np.load(data_path,allow_pickle=False) as data:
        ids, truth = data["ids"], data["truth"]
    assert len(rows) == 42 * len(INITS) * len(seeds) * WEEKS
    assert len(diag) == 2 * len(SCENARIOS) * len(INITS) * len(seeds)
    assert set(rows.seed) == set(seeds) and rows.task.eq(info["task"]).all()
    assert not rows.duplicated([*KEYS, "week"]).any()
    assert rows.groupby(KEYS, sort=False).size().eq(WEEKS).all()
    assert np.array_equal(rows.week.values.reshape(-1,WEEKS)[0],np.arange(1,WEEKS+1))
    assert (rows.week.values.reshape(-1,WEEKS)==np.arange(1,WEEKS+1)).all()
    assert (rows.n.values == BATCH*rows.week.values).all()
    for upto in (1,2):
        cols=["initialization","seed","week"] + (["model"] if upto==2 else [])
        assert rows[rows.week==upto].groupby(cols).batch_ids.nunique().eq(1).all()
    random = rows[rows.model=="random"]
    assert random.groupby(["initialization","seed","week"]).batch_ids.nunique().eq(1).all()
    for size in (5,10,20):
        pair=rows[(rows.scenario.isin([f"pulse_{size}",f"persistent_{size}"])) & (rows.week<=3)]
        assert pair.groupby(["initialization","seed","model","week"]).batch_ids.nunique().eq(1).all()
    id_lookup = dict(zip(ids,range(len(ids))))
    picked_strings = rows.batch_ids.str.split("|").tolist()
    assert all(len(b)==BATCH for b in picked_strings)
    picked = np.array([[id_lookup[item] for item in batch] for batch in picked_strings],dtype=int)
    selected=picked.reshape(-1,WEEKS*BATCH)
    assert (np.diff(np.sort(selected,axis=1),axis=1) != 0).all()
    observed=np.array(rows.observed_yields.str.split("|").tolist(),dtype=float)
    max_seen=np.maximum.accumulate(truth[selected],axis=1)[:,BATCH-1::BATCH].reshape(-1)
    assert np.allclose(rows.best_reference,max_seen,rtol=0,atol=1e-10)
    assert np.allclose(rows.gap_pp,truth.max()-max_seen,rtol=0,atol=1e-10)
    assert np.allclose(rows.normalized_gap,rows.gap_pp/np.ptp(truth),rtol=0,atol=1e-10)
    for cutoff in (1,2,5):
        assert np.array_equal(rows[f"hit_{cutoff}pp"],rows.gap_pp<=cutoff)
    ref=truth[picked]
    difference=observed-ref
    for scenario,(mode,amount) in SCENARIOS.items():
        scenario_rows=rows.scenario.eq(scenario)
        for seed in seeds:
            match=rows.seed.eq(seed) & scenario_rows
            active=match & (rows.week.ge(2) if mode=="persistent" else rows.week.eq(2))
            assert np.allclose(difference[match & ~active],0,rtol=0,atol=1e-9)
            if mode in ("pulse","persistent"):
                noise=[]
                for i in ids:
                    noise_seed=int(hashlib.sha256(f"{info['task']}/{seed}/{i}".encode()).hexdigest()[:16],16)
                    noise.append(np.random.default_rng(noise_seed).standard_normal())
                assert np.allclose(difference[active],amount*np.array(noise)[picked[active]],rtol=0,atol=1e-9)
            elif mode=="one":
                loc=int(np.random.default_rng(seed+15001).integers(BATCH))
                target=np.zeros(BATCH)
                target[loc]=amount
                assert np.allclose(difference[active],target,rtol=0,atol=1e-9)
            else:
                assert np.allclose(difference[active],amount,rtol=0,atol=1e-9)
    assert diag.posterior_sd_max_change_pp.max()<1e-9


def seed_blocks(rows, metrics):
    grouped = rows.groupby(["model","scenario","policy","week","initialization","seed","family"],
                           sort=False)[metrics].mean()
    return grouped.groupby(level=["model","scenario","policy","week","seed"]).mean().reset_index()


def intervals(differences):
    samples = np.asarray(differences)
    assert samples.ndim==1 and len(samples)>0
    rng=np.random.default_rng(6671)
    simulated=samples[rng.integers(len(samples),size=(5000,len(samples)))].mean(axis=1)
    return samples.mean(), *np.quantile(simulated,[.025,.975])


def contrasts(blocks):
    keep=blocks[blocks.policy=="keep"]
    clean=keep[keep.scenario=="clean"].set_index(["model","week","seed"])
    base=keep.set_index(["model","scenario","week","seed"])
    entries=[]
    for (model,scenario,policy,week), frame in blocks.groupby(["model","scenario","policy","week"],sort=False):
        comparator = clean.loc[(model,week)] if policy=="keep" else base.loc[(model,scenario,week)]
        target=frame.set_index("seed")[METRICS]-comparator[METRICS]
        name="clean" if policy=="keep" else "keep"
        for metric in ["gap_pp","hit_1pp","identified_gap_pp"]:
            levels = intervals(target[metric])
            entries.append((model,scenario,policy,week,name,metric,*levels))
    return pd.DataFrame(entries,columns=["model","scenario","policy","week","reference",
                                          "metric","delta","ci_low","ci_high"])


def model_interactions(blocks):
    subset = blocks[(blocks.policy=="keep") & blocks.model.isin(["ordinary","role_mix"])]
    pivot = subset.pivot(index=["week","seed"],columns=["model","scenario"],values="gap_pp")
    items = []
    for week in sorted(subset.week.unique()):
        table = pivot.loc[week]
        for scenario in SCENARIOS:
            role_delta = table[("role_mix",scenario)]-table[("role_mix","clean")]
            gp_delta = table[("ordinary",scenario)]-table[("ordinary","clean")]
            items.append((scenario,week,*intervals(role_delta-gp_delta)))
    return pd.DataFrame(items,columns=["scenario","week","delta_role_mix_minus_ordinary","ci_low","ci_high"])


def decision_summary(diag):
    keys=["model","scenario"]
    metrics=[column for column in diag.columns if column not in KEYS+["task","family","split"]]
    by_family = diag.groupby([*keys,"family","initialization","seed"])[metrics].mean()
    return by_family.groupby(level=keys).mean().reset_index()


def figures(points, comparisons, decision, output):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"font.size":10,
                         "savefig.dpi":210})
    blue, green, orange, purple = "#163f73","#2b8669","#e27933","#9269b6"
    models={"ordinary":"普通 GP","role_mix":"组分混合 GP"}
    scenarios={"clean":"无附加噪声","pulse_20":"仅第 2 周，20 pp",
               "persistent_10":"持续，10 pp","persistent_20":"持续，20 pp"}
    colors=dict(zip(scenarios,[blue,green,orange,purple]))
    fig, axs=plt.subplots(1,2,figsize=(10.2,4.35),sharey=True)
    for ax,(model,label) in zip(axs,models.items()):
        for scenario,color in colors.items():
            data=points[(points.model==model)&(points.scenario==scenario)&(points.policy=="keep")].sort_values("week")
            ax.plot(data.week,data.gap_pp,color=color,label=scenarios[scenario],linewidth=2,marker="o",ms=4)
        ax.axvline(2,color="#adb4c0",linewidth=0.8,linestyle="--")
        ax.set_xticks(range(1,8))
        ax.set_title(label,loc="left",fontweight="bold")
        ax.set_xlabel("周")
        ax.grid(axis="y",alpha=.18)
    axs[0].set_ylabel("距表内最高产率（百分点）")
    handles, labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.015))
    fig.suptitle("单周扰动与持续噪声下的 SMBO 优化轨迹",fontweight="bold",fontsize=15)
    fig.subplots_adjust(left=.09,right=.98,top=.82,bottom=.23,wspace=.16)
    fig.savefig(output/"01_noise_trajectories.png",facecolor="white")
    plt.close(fig)

    name_map={"exclude_flagged":"排除标记数据","downweight_flagged":"下调标记数据权重",
              "delay_one_week":"沿用旧模型一轮"}
    fig,axs=plt.subplots(1,2,figsize=(10.2,4.3),sharey=True)
    for ax,(scenario,label) in zip(axs,[("one_low","第二周单点低报 35 pp"),("batch_low","第二周整批低报 15 pp")]):
        data=comparisons[(comparisons.scenario==scenario)&(comparisons.week==4)&
            (comparisons.metric=="gap_pp")&(comparisons.policy!="keep")]
        for j,policy in enumerate(RECOVERY_POLICIES):
            for delta,(model,color) in zip((-.10,.10),[("ordinary",blue),("role_mix",orange)]):
                d=data[(data.model==model)&(data.policy==policy)].iloc[0]
                ax.errorbar(d.delta,j+delta,xerr=[[d.delta-d.ci_low],[d.ci_high-d.delta]],fmt="o",
                            color=color,capsize=3,label=models[model] if j==0 else None)
        ax.set_title(label,fontsize=11,loc="left",fontweight="bold")
        ax.axvline(0,color="#a9aeb8",linestyle="--")
        ax.set_xlabel("第 4 周 gap 相对照常纳入的差值（pp）")
        ax.grid(axis="x",alpha=.16)
    axs[0].set_yticks(range(3),[name_map[x] for x in RECOVERY_POLICIES])
    axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.suptitle("识别可疑反馈后的三种处理方式",fontweight="bold",fontsize=15)
    fig.subplots_adjust(left=.22,right=.97,top=.80,bottom=.23,wspace=.20)
    fig.savefig(output/"02_recovery.png",facecolor="white")
    plt.close(fig)

    pulse=decision[decision.scenario.isin(["clean","pulse_5","pulse_10","pulse_20"])]
    fig,axs=plt.subplots(1,2,figsize=(10.2,4.5))
    for model,color in [("ordinary",blue),("role_mix",orange)]:
        order=["clean","pulse_5","pulse_10","pulse_20"]
        data=pulse[pulse.model==model].set_index("scenario").loc[order]
        axs[0].plot([0,5,10,20],data.batch_overlap_count,marker="o",linewidth=2,color=color,label=models[model])
    axs[0].set(xlabel="第 2 周高斯噪声标准差（pp）",ylabel="与无噪声推荐重合的条件数",
               xticks=[0,5,10,20],ylim=(0,10.65))
    axs[0].set_title("第 3 周实际 batch‑10 重合数",loc="left",fontweight="bold")
    axs[0].legend(loc="lower left",frameon=False)
    metrics=["clean_vs_mean_change_top10","clean_vs_incumbent_change_top10",
             "clean_vs_joint_change_top10"]
    for i,(model,color) in enumerate([("ordinary",blue),("role_mix",orange)]):
        data=decision[(decision.model==model)&(decision.scenario=="pulse_20")].iloc[0]
        axs[1].bar(np.arange(3)+(-.18 if i==0 else .18),10-data[metrics].to_numpy(float),
                   width=.34,color=color,label=models[model])
    axs[1].set(xticks=range(3),xticklabels=["只改预测均值","只改 EI 门槛","均值和门槛都改"],
               ylabel="与无噪声 EI 前 10 相比，被替换的条件数",ylim=(0,10.0))
    axs[1].set_title("第 3 周首次打分消融，σ = 20 pp",loc="left",fontweight="bold")
    for ax in axs:
        ax.grid(axis="y",alpha=.16)
    fig.suptitle("异常反馈如何改变下一批选点",fontweight="bold",fontsize=15)
    fig.subplots_adjust(left=.09,right=.97,top=.81,bottom=.17,wspace=.37)
    fig.savefig(output/"03_selection.png",facecolor="white")
    plt.close(fig)


def summarize(args):
    plan=json.loads((args.raw/"plan.json").read_text(encoding="utf-8"))
    catalog_path=args.tasks/"catalog.json"
    assert plan["catalog_sha256"]==hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    runner=Path(__file__).with_name("run_benchmark.py")
    assert plan["runner_sha256"]==hashlib.sha256(runner.read_bytes()).hexdigest()
    catalog={r["task"]:r for r in json.loads(catalog_path.read_text(encoding="utf-8"))}
    assert set(plan["tasks"])<=set(catalog)
    args.out.mkdir(parents=True,exist_ok=False)
    all_rows, all_diag = [], []
    for name in plan["tasks"]:
        rows=pd.read_csv(args.raw/f"{name}.csv")
        diag=pd.read_csv(args.raw/f"{name}.diag.csv")
        verify_task(rows,diag,args.tasks/f"{name}.npz",catalog[name],plan["seeds"])
        all_rows.append(rows.drop(columns=["batch_ids","observed_yields"]))
        all_diag.append(diag)
    rows=pd.concat(all_rows,ignore_index=True)
    diagnostics=pd.concat(all_diag,ignore_index=True)
    blocks=seed_blocks(rows,METRICS)
    points=blocks.groupby(["model","scenario","policy","week"])[METRICS].mean().reset_index()
    paired=contrasts(blocks)
    interaction=model_interactions(blocks)
    decision=decision_summary(diagnostics)
    breakdown=rows.groupby(["family","initialization","model","scenario","policy","week"])[METRICS].mean().reset_index()
    for name,frame in [("summary",points),("paired_contrasts",paired),("selection_diagnostics",decision),
                       ("family_and_initialization",breakdown),("seed_blocks",blocks),("model_noise_interactions",interaction)]:
        frame.to_csv(args.out/f"{name}.csv",index=False,encoding="utf-8-sig")
    figures(points,paired,decision,args.out)
    audit={"tasks":len(all_rows),"pool_conditions":sum(catalog[k]["n"] for k in plan["tasks"]),
           "paired_starts":len(plan["tasks"])*len(INITS)*len(plan["seeds"]),
           "trajectories":len(rows)//WEEKS, "checkpoints":len(rows),
           "first_selection_diagnostics":len(diagnostics),
           "verified":["input hashes","seed, group and visit budget coverage","paired initial and week 2 batches",
                       "matching pulse/persistent decisions through week 3","no repeated trial within budget",
                       "noise and injected outliers match plan","reference-based gap and hits",
                       "input-order invariant first week-3 posterior SD under label-only perturbation"]}
    (args.out/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,ensure_ascii=False))
    show=points[(points.model!="random")&(points.policy=="keep")&(points.week.isin(ROUNDS))]
    print(show[["model","scenario","week","gap_pp","identified_gap_pp","hit_1pp","hit_5pp"]].round(3).to_string(index=False))
    print("Selection",decision.round(3).to_string(index=False))
    selector=(paired.policy!="keep") & (paired.week.isin(ROUNDS)) & (paired.metric=="gap_pp")
    print("Corrections",paired[selector].round(3).to_string(index=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tasks",type=Path,default=Path("tasks"))
    parser.add_argument("--raw",type=Path,default=Path("raw"))
    parser.add_argument("--out",type=Path,default=Path("report"))
    summarize(parser.parse_args())

if __name__=="__main__":
    main()

