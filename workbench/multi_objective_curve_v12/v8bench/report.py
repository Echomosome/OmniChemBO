"""Read-only, world-clustered evaluation of the frozen v8 factorial campaign.

This module never imports an optimizer, fits a GP, or generates observations.
Results come only from completed records named by frozen_plan.json.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from prebench.report import _completed_rows, _div, _layout

VARIANTS = (
    "ordinary_legacy60", "ordinary_smooth60", "ordinary_legacy240",
    "ordinary_smooth240", "rolemix_legacy60", "rolemix_smooth240",
    "ordinary_endpoint60",
)
LABELS = {
    "ordinary_legacy60": "普通GP · 原采集 · 60步",
    "ordinary_smooth60": "普通GP · 平滑采集 · 60步",
    "ordinary_legacy240": "普通GP · 原采集 · 240步",
    "ordinary_smooth240": "普通GP · 平滑采集 · 240步",
    "rolemix_legacy60": "Role Mix · 原采集 · 60步",
    "rolemix_smooth240": "Role Mix · 平滑采集 · 240步",
    "ordinary_endpoint60": "普通GP · 120min qLogNEI · 60步",
}
COLORS = ("#526db0", "#aa5790", "#87923e", "#238478", "#8c8c8c", "#c76e42", "#60517c")
BASELINE = "ordinary_legacy60"
PRIMARY = "ordinary_smooth240"
METRICS = (
    "hvr", "yield_gap", "best_yield", "goal_yield", "identified_yield_gap",
    "within_1pp", "within_2pp", "within_5pp", "tubes", "elapsed_seconds",
    "fit_seconds", "acquisition_seconds",
)
FACTORIAL = {
    "acquisition_at_60": {"ordinary_smooth60": 1, "ordinary_legacy60": -1},
    "acquisition_at_240": {"ordinary_smooth240": 1, "ordinary_legacy240": -1},
    "fit_budget_with_legacy": {"ordinary_legacy240": 1, "ordinary_legacy60": -1},
    "fit_budget_with_smooth": {"ordinary_smooth240": 1, "ordinary_smooth60": -1},
    "acquisition_marginal": {"ordinary_smooth60": .5, "ordinary_legacy60": -.5,
                             "ordinary_smooth240": .5, "ordinary_legacy240": -.5},
    "fit_budget_marginal": {"ordinary_legacy240": .5, "ordinary_legacy60": -.5,
                            "ordinary_smooth240": .5, "ordinary_smooth60": -.5},
    "interaction": {"ordinary_smooth240": 1, "ordinary_smooth60": -1,
                    "ordinary_legacy240": -1, "ordinary_legacy60": 1},
    "role_combined_change": {"rolemix_smooth240": 1, "rolemix_legacy60": -1},
    "role_transfer_interaction": {"rolemix_smooth240": 1, "rolemix_legacy60": -1,
                                  "ordinary_smooth240": -1, "ordinary_legacy60": 1},
}
EFFECT_LABELS = {
    "acquisition_at_60": "只改采集：60步",
    "acquisition_at_240": "只改采集：240步",
    "fit_budget_with_legacy": "只加拟合步数：原采集",
    "fit_budget_with_smooth": "只加拟合步数：平滑采集",
    "acquisition_marginal": "采集改动的平均主效应",
    "fit_budget_marginal": "拟合预算的平均主效应",
    "interaction": "采集×拟合的交互效应",
    "role_combined_change": "Role Mix中两项合并改动",
    "role_transfer_interaction": "Role Mix改动效应−普通GP改动效应",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def md_table(frame):
    """Small Markdown table without optional tabulate dependency."""
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    columns=list(frame.columns)
    lines=["| "+" | ".join(map(cell,columns))+" |", "| "+" | ".join(["---"]*len(columns))+" |"]
    lines += ["| "+" | ".join(cell(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None)]
    return "\n".join(lines)


def mean_ci(values):
    """Pointwise t approximation across world means; repetitions are not n."""
    from scipy.stats import t
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n_worlds=0, mean=None, lo=None, hi=None)
    mean = float(x.mean())
    if len(x) < 2:
        return dict(n_worlds=1, mean=mean, lo=None, hi=None)
    radius = float(t.ppf(.975, len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)))
    return dict(n_worlds=len(x), mean=mean, lo=mean-radius, hi=mean+radius)


def load_campaign(root):
    root = Path(root)
    plan = read_json(root/"frozen_plan.json")
    rows, statuses, records, worlds, planned_ids = [], [], {}, {}, set()
    pairing = {}
    for item in plan["runs"]:
        run_id, spec = item["run_id"], item["spec"]
        if run_id in planned_ids:
            raise ValueError(f"Duplicate frozen run ID: {run_id}")
        planned_ids.add(run_id)
        variant = spec["variant"]
        path = root/"runs"/f"{run_id}.json"
        status = dict(run_id=run_id, world_id=item["world_id"], seed=spec["seed"],
                      variant=variant, state="missing", raw_state="missing", outer_state=None,
                      error="", source=str(path.relative_to(root)))
        if path.exists():
            try:
                raw = path.read_bytes()
                record = json.loads(raw)
                status["state"] = status["raw_state"] = record.get("status", "unknown")
                status["error"] = record.get("error") or ""
                outcome_path = root/"outcomes"/f"{run_id}.json"
                if outcome_path.exists():
                    outcome=read_json(outcome_path)
                    if outcome.get("run_id") != run_id or outcome.get("manifest_sha256") != plan.get("manifest_sha256"):
                        raise ValueError("Outer outcome identity differs from frozen plan")
                    status["outer_state"]=outcome.get("status")
                    status["state"]=outcome.get("status",status["state"])
                    status["error"]=outcome.get("error") or status["error"]
                if status["state"] == "completed":
                    if record.get("status") != "completed":
                        raise ValueError("Outer completed outcome lacks completed raw record")
                    proof=read_json(path.with_name(path.stem+".terminal.json"))
                    if (proof.get("record_sha256") != hashlib.sha256(raw).hexdigest()
                        or proof.get("record_bytes") != len(raw)
                        or proof.get("run_id") != run_id
                        or proof.get("manifest_sha256") != plan.get("manifest_sha256")
                        or proof.get("status") != "completed"
                        or proof.get("rounds_completed") != len(record.get("metrics",[]))):
                        raise ValueError("Completed record terminal proof mismatch")
                    config = record.get("config", {})
                    for key, value in spec.items():
                        if config.get(key) != value:
                            raise ValueError(f"Frozen configuration mismatch: {key}")
                    if record.get("world_id") != item["world_id"]:
                        raise ValueError("Frozen world ID mismatch")
                    if plan.get("manifest_sha256") and record.get("manifest_sha256") != plan["manifest_sha256"]:
                        raise ValueError("Frozen manifest mismatch")
                    world_id = item["world_id"]
                    if world_id in plan.get("worlds_sha256", {}):
                        if world_id not in worlds:
                            raw = (root/"worlds"/f"{world_id}.json").read_bytes()
                            if hashlib.sha256(raw).hexdigest() != plan["worlds_sha256"][world_id]:
                                raise ValueError("Frozen world checksum mismatch")
                            worlds[world_id] = json.loads(raw)
                        w = worlds[world_id]
                        if record["conditions"] != w["conditions"] or not np.array_equal(record["truth"], w["truth"]):
                            raise ValueError("Record world contents differ from frozen world")
                    key = (world_id, int(spec["seed"]))
                    shared = (record.get("initial_indices"), record.get("observation_table_sha256"))
                    if key in pairing and pairing[key] != shared:
                        raise ValueError("Paired variants do not share initial indices and noisy observation table hash")
                    pairing[key] = shared
                    rr = _completed_rows(record, item)
                    proposals = {e["round"]: e for e in record["events"] if e.get("kind") == "propose"}
                    for row in rr:
                        row["variant"] = variant
                        row["world_seed"] = record.get("world_seed")
                        row["source"] = status["source"]
                        diag = proposals.get(row["round"], {}).get("diagnostics", {}).get("acquisition", {})
                        steps = diag.get("steps", [])
                        # On the smooth path, these raw zeros diagnose unsmoothed
                        # improvement; they do NOT imply equal smooth scores.
                        raw_counts = [s.get("raw_hard_mc_zero_count", s.get("all_mc_zero_count")) for s in steps]
                        raw_available = bool(steps) and all(v is not None for v in raw_counts)
                        raw_zero_steps = sum(v == s.get("eligible_candidates") for v, s in zip(raw_counts, steps)) if raw_available else None
                        total_scored = sum(s.get("eligible_candidates", 0) for s in steps)
                        ties = [s.get("max_score_ties") for s in steps]
                        exact_ties = [s.get("exact_max_score_ties") for s in steps]
                        row.update(
                            selection_steps=len(steps),
                            raw_zero_candidate_count=sum(raw_counts) if raw_available else None,
                            scored_candidates=total_scored if steps else None,
                            raw_zero_fraction=sum(raw_counts)/total_scored if raw_available and total_scored else None,
                            raw_all_zero_steps=raw_zero_steps,
                            raw_zero_steps_goal_unmet=raw_zero_steps if raw_zero_steps is not None and row["pre_round_hvr"] is not None and row["pre_round_hvr"]>1e-12 else (0 if raw_zero_steps is not None else None),
                            tied_selection_steps=sum(v>1 for v in ties) if ties and all(v is not None for v in ties) else None,
                            all_scores_tied_steps=sum(v == s.get("eligible_candidates") for v,s in zip(ties, steps)) if ties and all(v is not None for v in ties) else None,
                            max_score_ties=max(ties) if ties and all(v is not None for v in ties) else None,
                            exact_tied_selection_steps=sum(v>1 for v in exact_ties) if exact_ties and all(v is not None for v in exact_ties) else None,
                            exact_all_scores_tied_steps=sum(v == s.get("eligible_candidates") for v,s in zip(exact_ties, steps)) if exact_ties and all(v is not None for v in exact_ties) else None,
                            tau_pp=diag.get("tau_pp", config.get("tau_pp")),
                        )
                    rows.extend(rr)
                    records[run_id] = record
            except Exception as exc:
                status.update(state="invalid_record", error=f"{type(exc).__name__}: {exc}")
        elif (root/"outcomes"/f"{run_id}.json").exists():
            try:
                outcome=read_json(root/"outcomes"/f"{run_id}.json")
                if outcome.get("run_id") != run_id or outcome.get("manifest_sha256") != plan.get("manifest_sha256"):
                    raise ValueError("Outer outcome identity differs from frozen plan")
                status.update(state=outcome.get("status","missing"),outer_state=outcome.get("status"),
                              error=outcome.get("error") or "No raw record was produced")
                if status["state"] == "completed":
                    raise ValueError("Outer completed outcome has no raw record")
            except Exception as exc:
                status.update(state="invalid_record",error=f"{type(exc).__name__}: {exc}")
        statuses.append(status)
    extras = sorted(p.name for p in (root/"runs").glob("*.json") if not p.name.endswith(".terminal.json") and p.stem not in planned_ids)
    return plan, pd.DataFrame(rows), pd.DataFrame(statuses), records, extras


def common_panel(plan, rows):
    """Keep a world only if every planned seed has all planned variants.

    This never silently compares algorithms on different successful subsets.
    Failure counts remain visible. A partial panel is explicitly incomplete.
    """
    items = plan["runs"]
    variants = list(dict.fromkeys(i["spec"]["variant"] for i in items))
    horizons = {int(i["spec"]["rounds"]) for i in items}
    if len(horizons) != 1:
        raise ValueError("This report requires a single frozen horizon")
    horizon = horizons.pop()
    worlds = sorted({i["world_id"] for i in items})
    lookup = {}
    for item in items:
        key = (item["world_id"], int(item["spec"]["seed"]), item["spec"]["variant"])
        if key in lookup:
            raise ValueError(f"Duplicate comparison key: {key}")
        lookup[key] = item["run_id"]
    completed = set(rows.loc[rows["round"] == horizon, "run_id"]) if not rows.empty else set()
    seeds_by_world, included_worlds, missing = {}, [], []
    for world in worlds:
        seed_sets = [{s for w,s,v in lookup if w==world and v==variant} for variant in variants]
        if not seed_sets or any(not x for x in seed_sets) or any(x != seed_sets[0] for x in seed_sets):
            raise ValueError(f"Variants lack identical planned seed sets in {world}")
        seeds_by_world[world] = sorted(seed_sets[0])
        incomplete = [lookup[(world,s,v)] for s in seeds_by_world[world] for v in variants
                      if lookup[(world,s,v)] not in completed]
        if incomplete:
            missing.append(dict(world_id=world, missing_or_invalid_runs=incomplete))
        else:
            included_worlds.append(world)
    ids = {lookup[(w,s,v)] for w in included_worlds for s in seeds_by_world[w] for v in variants}
    subset = rows[rows.run_id.isin(ids)].copy() if ids else pd.DataFrame()
    return dict(variants=variants, horizon=horizon, planned_worlds=worlds,
                included_worlds=included_worlds, seeds_by_world=seeds_by_world,
                included_runs=len(ids), planned_runs=len(items), missing=missing,
                complete=len(included_worlds)==len(worlds), rows=subset)


def summarize(panel):
    """Average repetitions inside a world; worlds determine inference n."""
    frame = panel["rows"]
    if frame.empty:
        return tuple(pd.DataFrame() for _ in range(5))
    world_means = frame.groupby(["world_id","family","variant","round"], as_index=False)[list(METRICS)].mean()
    aggregates = []
    for (variant, round_n), part in world_means.groupby(["variant","round"]):
        for metric in METRICS:
            aggregates.append(dict(variant=variant, round=round_n, metric=metric, **mean_ci(part[metric])))
    differences, effects, seed_spread = [], [], []
    for round_n in sorted(world_means["round"].unique()):
        final = world_means[world_means["round"] == round_n]
        for metric in ("hvr", "yield_gap", "identified_yield_gap", "best_yield", "elapsed_seconds"):
            pivot = final.pivot(index="world_id", columns="variant", values=metric)
            for variant in panel["variants"]:
                if variant == BASELINE or variant not in pivot or BASELINE not in pivot:
                    continue
                delta = pivot[variant]-pivot[BASELINE]
                differences.append(dict(variant=variant, baseline=BASELINE, round=round_n,
                                        metric=metric, primary=variant==PRIMARY and metric=="hvr" and round_n==panel["horizon"],
                                        **mean_ci(delta)))
            for effect, weights in FACTORIAL.items():
                if all(v in pivot for v in weights):
                    delta = sum(pivot[v]*w for v,w in weights.items())
                    effects.append(dict(effect=effect, round=round_n, metric=metric,
                                        weights=json.dumps(weights,sort_keys=True), **mean_ci(delta)))
    # Within-world seed spread is reported separately and is not the t-CI n.
    for (world,variant,round_n), part in frame.groupby(["world_id","variant","round"]):
        for metric in ("hvr", "yield_gap", "identified_yield_gap"):
            x=part[metric].dropna()
            seed_spread.append(dict(world_id=world,variant=variant,round=round_n,metric=metric,
                                    n_seeds=len(x),mean=x.mean(),sd=x.std(ddof=1) if len(x)>1 else None,
                                    min=x.min(),max=x.max()))
    return world_means, pd.DataFrame(aggregates), pd.DataFrame(differences), pd.DataFrame(effects), pd.DataFrame(seed_spread)


def curves(aggregate, panel, metric, title, ylabel):
    import plotly.graph_objects as go
    fig=go.Figure()
    for i,variant in enumerate(panel["variants"]):
        part=aggregate[(aggregate.variant==variant)&(aggregate.metric==metric)].sort_values("round")
        if part.empty:
            continue
        color=COLORS[i%len(COLORS)]
        if part.lo.notna().all():
            fig.add_scatter(x=list(part["round"])+list(part["round"])[::-1],
                            y=list(part.hi)+list(part.lo)[::-1],fill="toself",fillcolor=color,
                            opacity=.1,line=dict(width=0),showlegend=False,hoverinfo="skip")
        fig.add_scatter(x=part["round"],y=part["mean"],mode="lines+markers",name=LABELS.get(variant,variant),
                        line=dict(color=color),customdata=part.n_worlds,
                        hovertemplate="第%{x}轮：%{y:.5f}<br>独立世界数%{customdata}<extra>%{fullData.name}</extra>")
    if metric=="hvr":
        fig.add_hline(y=0,line_dash="dash",line_color="#243b50",annotation_text="完整池Goal")
    elif metric=="best_yield":
        goal=panel["rows"].groupby("world_id").goal_yield.first().mean()
        for gap in (0,1,2,5):
            fig.add_scatter(x=[1,panel["horizon"]],y=[goal-gap]*2,mode="lines",
                            name="平均Goal" if not gap else f"平均Goal−{gap}个百分点",
                            line=dict(dash="dash" if not gap else "dot",width=1,color="#243b50"))
    _layout(fig,title,y=ylabel)
    fig.update_layout(height=540,margin=dict(b=150),legend=dict(y=-.25,orientation="h"))
    return fig


def effect_figure(frame, title, labels, field):
    import plotly.graph_objects as go
    fig=go.Figure(go.Scatter(x=frame["mean"],y=[labels.get(v,v) for v in frame[field]],mode="markers",
                             error_x=dict(type="data",array=frame.hi-frame["mean"],arrayminus=frame["mean"]-frame.lo),
                             marker=dict(size=10,color="#238478"),customdata=frame.n_worlds,
                             hovertemplate="Δ=%{x:.6f}<br>世界数%{customdata}<extra>%{y}</extra>"))
    fig.add_vline(x=0,line_dash="dash",line_color="#c76e42")
    _layout(fig,title,x="归一化HV遗憾差：负值表示该对比降低遗憾",y="")
    fig.update_layout(height=max(390,50*len(frame)),margin=dict(l=280))
    return fig


def diagnostics(frame):
    import plotly.graph_objects as go
    text=["<h2 id='diagnostics'>计算、拟合与选点诊断</h2>",
          "<p>仅统计共同完整面板中的第2—4轮。60步与240步均从头拟合，保存预算内负边际对数似然最小的状态。最优步骤碰到预算上限，或最后10步损失仍下降，都不能据此宣称已经充分收敛。</p>"]
    d=frame[frame["round"]>1]
    if d.empty:
        return text,pd.DataFrame()
    table=d.groupby("variant").agg(adaptive_rounds=("round","count"),fit_seconds=("fit_seconds","mean"),
                acquisition_seconds=("acquisition_seconds","mean"),best_at_budget_fraction=("fit_best_at_budget","mean"),
                mean_best_step=("fit_best_step","mean"),median_last10_nll_improvement=("last10_nll_improvement","median"),
                raw_zero_count=("raw_zero_candidate_count",lambda x:x.sum(min_count=1)),
                scored_candidates=("scored_candidates",lambda x:x.sum(min_count=1)),
                raw_all_zero_steps=("raw_all_zero_steps",lambda x:x.sum(min_count=1)),
                raw_zero_steps_goal_unmet=("raw_zero_steps_goal_unmet",lambda x:x.sum(min_count=1)),
                tied_selection_steps=("tied_selection_steps",lambda x:x.sum(min_count=1)),
                all_scores_tied_steps=("all_scores_tied_steps",lambda x:x.sum(min_count=1)),
                exact_tied_selection_steps=("exact_tied_selection_steps",lambda x:x.sum(min_count=1)),
                exact_all_scores_tied_steps=("exact_all_scores_tied_steps",lambda x:x.sum(min_count=1)),
                selection_steps=("selection_steps","sum")).reset_index()
    table["raw_zero_fraction"]=table.raw_zero_count/table.scored_candidates.replace(0,np.nan)
    text += ["<p><strong>原始MC改进全零 ≠ 平滑采集分数全相等。</strong>raw_zero只判断未平滑的真实正增益；平滑采集仍可能区分候选。tied_selection_steps表示最佳分数存在并列，all_scores_tied_steps才表示该步所有候选都并列。最大值并列采用1e−12绝对容差记录；真正选点用稳定顺序的argmax。qLogNEI无对应raw_zero计数，留空。</p>",table.round(5).to_html(index=False,classes="table")]
    fig=go.Figure()
    for col,name in [("fit_seconds","拟合"),("acquisition_seconds","采集")]:
        fig.add_bar(x=[LABELS.get(v,v) for v in table.variant],y=table[col],name=name)
    fig.update_layout(barmode="stack")
    text += [_div(_layout(fig,"每个自适应轮次平均计算耗时",x="配置",y="秒"),"runtime")]
    z=d.dropna(subset=["raw_zero_fraction","pre_round_hvr"])
    if len(z):
        fig=go.Figure()
        for i,(variant,part) in enumerate(z.groupby("variant")):
            fig.add_scatter(x=part.pre_round_hvr,y=part.raw_zero_fraction,mode="markers",name=LABELS.get(variant,variant),
                            marker=dict(opacity=.65,color=COLORS[i%len(COLORS)]),
                            customdata=np.column_stack([part.world_id,part.seed,part["round"],part.tied_selection_steps]),
                            hovertemplate="%{customdata[0]} / seed%{customdata[1]}<br>第%{customdata[2]}轮<br>轮前HVR=%{x:.5f}<br>原始全零比例=%{y:.3f}<br>最大值并列步数=%{customdata[3]}<extra>%{fullData.name}</extra>")
        _layout(fig,"原始增益全零发生在什么阶段？",x="该轮开始前HVR",y="候选原始MC增益全零比例")
        fig.update_layout(height=510,margin=dict(b=130),legend=dict(y=-.25))
        text += [_div(fig,"zero-context")]
    return text,table


def replay(records):
    import plotly.graph_objects as go
    keys=sorted(k for k,r in records.items() if r.get("config",{}).get("variant")==PRIMARY)
    if not keys:
        return []
    key=keys[0]
    record=records[key]
    events=[e for e in record["events"] if e.get("kind")=="reveal"]
    indices=events[-1]["observed_indices"]
    obs=np.asarray(record["observations_table"],float)
    truth=np.asarray(record["truth"],float)
    conditions=record["conditions"]
    def masked(event):
        seen=set(event["observed_indices"])
        return [obs[i].tolist() if i in seen else [None]*5 for i in indices]
    hover=["<br>".join(f"{html.escape(str(k))}: {html.escape(str(v))}" for k,v in conditions[i].items()) for i in indices]
    fig=go.Figure(go.Heatmap(z=masked(events[0]),x=[40,60,80,100,120],
                y=[conditions[i]["recipe_id"] for i in indices],zmin=0,zmax=100,colorscale="Viridis",
                customdata=[[h]*5 for h in hover],hovertemplate="%{customdata}<br>%{x}min：观测%{z:.2f}%<extra></extra>"))
    fig.frames=[go.Frame(name=str(e["round"]),data=[go.Heatmap(z=masked(e))]) for e in events]
    fig.update_layout(sliders=[dict(active=0,currentvalue=dict(prefix="揭晓至第"),steps=[dict(label=str(e["round"]),method="animate",args=[[str(e["round"])],dict(mode="immediate",frame=dict(duration=0,redraw=True),transition=dict(duration=0))]) for e in events])])
    _layout(fig,"模型真正看到什么？拖动轮次逐批揭晓",x="时间 / min",y="实际所选条件")
    fig.update_layout(height=max(500,min(1200,24*len(indices))))
    text=["<h2 id='replay'>逐轮回放与完整实验条件</h2>",f"<p>按ID固定取主候选首条完整轨迹：{html.escape(key)}。没有挑选最好的一次。热图只有已经揭晓的带噪声结果；尚未完成的管留白。最终被选中的行预先排列，便于回放，不代表初始化时已经知道结果。</p>",_div(fig,"masked-replay")]
    table=pd.DataFrame([dict(round=e["round"],**conditions[i]) for e in events for i in e["indices"]])
    text += ["<details><summary>展开每管的完整反应条件</summary>",table.to_html(index=False,classes="table",escape=True),"</details>"]
    fig=go.Figure()
    fig.add_scatter(x=[40,60,80,100,120],y=truth.max(0),name="完整池逐时间Goal",line=dict(dash="dash",color="#243b50"))
    for i,event in enumerate(events):
        fig.add_scatter(x=[40,60,80,100,120],y=truth[event["observed_indices"]].max(0),name=f"第{event['round']}轮",line=dict(color=COLORS[i]))
    text += ["<p>下面是评估者的潜在真值视图。不同时间的最高产率可能属于不同配方，因此这是已发现条件集的包络，不是一管的动力学曲线。</p>",_div(_layout(fig,"逐时间Goal与已发现包络",x="时间 / min",y="潜在产率 / %"),"time-goal")]
    return text


def build_report(root, output):
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    plan,rows,statuses,records,extras=load_campaign(root)
    development=plan.get("split") == "development"
    panel=common_panel(plan,rows)
    worlds,aggregates,diffs,effects,spread=summarize(panel)
    for name,frame in [("run_status",statuses),("round_metrics",rows),("world_means",worlds),("aggregate_curves",aggregates),
                       ("paired_differences",diffs),("factorial_effects",effects),("within_world_seed_spread",spread)]:
        frame.to_csv(output/f"{name}.csv",index=False)
    coverage={k:v for k,v in panel.items() if k!="rows"}
    (output/"comparison_coverage.json").write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding="utf-8")
    counts=statuses.state.value_counts().to_dict()
    completed=int(counts.get("completed",0))
    headline=f"v8{'开发资源探针（不作正式排名）' if development else '留出世界预benchmark'}：完成{completed}/{len(statuses)}条，完整共同面板{len(panel['included_worlds'])}/{len(panel['planned_worlds'])}个世界"
    uncertainty=("每个世界先对配对重复求平均，再在独立世界均值之间计算点态95% t区间；完整设计为8个世界，每个世界3个重复，统计n是8而不是24。"
                 "四类曲线各有两个新世界，家族是固定、等额选取的，t区间只是该分层合成设计下的近似，不是对任意化学反应的泛化保证。"
                 "各世界的seed波动另列在within_world_seed_spread.csv，不与世界差异混为一谈。")
    chunks=["<p class='alert'>合成数据 · 当前输入不含DFT · 不是Nature实测时间序列 · 不是实验产率预测保证</p>",
            f"<h1>{html.escape(headline)}</h1>","<p>普通GP的2×2比较将采集平滑和拟合步数分开；Role Mix只检验合并改动能否迁移。120min qLogNEI优化的是另一目标，单独解释。</p>",
            f"<p>{uncertainty}</p>","<nav><a href='#results'>整体结果</a> · <a href='#factorial'>2×2改动分解</a> · <a href='#worlds'>各世界表现</a> · <a href='#diagnostics'>数值诊断</a> · <a href='#replay'>逐轮回放</a> · <a href='#provenance'>状态与来源</a></nav>"]
    md=["# v8预benchmark结果", "", headline, "", "**合成时间曲线；不含DFT；不得等同真实电化学性能。**", "", uncertainty,"",
        "主对比预先固定为ordinary_smooth240 − ordinary_legacy60在第4轮的HVR差。其余对比为探索性、未经多重比较校正。",""]
    if development:
        chunks += ["<p class='alert'>这是开发资源探针，只有运行时间与正确性用途，不用于调参、模型选择或正式性能结论。所有图表与区间仅为描述性诊断；正式结论必须单独读取heldout目录。</p>"]
        md += ["**本目录是开发资源探针，不是正式留出结果；禁止据此选模型或宣称提升。**", ""]
    if not panel["complete"]:
        chunks += ["<p class='alert'>矩阵尚不完整。图表仅使用所有变体、所有计划seed均完成的世界；失败没有记零，也没有挑选各模型各自成功的子集。共同面板可能有选择偏差，不能称作完整正式结论。</p>"]
    if not worlds.empty:
        finaldiff=diffs[(diffs["round"]==panel["horizon"])&(diffs.metric=="hvr")]
        primary=finaldiff[finaldiff.variant==PRIMARY]
        primary.to_csv(output/"primary_contrast.csv",index=False)
        chunks += ["<h2 id='results'>整体结果：同一初始批、同一含噪声表、同一剩余候选池</h2>",
                   "<p>第1轮为共同初始12管，每种电极3管；第2—4轮每轮10管，结束共42管、210个观测点。初始化之后没有强制电极均分，也不分A/B/C子池。</p>"]
        if len(primary)==1:
            r=primary.iloc[0]
            interval="不可估计" if pd.isna(r.lo) else f"[{r.lo:.6f}, {r.hi:.6f}]"
            statement=f"预先指定的主对比：平滑采集+240步 − 原采集+60步，ΔHVR={r['mean']:.6f}，95%区间{interval}，n={int(r.n_worlds)}个世界；负值有利于新配置。"
            chunks += ["<p class='alert'>"+statement+"</p>"]
            md += [statement,"", "跨零表示这批世界尚不能确定平均差异方向。主对比同时改变两项，归因需要查看下面的2×2拆分。",""]
        chunks += ["<div class='grid'>",_div(curves(aggregates,panel,"hvr","产率–时间HVR：越低越好","归一化HV遗憾"),"hvr"),
                   _div(curves(aggregates,panel,"best_yield","最高产率与完整池Goal","潜在产率 / %"),"yield"),"</div>",
                   "<p>最高产率曲线不计时间偏好；HVR同时考虑更早获得高产率。平均Goal减1/2/5个百分点只作图示，达标率仍先按每个世界自己的Goal计算。阴影和误差棒是近似点态区间。</p>",
                   _div(effect_figure(finaldiff,"最终配对差值：各配置−普通GP原采集60步",LABELS,"variant"),"paired-effects")]
        final=worlds[worlds["round"]==panel["horizon"]]
        summary=final.groupby("variant")[["hvr","yield_gap","identified_yield_gap","within_1pp","within_2pp","within_5pp","elapsed_seconds"]].mean()
        summary.to_csv(output/"final_summary.csv")
        chunks += ["<p>identified_yield_gap按观测最高点选优，再用潜在真值评价：发现过好条件不等于从噪声中正确识别了它。阈值均为绝对百分点。</p>",summary.round(5).to_html(classes="table")]
        md += ["## 最终共同面板均值", "", md_table(summary.round(6).reset_index()), "", "## 配对HVR差值", "", md_table(finaldiff[["variant","mean","lo","hi","n_worlds"]]), ""]
        chunks += ["<h2 id='factorial'>把采集改动与训练预算分开看</h2>",
                   "<p>先看同一拟合预算下改采集，再看同一采集下增加拟合步数。交互项等于‘240步时平滑效应−60步时平滑效应’，负值表示两者合用的HVR下降更大；它不是单独某个模型的绝对成绩。</p>"]
        f=effects[(effects["round"]==panel["horizon"])&(effects.metric=="hvr")]
        chunks += [_div(effect_figure(f,"普通GP的2×2分解与Role Mix迁移（探索性）",EFFECT_LABELS,"effect"),"factorial-effects")]
        matrix=np.array([[float(final[final.variant==v].hvr.mean()) for v in pair] for pair in [("ordinary_legacy60","ordinary_smooth60"),("ordinary_legacy240","ordinary_smooth240")]])
        fig=go.Figure(go.Heatmap(z=matrix,x=["原采集","平滑采集"],y=["60步","240步"],text=np.round(matrix,5),texttemplate="%{text}",colorscale="YlGnBu",colorbar_title="HVR"))
        chunks += [_div(_layout(fig,"2×2最终平均HVR",x="采集",y="GP拟合预算"),"factorial-matrix"),
                   "<p>Role Mix只比较原60步与平滑240步，不能单独识别其采集效应、预算效应或两者交互。endpoint qLogNEI以120分钟产率为采集目标；即使HVR较差，也不能据此认定qLogNEI普遍更差。</p>"]
        md += ["## 2×2与迁移对比（探索性）", "", md_table(f[["effect","mean","lo","hi","n_worlds"]]),""]
        chunks += ["<h2 id='worlds'>平均提升来自哪些世界？</h2>"]
        for field,title in [("world_id","8个新世界分别看"),("family","四种固定曲线家族")]:
            heat=final.pivot_table(index=field,columns="variant",values="hvr",aggfunc="mean").reindex(columns=panel["variants"])
            fig=go.Figure(go.Heatmap(z=heat.to_numpy(),x=[LABELS.get(v,v) for v in heat.columns],y=heat.index,
                        text=np.round(heat.to_numpy(),4),texttemplate="%{text}",colorscale="YlGnBu",colorbar_title="HVR"))
            _layout(fig,title,x="配置",y="")
            fig.update_layout(height=max(420,45*len(heat)),margin=dict(l=230,b=160))
            chunks += [_div(fig,"heat-"+field)]
        dtext,dtable=diagnostics(panel["rows"])
        dtable.to_csv(output/"diagnostics.csv",index=False)
        chunks += dtext
        panel_records={k:r for k,r in records.items() if k in set(panel["rows"].run_id)}
        chunks += replay(panel_records)
    else:
        pd.DataFrame(columns=["variant","baseline","round","metric","mean","lo","hi","n_worlds"]).to_csv(output/"primary_contrast.csv",index=False)
        chunks += ["<p class='alert'>没有完整的共同世界面板，不生成性能排序。</p>"]
    problems=statuses[statuses.state!="completed"]
    chunks += ["<h2 id='provenance'>运行状态、失败与可复核来源</h2>",f"<p>状态计数：{html.escape(json.dumps(counts,ensure_ascii=False))}；计划外文件不纳入：{html.escape(str(extras))}。</p>",
               problems.to_html(index=False,classes="table",escape=True) if len(problems) else "<p>所有计划记录正常完成；此报告未补跑或替换任何运行。</p>",
               "<p>本页直接读取冻结计划与原始逐轮JSON，离线显示，不调用模型或产生新数据。世界、配置、源码摘要、原始状态和逐轮表均随包保存。科学评估未使用开发阶段时间探针。</p>"]
    md += ["## 可复核文件", "", "- run_status.csv：全部计划运行，包括失败和缺失。", "- world_means.csv：先在每个世界内对重复平均。", "- paired_differences.csv：跨世界配对差的t近似区间。", "- factorial_effects.csv：2×2对比权重及结果。", "- within_world_seed_spread.csv：世界内部的seed波动，独立展示。", "- comparison_coverage.json：共同面板及被排除世界。", "", f"状态：{counts}；共同完整世界{len(panel['included_worlds'])}/{len(panel['planned_worlds'])}。", ""]
    (output/"README.md").write_text("\n".join(md),encoding="utf-8")
    style="body{max-width:1450px;margin:30px auto;padding:0 22px;font:16px/1.6 Arial,'Microsoft YaHei',sans-serif;color:#243b50;background:#fafcfb}h1,h2{color:#238478}h2{margin-top:42px;scroll-margin-top:20px}.alert{background:#fff0d3;padding:12px 18px;border-left:5px solid #c76e42}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}th,td{border:1px solid #d5dedb;padding:6px 10px;text-align:left}th{background:#e9f2ef}p{max-width:1150px}nav{background:#e9f2ef;padding:12px 16px}nav a{color:#17675d}summary{cursor:pointer;color:#17675d}@media(max-width:950px){.grid{grid-template-columns:1fr}}"
    document="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>v8合成时间曲线预benchmark</title><style>"+style+"</style><script>"+get_plotlyjs()+"</script></head><body>"+"\n".join(chunks)+"</body></html>"
    (output/"report.html").write_text(document,encoding="utf-8")
    return dict(planned=len(statuses),completed=completed,status_counts=counts,
                planned_worlds=len(panel["planned_worlds"]),paired_worlds=len(panel["included_worlds"]),
                complete_panel=panel["complete"],report=str(output/"report.html"))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args(argv)
    print(json.dumps(build_report(a.root,a.output),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
