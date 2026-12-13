"""Build a strictly descriptive, offline report from frozen synthetic runs.

This module never fits a model or generates observations. Only completed runs
enter a comparison, and comparisons use the intersection of paired seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd


GROUPS = {
    "models": ("模型比较", "model", "ordinary", 4),
    "ablation": ("组分核消融", "model", "role_mix", 4),
    "policy": ("采集策略", "policy", "curve_nehvi", 4),
    "initialization": ("初始化", "initialization", "coverage_maximin", 4),
    "throughput": ("通量与周数", "batch_size", "10", 7),
    "device": ("设备约束", "domain", "free", 4),
}
COLORS = ["#238478", "#c76e42", "#526db0", "#aa5790", "#87923e", "#60517c", "#8c8c8c"]
SYNTHETIC = "合成时间曲线预benchmark · 非真实化学实验 · 非旧v7结果恢复"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean_ci(values):
    """Two-sided Student t95 interval across independent repetition seeds."""
    from scipy.stats import t
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, mean=None, lo=None, hi=None)
    mean = float(x.mean())
    if len(x) < 2:
        return dict(n=1, mean=mean, lo=None, hi=None)
    radius = float(t.ppf(.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return dict(n=len(x), mean=mean, lo=mean-radius, hi=mean+radius)


def _completed_rows(record, item):
    """Recompute scientific outcomes from revealed latent truth, never maxima
    of noisy observations. Stored timings are descriptive runner evidence.
    """
    from curve_opt.metrics import curve_metrics
    truth = np.asarray(record["truth"], float)
    obs = np.asarray(record["observations_table"], float)
    if truth.shape != obs.shape or truth.ndim != 2 or truth.shape[1] != 5:
        raise ValueError("invalid latent/noisy trajectory table shape")
    if not np.isfinite(truth).all() or not np.isfinite(obs).all():
        raise ValueError("nonfinite reference table")
    spec = item["spec"]
    stored = {int(m["round"]): m for m in record.get("metrics", [])}
    proposals = {int(e["round"]): e for e in record.get("events", []) if e.get("kind") == "propose"}
    rows, seen, previous = [], set(), []
    for event in record.get("events", []):
        if event.get("kind") != "reveal":
            continue
        round_n = int(event["round"])
        indices = [int(i) for i in event["observed_indices"]]
        if round_n in seen or len(indices) != len(set(indices)):
            raise ValueError("duplicate round or repeated selected tube")
        if any(i < 0 or i >= len(truth) for i in indices):
            raise ValueError("selected index outside reference pool")
        additions = [int(i) for i in event["indices"]]
        if indices != previous + additions:
            raise ValueError("revealed cumulative indices do not follow the recorded proposal order")
        previous = indices
        seen.add(round_n)
        metric = curve_metrics(truth[indices], truth)
        old = stored.get(round_n, {})
        # No optimistic fill-in of missing metrics from a partially run record.
        row = dict(run_id=item["run_id"], world_id=item["world_id"],
                   family=record.get("family", item["world_id"]), seed=int(spec["seed"]),
                   round=round_n, model=spec["model"], policy=spec["policy"],
                   initialization=spec["initialization"], batch_size=spec["batch_size"],
                   domain=spec["domain"], tubes=len(indices), observations=len(indices)*5,
                   hvr=metric["hvr"], best_yield=metric["best_yield"],
                   goal_yield=metric["goal_best_yield"], yield_gap=metric["yield_gap"],
                   observed_best_yield=float(obs[indices].max()),
                   within_1pp=float(metric["yield_gap"] <= 1),
                   within_2pp=float(metric["yield_gap"] <= 2),
                   within_5pp=float(metric["yield_gap"] <= 5))
        local_row, time_index = np.unravel_index(int(obs[indices].argmax()), obs[indices].shape)
        identified = float(truth[indices[local_row], time_index])
        row["observed_argmax_latent_yield"] = identified
        row["identified_yield_gap"] = metric["goal_best_yield"] - identified
        for key in ("fit_seconds", "acquisition_seconds", "round_seconds", "elapsed_seconds",
                    "all_mc_zero_fraction", "scored_candidates", "all_mc_zero_count"):
            row[key] = old.get(key)
        diagnostic = proposals.get(round_n, {}).get("diagnostics", {})
        model_diagnostic = diagnostic.get("model", {})
        if not isinstance(model_diagnostic, dict):
            model_diagnostic = {}
        best_step, fit_steps = model_diagnostic.get("best_step"), model_diagnostic.get("fit_steps_requested")
        history = model_diagnostic.get("loss_history", [])
        row.update(fit_best_step=best_step, fit_steps_requested=fit_steps,
                   fit_best_at_budget=float(best_step == fit_steps) if best_step is not None and fit_steps is not None else None,
                   final_nll=history[-1] if history else None,
                   last10_nll_improvement=history[-11]-history[-1] if len(history)>=11 else None)
        acquisition = diagnostic.get("acquisition", {})
        steps = acquisition.get("steps", []) if isinstance(acquisition, dict) else []
        zero_steps = sum(s.get("all_mc_zero_count") == s.get("eligible_candidates") for s in steps) if steps and spec["policy"]=="curve_nehvi" else None
        pre_hvr = rows[-1]["hvr"] if rows else None
        row.update(pre_round_hvr=pre_hvr, all_zero_selection_steps=zero_steps,
                   zero_steps_pre_round_goal_unmet=zero_steps if zero_steps is not None and pre_hvr is not None and pre_hvr>1e-12 else (0 if zero_steps is not None else None),
                   zero_steps_pre_round_goal_met=zero_steps if zero_steps is not None and pre_hvr is not None and pre_hvr<=1e-12 else (0 if zero_steps is not None else None))
        for j, t in enumerate((40, 60, 80, 100, 120)):
            row[f"best_{t}"] = metric["best_by_time"][j]
            row[f"goal_{t}"] = metric["goal_by_time"][j]
        rows.append(row)
    if len(rows) != int(spec["rounds"]):
        raise ValueError(f"completed record has {len(rows)} reveals; expected {spec['rounds']}")
    if sorted(seen) != list(range(1, int(spec["rounds"])+1)):
        raise ValueError("round sequence is incomplete")
    return rows


def load_campaign(root):
    root = Path(root)
    plan = _read(root / "frozen_plan.json")
    rows, statuses, records = [], [], {}
    worlds = {}
    seen = set()
    for item in plan["runs"]:
        run_id = item["run_id"]
        if run_id in seen:
            raise ValueError(f"duplicate run_id in frozen plan: {run_id}")
        seen.add(run_id)
        path = root / "runs" / f"{run_id}.json"
        status = dict(run_id=run_id, world_id=item["world_id"],
                      seed=item["spec"]["seed"], comparisons=",".join(item.get("comparisons", [])),
                      model=item["spec"]["model"], policy=item["spec"]["policy"],
                      state="missing", raw_state="missing", resolution="original_record", source_path=str(path.relative_to(root)), error="")
        if path.exists():
            try:
                record = _read(path)
                status["state"] = record.get("status", "unknown")
                status["raw_state"] = status["state"]
                status["error"] = record.get("error") or ""
                sidecar = root/"recovered_runs"/f"{run_id}.json"
                if sidecar.exists():
                    from .recover_record import validate_recovery_sidecar
                    restored = _read(sidecar)
                    validate_recovery_sidecar(restored, root)
                    if restored.get("status") != "completed_recovered" or restored.get("run_id") != run_id or restored.get("recovery",{}).get("original_run_id") != run_id:
                        raise ValueError("recovery sidecar ID/status is not the expected completed exact-source recovery")
                    record = restored
                    status.update(state="completed_recovered", resolution="validated_exact_serialized_recovery",
                                  source_path=str(sidecar.relative_to(root)), error=record.get("error") or "")
                if status["state"] in ("completed", "completed_recovered"):
                    from .runner import validate_spec
                    config = record.get("config", record.get("spec", {}))
                    scientific_config = {k:v for k,v in config.items() if k not in {"run_id", "comparisons"}}
                    expected_config = {k:v for k,v in validate_spec(item["spec"]).items() if k not in {"run_id", "comparisons"}}
                    if record.get("world_id") != item["world_id"] or scientific_config != expected_config:
                        raise ValueError("run world/config does not match frozen plan")
                    if plan.get("manifest_sha256") and record.get("manifest_sha256") != plan["manifest_sha256"]:
                        raise ValueError("record manifest differs from frozen plan")
                    world_id = item["world_id"]
                    if world_id in plan.get("worlds_sha256", {}):
                        if world_id not in worlds:
                            raw = (root/"worlds"/f"{world_id}.json").read_bytes()
                            if hashlib.sha256(raw).hexdigest() != plan["worlds_sha256"][world_id]:
                                raise ValueError("world file checksum differs from frozen plan")
                            worlds[world_id] = json.loads(raw)
                        world = worlds[world_id]
                        if record.get("conditions") != world["conditions"] or not np.array_equal(record["truth"], world["truth"]):
                            raise ValueError("record conditions/latent truth differ from frozen world")
                    rr = _completed_rows(record, item)
                    for row in rr:
                        row.update(record_resolution=status["resolution"],source_path=status["source_path"])
                    rows.extend(rr)
                    records[run_id] = record
            except Exception as exc:
                status.update(state="invalid_record", error=f"{type(exc).__name__}: {exc}")
        statuses.append(status)
    # Files not named in the plan never silently enter numerical results.
    extras = sorted(p.name for p in (root / "runs").glob("*.json") if p.stem not in seen)
    return plan, pd.DataFrame(rows), pd.DataFrame(statuses), records, extras


def paired_group(plan, rows, group):
    """Return only a complete multi-variant, multi-world matched seed panel.

    Strict matching is deliberate: attrition is listed separately, and an
    algorithm with failures cannot gain by being evaluated on easier worlds.
    """
    title, field, baseline, horizon = GROUPS[group]
    baseline = str(plan.get("comparison_baselines", {}).get(group, baseline))
    horizon = int(plan.get("comparison_rounds", {}).get(group, horizon))
    items = [i for i in plan["runs"] if group in i.get("comparisons", [])]
    if not items:
        return None
    variants = list(dict.fromkeys(str(i["spec"][field]) for i in items))
    worlds = sorted({i["world_id"] for i in items})
    lookup = {}
    for item in items:
        key = (item["world_id"], int(item["spec"]["seed"]), str(item["spec"][field]))
        if key in lookup:
            raise ValueError(f"Confounded/duplicate comparison key {group}: {key}")
        lookup[key] = item["run_id"]
    annotated_seeds = sorted({key[1] for key in lookup})
    # A shared ordinary trajectory may have ten seeds while the expensive
    # policy contrast was explicitly scheduled for three. Those seven extra
    # ordinary seeds are not missing counterpart experiments.
    planned_seed_sets = [{seed for w, seed, v in lookup if w == world and v == variant}
                         for world in worlds for variant in variants]
    expected_seeds = sorted(set.intersection(*planned_seed_sets)) if planned_seed_sets else []
    eligible = []
    if not rows.empty:
        complete_at = set(rows.loc[rows["round"] == horizon, "run_id"])
        for seed in expected_seeds:
            if all(lookup.get((w, seed, v)) in complete_at for w in worlds for v in variants):
                eligible.append(seed)
    ids = {lookup[(w, s, v)] for w in worlds for s in eligible for v in variants}
    subset = rows.loc[rows.run_id.isin(ids) & (rows["round"] <= horizon)].copy() if ids else pd.DataFrame()
    if len(subset):
        subset["variant"] = subset[field].astype(str)
    return dict(group=group, title=title, field=field, baseline=baseline, horizon=horizon,
                variants=variants, worlds=worlds, seeds=eligible, expected_seeds=expected_seeds,
                annotated_seeds=annotated_seeds, paired_target_runs=len(expected_seeds)*len(worlds)*len(variants),
                planned_runs=len(items), included_runs=len(ids), rows=subset,
                complete=bool(expected_seeds) and len(eligible) == len(expected_seeds))


def aggregate_group(info):
    if info["rows"].empty:
        return pd.DataFrame(), pd.DataFrame()
    frame = info["rows"]
    numeric = ["hvr", "best_yield", "goal_yield", "yield_gap", "identified_yield_gap", "observed_argmax_latent_yield", "tubes", "within_1pp", "within_2pp", "within_5pp",
               "fit_seconds", "acquisition_seconds", "elapsed_seconds", "all_mc_zero_fraction",
               *[f"best_{t}" for t in (40,60,80,100,120)], *[f"goal_{t}" for t in (40,60,80,100,120)]]
    # A seed contributes ONE value: mean over fixed landscapes, not four fake
    # independent chemistry replicates. World-specific figures also available.
    pooled = frame.groupby(["variant", "seed", "round"], as_index=False)[numeric].mean()
    aggregate = []
    for world, panel in [("fixed_world_mean", pooled), *list(frame.groupby("world_id"))]:
        for (variant, round_n), selected in panel.groupby(["variant", "round"]):
            for metric in numeric:
                stats = mean_ci(selected[metric].dropna())
                aggregate.append(dict(group=info["group"], world_id=world, variant=variant,
                                      round=round_n, metric=metric, **stats))
    differences = []
    base = info["baseline"]
    for world, panel in [("fixed_world_mean", pooled), *list(frame.groupby("world_id"))]:
        for variant in info["variants"]:
            if variant == base:
                continue
            for round_n in range(1, info["horizon"]+1):
                final = panel.loc[panel["round"] == round_n]
                for metric in ("hvr", "yield_gap", "identified_yield_gap", "best_yield", "tubes", "elapsed_seconds"):
                    pivot = final.pivot(index="seed", columns="variant", values=metric)
                    if variant not in pivot or base not in pivot:
                        continue
                    both = pivot[[variant, base]].dropna()
                    delta = both[variant] - both[base]
                    differences.append(dict(group=info["group"], world_id=world, variant=variant,
                                            baseline=base, round=round_n, metric=metric, **mean_ci(delta)))
    return pd.DataFrame(aggregate), pd.DataFrame(differences)


def _layout(fig, title, x="轮次（第1轮为共同初始12管）", y=""):
    fig.update_layout(template="plotly_white", title=title, height=420,
                      font=dict(family="Arial, Microsoft YaHei, sans-serif", color="#243b50"),
                      margin=dict(t=65,l=70,r=30,b=65), legend=dict(orientation="h",y=-.19),
                      xaxis_title=x,yaxis_title=y)
    return fig


def _curve(aggregate, metric, info, *, title, y):
    import plotly.graph_objects as go
    fig = go.Figure()
    selected = aggregate[(aggregate.world_id == "fixed_world_mean") & (aggregate.metric == metric)]
    for i, variant in enumerate(info["variants"]):
        d = selected[selected.variant == variant].sort_values("round")
        color = COLORS[i % len(COLORS)]
        if d.empty:
            continue
        if d.lo.notna().all():
            fig.add_trace(go.Scatter(x=list(d["round"])+list(d["round"])[::-1],
                                    y=list(d.hi)+list(d.lo)[::-1], fill="toself", fillcolor=color,
                                    opacity=.12, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d["round"], y=d["mean"], mode="lines+markers", name=variant,
                                line=dict(color=color), customdata=d["n"],
                                hovertemplate="第%{x}轮: %{y:.4f}<br>配对seed n=%{customdata}<extra>%{fullData.name}</extra>"))
    if metric == "hvr":
        fig.add_hline(y=0, line_dash="dash", line_color="#243b50", annotation_text="完整合成候选池Goal")
    if metric == "best_yield":
        goal = info["rows"].groupby("world_id")["goal_yield"].first().mean()
        threshold_colors={1:"#9873a6",2:"#b88940",5:"#838c85"}
        for gap in (0, 1, 2, 5):
            if gap==0:
                fig.add_hline(y=goal, line_dash="dash", line_color="#243b50",
                              annotation_text="Goal", annotation_position="top right")
            else:
                fig.add_scatter(x=[1,info["horizon"]], y=[goal-gap,goal-gap],mode="lines",
                                name=f"Goal−{gap}个百分点",line=dict(dash="dot",color=threshold_colors[gap],width=1),
                                hovertemplate=f"Goal−{gap}个百分点: %{{y:.2f}}%<extra></extra>")
    fig = _layout(fig, title, y=y)
    if metric == "best_yield":
        fig.update_layout(height=460,margin=dict(t=65,l=70,r=30,b=110),legend=dict(orientation="h",y=-.24))
    return fig


def _div(fig, ident):
    # Include JS only once in the report head, making this offline and portable.
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=ident,
                       config=dict(displaylogo=False, responsive=True))


def build_report(root, output):
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plan, rows, statuses, records, extras = load_campaign(root)
    statuses.to_csv(output / "run_status.csv", index=False)
    rows.to_csv(output / "round_metrics.csv", index=False)
    counts = statuses.state.value_counts().to_dict()
    normal_complete = int(counts.get("completed", 0))
    recovered_complete = int(counts.get("completed_recovered", 0))
    complete = normal_complete + recovered_complete
    header = f"<p class='alert'>{SYNTHETIC}</p><h1>v7 时间曲线预benchmark</h1><p>可完整评估 {complete} / {len(statuses)} 个计划运行，其中正常完成 {normal_complete} 条，经原始序列化证据校验恢复 {recovered_complete} 条。状态：{html.escape(json.dumps(counts,ensure_ascii=False))}</p>"
    notes = ("每管揭晓五个时间点；轮次代表实验周，首批12管计为第1轮。初始之后不设电极配额。"
             "主评估用已选条件的无噪声潜在产率，模型只能读取已揭晓的带噪声观测。"
             "曲线阴影为均值的点态95% t区间；先在每个seed内对固定场景等权平均，再跨seed计算。"
             "因此区间只反映这几个固定合成场景下的重复变化，不是对真实化学体系的泛化置信度。"
             "所有缺失与失败均列出；数值比较仅采用所有变体、所有场景均完整的共同seed。")
    chunks = [header, "<p>"+notes+"</p>"]
    links=[f"<a href='#{group}'>{html.escape(meta[0])}</a>" for group,meta in GROUPS.items()
           if any(group in item.get("comparisons",[]) for item in plan["runs"])]
    links += ["<a href='#diagnostics'>数值与计算诊断</a>","<a href='#provenance'>缺失与来源</a>"]
    chunks += ["<nav>"+" · ".join(links)+"</nav>"]
    markdown = ["# v7 时间曲线预benchmark结果", "", f"**{SYNTHETIC}**", "", f"可完整评估：{complete}/{len(statuses)}；正常完成{normal_complete}条，精确来源恢复{recovered_complete}条；状态：{counts}。", "", notes, ""]
    if recovered_complete:
        recovery_note=("有1条运行的最终JSON写入不完整，但临时文件已实际序列化完整的第7轮事件和指标。"
                       "报告使用经过原始文件哈希与内容校验的单独恢复副本，不改写原始JSON；没有重新训练、重新选点或新增模拟。"
                       "run_status.csv保留原始状态、恢复来源与处理方式，round_metrics.csv逐行标出来源。"
                       "通量部分另给出排除seed6100全部配对记录的敏感性结果。")
        chunks += ["<p class='alert'>"+recovery_note+"</p>"]
        markdown += [recovery_note, ""]
    exclusions = plan.get("resource_exclusions", [])
    if exclusions:
        text = json.dumps(exclusions, ensure_ascii=False, indent=2)
        chunks += ["<h2>正式评测前的资源门槛</h2><p>真正的qLogNEHVI在开发场景、完整候选池的150秒试运行中未完成自适应轮次，因此未进入本次正式矩阵。这说明当前实现与预算下的计算限制，不能据此判断收敛优劣；不赋零分，也不列入性能排名。</p>",
                   "<details><summary>展开资源排除记录与来源</summary><pre>"+html.escape(text)+"</pre></details>"]
        markdown += ["## 正式评测前的资源排除", "", "以下为开发场景上的资源门槛，不代表算法性能较差，不纳入正式性能排名。", "", "```json", text, "```", ""]
    all_aggregate, all_diff, overview = [], [], []
    for group in GROUPS:
        info = paired_group(plan, rows, group)
        if info is None:
            continue
        part = "完整" if info["complete"] else "部分结果，不能称作已完成的比较"
        subtitle = f"{info['title']}：{part}；共同seed {len(info['seeds'])}/{len(info['expected_seeds'])}，场景 {len(info['worlds'])}，截至第{info['horizon']}轮"
        overview.append({k: v for k,v in info.items() if k != "rows"})
        chunks += [f"<h2 id='{group}'>{html.escape(subtitle)}</h2>"]
        markdown += [f"## {subtitle}", ""]
        if info["rows"].empty:
            chunks += ["<p class='alert'>没有满足完整配对条件的数据；不生成模型胜负结论。</p>"]
            markdown += ["没有完整配对数据，不生成数值排名。", ""]
            continue
        aggregate, diff = aggregate_group(info)
        all_aggregate.append(aggregate)
        all_diff.append(diff)
        chunks += ["<div class='grid'>",
                   _div(_curve(aggregate, "hvr", info, title="产率–时间的归一化HV遗憾：越低越好", y="归一化HV遗憾"),group+"-hvr"),
                   _div(_curve(aggregate, "best_yield", info,title="已发现最高潜在产率与完整池Goal",y="产率 / %"),group+"-yield"), "</div>"]
        chunks += ["<details><summary>展开带噪声观测的选优风险：以观测最高者选配方，真实表现如何？</summary><p>主指标衡量是否发现好条件；下图衡量能否依据带噪声测量识别它。观测最高的点未必是已发现条件中潜在产率最高的点。</p>",
                   _div(_curve(aggregate,"identified_yield_gap",info,title="观测产率最高点对应的潜在产率差距",y="距完整池最高产率 / 百分点"),group+"-identified"),"</details>"]
        end = diff[(diff.world_id == "fixed_world_mean") & (diff.metric == "hvr") & (diff["round"] == info["horizon"])] if not diff.empty else pd.DataFrame()
        if not end.empty:
            if group == "models":
                primary = end[(end.variant=="random") & (end.baseline=="ordinary")]
                if len(primary)==1:
                    r=primary.iloc[0]
                    interval="区间不可估计" if pd.isna(r.lo) else f"95%区间 [{-r.hi:.5f}, {-r.lo:.5f}]"
                    statement=f"预先指定的主对比 ordinary − random：第4轮ΔHVR={-r['mean']:.5f}，{interval}，配对seed n={int(r.n)}；负值有利于ordinary。"
                    chunks += ["<p class='alert'>"+html.escape(statement)+"</p>"]
                    markdown += [statement," "]
            fig = go.Figure(go.Scatter(y=end.variant, x=end["mean"], mode="markers",
                                      error_x=dict(type="data",array=end.hi-end["mean"],arrayminus=end["mean"]-end.lo),
                                      marker=dict(size=10,color="#238478")))
            fig.add_vline(x=0, line_dash="dash")
            chunks += [_div(_layout(fig,f"配对差值：候选 − {info['baseline']}（负值更好）",x="最终归一化HV遗憾差与95% t区间"),group+"-effect")]
            markdown += ["| 候选 | 配对ΔHVR | 95%区间 | 配对seed |", "|---|---:|---|---:|"]
            for _, r in end.iterrows():
                interval = "不可估计" if pd.isna(r.lo) else f"[{r.lo:.5f}, {r.hi:.5f}]"
                markdown += [f"| {r.variant} | {r['mean']:.5f} | {interval} | {int(r.n)} |"]
            markdown += ["", "区间跨零表示当前重复下尚不能确定平均差异的方向；多个比较未经多重检验校正，不作显著优胜宣称。", ""]
        final = info["rows"][info["rows"]["round"] == info["horizon"]]
        heat = final.pivot_table(index="world_id", columns="variant", values="hvr", aggfunc="mean").reindex(columns=info["variants"])
        fig = go.Figure(go.Heatmap(z=heat.to_numpy(),x=heat.columns,y=heat.index,colorscale="YlGnBu", text=np.round(heat.to_numpy(),4),texttemplate="%{text}", colorbar_title="HVR"))
        chunks += [_div(_layout(fig,"场景分别看：最终归一化HV遗憾",x="变体",y="固定合成场景"),group+"-heat")]
        timing = final.groupby("variant").agg(actual_tubes=("tubes","mean"),elapsed_seconds=("elapsed_seconds","mean"),within_1pp=("within_1pp","mean"),within_2pp=("within_2pp","mean"),within_5pp=("within_5pp","mean")).reindex(info["variants"])
        chunks += ["<p>以下达标率是‘距该场景完整候选池最高产率1／2／5个百分点以内’，不是相对误差；耗时包含初始化至指定轮次，设备比较采用实际完成管数。</p>",timing.round(4).to_html(classes="table")]
        if group == "throughput":
            chunks += [_div(_curve(aggregate,"tubes",info,title="实际累计管数：实验周相同，通量不同",y="实际累计管数"),group+"-tubes")]
            if recovered_complete:
                sensitivity = _throughput_recovery_sensitivity(info)
                sensitivity.to_csv(output/"throughput_recovery_sensitivity.csv",index=False)
                chunks += ["<h3>写入恢复的敏感性检查</h3><p>仅对同一批已保存轨迹重新汇总：保留验证后的恢复记录，与删除seed6100在四个场景、全部batch变体的整组配对结果比较。后者不使用该恢复记录，其他seed不变。以下为最终第7轮均值，非新增benchmark。</p>",sensitivity.round(6).to_html(index=False,classes="table")]
                chunks += ["<p>均值排序保持一致不代表配对区间结论不变；需要同时查看排除整组seed后的差值区间。补充统计如已生成，见<a href='sensitivity_paired_differences.csv'>sensitivity_paired_differences.csv</a>；可由prebench/supplement_statistics.py只读已有CSV复核，不运行benchmark。</p>"]
                markdown += ["### 通量恢复敏感性", "", "`throughput_recovery_sensitivity.csv` 比较纳入验证恢复记录的共同配对面板与排除seed6100全组后的最终HVR和产率差均值；不新增任何实验。", ""]
                markdown += ["均值排序不变不等于配对区间结论不变；如已生成，详见 `sensitivity_paired_differences.csv`，可用 `prebench/supplement_statistics.py` 从已有CSV复核。", ""]
    if all_aggregate:
        pd.concat(all_aggregate,ignore_index=True).to_csv(output/"aggregate_curves.csv",index=False)
    else:
        pd.DataFrame(columns=["group","world_id","variant","round","metric","n","mean","lo","hi"]).to_csv(output/"aggregate_curves.csv",index=False)
    if all_diff:
        joined=pd.concat(all_diff,ignore_index=True)
        joined.to_csv(output/"paired_differences.csv",index=False)
        primary=joined[(joined.group=="models") & (joined.variant=="random") & (joined.baseline=="ordinary") & (joined.metric=="hvr")].copy()
        old_lo,old_hi=primary.lo.copy(),primary.hi.copy()
        primary["mean"]=-primary["mean"]
        primary["lo"],primary["hi"]=-old_hi,-old_lo
        primary["variant"],primary["baseline"]="ordinary","random"
        primary.to_csv(output/"primary_contrast.csv",index=False)
    else:
        empty=pd.DataFrame(columns=["group","world_id","variant","baseline","round","metric","n","mean","lo","hi"])
        empty.to_csv(output/"paired_differences.csv",index=False)
        empty.to_csv(output/"primary_contrast.csv",index=False)
    chunks += _diagnostics(rows)
    if records:
        chunks += _example_replay(records)
    problems = statuses[~statuses.state.isin(["completed","completed_recovered"])]
    chunks += ["<h2 id='provenance'>缺失、失败与来源</h2>",f"<p>计划外记录（不纳入）：{html.escape(str(extras))}</p>",
               problems.to_html(index=False,classes="table",escape=True) if len(problems) else "<p>所有计划运行均可完整评估；恢复副本如有使用，已在顶部及CSV逐条标注。</p>",
               "<p>合成场景、带噪声观测、冻结计划、源码摘要、原始逐轮JSON均在本报告上一级目录；该HTML不触发训练或新的benchmark。</p>"]
    markdown += ["## 文件与边界", "", "- `run_status.csv`：所有计划运行，含失败和缺失。", "- `round_metrics.csv`：从揭晓索引及潜在真值重算的逐轮指标。", "- `aggregate_curves.csv`：固定场景平均及各场景的点态区间。", "- `paired_differences.csv`：各轮配对差值与区间。", "- `report.html`：可离线打开的交互图表。", "", "比较使用冻结计划的注释，不把不同实验设置的结果混作同一比较；该报告没有根据结果修改模型或合成场景。", "", f"未完成记录：{len(problems)}；计划外文件：{extras}。", ""]
    (output/"README.md").write_text("\n".join(markdown),encoding="utf-8")
    (output/"comparison_coverage.json").write_text(json.dumps(overview,ensure_ascii=False,indent=2),encoding="utf-8")
    style = "body{max-width:1450px;margin:30px auto;padding:0 22px;font:16px/1.6 Arial,'Microsoft YaHei',sans-serif;color:#243b50;background:#fafcfb}h1,h2{color:#238478}h2{margin-top:42px;scroll-margin-top:20px}.alert{background:#fff0d3;padding:12px 18px;border-left:5px solid #c76e42}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}th,td{border:1px solid #d5dedb;padding:6px 10px;text-align:left}th{background:#e9f2ef}p{max-width:1150px}nav{background:#e9f2ef;padding:12px 16px}nav a{color:#17675d}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;color:#17675d}@media(max-width:950px){.grid{grid-template-columns:1fr}}"
    document = "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>v7合成预benchmark</title><style>"+style+"</style><script>"+get_plotlyjs()+"</script></head><body>"+"\n".join(chunks)+"</body></html>"
    (output/"report.html").write_text(document,encoding="utf-8")
    return dict(planned=len(statuses),completed=complete,normal_completed=normal_complete,
                recovered_completed=recovered_complete,status_counts=counts,report=str(output/"report.html"))


def _throughput_recovery_sensitivity(info):
    frame=info["rows"]
    result=[]
    for label,panel in [("validated_recovery_included",frame),
                        ("seed6100_excluded_all_worlds_and_batches",frame[frame.seed!=6100])]:
        final=panel[panel["round"]==info["horizon"]]
        per_seed=final.groupby(["variant","seed"],as_index=False)[["hvr","yield_gap"]].mean()
        for variant,selected in per_seed.groupby("variant"):
            result.append(dict(panel=label,batch_size=variant,round=info["horizon"],
                               worlds=len(info["worlds"]),paired_seeds=len(selected),
                               final_hvr_mean=float(selected.hvr.mean()),final_yield_gap_pp_mean=float(selected.yield_gap.mean())))
    return pd.DataFrame(result)


def _diagnostics(rows):
    import plotly.graph_objects as go
    chunks = ["<h2 id='diagnostics'>数值与计算诊断</h2><p>以下覆盖所有已完成运行，包含不同设置，不能直接用作模型速度排名。正式速度比较请读取同一comparison中的逐轮数据。全零MC表示有限样本未测到正超体积增益，不等于该条件无效。</p>"]
    if rows.empty:
        return chunks + ["<p>尚无完成记录。</p>"]
    diagnostic = rows.groupby(["model","policy"]).agg(rounds=("round","count"),fit_seconds=("fit_seconds","mean"),acquisition_seconds=("acquisition_seconds","mean"),zero_count=("all_mc_zero_count",lambda s:s.sum(min_count=1)),scored=("scored_candidates","sum"),
                      fitted_rounds=("fit_best_at_budget","count"),best_at_budget_fraction=("fit_best_at_budget","mean"),median_last10_nll_improvement=("last10_nll_improvement","median"),
                      zero_steps_goal_unmet_before_round=("zero_steps_pre_round_goal_unmet",lambda s:s.sum(min_count=1)),
                      zero_steps_goal_met_before_round=("zero_steps_pre_round_goal_met",lambda s:s.sum(min_count=1)))
    diagnostic["zero_fraction"] = diagnostic.zero_count / diagnostic.scored.replace(0,np.nan)
    chunks += ["<p>best_at_budget_fraction表示最优损失出现在第60步边界的比例；last10_nll_improvement为最后10步负边际对数似然的下降值，正值表示仍在改善。这评估的是固定60步的实用配置，不是充分收敛后的核优劣排名。空白/NaN表示该诊断不适用或未记录，例如qLogNEI不提供自定义MC全零计数。</p>",diagnostic.round(4).to_html(classes="table")]
    d = diagnostic.reset_index()
    labels = d.model + " / " + d.policy
    fig=go.Figure()
    for field, name in [("fit_seconds","GP拟合"),("acquisition_seconds","采集计算")]:
        fig.add_bar(x=labels,y=d[field],name=name)
    fig.update_layout(barmode="stack")
    chunks += [_div(_layout(fig,"每轮平均计算耗时（混合设置，仅诊断）",x="模型 / 采集策略",y="秒"),"runtime")]
    scatter = rows.dropna(subset=["pre_round_hvr", "all_mc_zero_fraction"])
    if len(scatter):
        fig = go.Figure()
        for i,(model, selected) in enumerate(scatter.groupby("model")):
            fig.add_scatter(x=selected.pre_round_hvr,y=selected.all_mc_zero_fraction,
                            mode="markers",name=model,marker=dict(color=COLORS[i%len(COLORS)],opacity=.65),
                            customdata=np.column_stack([selected.run_id,selected["round"],selected.hvr,selected.all_zero_selection_steps]),
                            hovertemplate="%{customdata[0]}<br>第%{customdata[1]}轮<br>轮前HVR=%{x:.5f}<br>候选全零比例=%{y:.3f}<br>轮后HVR=%{customdata[2]}<br>整步全零次数=%{customdata[3]}<extra>%{fullData.name}</extra>")
        chunks += ["<p>全零可能发生在Goal已达到之后，也可能在仍有差距时发生。下图按<strong>该批开始前</strong>的潜在HVR对照；若Goal在本批中途达到，不据此提前判断某一步全零有害。</p>",
                   _div(_layout(fig,"全零MC与剩余改进空间",x="该轮开始前HVR",y="候选MC增益全零比例"),"zero-context")]
    return chunks


def _example_replay(records):
    import plotly.graph_objects as go
    candidates = sorted(records)
    preferred = [k for k in candidates if records[k].get("config",{}).get("model") == "ordinary" and records[k].get("config",{}).get("policy") == "curve_nehvi"]
    key = (preferred or candidates)[0]
    record=records[key]
    reveals=[e for e in record["events"] if e.get("kind")=="reveal"]
    final_indices=reveals[-1]["observed_indices"]
    truth=np.asarray(record["truth"],float)
    observed=np.asarray(record["observations_table"],float)
    conditions=record["conditions"]
    labels=[str(conditions[i]["recipe_id"]) for i in final_indices]
    hover=["<br>".join(f"{html.escape(str(k))}: {html.escape(str(v))}" for k,v in conditions[i].items()) for i in final_indices]
    def array_at(event):
        seen=set(event["observed_indices"])
        return np.asarray([observed[i] if i in seen else [np.nan]*5 for i in final_indices])
    fig=go.Figure(go.Heatmap(z=array_at(reveals[0]), x=[40,60,80,100,120],y=labels,zmin=0,zmax=100,colorscale="Viridis",customdata=[[text]*5 for text in hover],hovertemplate="%{customdata}<br>时间%{x}min<br>观测产率%{z:.2f}%<extra></extra>"))
    fig.frames=[go.Frame(name=str(e["round"]),data=[go.Heatmap(z=array_at(e))]) for e in reveals]
    fig.update_layout(sliders=[dict(active=0,currentvalue=dict(prefix="揭晓至第"),steps=[dict(label=str(e["round"]),method="animate",args=[[str(e["round"])],dict(mode="immediate",frame=dict(duration=0,redraw=True),transition=dict(duration=0))]) for e in reveals])])
    _layout(fig,"实际输入模型的带噪声曲线：拖动轮次，尚未揭晓的行留白",x="采样时间 / min",y="本次最终所选条件")
    fig.update_layout(height=max(550,min(1200,24*len(labels))))
    chunks=["<h2>一条真实运行轨迹的回放（数据仍为合成）</h2>",f"<p>固定选取首条ordinary / curve_nehvi完整轨迹：{html.escape(key)}，没有挑选效果最好的seed。只显示实际选中的条件；下方完整表为此轨迹最终所选条件。</p>",_div(fig,"replay")]
    df=pd.DataFrame([dict(round=event["round"],**conditions[i]) for event in reveals for i in event["indices"]])
    chunks += ["<details><summary>展开完整实验条件表</summary>",df.to_html(index=False,escape=True,classes="table"),"</details>"]
    curves=go.Figure()
    curves.add_scatter(x=[40,60,80,100,120],y=truth.max(axis=0),name="完整池逐时间Goal",line=dict(dash="dash",color="#243b50"))
    for i,event in enumerate(reveals):
        curves.add_scatter(x=[40,60,80,100,120],y=truth[event["observed_indices"]].max(axis=0),name=f"第{event['round']}轮已发现",line=dict(color=COLORS[i%len(COLORS)]))
    chunks += ["<p>下图是评估者使用的潜在真值包络：各时间的最高产率可能来自不同配方，不是一管的反应曲线。</p>",_div(_layout(curves,"各时间点已发现的潜在最高产率",x="采样时间 / min",y="产率 / %"),"time-goal")]
    return chunks


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args(argv)
    print(json.dumps(build_report(args.root,args.output),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
