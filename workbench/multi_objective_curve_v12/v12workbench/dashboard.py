"""Streamlit workbench. Reading or opening a page never starts an experiment.

Only plain JSON / CSV is accepted. No pickle, plugin execution, or hidden demo
results are used. Plotting helpers are independent of Streamlit for inspection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TIMES = np.array([40.0, 60.0, 80.0, 100.0, 120.0])
FACTORS = ["electrode", "current_density", "tempol", "acn_fraction", "temperature", "tbaoac"]
MODEL_NAMES = {
    "ordinary": "普通 GP",
    "signed": "Signed GP（允许电极负相关）",
    "role_mix": "Role-mix GP（操作因素与电极分块）",
    "role_add": "组分加和核 GP",
    "role_product": "组分乘积核 GP",
    "joint_time": "联合条件–时间核 GP",
    "time_fusion": "时间混合核 GP · v9 候选",
    "tube_noise": "管内相关噪声 GP · v10 保留候选",
}
POLICY_NAMES = {
    "curve_nehvi": "整条时间曲线 · 网格 MC NEHVI",
    "curve_log_softplus": "整条时间曲线 · v8 Log-Softplus",
    "curve_rb": "整条时间曲线 · 条件期望积分 RB · v10 保留候选",
    "pareto": "整条时间曲线 · BoTorch qLogNEHVI",
    "endpoint": "120 min 端点 · BoTorch qLogNEI",
}
RESEARCH_IDS = tuple(
    f"{model}_{acquisition}240"
    for model in ("ordinary", "role_mix", "signed", "joint_time")
    for acquisition in ("curve", "qlognehvi")
) + ("ordinary_endpoint240", "role_mix_endpoint240", "random")


def research_matrix():
    """Display-only specification; reading this table never fits or benchmarks."""
    return pd.DataFrame([
        {"GP": MODEL_NAMES[model], "整曲线 MC NEHVI": f"{model}_curve240",
         "qLogNEHVI（产率–时间）": f"{model}_qlognehvi240",
         "qLogNEI（120 min）": f"{model}_endpoint240" if model in {"ordinary", "role_mix"} else "—",
         "训练 / MC": "Adam240 / MC128"}
        for model in ("ordinary", "role_mix", "signed", "joint_time")
    ])


ROOT = Path(__file__).resolve().parents[1]
STORE_ROOT = ROOT / "workbench_data" / "v12_projects"
MAX_UPLOAD = 32 * 1024 * 1024


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def read_json_bytes(content: bytes) -> dict:
    """Reject executable serialization, non-finite JSON values and oversize input."""
    if len(content) > MAX_UPLOAD:
        raise ValueError("文件超过 32 MiB；请拆分导出记录。")

    def reject_constant(token: str) -> None:
        raise ValueError(f"JSON 中存在非有限数值：{token}")

    value = json.loads(content.decode("utf-8-sig"), parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("JSON 顶层必须是对象。")
    return value


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    if len(content) > MAX_UPLOAD:
        raise ValueError("CSV 超过 32 MiB。")
    from io import BytesIO
    return pd.read_csv(BytesIO(content), encoding="utf-8-sig")


def normalize_run(run: dict) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
    """Validate the display contract; never reinterpret v6 endpoints as curves."""
    if run.get("schema") not in {"curve-run-v7-rebuilt", "curve-run-v9", "curve-run-v10", "curve-run-v11", "curve-run-v12"}:
        raise ValueError("只接受 v7 / v8 / v9 / v10 / v11 / v12 时间曲线运行记录。v6 端点记录不能转换成五点时间曲线。")
    frame = pd.DataFrame(run.get("conditions", []))
    missing = [col for col in ["recipe_id", *FACTORS] if col not in frame]
    if missing:
        raise ValueError("运行记录缺少完整条件列：" + ", ".join(missing))
    if frame["recipe_id"].duplicated().any():
        raise ValueError("运行记录 recipe_id 不能重复。")
    truth = np.asarray(run.get("truth", []), dtype=float)
    if truth.shape != (len(frame), 5) or not np.isfinite(truth).all() or np.any((truth < 0) | (truth > 100)):
        raise ValueError("truth 必须为与条件表逐行对应的有限数值 N × 5 数组。")
    if run.get("reference_kind") == "synthetic_latent":
        _observation_values(run, truth)
    events = run.get("events", [])
    if not isinstance(events, list):
        raise ValueError("events 必须为数组。")
    for event in events:
        if not isinstance(event, dict) or event.get("kind") not in {"propose", "reveal"}:
            raise ValueError("events 仅允许 propose / reveal 事件。")
        if isinstance(event.get("round"), bool) or not isinstance(event.get("round"), int) or event["round"] < 1:
            raise ValueError("事件轮次必须为从 1 开始的整数。")
        indices = event.get("indices", [])
        if not isinstance(indices, list) or any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= len(frame)
            for i in indices
        ):
            raise ValueError("事件包含越界或非整数条件索引。")
    return frame, truth, events


def _observation_values(run: dict, truth: np.ndarray) -> np.ndarray:
    """Synthetic noisy feedback is not the latent evaluator reference.

    Existing measured-table records have no separate observation table and keep
    their original exact replay behavior. Missing synthetic observations fail
    closed instead of silently revealing latent values.
    """
    if run.get("reference_kind") != "synthetic_latent":
        return truth
    values = np.asarray(run.get("observations_table", []), dtype=float)
    if values.shape != truth.shape or not np.isfinite(values).all() or np.any((values < 0) | (values > 100)):
        raise ValueError("合成记录 observations_table 必须为与 truth 同形状的有限 0–100 观测表；不能用潜在真值代替反馈。")
    return values


def replay_state(run: dict, event_index: int) -> dict:
    """The displayed mask is reconstructed from revealed events, never predictions."""
    frame, truth, events = normalize_run(run)
    if not events:
        return {"conditions": frame, "truth": truth, "observed": [], "pending": [], "known": np.full_like(truth, np.nan)}
    if not 0 <= event_index < len(events):
        raise ValueError("回放步数超出范围。")
    observed: list[int] = []
    pending: list[int] = []
    for event in events[: event_index + 1]:
        indices = list(event.get("indices", []))
        if event["kind"] == "propose":
            pending = indices
        else:
            for index in indices:
                if index not in observed:
                    observed.append(index)
            pending = [index for index in pending if index not in indices]
    known = np.full_like(truth, np.nan)
    known[observed] = _observation_values(run, truth)[observed]
    return {"conditions": frame, "truth": truth, "observed": observed, "pending": pending, "known": known}


def progress_frame(run: dict, *, evaluator: bool = False) -> pd.DataFrame:
    """One row per reveal; noisy observed progress unless evaluator is explicit."""
    _, truth, events = normalize_run(run)
    values = truth if evaluator else _observation_values(run, truth)
    observed: list[int] = []
    rows = []
    for event in events:
        if event["kind"] != "reveal":
            continue
        observed.extend(i for i in event["indices"] if i not in observed)
        if observed:
            row = {"round": int(event["round"]), "tubes": len(observed), "best_yield": float(values[observed].max())}
            row.update({f"best_{int(t)}": float(values[observed, k].max()) for k, t in enumerate(TIMES)})
            rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison(runs: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Join completed runs by common seeds, rejecting incompatible evidence."""
    if len(runs) < 2 or any(run.get("status") != "completed" for run in runs):
        raise ValueError("比较要求至少两条完整完成的记录；请先移除失败或未完成记录。")
    manifests = {run.get("manifest_sha256") for run in runs}
    if len(manifests) != 1 or not next(iter(manifests)):
        raise ValueError("受控比较需要同一冻结计划的非空 manifest_sha256。跨计划比较应先核验源码、环境和数据来源，当前界面不自动合并。")
    modes = {run.get("config", {}).get("mode") for run in runs}
    if len(modes) != 1 or next(iter(modes)) not in {"models", "strategies", "initialization", "throughput", "policies", "devices"}:
        raise ValueError("记录必须属于同一种比较模式。多研究合成 campaign 请使用随包报告；此页不自动混合不同模型、采集策略、通量或世界。")
    mode = next(iter(modes))
    varying = {"models": "model", "strategies": "variant", "initialization": "initialization", "throughput": "batch_size", "policies": "policy", "devices": "domain"}[mode]
    fingerprints = set()
    invariant_configs = set()
    grouped: dict[str, dict[int, dict]] = {}
    for run in runs:
        frame, truth, _ = normalize_run(run)
        fingerprint = hashlib.sha256(json_text({"conditions": frame.to_dict("records"), "truth": truth.tolist(), "reference_kind": run.get("reference_kind", "measured_table"), "world_id": run.get("world_id", run.get("world", {}).get("world_id"))}).encode()).hexdigest()
        fingerprints.add(fingerprint)
        ignored = {varying, "comparison_value", "max_seconds_per_run", "seed"}
        if mode == "strategies":
            ignored |= {"variant", "model", "policy", "fit_steps", "mc_samples", "tau_pp", "chunk_size", "fit_method", "polish_evals"}
        config = {k: v for k, v in run["config"].items() if k not in ignored}
        invariant_configs.add(json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False))
        group = str(run["config"][varying])
        seed = int(run["seed"])
        if seed in grouped.setdefault(group, {}):
            raise ValueError(f"{group} / seed {seed} 存在重复记录，不能当作独立重复。")
        grouped[group][seed] = run
    if len(fingerprints) != 1 or len(invariant_configs) != 1:
        raise ValueError("数据、条件顺序或非比较因素不同，无法合并为受控比较。")
    if len(grouped) < 2:
        raise ValueError("至少需要两个不同的比较方案。")
    common = sorted(set.intersection(*(set(records) for records in grouped.values())))
    if not common:
        raise ValueError("各方案之间没有共同 seed。")
    rows = []
    from curve_opt.metrics import curve_metrics
    for seed in common:
        observation_fingerprints = set()
        for records in grouped.values():
            paired_run = records[seed]
            _, reference, _ = normalize_run(paired_run)
            observation_fingerprints.add(hashlib.sha256(
                _observation_values(paired_run, reference).astype("<f8").tobytes()
            ).hexdigest())
        if len(observation_fingerprints) != 1:
            raise ValueError(f"seed {seed} 的观测 / 噪声表不一致，不能作配对比较。")
        if mode != "initialization":
            initials = []
            for records in grouped.values():
                initial = next((event["indices"] for event in records[seed]["events"] if event["kind"] == "reveal"), [])
                initials.append(tuple(sorted(initial)))
            if len(set(initials)) != 1:
                raise ValueError(f"seed {seed} 的初始条件不一致，无法作统一起点的比较。")
        for group, records in grouped.items():
            run = records[seed]
            _, truth, events = normalize_run(run)
            observed = []
            completed_rounds = []
            for event in events:
                if event["kind"] != "reveal":
                    continue
                observed.extend(i for i in event["indices"] if i not in observed)
                stats = curve_metrics(truth[observed], truth)
                completed_rounds.append(int(event["round"]))
                rows.append({"group": group, "seed": seed, "round": int(event["round"]), "tubes": len(observed), "best_yield": stats["best_yield"], "hypervolume": stats["hypervolume"], "hvr": stats["hvr"]})
            if completed_rounds != list(range(1, int(run["config"]["rounds"]) + 1)):
                raise ValueError(f"{group} / seed {seed} 的轮次不完整；不计算均值。")
    _, truth, _ = normalize_run(runs[0])
    stats = curve_metrics(truth, truth)
    return pd.DataFrame(rows), {"mode": mode, "varying": varying, "common_seeds": common, "excluded_records": sum(len(records) - len(common) for records in grouped.values()), "goal_yield": stats["goal_best_yield"], "goal_hv": stats["goal_hypervolume"], "synthetic": runs[0].get("reference_kind") == "synthetic_latent"}


def _comparison_chart(st: Any, runs: list[dict]) -> None:
    import plotly.graph_objects as go
    from scipy.stats import t as student_t
    st.subheader("共同 seed 的受控比较")
    try:
        frame, info = paired_comparison(runs)
    except ValueError as exc:
        st.info(str(exc))
        return
    if info["synthetic"]:
        st.warning("合成时间曲线预 benchmark：以下性能指标由评估器使用无噪声潜在真值计算，避免把噪声偶然偏高当作优化收益；不代表实测电化学结果。")
    st.caption(f"共同 seed：{info['common_seeds']}；排除不成对记录 {info['excluded_records']} 条。这里是评估器视角，参考值由完整已知数据池计算。")
    metric = st.selectbox("比较指标", ["best_yield", "hypervolume", "hvr"], format_func={"best_yield": "最佳产率（越高越好）", "hypervolume": "产率–时间超体积（越高越好）", "hvr": "归一化超体积遗憾（越低越好）"}.get, key="compare_metric")
    palette = ["#238478", "#315c86", "#ce8752", "#875b9e", "#617c5c", "#aa6470"]
    figure = go.Figure()
    count = len(info["common_seeds"])
    for group_index, (group, subset) in enumerate(frame.groupby("group", sort=False)):
        stats = subset.groupby("round")[metric].agg(["mean", "std", "count"]).reset_index()
        color = palette[group_index % len(palette)]
        if count > 1:
            radius = float(student_t.ppf(0.975, count - 1)) * stats["std"] / np.sqrt(count)
            figure.add_trace(go.Scatter(x=stats["round"], y=stats["mean"] + radius, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
            rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
            figure.add_trace(go.Scatter(x=stats["round"], y=stats["mean"] - radius, mode="lines", line={"width": 0}, fill="tonexty", fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.14)", showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=stats["round"], y=stats["mean"], mode="lines+markers", line={"color": color}, name=str(group)))
    goal = info["goal_yield"] if metric == "best_yield" else info["goal_hv"] if metric == "hypervolume" else 0.0
    figure.add_hline(y=goal, line_dash="dash", line_color="#243b50", annotation_text="完整样本池 goal")
    figure.update_layout(xaxis_title="轮次（第 1 轮为初始化）", yaxis_title=metric)
    st.plotly_chart(figure, use_container_width=True)
    st.caption("阴影为固定数据集、共同 seed 下逐轮均值的 95% t 区间；不是整条曲线同时覆盖区间，也不能据区间重叠直接判定两模型差异。" if count > 1 else "只有 1 个共同 seed：显示单次轨迹，不计算置信区间。")
    st.dataframe(frame, hide_index=True, use_container_width=True)
    _csv_download(st, "下载配对比较明细", frame, "paired_comparison.csv", "paired_comparison_download")


def _download(st: Any, label: str, obj: Any, filename: str, key: str) -> None:
    st.download_button(label, json_text(obj), file_name=filename, mime="application/json", key=key)


def _csv_download(st: Any, label: str, frame: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), file_name=filename, mime="text/csv", key=key)


def _strategy_fields(st, prefix, defaults=None):
    from v12opt.strategy import catalog
    base={"model":"ordinary","policy":"curve_nehvi","fit_steps":240,"mc_samples":128,"tau_pp":0.5,"fit_method":"adam","polish_evals":0}
    base.update(defaults or {})
    presets=[p for p in catalog() if p['model'] != 'random']; lookup={row['id']:row for row in presets}
    preset=st.selectbox("策略预设", ["custom",*lookup], format_func=lambda x:"自定义 / 当前设置" if x=='custom' else lookup[x]['name'], key=f"{prefix}_preset")
    if preset!='custom':base.update(lookup[preset])
    key=f'{prefix}_{preset}'
    left,right=st.columns(2)
    model=left.selectbox("GP 模型",list(MODEL_NAMES),index=list(MODEL_NAMES).index(base['model']),format_func=MODEL_NAMES.get,key=f"{key}_model")
    policies=[p for p in POLICY_NAMES if model!='tube_noise' or p in {'curve_nehvi','curve_rb'}]
    selected_policy=base['policy'] if base['policy'] in policies else 'curve_nehvi'
    policy=right.selectbox("采集策略",policies,index=policies.index(selected_policy),format_func=POLICY_NAMES.get,key=f"{key}_policy")
    a,b,c=st.columns(3)
    steps=int(a.number_input("Adam 拟合步数",1,2000,int(base['fit_steps']),key=f'{key}_steps'))
    samples=[16,32,64,128,256,512]
    if int(base['mc_samples']) not in samples:samples.append(int(base['mc_samples']));samples.sort()
    mc=int(b.selectbox("Monte Carlo 样本数",samples,index=samples.index(int(base['mc_samples'])),key=f'{key}_mc'))
    tau=float(c.number_input("平滑温度 τ / 产率百分点",0.0001,10.0,float(base['tau_pp']),format='%.4f',disabled=policy!='curve_log_softplus',key=f'{key}_tau'))
    left,right=st.columns(2)
    methods=['adam','adam_lbfgs']
    method=left.selectbox('拟合方法',methods,index=methods.index(base['fit_method']),
        format_func={'adam':'Adam（固定步数）','adam_lbfgs':'Adam 后接 L-BFGS'}.get,
        key=f'{key}_fit_method',help='L-BFGS 从 Adam 保存的最佳参数继续优化；更低的训练目标值不等于更好的实验推荐。')
    polish=120 if method=='adam_lbfgs' else 0
    right.number_input('后续目标函数评估上限',min_value=0,max_value=120,value=polish,
        disabled=True,key=f'{key}_{method}_polish',help='上限 120 次目标函数评估，不代表 120 次迭代；线搜索可能在一次迭代内多次评估。Adam 单独运行时为 0。')
    if method=='adam_lbfgs' and (model not in {'ordinary','tube_noise'} or policy!='curve_nehvi'):
        st.warning('当前混合拟合只支持 ordinary / tube_noise + curve_nehvi。请调整配置；保存和推荐时也会拒绝不兼容组合。')
    st.caption('v12 研究预设统一 Adam 240、MC128，比较 GP 结构 × 采集策略。模型决定相似性；Adam 负责训练；采集函数决定下一批；MC128 只是积分样本数。默认普通 GP + 整曲线 MC NEHVI，不会自动更改已有项目。')
    st.caption(f"当前组合：{MODEL_NAMES[model]} · {POLICY_NAMES[policy]} · {method} / Adam {steps} 步 · MC {mc}。MC 数量不是实验管数。")
    return {'model':model,'policy':policy,'fit_steps':steps,'mc_samples':mc,'tau_pp':tau,
            'fit_method':method,'polish_evals':polish}



def _settings_form(st: Any, prefix: str, real: bool = True) -> tuple[dict, int]:
    from v12workbench.real import DEFAULT_SETTINGS
    settings=json.loads(json.dumps(DEFAULT_SETTINGS))
    settings.update(_strategy_fields(st,prefix))
    a,b,c=st.columns(3)
    settings['batch_size']=int(a.number_input('后续每轮目标管数',1,60,10,key=f'{prefix}_batch'))
    settings['initial_n']=int(b.number_input('初始管数（独立于后续 batch）',1,60,12,key=f'{prefix}_initial_n'))
    seed=int(c.number_input('随机种子',0,2_147_483_647,0,key=f'{prefix}_seed'))
    methods=['planned_week1','coverage_maximin','coverage_random','coverage_kmeans','free_random','free_maximin']
    settings['initial_method']=st.selectbox('初始化方式',methods,index=0 if real else 1,key=f'{prefix}_init')
    st.caption('首批可为 12 管，之后每轮为 10 管。coverage_* 仅在首批覆盖阴极；coverage_kmeans 在各阴极内聚类。首批之后始终在整个剩余可行样本池选点，不均分阴极名额。')
    with st.expander('设备与库存约束',expanded=real):
        settings['device_mode']=st.checkbox('启用设备与阴极库存约束',value=real,key=f'{prefix}_device')
        settings['equal_area_confirmed']=st.checkbox('已核实所有电极有效浸没面积一致，可用共同电流密度代表共同电流',value=False,key=f'{prefix}_area')
        if settings['device_mode'] and not settings['equal_area_confirmed']:
            st.info('一拖六内部共享电流；未确认面积一致时，系统禁止自动排程。')
        settings['share_temperature']=st.checkbox('同一设备内温度相同',value=True,key=f'{prefix}_temp')
        a,b=st.columns(2)
        settings['devices']=int(a.number_input('设备数',1,12,3,key=f'{prefix}_devices'))
        settings['slots_per_device']=int(b.number_input('每台本轮使用的槽位',1,6,5,key=f'{prefix}_slots'))
        cols=st.columns(4)
        settings['inventory']={e:int(col.number_input(f'{e} 阴极库存',0,60,3,key=f'{prefix}_inventory_{e}')) for e,col in zip(['Graphite','Ni','Sn','Mg'],cols)}
        from curve_opt.space import maximum_tubes
        st.caption(f'设备 / 阴极库存给出的同时在位上限：{maximum_tubes(settings)} 管；共享设置可能进一步减少实际可行数。')
    st.caption('输入为操作条件、时间与电极类别；没有虚构电极的分子 DFT 描述符。真实推荐与 benchmark 使用同一个策略接口。')
    return settings,seed


def _overview(st: Any) -> None:
    st.title('反应优化工作台 · v12')
    _recommendation_card(st)
    st.markdown('一管对应一个配方；**40、60、80、100、120 min** 五次 HPLC 取样构成一条曲线。目标是在产率与反应时间之间找到合适的条件。')
    a,b,c=st.columns(3);a.metric('默认候选配方','2,160');b.metric('每管取样时点','5');c.metric('首批 / 后续 batch','12 / 10')
    st.markdown('**GP 结构与采集函数分开比较**：普通、**Role-mix**、Signed、联合条件–时间 GP，分别搭配整曲线 MC NEHVI 与 qLogNEHVI；另列 qLogNEI 终点对照和 Random。研究预设统一 Adam240、MC128。默认保留普通 GP + 整曲线 MC NEHVI；研究结果不会自动修改现有实测项目。')
    st.dataframe(research_matrix(), hide_index=True, use_container_width=True)
    st.caption('两种整曲线采集都评价产率–时间折中；qLogNEI 终点对照只优化 120 min 产率，目标不同。Role-mix 是当前操作条件的分块核，并非历史 DFT 描述符方案的原样迁移。')
    st.dataframe(pd.DataFrame({'环节':['准备','初始化','每周实验','更新模型','benchmark','结果阅读'],
        '操作':['设定条件空间、设备、库存与策略','首批覆盖各阴极；数量独立于后续 batch','导出整批完整条件，五时点取样后回填校准产率','只用已测数据推荐；初始之后无强制阴极配额','上传完整条件 / 曲线表，统一起点，多 seed 配对，显式启动','逐轮遮蔽热图、完整条件、最高产率 Goal 与 1 / 2 / 5 pp 距离']}),hide_index=True,use_container_width=True)
    st.info('研究报告中的合成预 benchmark 与真实实验数据分开标记。实测项目不知道全空间最高产率，不画虚构 Goal；固定表 benchmark 的 Goal 只是上传表的最高值。')
    st.markdown('从左侧进入 **实测 SMBO**、**benchmark 配置与运行**、**结果回放** 或 **研究报告**。打开页面不会启动拟合或 benchmark。')
    with st.expander('所有内置策略与参数'):
        from v12opt.strategy import catalog
        st.dataframe(pd.DataFrame(catalog()),hide_index=True,use_container_width=True)
        st.caption('预设名称是配置标识，不表示已证明胜出。可在创建项目及每批之间调整模型、采集策略和拟合预算。')


def _project_create(st: Any) -> None:
    from v12workbench.real import new_project
    from v12workbench.store import save_project, restore_project
    tab_new, tab_import = st.tabs(["新建项目", "恢复导出的项目"])
    with tab_new:
        name = st.text_input("项目名称", "电化学偶联 · 时间曲线", key="new_name")
        settings, seed = _settings_form(st, "new", real=True)
        with st.expander("导入 / 导出模型设置（纯 JSON）"):
            st.caption("支持本版内置模型的参数设置；不会加载任意 Python 代码、pickle 或外部权重。")
            preset = st.file_uploader("可选：项目设置 JSON", type=["json"], key="new_preset_upload")
            if preset is not None:
                try:
                    loaded = read_json_bytes(preset.getvalue())
                    if loaded.get("schema") not in {"curve-settings-v7-rebuilt", "curve-settings-v9", "curve-settings-v10", "curve-settings-v11", "curve-settings-v12"} or not isinstance(loaded.get("settings"), dict):
                        raise ValueError("不是本版设置文件。")
                    settings = dict(loaded["settings"])
                    settings.setdefault("tau_pp", 0.5)
                    settings.setdefault("chunk_size", 32)
                    settings.setdefault("fit_method", "adam")
                    settings.setdefault("polish_evals", 0)
                    seed = int(loaded.get("seed", seed))
                    st.json(settings)
                    st.info("创建时使用此 JSON 设置，覆盖上方输入；创建前会进行完整校验。")
                except Exception as exc:
                    st.error(str(exc))
                    return
            _download(st, "下载当前模型与设备设置", {"schema": "curve-settings-v12", "settings": settings, "seed": seed}, "curve_settings.json", "settings_download")
        if st.button("创建并保存项目", type="primary", key="create_project"):
            try:
                project = new_project(name, settings=settings, seed=seed)
                path = save_project(project, STORE_ROOT)
                st.session_state["active_project_path"] = str(path)
                st.success("项目已保存。创建没有自动推荐或运行实验。")
                st.rerun()
            except Exception as exc:
                st.error(f"未创建：{exc}")
    with tab_import:
        uploaded = st.file_uploader("项目导出 JSON", type=["json"], key="restore_project_file")
        if uploaded is not None:
            try:
                project = read_json_bytes(uploaded.getvalue())
                from v12workbench.real import validate_project, migrate_legacy_project
                if project.get("schema") in {"curve-project-v7-rebuilt", "curve-project-v9", "curve-project-v10", "curve-project-v11"}:
                    migrate_legacy_project(project)
                    st.info("将保留旧项目的策略与全部记录，保存为新的 v12 副本；旧文件不覆盖。")
                else:
                    validate_project(project)
                st.write({"名称": project.get("name"), "观测数": len(project["observations"]), "待测管数": len(project["pending"]), "原版本号": project.get("revision")})
                if st.button("保存为独立恢复副本", key="restore_project_button"):
                    path = restore_project(project, STORE_ROOT)
                    st.session_state["active_project_path"] = str(path)
                    st.rerun()
            except Exception as exc:
                st.error(f"无法恢复：{exc}")


def _feedback_section(st: Any, project: dict, history: bool = False) -> None:
    from v12workbench.real import observe_project, import_history
    from v12workbench.store import save_project
    prefix = "history" if history else "feedback"
    st.caption("输入校准得到的产率百分数；HPLC 峰面积本身不是产率。每管必须具备全部五个 nominal_time。actual_time 可选；填写时模型使用实测时间。yield_se 目前仅记录，不进入似然。")
    uploaded = st.file_uploader("历史完整曲线 CSV" if history else "本批结果 CSV", type=["csv"], key=f"{prefix}_upload")
    if uploaded is None:
        return
    try:
        raw = uploaded.getvalue()
        frame = read_csv_bytes(raw)
        st.dataframe(frame, hide_index=True, use_container_width=True)
        digest = hashlib.sha256(raw).hexdigest()
        token = f"{project['project_id']}:{project['revision']}:{prefix}:{digest}"
        state_key = f"validated_{prefix}"
        if st.button("校验，不写入", key=f"{prefix}_validate"):
            updated = import_history(project, frame) if history else observe_project(project, frame)
            st.session_state[state_key] = (token, updated)
        validated = st.session_state.get(state_key)
        if validated and validated[0] == token:
            st.success("完整性与字段校验通过；请确认预览后保存。")
            if st.button("确认保存历史数据" if history else "确认保存本批结果", key=f"{prefix}_save", type="primary"):
                save_project(validated[1], STORE_ROOT, expected_revision=project["revision"])
                del st.session_state[state_key]
                st.rerun()
    except Exception as exc:
        st.error(f"数据未写入：{exc}")


def _real_charts(st: Any, project: dict) -> None:
    if not project["observations"]:
        st.info("尚无实测曲线。这里不会展示模拟产率或推测的最高产率。")
        return
    import plotly.express as px
    frame = pd.DataFrame(project["observations"])
    st.dataframe(frame, use_container_width=True, hide_index=True)
    options = frame["tube_id"].drop_duplicates().astype(str).tolist()
    chosen = st.multiselect("显示哪些实测管", options, default=options[-min(6, len(options)):], key=f"curves_{project['project_id']}")
    subset = frame[frame["tube_id"].astype(str).isin(chosen)].copy()
    if not subset.empty:
        subset["display_time"] = pd.to_numeric(subset.get("actual_time", subset["nominal_time"]), errors="coerce").fillna(subset["nominal_time"])
        subset = subset.sort_values(["tube_id", "display_time"])
        fig = px.line(subset, x="display_time", y="yield_percent", color="tube_id", markers=True, hover_data=["recipe_id", "nominal_time"], labels={"display_time": "实际取样时间 / min", "yield_percent": "HPLC 产率 / %"})
        st.plotly_chart(fig, use_container_width=True)
    st.caption("这里显示观测值；连接线帮助读图，不代表已验证的连续动力学模型。真实实验的全空间最优未知，因此不添加虚构 goal 线。")
    from curve_opt.metrics import pareto_points
    time = pd.to_numeric(frame.get("actual_time", frame["nominal_time"]), errors="coerce").fillna(frame["nominal_time"])
    points = pareto_points(frame["yield_percent"].to_numpy(float), time.to_numpy(float))
    if len(points):
        pareto = pd.DataFrame(points, columns=["time", "yield"])
        fig = px.scatter(pareto, x="time", y="yield", labels={"time": "时间 / min（越短越好）", "yield": "产率 / %（越高越好）"}, title="已测结果的 Pareto 点")
        fig.update_traces(marker={"color": "#238478", "size": 11})
        st.plotly_chart(fig, use_container_width=True)


def _real(st: Any) -> None:
    from v12workbench.store import list_projects, load_project, save_project
    from v12workbench.real import propose_project, feedback_template
    st.title("实测 SMBO")
    st.caption("项目保存在本地 workbench_data/v12_projects；每次修改校验版本并备份。建议每轮下载 JSON，并复制整个目录到自己的备份位置。")
    projects = list_projects(STORE_ROOT)
    choices = ["新建 / 恢复"] + [str(p["path"]) for p in projects]
    labels = {str(p["path"]): f"{p['name']} · v{p['revision']} · {p['project_id'][:8]}" for p in projects}
    active = st.session_state.get("active_project_path", "新建 / 恢复")
    selection = st.selectbox("选择项目", choices, index=choices.index(active) if active in choices else 0, format_func=lambda value: labels.get(value, value), key="project_selection")
    if selection == "新建 / 恢复":
        _project_create(st)
        return
    st.session_state["active_project_path"] = selection
    try:
        project = load_project(Path(selection))
    except Exception as exc:
        st.error(f"无法打开项目：{exc}")
        return
    a, b, c = st.columns(3)
    observed_tubes = len({o["tube_id"] for o in project["observations"]})
    a.metric("已测完整反应管", observed_tubes)
    b.metric("HPLC 观测值", len(project["observations"]))
    c.metric("本批待测反应管", len(project["pending"]))
    _download(st, "下载完整项目备份", project, f"project_{project['project_id']}_r{project['revision']}.json", "project_backup")
    with st.expander("当前模型、初始化和设备设置"):
        st.json(project["settings"])
        from v12opt.strategy import strategy_components
        st.json(strategy_components(project["settings"]))
        st.caption("没有待测批次时，可以调整下一轮的模型、库存和设备设置；既有批次记录仍保留当时设置。")
        if not project["pending"]:
            selected_strategy = _strategy_fields(st, f"next_strategy_{project['project_id']}_{project['revision']}", project["settings"])
            if st.button("保存下一轮策略", key="save_next_strategy"):
                try:
                    from v12workbench.real import update_settings
                    updated=update_settings(project,selected_strategy)
                    save_project(updated,STORE_ROOT,expected_revision=project["revision"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"策略未保存：{exc}")
        edited = st.text_area("编辑设置 JSON", value=json_text(project["settings"]), height=280, key=f"settings_edit_{project['project_id']}_{project['revision']}", disabled=bool(project["pending"]))
        imported = st.file_uploader("或导入 v7 / v9 / v10 / v11 / v12 设置文件", type=["json"], key=f"settings_import_{project['project_id']}_{project['revision']}", disabled=bool(project["pending"]))
        if st.button("校验并保存下一轮设置", key="settings_save", disabled=bool(project["pending"])):
            try:
                from v12workbench.real import update_settings
                overrides = read_json_bytes(edited.encode("utf-8"))
                if imported is not None:
                    preset = read_json_bytes(imported.getvalue())
                    if preset.get("schema") not in {"curve-settings-v7-rebuilt", "curve-settings-v9", "curve-settings-v10", "curve-settings-v11", "curve-settings-v12"} or not isinstance(preset.get("settings"), dict):
                        raise ValueError("不是本版设置文件。")
                    overrides = dict(preset["settings"])
                    overrides.setdefault("fit_method", "adam")
                    overrides.setdefault("polish_evals", 0)
                updated = update_settings(project, overrides)
                save_project(updated, STORE_ROOT, expected_revision=project["revision"])
                st.rerun()
            except Exception as exc:
                st.error(f"设置未写入：{exc}")
    if st.button("推荐并保存下一批", disabled=bool(project["pending"]), type="primary", key="propose_next"):
        try:
            with st.spinner("根据已测数据推荐整管条件；没有运行 benchmark…"):
                updated = propose_project(project)
                save_project(updated, STORE_ROOT, expected_revision=project["revision"])
            st.rerun()
        except Exception as exc:
            st.error(f"未产生或保存新批次：{exc}")
    if project["pending"]:
        st.subheader("本批完整条件")
        pending = pd.DataFrame(project["pending"])
        st.dataframe(pending, hide_index=True, use_container_width=True)
        _csv_download(st, "下载本批条件与设备排程", pending, "pending_conditions.csv", "pending_download")
        template = feedback_template(project)
        _csv_download(st, "下载五时点 HPLC 回填模板", template, "feedback_template.csv", "feedback_template_download")
        st.caption("每行条件是一管；回填模板每管五行。待测批次尚未完成时，不继续自动推荐下一批。")
        _feedback_section(st, project)
    with st.expander("导入历史实测曲线"):
        st.caption("必须使用当前条件表中的 recipe_id；重复实验需使用不同 tube_id。只有完整的五时点曲线会被接受。")
        _csv_download(st, "下载候选配方条件表", pd.DataFrame(project["conditions"]), "recipe_conditions.csv", "all_conditions")
        _feedback_section(st, project, history=True)
    with st.expander("推荐诊断与批次记录"):
        fit=project.get('last_diagnostics',{}).get('model',{})
        if fit:_fit_summary(st,fit)
        st.json(project.get("batches", []))
        st.caption("请检查实际推荐数、设备约束和采集分数诊断。所有 MC 增益为零时不能把确定性的排序结果解释成模型强烈偏好。")
    _real_charts(st, project)


def _benchmark(st: Any) -> None:
    from v12workbench.benchmark import validate_config, build_plan, world_from_tables, validate_plan
    from v12workbench import jobs
    from v12opt.strategy import catalog
    st.title('benchmark 配置与运行')
    st.caption('只有点击“启动已校验 benchmark”才创建后台任务。读页面、校验数据和查看结果都不会运行模型。')
    st.markdown('上传同一固定反应物体系的 **完整条件表** 与 **配方 × 五时点校准产率表**。两张表以 recipe_id 对齐；缺失值不会补 0，也不把端点数据插值成时间曲线。')
    left,right=st.columns(2)
    condition_upload=left.file_uploader('条件 CSV',type=['csv'],key='bench_conditions')
    curve_upload=right.file_uploader('完整五时点曲线 CSV',type=['csv'],key='bench_curves')
    _csv_download(left,'下载条件表表头',pd.DataFrame(columns=['recipe_id',*FACTORS]),'conditions.csv','bench_condition_header')
    _csv_download(right,'下载曲线表表头',pd.DataFrame(columns=['recipe_id','nominal_time','yield_percent']),'measured_curves.csv','bench_curve_header')
    mode=st.selectbox('本次比较', ['strategies','initialization','throughput'],format_func={'strategies':'不同模型 / 采集策略组合','initialization':'Random vs K-means 等初始化','throughput':'batch 5 / 10 / 15'}.get,key='bench_mode')
    presets=catalog();lookup={p['id']:p for p in presets}
    if mode=='strategies':
        ids=st.multiselect('待比较策略',list(lookup),default=[x for x in RESEARCH_IDS if x in lookup],format_func=lambda x:lookup[x]['name'],key='bench_strategies')
        strategies=[lookup[x] for x in ids]
        st.caption('默认 11 项：4 种 GP × 2 种产率–时间采集，以及普通 / Role-mix 的 qLogNEI 终点对照与 Random。8 项主矩阵统一目标与训练预算；终点对照目标不同，不混称为同目标算法优劣。')
        st.dataframe(research_matrix(),hide_index=True,use_container_width=True)
    else:
        selected=st.selectbox('固定策略',list(lookup),index=list(lookup).index('ordinary_curve240'),format_func=lambda x:lookup[x]['name'],key='bench_fixed_strategy')
        strategies=[lookup[selected]]
    with st.expander('本次策略配置 / 导入自定义策略 JSON'):
        st.dataframe(pd.DataFrame(strategies),hide_index=True,use_container_width=True)
        custom=st.file_uploader('可选：纯 JSON 策略清单（strategies 数组）',type=['json'],key='bench_custom_strategies')
        if custom is not None:
            try:
                payload=read_json_bytes(custom.getvalue());strategies=payload['strategies']
                st.json(strategies)
            except Exception as exc:st.error(str(exc));return
    a,b,c=st.columns(3)
    initial_n=int(a.number_input('初始管数',1,1000,12,key='bench_initial_n'))
    q=int(b.number_input('后续每轮管数',1,100,10,key='bench_batch'))
    rounds=int(c.number_input('总轮数（含初始化）',1,100,7 if mode=='throughput' else 4,key=f'bench_rounds_{mode}'))
    a,b,c=st.columns(3)
    seed=int(a.number_input('起始 seed',0,2_147_482_648,6100,key='bench_seed'))
    repeats=int(b.number_input('配对 seed 数',1,1000,3,key='bench_repeats'))
    limit=int(c.number_input('每条轨迹超时 / 秒',5,86400,600,key='bench_timeout'))
    methods=['coverage_maximin','coverage_random','coverage_kmeans','free_random','free_kmeans','free_maximin','planned_week1']
    initial=st.selectbox('固定初始化',methods,key='bench_initializer')
    config={'mode':mode,'strategies':strategies,'initialization':initial,'initial_n':initial_n,'batch_size':q,
            'rounds':rounds,'seeds':list(range(seed,seed+repeats)),'max_seconds_per_run':limit,'domain':'free','settings':{}}
    if mode=='initialization':config['initializations']=st.multiselect('比较哪些初始化',methods[:-1],default=['coverage_random','coverage_kmeans'],key='bench_initializers')
    if mode=='throughput':config['batch_sizes']=st.multiselect('比较哪些 batch', [5,10,15],default=[5,10,15],key='bench_batches')
    with st.expander('可选：设备约束（默认统一自由样本池）'):
        device=st.checkbox('本次使用真实设备可行域',key='bench_device')
        if device:
            from v12workbench.real import DEFAULT_SETTINGS
            hw={k:DEFAULT_SETTINGS[k] for k in ['devices','slots_per_device','share_temperature','inventory']}
            hw.update(device_mode=True,equal_area_confirmed=st.checkbox('确认有效电极面积一致',key='bench_equal_area'))
            raw=st.text_area('设备和库存 JSON',json_text(hw),key='bench_hardware')
            try:config['settings']=read_json_bytes(raw.encode());config['domain']='device'
            except Exception as exc:st.error(str(exc));return
            st.caption('设备 benchmark 要求 planned_week1、初始 12 管及完整可行条件。后续只遵守硬件限制，没有人为阴极配额。')
    st.caption('策略比较固定起点、配对 seed、候选池、轮数和 batch。主矩阵沿同一行比较采集函数、沿同一列比较 GP；历史或自定义预设可能改变预算，请核对配置表。初始化之后不强行均分阴极。')
    try:
        config=validate_config(config);plan=build_plan(config)
        st.write(f'计划 {len(plan)} 条轨迹；每条 {initial_n+(rounds-1)*q} 管（通量比较分别计算）。')
        _download(st,'下载配置',config,'benchmark_config_v12.json','bench_config_download')
    except Exception as exc:st.error(f'配置无效：{exc}');return
    if condition_upload is not None and curve_upload is not None:
        try:
            raw_c,raw_y=condition_upload.getvalue(),curve_upload.getvalue()
            token=hashlib.sha256(raw_c+raw_y+json_text(config).encode()).hexdigest()
            if st.button('校验数据与完整计划',key='bench_validate'):
                world=world_from_tables(read_csv_bytes(raw_c),read_csv_bytes(raw_y),curve_upload.name)
                checked,plan=validate_plan(world,config)
                st.session_state['bench_validated']=(token,world,checked)
            checked=st.session_state.get('bench_validated')
            if checked and checked[0]==token:
                world=checked[1];truth=np.asarray(world['truth']);st.success(f'校验通过：{len(world["conditions"])} 个配方 × 5 时点；上传表最高产率 {truth.max():.2f}%。')
                st.dataframe(pd.DataFrame(world['conditions']),hide_index=True,use_container_width=True)
                st.caption('该最大值只属于这张已知数据表，不代表未知的真实全空间最优；benchmark 不添加合成噪声。')
                if st.button('启动已校验 benchmark',type='primary',key='bench_launch'):
                    jid=jobs.launch(world,checked[2]);st.session_state['active_job_id']=jid
                    del st.session_state['bench_validated'];st.success(f'后台任务已建立：{jid}');st.rerun()
            else:st.info('数据或配置改变后，需要重新校验再启动。')
        except Exception as exc:st.error(f'没有启动：{exc}')
    else:st.info('上传两张完整数据表后，先校验，再显式启动。随包研究结果在“研究报告”，无需重新跑。')
    st.divider();_jobs_panel(st)


def _jobs_panel(st):
    from v12workbench import jobs
    rows=jobs.list_jobs()
    if not rows:st.info('本地尚无 GUI benchmark 任务。');return
    ids=[r['job_id'] for r in rows];active=st.session_state.get('active_job_id')
    jid=st.selectbox('查看后台任务',ids,index=ids.index(active) if active in ids else 0,key='bench_job_select')
    status=jobs.read_status(jid);st.json(status)
    st.progress(min(1.,status.get('returned',0)/max(1,status.get('total',1))))
    a,b=st.columns(2)
    if a.button('刷新任务状态',key='bench_refresh'):st.rerun()
    running=status.get('state') in {'queued','running'}
    if b.button('停止后续运行并取消当前任务',disabled=not running,key='bench_cancel'):
        jobs.cancel(jid);st.info('停止请求已保存；当前阶段结束或等待 5 秒后终止子进程，已有结果保留。')
    p=jobs.job_path(jid)
    _download(st,'下载冻结计划',read_json_bytes((p/'manifest.json').read_bytes()),'benchmark_manifest.json','job_manifest')
    runs=jobs.read_runs(jid)
    if runs:
        st.dataframe(pd.DataFrame([{'run_id':r.get('run_id'),'状态':r.get('status'),'完成轮数':len(r.get('metrics',[]))} for r in runs]),hide_index=True,use_container_width=True)
        if st.button('在结果页回放此任务',key='bench_view_job'):
            st.session_state['replay_job_id']=jid
            st.info('已选择此任务；请从侧栏打开“结果回放”。')
    if (p/'worker.log').exists():
        with st.expander('后台日志（最后 12,000 字符）'):st.code((p/'worker.log').read_text(encoding='utf-8',errors='replace')[-12000:])


def report_choices(root=None):
    """Known current-version paths only; absence is not replaced by an old result."""
    root=Path(root or ROOT)
    return [
        ('v12 开发阶段',root/'v12_results'/'development'/'report'/'report.html'),
        ('v12 独立验证',root/'v12_results'/'heldout'/'report'/'report.html'),
    ]


def read_formal_recommendation(root=None):
    """Read only the completed heldout decision; never apply settings or fit."""
    path=Path(root or ROOT)/'v12_results'/'heldout'/'report'/'default_decision.json'
    if not path.is_file():return None
    decision=read_json_bytes(path.read_bytes())
    if decision.get('schema')!='v12-report-default-decision-v1':
        raise ValueError('不是 V12 独立验证的推荐记录。')
    if decision.get('formal_inference') is not True:return None
    selected=decision.get('selected_default')
    core=set(RESEARCH_IDS[:8])
    if selected not in core:
        raise ValueError('正式推荐必须是八项同目标主矩阵中的方案。')
    qualified=decision.get('qualified_arms',[])
    if not isinstance(qualified,list) or any(x not in core for x in qualified):
        raise ValueError('推荐记录的 Holm 合格方案列表无效。')
    if selected!='ordinary_curve240' and (selected not in qualified or decision.get('stable_lead_claim') is not True):
        raise ValueError('推荐变更缺少正式检验支持。')
    return decision


def _recommendation_card(st):
    try:decision=read_formal_recommendation()
    except (ValueError,OSError) as exc:
        st.warning(f'正式推荐记录无法显示：{exc}');return
    if decision is None:return
    from v12opt.strategy import research_catalog
    names={row['id']:row['name'] for row in research_catalog()}
    selected=decision['selected_default']
    st.subheader('独立验证的报告推荐')
    st.info(names[selected])
    if decision.get('stable_lead_claim') is True:
        st.caption('推荐来自独立验证的七项主比较及 Holm 校正；范围限于本次同目标候选和合成世界，不代表全局最优。')
    else:
        st.caption('本次正式检验未支持更换基线，报告推荐继续保留普通 GP + 整曲线 MC NEHVI。')
    st.caption('这张卡片只读。新建项目仍从 ordinary_curve240 开始；如需采用报告推荐，请在策略预设中主动选择。已有项目与待测批次不自动修改。')


def _reports(st):
    st.title('研究报告 · 只读结果')
    _recommendation_card(st)
    paths=report_choices()
    receipt_path=ROOT/'v12_results'/'development'/'development_gate.json'
    gate={}
    if receipt_path.is_file():
        try:gate=read_json_bytes(receipt_path.read_bytes())
        except (ValueError,OSError) as exc:st.warning(f'开发技术门槛记录无法读取：{exc}')
    for label,path in paths:
        if not path.is_file():
            if label=='v12 独立验证' and gate.get('status')=='stop':
                st.info('v12 独立验证：未启动：开发技术 / 资源门槛未通过；不是按效果筛掉模型。')
            elif label=='v12 独立验证' and gate.get('status')=='proceed':
                st.info('v12 独立验证：开发技术 / 资源门槛已通过，尚无已保存验证报告。')
            else:
                st.info(f'{label}：尚无已保存报告，结果待完成；此页不会启动或补跑 benchmark。')
    found=[(label,path) for label,path in paths if path.is_file()]
    recovered=ROOT/'provenance'/'v10_recovery'/'development_report.html'
    if recovered.is_file():
        with st.expander('恢复来源：v10 开发报告（历史资料）'):
            st.caption('恢复到的是 v10 冻结代码和开发报告；这里没有 v10 最终独立验证原件。本历史报告不作为 v12 最新结果。')
            st.download_button('下载恢复的 v10 开发报告',recovered.read_bytes(),file_name='v10_development_recovered.html',mime='text/html')
    if not found:return
    selected=st.selectbox('选择 v12 随包报告',range(len(found)),format_func=lambda i:found[i][0])
    label,path=found[selected];raw=path.read_text(encoding='utf-8')
    st.download_button('下载完整交互报告',raw,file_name='v12_'+path.parts[-3]+'_report.html',mime='text/html')
    st.caption('开发技术检查与独立验证分开阅读。开发阶段不按性能选赢家；完整矩阵由独立验证统一比较。合成世界结果不代表实测 HPLC 表现；实际执行状态、配对单位和区间以报告为准。')
    if st.checkbox('在此页展开交互报告',value=False,key='report_embed'):
        import streamlit.components.v1 as components
        components.html(raw,height=1000,scrolling=True)


def _fit_summary(st,fit):
    """Display recorded diagnostics only; old missing values remain unreported."""
    selected={k:fit[k] for k in ['fit_method','total_objective_evaluations',
        'warmup_objective_evaluations','polish_objective_evaluations','polish_evaluation_cap',
        'optimizer_iterations','termination_reason','best_stage'] if k in fit}
    if selected:
        st.write('本次拟合记录',selected)
        st.caption('评估次数为实际记录，不是预设预算。stop reason 描述停止原因；达到预算或数值失败后恢复最佳点均不等于收敛。')


def _replay_charts(st: Any, run: dict, key: str) -> None:
    import plotly.express as px
    import plotly.graph_objects as go
    frame, truth, events = normalize_run(run)
    synthetic = run.get("reference_kind") == "synthetic_latent"
    if synthetic:
        st.warning("合成时间曲线预 benchmark · 非实测数据。默认展示模型收到的含噪声观测；勾选评估器视角后才显示无噪声潜在真值与 goal。")
    if not events:
        st.info("记录没有可回放事件。若任务失败，请查看错误与配置；不把失败记录加入性能均值。")
        st.json({"status": run.get("status"), "error": run.get("error"), "config": run.get("config")})
        return
    position = int(st.slider("回放事件", 1, len(events), len(events), key=f"{key}_event")) - 1 if len(events) > 1 else 0
    event = events[position]
    state = replay_state(run, position)
    observed, pending = state["observed"], state["pending"]
    a, b, c = st.columns(3)
    a.metric("当前轮次", int(event["round"]))
    b.metric("已揭晓反应管", len(observed))
    c.metric("已建议、尚未揭晓", len(pending))
    st.write("当前事件：" + ("提出本批条件" if event["kind"] == "propose" else "揭晓本批五点曲线"))
    evaluator = st.checkbox("评估器视角：显示完整真值 / 最高产率参考（优化器不可见）", value=False, key=f"{key}_truth")
    display_values = truth if evaluator else state["known"]
    if synthetic:
        st.caption("当前图表：" + ("评估器的无噪声潜在真值；goal 同样基于潜在真值。" if evaluator else "已揭晓的含噪声观测；未知配方保持遮蔽，不叠加潜在真值 goal。"))
    batch_indices = event["indices"]
    st.subheader("本批条件")
    st.dataframe(frame.iloc[batch_indices], hide_index=True, use_container_width=True)
    _csv_download(st, "下载本批完整条件", frame.iloc[batch_indices], f"round_{event['round']}_conditions.csv", f"{key}_conditions_download")
    with st.expander("该事件采集 / 模型诊断"):
        diag=event.get("diagnostics", {})
        fit=diag.get('fit',diag.get('model',{}))
        if fit:_fit_summary(st,fit)
        st.json(diag)
    st.subheader("条件 × 时间热图")
    mode = st.radio("热图行范围", ["本批", "已揭晓", "全部配方"], horizontal=True, key=f"{key}_rows")
    indices = batch_indices if mode == "本批" else observed if mode == "已揭晓" else list(range(len(frame)))
    if len(indices) > 100:
        start = int(st.number_input("起始配方行（每页最多 100）", 1, len(indices), 1, key=f"{key}_page")) - 1
        indices = indices[start:start + 100]
        st.caption("为保证可读性，热图分页显示；条件 CSV 包含本批完整数据。")
    if indices:
        values = display_values
        condition_hover = frame.iloc[indices][FACTORS].astype(str).agg(" | ".join, axis=1).to_numpy()
        custom = np.repeat(condition_hover[:, None], 5, axis=1)
        figure = go.Figure(go.Heatmap(z=values[indices], x=TIMES, y=frame.iloc[indices]["recipe_id"].astype(str), customdata=custom, colorscale="Teal", zmin=0, zmax=100, colorbar={"title": "产率 / %"}, hovertemplate="%{y}<br>%{x} min · %{z:.2f}%<br>%{customdata}<extra></extra>", hoverongaps=False))
        figure.update_layout(height=min(1000, max(320, len(indices) * 22 + 120)), xaxis_title="取样时间 / min", yaxis_title="配方编号", plot_bgcolor="#e9edf0")
        st.plotly_chart(figure, use_container_width=True)
        st.caption("灰色空白 = 尚未揭晓，绝不代表零产率。开启评估器视角才会显示未知配方的真值。悬停显示六项完整条件。")
    else:
        st.info("本视图还没有可显示的配方。")
    visible = list(range(len(frame))) if evaluator else observed
    if visible:
        options = frame.iloc[visible]["recipe_id"].astype(str).tolist()
        selected = st.multiselect("查看时间曲线", options, default=[str(frame.iloc[i]["recipe_id"]) for i in batch_indices if i in visible][:6], key=f"{key}_selected_curves")
        figure = go.Figure()
        for index in visible:
            if str(frame.iloc[index]["recipe_id"]) in selected:
                figure.add_trace(go.Scatter(x=TIMES, y=display_values[index], mode="lines+markers", name=str(frame.iloc[index]["recipe_id"])))
        if evaluator:
            figure.add_trace(go.Scatter(x=TIMES, y=truth.max(axis=0), mode="lines", line={"color": "#243b50", "dash": "dash"}, name="各时点最高产率 goal"))
            st.caption("各时点 goal 可能来自不同配方；这条上包络不代表某一根反应管可实现的完整曲线。")
        if selected or evaluator:
            figure.update_layout(xaxis_title="时间 / min", yaxis_title="产率 / %", title="选定配方的五点曲线")
            st.plotly_chart(figure, use_container_width=True)
    progress = progress_frame(run, evaluator=evaluator)
    progress = progress[progress["round"] <= int(event["round"])] if not progress.empty else progress
    if event["kind"] == "propose" and not progress.empty:
        progress = progress[progress["round"] < int(event["round"])]
    if not progress.empty:
        axis = st.radio("优化曲线横轴", ["轮次（时间效率）", "累计反应管数"], horizontal=True, key=f"{key}_axis")
        column = "round" if axis.startswith("轮次") else "tubes"
        figure = go.Figure(go.Scatter(x=progress[column], y=progress["best_yield"], mode="lines+markers", name="已选配方最佳潜在产率（评估器）" if synthetic and evaluator else "至今最佳已测产率"))
        if evaluator:
            goal = float(truth.max())
            figure.add_hline(y=goal, line_dash="dash", line_color="#243b50", annotation_text=f"完整样本池最高产率 {goal:.2f}%")
            for tolerance, color in [(1, "#238478"), (2, "#73a4a6"), (5, "#a0b4c2")]:
                figure.add_hline(y=goal - tolerance, line_dash="dot", line_color=color, annotation_text=f"距 goal {tolerance} 个百分点")
        figure.update_layout(xaxis_title=axis, yaxis_title="产率 / %", title="优化进展（包含初始化）")
        st.plotly_chart(figure, use_container_width=True)
        st.caption("这是单条运行轨迹；不能把一次曲线当作跨 seed 的性能结论。1 / 2 / 5 是绝对产率百分点差。")
    if observed:
        from curve_opt.metrics import pareto_points, curve_metrics
        curves = display_values[observed]
        points = pareto_points(curves.ravel(), np.tile(TIMES, len(observed)))
        figure = go.Figure(go.Scatter(x=points[:, 0], y=points[:, 1], mode="markers", name="已选配方潜在 Pareto（评估器）" if synthetic and evaluator else "已揭晓观测 Pareto", marker={"color": "#238478", "size": 10}))
        if evaluator:
            goal_points = pareto_points(truth.ravel(), np.tile(TIMES, len(frame)))
            figure.add_trace(go.Scatter(x=goal_points[:, 0], y=goal_points[:, 1], mode="lines+markers", name="完整池 Pareto goal", line={"dash": "dash", "color": "#243b50"}))
        figure.update_layout(xaxis_title="时间 / min（越短越好）", yaxis_title="产率 / %（越高越好）", title="产率与时间的权衡")
        st.plotly_chart(figure, use_container_width=True)
        st.json(curve_metrics(curves, truth if evaluator else None))


def _replay(st: Any) -> None:
    st.title("benchmark 结果回放")
    st.caption("导入 v7 / v8 / v9 / v10 / v11 / v12 单次运行 JSON，或读取本地后台任务。页面只读取已有记录，不补造结果。")
    uploads = st.file_uploader("选择一个或多个运行记录（不要选 terminal proof）", type=["json"], accept_multiple_files=True, key="run_uploads")
    valid = []
    for uploaded in uploads or []:
        try:
            raw=uploaded.getvalue();run=read_json_bytes(raw);normalize_run(run)
            valid.append((uploaded.name,hashlib.sha256(raw).hexdigest()[:12],run))
        except Exception as exc:st.error(f"{uploaded.name}：{exc}")
    from v12workbench import jobs
    local=jobs.list_jobs();choices=['不读取本地任务',*[row['job_id'] for row in local]]
    active=st.session_state.get('replay_job_id')
    jid=st.selectbox('或读取本地后台任务',choices,index=choices.index(active) if active in choices else 0,key='replay_local_job')
    if jid!='不读取本地任务':
        for run in jobs.read_runs(jid):
            try:
                normalize_run(run);raw=json_text(run).encode()
                valid.append((str(run.get('run_id','run'))+'.json',hashlib.sha256(raw).hexdigest()[:12],run))
            except Exception as exc:st.info(f"{run.get('run_id')} 暂未形成可回放记录：{exc}")
    if not valid:
        st.info('导入已有记录，或选择已运行的本地任务。新策略沿用整管五时点回放；跨世界的研究比较请查看研究报告。')
        return
    selected = st.selectbox("回放哪条记录", range(len(valid)), format_func=lambda i: f"{valid[i][0]} · {valid[i][2].get('status', '?')} · seed {valid[i][2].get('seed', '?')}")
    name, digest, run = valid[selected]
    _download(st,"下载这条原始运行记录",run,name,"replay_download_run")
    if run.get("status") != "completed":
        st.warning(f"运行状态：{run.get('status')}。可检查已保存的部分事件，但不能作为完整预算结果。")
    with st.expander("运行配置与状态"):
        st.json({key: run.get(key) for key in ["schema", "reference_kind", "world_id", "status", "seed", "config", "error", "provenance"]})
    _replay_charts(st, run, digest)
    if len(valid) > 1:
        st.subheader("已导入记录清单")
        st.dataframe(pd.DataFrame([{"文件": name, "状态": run.get("status"), "seed": run.get("seed"), "模型": run.get("config", {}).get("model"), "策略": run.get("config", {}).get("variant", run.get("config", {}).get("policy")), "batch": run.get("config", {}).get("batch_size")} for name, _, run in valid]), hide_index=True, use_container_width=True)
        st.caption("以下比较会先检查相同数据、预算与控制变量，并只使用共同 seed。未完成、混杂或重复记录不会合成性能均值。")
        _comparison_chart(st, [run for _, _, run in valid])


def main() -> None:
    import streamlit as st
    st.set_page_config(page_title="反应优化工作台 · v12", page_icon="🧪", layout="wide")
    st.markdown("<style>:root{--primary-color:#238478;}h1,h2,h3{color:#243b50;}div[data-testid='stMetric']{background:#edf5f3;padding:14px;border-radius:4px;}section[data-testid='stSidebar']{background:#edf2f4;}</style>", unsafe_allow_html=True)
    st.sidebar.title("反应优化工作台")
    st.sidebar.caption("v12 · GP 结构 × 采集函数")
    pages = {"工作台概览": _overview, "实测 SMBO": _real, "benchmark 配置与运行": _benchmark, "结果回放": _replay, "研究报告": _reports}
    page = st.sidebar.radio("页面", list(pages))
    st.sidebar.divider()
    st.sidebar.caption("打开页面不会启动优化或 benchmark。每次实测推荐需要点击按钮；结果需校验后保存。")
    try:
        pages[page](st)
    except Exception as exc:
        st.error(f"页面未完成：{type(exc).__name__}: {exc}")
        st.caption("此错误不会自动启动重试或新的 benchmark。请记录错误文字，并检查 README 的依赖和操作步骤。")
