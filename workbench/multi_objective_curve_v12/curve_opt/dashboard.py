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
    "role_mix": "组分混合核 GP",
    "role_add": "组分加和核 GP",
    "role_product": "组分乘积核 GP",
}
POLICY_NAMES = {
    "curve_nehvi": "整条时间曲线 · 网格 MC NEHVI",
    "pareto": "整条时间曲线 · BoTorch qLogNEHVI",
    "endpoint": "120 min 端点 · BoTorch qLogNEI",
}
ROOT = Path(__file__).resolve().parents[1]
STORE_ROOT = ROOT / "workbench_data" / "curve_projects"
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
    if run.get("schema") != "curve-run-v7-rebuilt":
        raise ValueError("只接受 curve-run-v7-rebuilt 记录。v6 端点记录不能转换成五点时间曲线。")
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
    if len(modes) != 1 or next(iter(modes)) not in {"models", "initialization", "throughput", "policies", "devices"}:
        raise ValueError("记录必须属于同一种比较模式。多研究合成 campaign 请使用随包报告；此页不自动混合不同模型、采集策略、通量或世界。")
    mode = next(iter(modes))
    varying = {"models": "model", "initialization": "initialization", "throughput": "batch_size", "policies": "policy", "devices": "domain"}[mode]
    fingerprints = set()
    invariant_configs = set()
    grouped: dict[str, dict[int, dict]] = {}
    for run in runs:
        frame, truth, _ = normalize_run(run)
        fingerprint = hashlib.sha256(json_text({"conditions": frame.to_dict("records"), "truth": truth.tolist(), "reference_kind": run.get("reference_kind", "measured_table"), "world_id": run.get("world_id", run.get("world", {}).get("world_id"))}).encode()).hexdigest()
        fingerprints.add(fingerprint)
        config = {k: v for k, v in run["config"].items() if k not in {varying, "comparison_value", "max_seconds_per_run", "seed"}}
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


def _settings_form(st: Any, prefix: str, real: bool = True) -> tuple[dict, int]:
    from curve_opt.real import DEFAULT_SETTINGS
    settings = json.loads(json.dumps(DEFAULT_SETTINGS))
    left, right = st.columns(2)
    settings["model"] = left.selectbox("GP 模型", list(MODEL_NAMES), format_func=MODEL_NAMES.get, key=f"{prefix}_model")
    settings["policy"] = right.selectbox("采集策略", list(POLICY_NAMES), format_func=POLICY_NAMES.get, key=f"{prefix}_policy")
    a, b, c = st.columns(3)
    settings["batch_size"] = int(a.number_input("每轮目标管数", 1, 60, 15, key=f"{prefix}_batch"))
    settings["initial_n"] = int(b.number_input("初始管数", 1, 60, 12, key=f"{prefix}_initial_n"))
    seed = int(c.number_input("随机种子", 0, 2_147_483_647, 0, key=f"{prefix}_seed"))
    methods = ["planned_week1", "coverage_maximin", "coverage_random", "coverage_kmeans", "free_random", "free_maximin"]
    settings["initial_method"] = st.selectbox("初始化方式", methods, index=0 if real else 1, key=f"{prefix}_init")
    if settings["initial_method"] == "planned_week1":
        st.caption("首周优先顺序来自 12 管方案：4 种阴极 × 11 / 14 / 17 mA·cm⁻²；TEMPOL 20%、乙腈 30%、50 ℃、TBAOAc 1 eq。实际数量受目标 batch、初始管数和库存共同限制；默认组合得到 12 管。")
    else:
        st.caption("coverage_* 只在初始化时覆盖并平衡阴极；coverage_kmeans 为各阴极内分层聚类，区别于整个样本池的全局 K-means。之后不均分阴极名额。")
    with st.expander("设备约束与数值设置", expanded=real):
        settings["device_mode"] = st.checkbox("启用设备与阴极库存约束", value=real, key=f"{prefix}_device")
        settings["equal_area_confirmed"] = st.checkbox("已核实所有电极有效浸没面积一致，可用共同电流密度代表共同电流", value=False, key=f"{prefix}_area")
        if settings["device_mode"] and not settings["equal_area_confirmed"]:
            st.info("一拖六内部共享的是电流。未确认有效面积一致时，系统禁止自动排程，避免把同 J 误当作同 I。")
        settings["share_temperature"] = st.checkbox("同一设备内温度相同", value=True, key=f"{prefix}_temp")
        a, b = st.columns(2)
        settings["devices"] = int(a.number_input("设备数", 1, 12, 3, key=f"{prefix}_devices"))
        settings["slots_per_device"] = int(b.number_input("每台本轮使用的槽位", 1, 6, 5, key=f"{prefix}_slots"))
        cols = st.columns(4)
        settings["inventory"] = {electrode: int(col.number_input(f"{electrode} 阴极库存", 0, 60, 3, key=f"{prefix}_inventory_{electrode}")) for electrode, col in zip(["Graphite", "Ni", "Sn", "Mg"], cols)}
        a, b = st.columns(2)
        settings["fit_steps"] = int(a.number_input("每次 GP 拟合步数", 1, 1000, 60, key=f"{prefix}_steps"))
        settings["mc_samples"] = int(b.selectbox("Monte Carlo 样本数", [16, 32, 64, 128, 256, 512], index=3, key=f"{prefix}_mc"))
        from curve_opt.space import maximum_tubes
        st.caption(f"设备 / 库存给出的同时在位上限：{maximum_tubes(settings)} 管；共享设置还可能使实际可行数进一步减少。")
    st.caption("该反应空间使用操作条件与电极类别，没有声称给电极添加分子 DFT。网格 MC NEHVI 是自定义整曲线策略，不是 BoTorch qLogNEHVI 的别名。")
    return settings, seed


def _overview(st: Any) -> None:
    st.title("反应优化工作台 · v7 重建版")
    st.markdown("将一个反应管在 **40、60、80、100、120 min** 的 HPLC 结果作为一条曲线，在产率与反应时间之间寻找合适条件。")
    a, b, c = st.columns(3)
    a.metric("候选配方", "2,160")
    b.metric("每管取样时点", "5")
    c.metric("默认阴极库存上限", "12 管")
    st.warning("旧 v7 的 168 条原始轨迹未恢复。本重建版不包含这些结果，也没有重新运行 benchmark；不能用重建代码声称复现了旧性能结论。")
    st.markdown("**流程**：确定允许的条件 → 首批覆盖各阴极 → 执行每管五点取样 → 导入校准后的 HPLC 产率 → 拟合 GP → 推荐下一批整管条件 → 重复。")
    st.dataframe(pd.DataFrame({"环节": ["一次实验", "数据点", "初始覆盖", "后续推荐", "真实实验", "benchmark"], "本版规则": ["一管对应一个非时间配方", "15 管 × 5 时点 = 75 个观测，仍为 15 管", "coverage 方法仅在首批覆盖 / 平衡阴极", "在全部剩余可行配方中推荐，没有持续阴极配额", "只显示已测值；未知最高产率不画为已知 goal", "仅接收完整五点曲线数据；真值只由评估器使用"]}), hide_index=True, use_container_width=True)
    st.markdown("**使用入口**")
    st.markdown("- **实测 SMBO**：建立项目、导出整批条件与 HPLC 模板、校验并回填结果。\n- **benchmark 配置**：准备未来要运行的方案，导出 JSON；打开页面不会运行任务。\n- **结果回放**：导入已完成的重建版记录，查看每次建议与揭晓、完整条件、遮蔽热图和优化曲线。")
    st.info("v6 与其既有 benchmark 保留为独立伴随包。v6 的端点数据不能补成 v7 的时间曲线，打开原 v6 工作台可继续查看原有结果。")
    with st.expander("模型与目标的含义"):
        st.dataframe(pd.DataFrame([{"字段": key, "说明": value} for key, value in {**MODEL_NAMES, **POLICY_NAMES}.items()]), hide_index=True, use_container_width=True)
        st.markdown("`endpoint` 只以 120 min 的产率作为下一批目标，GP 仍可利用已测的所有时点。`pareto` 和 `curve_nehvi` 同时考虑产率与更早停反应；两者算法实现不同。选定一管后推荐的是完整取样曲线，而不是五个独立采样实验。")


def _project_create(st: Any) -> None:
    from curve_opt.real import new_project
    from curve_opt.store import save_project, restore_project
    tab_new, tab_import = st.tabs(["新建项目", "恢复导出的项目"])
    with tab_new:
        name = st.text_input("项目名称", "电化学偶联 · 时间曲线", key="new_name")
        settings, seed = _settings_form(st, "new", real=True)
        with st.expander("导入 / 导出模型设置（纯 JSON）"):
            st.caption("支持本版内置模型的参数设置；不会加载任意 Python 代码、pickle 或外部权重。")
            preset = st.file_uploader("可选：项目设置 JSON", type=["json"], key="new_preset")
            if preset is not None:
                try:
                    loaded = read_json_bytes(preset.getvalue())
                    if loaded.get("schema") != "curve-settings-v7-rebuilt" or not isinstance(loaded.get("settings"), dict):
                        raise ValueError("不是本版设置文件。")
                    settings = loaded["settings"]
                    seed = int(loaded.get("seed", seed))
                    st.json(settings)
                    st.info("创建时使用此 JSON 设置，覆盖上方输入；创建前会进行完整校验。")
                except Exception as exc:
                    st.error(str(exc))
                    return
            _download(st, "下载当前模型与设备设置", {"schema": "curve-settings-v7-rebuilt", "settings": settings, "seed": seed}, "curve_settings.json", "settings_download")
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
                from curve_opt.real import validate_project
                validate_project(project)
                st.write({"名称": project.get("name"), "观测数": len(project["observations"]), "待测管数": len(project["pending"]), "原版本号": project.get("revision")})
                if st.button("保存为独立恢复副本", key="restore_project_button"):
                    path = restore_project(project, STORE_ROOT)
                    st.session_state["active_project_path"] = str(path)
                    st.rerun()
            except Exception as exc:
                st.error(f"无法恢复：{exc}")


def _feedback_section(st: Any, project: dict, history: bool = False) -> None:
    from curve_opt.real import observe_project, import_history
    from curve_opt.store import save_project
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
    from curve_opt.store import list_projects, load_project, save_project
    from curve_opt.real import propose_project, feedback_template
    st.title("实测 SMBO")
    st.caption("项目保存在本地 workbench_data/curve_projects；每次修改校验版本并备份。建议每轮下载 JSON，并复制整个目录到自己的备份位置。")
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
        st.caption("没有待测批次时，可以调整下一轮的模型、库存和设备设置；既有批次记录仍保留当时设置。")
        edited = st.text_area("编辑设置 JSON", value=json_text(project["settings"]), height=280, key=f"settings_edit_{project['project_id']}_{project['revision']}", disabled=bool(project["pending"]))
        imported = st.file_uploader("或导入 curve-settings-v7-rebuilt 设置文件", type=["json"], key=f"settings_import_{project['project_id']}_{project['revision']}", disabled=bool(project["pending"]))
        if st.button("校验并保存下一轮设置", key="settings_save", disabled=bool(project["pending"])):
            try:
                from curve_opt.real import update_settings
                overrides = read_json_bytes(edited.encode("utf-8"))
                if imported is not None:
                    preset = read_json_bytes(imported.getvalue())
                    if preset.get("schema") != "curve-settings-v7-rebuilt" or not isinstance(preset.get("settings"), dict):
                        raise ValueError("不是本版设置文件。")
                    overrides = preset["settings"]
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
        st.json(project.get("batches", []))
        st.caption("请检查实际推荐数、设备约束和采集分数诊断。所有 MC 增益为零时不能把确定性的排序结果解释成模型强烈偏好。")
    _real_charts(st, project)


def _benchmark(st: Any) -> None:
    from curve_opt.runner import validate_config, build_plan
    st.title("benchmark 配置")
    st.info("此页面只生成配置和运行说明，不启动任务。交付重建版时没有重跑 benchmark。")
    st.markdown("需要同一固定反应物体系下完整的 **配方 × 五时点** 产率表。分成两份 CSV：条件表含 recipe_id 与六项条件；曲线表含 recipe_id、nominal_time、yield_percent。每个配方必须有 40 / 60 / 80 / 100 / 120 min 五行。")
    st.warning("Nature 2021 既有端点表不足以提供这些曲线。不要插值制造时间轨迹再当作实测数据；缺失测量不能用 0 填充。")
    mode = st.selectbox("本次只比较哪一项", ["models", "initialization", "throughput"], format_func={"models": "不同模型", "initialization": "Random vs K-means 等初始化", "throughput": "batch 5 / 10 / 15"}.get, key="bench_mode")
    settings, seed = _settings_form(st, "bench", real=False)
    rounds = int(st.number_input("总轮数（包含初始化）", 1, 30, 7 if mode == "throughput" else 4, key=f"bench_rounds_{mode}"))
    repetitions = int(st.number_input("配对 seed 重复次数", 1, 1000, 10, key="bench_repetitions"))
    config = {
        "mode": mode, "model": settings["model"], "policy": settings["policy"],
        "initialization": settings["initial_method"], "initial_n": settings["initial_n"],
        "batch_size": settings["batch_size"], "rounds": rounds,
        "seeds": list(range(seed, seed + repetitions)),
        "fit_steps": settings["fit_steps"], "mc_samples": settings["mc_samples"],
        "domain": "device" if settings["device_mode"] else "free",
        "settings": {key: settings[key] for key in ["device_mode", "equal_area_confirmed", "devices", "slots_per_device", "share_temperature", "inventory"]},
    }
    if mode == "models":
        config["models"] = st.multiselect("待比较模型", ["random", *MODEL_NAMES], default=["random", "ordinary", "signed", "role_mix"], format_func=lambda value: "随机选管基线" if value == "random" else MODEL_NAMES[value], key="bench_models")
    elif mode == "initialization":
        config["initializations"] = st.multiselect("待比较初始化", ["coverage_random", "coverage_kmeans", "coverage_maximin", "free_random", "free_kmeans", "free_maximin"], default=["coverage_random", "coverage_kmeans"], key="bench_initializations")
    else:
        config["batch_sizes"] = st.multiselect("待比较每轮管数", [5, 10, 15], default=[5, 10, 15], key="bench_batches")
    st.caption("模型比较固定数据、初始化、配对 seed、每轮管数及总轮数；初始化是第 1 轮。初始管数独立固定，所以 batch=5 的方案也可先共同观察 12 管，再每轮增加 5 管。初始化比较改变起点，其余条件固定。")
    try:
        config = validate_config(config)
        planned = build_plan(config)
        st.success(f"配置结构有效：拟运行 {len(planned)} 条轨迹。本页尚未检查输入数据，也没有运行轨迹。")
        _download(st, "下载 benchmark 配置", config, "benchmark_config.json", "bench_config_download")
        st.json(config)
    except Exception as exc:
        st.error(f"配置暂不可导出：{exc}")
    st.markdown("**命令 1：只校验与规划**")
    st.code('python -m curve_opt.runner --conditions conditions.csv --data measured_curves.csv --config benchmark_config.json --output results_curve/my_plan', language="powershell")
    st.markdown("**命令 2：今后明确决定运行时**")
    st.code('python -m curve_opt.runner --conditions conditions.csv --data measured_curves.csv --config benchmark_config.json --output results_curve/my_plan --execute', language="powershell")
    st.caption("只有加上 --execute 才执行新的 benchmark；本次重建没有执行该命令。中断后按 README 使用 --resume，输入与源码必须一致。")
    a, b = st.columns(2)
    _csv_download(a, "下载条件表空表头", pd.DataFrame(columns=["recipe_id", *FACTORS]), "conditions.csv", "benchmark_conditions_template")
    _csv_download(b, "下载曲线表空表头", pd.DataFrame(columns=["recipe_id", "nominal_time", "yield_percent"]), "measured_curves.csv", "benchmark_template")
    st.markdown("**时间效率如何判断**：横轴用轮数，比较每周得到的结果；同时记录累计管数，避免隐藏大 batch 多用实验的收益。对时间曲线目标报告产率–时间 Pareto 与超体积；达到预先声明产率阈值所需时间也应单独报告。")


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
        st.json(event.get("diagnostics", {}))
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
    st.caption("导入重建版单次运行 JSON。页面只读取已有记录；没有结果时不补画模拟图。")
    uploads = st.file_uploader("选择一个或多个运行记录", type=["json"], accept_multiple_files=True, key="run_uploads")
    if not uploads:
        st.info("目前没有导入结果。请导入已有实测参考表运行记录或明确标注的合成预 benchmark 运行记录。旧 v7 的 168 条轨迹仍未恢复；页面不会自动生成或补造结果。")
        return
    valid = []
    for uploaded in uploads:
        try:
            raw = uploaded.getvalue()
            run = read_json_bytes(raw)
            normalize_run(run)
            valid.append((uploaded.name, hashlib.sha256(raw).hexdigest()[:12], run))
        except Exception as exc:
            st.error(f"{uploaded.name}：{exc}")
    if not valid:
        return
    selected = st.selectbox("回放哪条记录", range(len(valid)), format_func=lambda i: f"{valid[i][0]} · {valid[i][2].get('status', '?')} · seed {valid[i][2].get('seed', '?')}")
    name, digest, run = valid[selected]
    if run.get("status") != "completed":
        st.warning(f"运行状态：{run.get('status')}。可检查已保存的部分事件，但不能作为完整预算结果。")
    with st.expander("运行配置与状态"):
        st.json({key: run.get(key) for key in ["schema", "reference_kind", "world_id", "status", "seed", "config", "error", "provenance"]})
    _replay_charts(st, run, digest)
    if len(valid) > 1:
        st.subheader("已导入记录清单")
        st.dataframe(pd.DataFrame([{"文件": name, "状态": run.get("status"), "seed": run.get("seed"), "模型": run.get("config", {}).get("model"), "batch": run.get("config", {}).get("batch_size")} for name, _, run in valid]), hide_index=True, use_container_width=True)
        st.caption("以下比较会先检查相同数据、预算与控制变量，并只使用共同 seed。未完成、混杂或重复记录不会合成性能均值。")
        _comparison_chart(st, [run for _, _, run in valid])


def main() -> None:
    import streamlit as st
    st.set_page_config(page_title="反应优化工作台 · v7 重建版", page_icon="🧪", layout="wide")
    st.markdown("<style>:root{--primary-color:#238478;}h1,h2,h3{color:#243b50;}div[data-testid='stMetric']{background:#edf5f3;padding:14px;border-radius:4px;}section[data-testid='stSidebar']{background:#edf2f4;}</style>", unsafe_allow_html=True)
    st.sidebar.title("反应优化工作台")
    st.sidebar.caption("v7 · 时间曲线重建版")
    pages = {"工作台概览": _overview, "实测 SMBO": _real, "benchmark 配置": _benchmark, "结果回放": _replay}
    page = st.sidebar.radio("页面", list(pages))
    st.sidebar.divider()
    st.sidebar.caption("打开页面不会启动优化或 benchmark。每次实测推荐需要点击按钮；结果需校验后保存。")
    try:
        pages[page](st)
    except Exception as exc:
        st.error(f"页面未完成：{type(exc).__name__}: {exc}")
        st.caption("此错误不会自动启动重试或新的 benchmark。请记录错误文字，并检查 README 的依赖和操作步骤。")
