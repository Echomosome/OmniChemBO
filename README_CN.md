<div align="center">

# OmniChemBO

**面向化学反应优化的交互式贝叶斯优化可视化工作台与公开噪声鲁棒性基准套件**

[English README](README.md) | [中文说明](README_CN.md) | [研究总结](docs/RESEARCH_SUMMARY.md) | [基准索引](benchmarks/README.md)

</div>

---

## 项目简介

**OmniChemBO** 汇集了两套基于 Streamlit 构建的**交互式化学反应贝叶斯优化可视化平台**，以及 **10 个基于公开反应数据集构建的可复现理论/鲁棒性基准模块**（完全基于公开开源数据集，**不含任何未公开湿实验数据**）：

1. **交互式可视化优化工作台（`workbench/`）**
   - **固定底物单目标工作台（`workbench/fixed_substrate_v6/`）**：六页面 Streamlit 平台，支持普通 Matérn 5/2 GP、组分混合核（Role-Mix）GP、Signed GP；one-hot 与 DFT 描述符编码；`EI + Kriging Believer` 与 `qLogNEI`；`K-means` / `Random` 共享初始化；逐批可视化回放、CSV 条件/反馈导入导出及模型插件接口（`model_plugins/`）。
   - **整曲线多目标工作台（`workbench/multi_objective_curve_v12/`）**：覆盖普通、组分混合、Signed 与 Joint-Time GP，并对比自定义整曲线 `MC-NEHVI`、BoTorch `qLogNEHVI` 与终点 `qLogNEI`，内置合成时间曲线预评测框架。
2. **公开基准鲁棒性与替代模型探究套件（`benchmarks/01`–`10`）**
   - 全部建立在公开开源反应数据集上：**EDBO 28 项固定底物任务**（Shields 等，*Nature* 2021，9,379 条条件）与**独立酰胺偶联高通量（HTE）数据集**（Zhang 等，*Chem. Sci.* 2025，418 对严格留出底物）。
   - 累计超过 **400 万条配对轨迹**，系统量化观测标签噪声时机、可疑批次补救、采集策略消融、直接小样本 MLP 代理以及跨底物预训练 MLP 均值先验的加速边界与负迁移风险。

---

## 核心研究发现

![单周测量噪声时机不对称性与可疑批次补救](assets/fig1_noise_timing_remediation.png)

1. **测量噪声的时机不对称性（763,392 条轨迹，`04_weekly_noise_gradient`）**：早期加噪（如第 2 周 $\sigma = 20\text{ pp}$）主要拖慢搜索收敛（第 4 周额外发现差距 `+1.08 pp`，第 7 周收窄至 `+0.40 pp`）；而仅在末轮加噪虽不影响已测轨迹（发现差距增量 `+0.00 pp`），却易因虚高读数引发严重的“赢家诅咒”，使最终按最高读数遴选的误差暴增 **`+8.03 pp`**（按 GP 后验均值遴选亦恶化 **`+6.27 pp`**）。
2. **可疑批次补救策略（3,010,560 条轨迹，`05_noise_compensation`）**：第 2 周 $\sigma = 20\text{ pp}$ 加噪后，持续保留（`6.18 pp`）或延迟纳入（`5.93 pp`）会严重恶化最终 GP 均值遴选，而永久剔除可将误差压低至 **`1.53–1.59 pp`**。在后续永久剔除前提下，紧邻下一批是否沿用加噪推荐仅差 `+0.009 pp`（95% 区间 `[−0.096, 0.120] pp`）。

![采集策略消融与预训练 MLP 均值先验](assets/fig2_acquisition_and_priors.png)

3. **采集策略与直接 MLP 代理（`06_exploration_dominance`、`07_mlp_surrogates`）**：70 管无噪下完整 `EI + KB`（`0.30 pp`）与后验均值门槛 EI（`0.31 pp`）远优于纯均值（`3.03 pp`）、纯方差（`4.02 pp`）和随机选点（`5.34 pp`），其选点以高均值为主导（42%～56% 落入均值前五）并兼顾方差探索。小样本直接以 MLP 替代 GP 无论无噪（`1.52–1.68` vs `0.29 pp`）还是持续加噪（`2.67–2.96` vs `0.97 pp`）均明显弱于普通 Matérn GP。
4. **跨底物预训练 MLP 均值先验的适用边界（`08`–`10`）**：将同族预训练 MLP 作为 GP 均值先验并配首轮 10 管自适应权重收缩，在 **前 30 管冷启动阶段** 可显著提速（EDBO 27 任务 `2.44 → 1.68 pp`；独立酰胺 HTE 418 对底物 `4.18 → 2.18 pp`，95% 区间 `[−2.05, −1.94] pp`）。但随预算增至 60～70 管，普通 GP 会逐步追平（酰胺第 70 管 `0.37` vs `0.05 pp`），且有 **79 / 418** 对陌生底物发生负迁移（最差 `1.95 → 16.43 pp`）。因此，在缺乏同族历史大数据集的相对长周期单反应优化中，简洁的 **`Matérn GP + EI + KB`** 在优化效率、噪声鲁棒性与实际可操作性上综合最佳。

---

## 快速上手

```bash
git clone https://github.com/Echomosome/OmniChemBO.git
cd OmniChemBO
pip install -r requirements.txt

# 启动固定底物 6 页面可视化工作台（v6）
cd workbench/fixed_substrate_v6 && streamlit run workbench_app.py

# 或启动整曲线多目标可视化工作台（v12）
cd workbench/multi_objective_curve_v12 && streamlit run workbench_v12.py
```

### 复现公开基准
各模块汇总结果与图表均已保存在 `benchmarks/*/report/` 中。如需从零重跑原始轨迹：
```bash
# 将共享的 28 个 EDBO 公开任务同步至 benchmarks/01..09/tasks/
python benchmarks/sync_shared_tasks.py

# （可选，用于模块 10）自动拉取并校验 SHA-1 的公开酰胺 HTE 数据集
python data/external_amide_hte/download_amide_hte.py
```

全部公开数据集来源与第三方许可证见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)，数学细节与完整结论见 [docs/MODEL_MATH.md](docs/MODEL_MATH.md)、[docs/V12_MATH_FINAL.md](docs/V12_MATH_FINAL.md) 与 [docs/RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md)。
