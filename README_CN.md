<div align="center">

# OmniChemBO

**面向化学反应优化的交互式贝叶斯优化可视化工作台与公开噪声鲁棒性基准套件**

[English README](README.md) | [中文说明](README_CN.md) | [研究总结](docs/RESEARCH_SUMMARY.md) | [基准索引](benchmarks/README.md)

</div>

---

## 项目简介

**OmniChemBO** 在应用层提供**统一单窗口 Streamlit 可视化平台（`app.py`）**，将所有代理模型、采集函数、交互式工作台以及 **10 个基于公开反应数据集构建的可复现理论/鲁棒性基准模块**完整整合在一个窗口内（完全基于公开开源数据集，**不含任何未公开湿实验数据**）：

1. **统一可视化应用平台（`streamlit run app.py` · `omnichembo_ui/`）**
   - **总览与模型注册中心（Overview & Model Registry）**：集中检索 7 类代理模型、7 类采集策略、10 套公开基准与运行环境能力，动态展示核心定量结论图表。
   - **实时 BO 与噪声补救演练场（Live BO & Noise Playground）**：直接在 **28 个 EDBO 公开反应任务** 上实时运行配对闭环仿真，同屏对比普通 Matérn 5/2 GP、Role-Mix GP、跨底物预训练 MLP/Ridge 先验（固定收缩 $\alpha=0.5/1.0$ 与自适应 $\hat\alpha$）、直接小样本 MLP（固定/重训隐层）与随机基线，支持自由注入单周/持续/系统偏移/单点异常噪声并实时对比 5 种可疑批次补救策略。
   - **噪声鲁棒性与补救基准看板（Suites 01–05）**：交互式 10 档强度 $\times$ 7 周时机噪声热图、32 种子全因子 95% 置信区间森林图、时机不对称性曲线及 70 组可疑批次补救对比。
   - **代理模型与跨底物迁移基准看板（Suites 06–10）**：EI 均值/方差前 5% 重合分解、直接 MLP 与 GP 对比、EDBO 自适应权重 $\hat\alpha$ 演化，以及支持 SMILES 检索的 **418 对外部酰胺 HTE 负迁移散点探索器**。
   - **固定底物 SMBO 实战工作台（Studio v6）**：整合 `workbench/fixed_substrate_v6`，支持人机闭环推荐、CSV 回填模板导出与上传、后验均值±不确定度可视化、BoTorch（Signed / Role-Mix / Ordinary qLogNEI）与纯 SciPy 双后端无缝切换及自定义插件接口（`model_plugins/`）。
   - **整曲线多目标 GP 工作台（Studio v12）**：整合 `workbench/multi_objective_curve_v12`，探索 4 类 5 时点（40–120 min）合成动力学世界、产率–时间 Pareto 前沿、超体积遗憾（HVR）实时预览、`v7–v12` 运行记录 JSON 回放与完整数学规范。
2. **独立工作台入口（`workbench/`）**
   - 保留 `workbench/fixed_substrate_v6/workbench_app.py` 与 `workbench/multi_objective_curve_v12/workbench_v12.py` 独立运行入口，兼容原有本地后台任务与测试套件。
3. **公开基准鲁棒性与替代模型探究套件（`benchmarks/01`–`10`）**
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

# 推荐：一键启动统一单窗口可视化平台（整合所有模型、实时仿真、10 套基准与 v6/v12 工作台）
streamlit run app.py

# （可选）单独启动固定底物 v6 或整曲线多目标 v12 工作台
cd workbench/fixed_substrate_v6 && streamlit run workbench_app.py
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
