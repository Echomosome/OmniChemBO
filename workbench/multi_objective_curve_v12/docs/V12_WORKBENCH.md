# V12 工作台：分开比较 GP、训练与采集函数

V12 将普通、Role-mix、Signed 和联合条件–时间 GP 放回同一张比较矩阵。界面保留完整条件表、五时点曲线、逐轮遮蔽热图、Goal 以及真实实验 SMBO。读取页面、导入配置和查看报告不会自动拟合或运行 benchmark。

## 启动与版本隔离

将 `reaction_optimizer_workbench_v12` 与旧版文件夹并列。Windows 双击 `START_V12_WINDOWS.bat`，地址为 `http://127.0.0.1:8512`。启动器先使用 `WORKBENCH_PYTHON` 指定的解释器，再查找本版或相邻现有环境，包括父目录 `.venv-workbench313`；启动时不安装、不升级依赖。

只有没有兼容环境时才使用 `SETUP_V12_WINDOWS.bat`，优先普通 CPython 3.13，次选 3.12；依赖仍是 `requirements-v7.txt` 中固定的版本。没有要求改用 3.13t。

V12 项目保存于 `workbench_data/v12_projects`，后台任务保存于 `workbench_data/v12_jobs`。导入 v7 / v9 / v10 / v11 项目会新建 V12 副本，生成新 ID，保留原策略、训练预算、观测、待测批次和设置历史。不会覆盖旧文件，也不会把已有项目自动换成新默认配置。每次保存有版本校验和不可变历史快照；建议每周下载项目 JSON 并备份数据目录。

## 四个独立层次

| 层次 | 界面选项 | 含义 |
|---|---|---|
| GP 结构 | ordinary、role_mix、signed、joint_time 等 | 条件和时点之间的相关性 |
| 拟合 | Adam 240 等 | 学习模型超参数的方式和预算 |
| 采集函数 | curve_nehvi、pareto、endpoint 等 | 如何评价下一批实验的预期收益 |
| 数值积分 | MC128 等 | 后验积分样本数；不是实验管数 |

默认新项目仍为 `ordinary + curve_nehvi + Adam240 + MC128`。这个默认值不是“V12 已证明它最佳”的声明。研究结论从随包报告读取，已有项目不会自动改变。

## 11 项研究预设

| GP | 整曲线 MC NEHVI | 整曲线 qLogNEHVI | 120 min qLogNEI |
|---|---|---|---|
| 普通 | `ordinary_curve240` | `ordinary_qlognehvi240` | `ordinary_endpoint240` |
| Role-mix | `role_mix_curve240` | `role_mix_qlognehvi240` | `role_mix_endpoint240` |
| Signed | `signed_curve240` | `signed_qlognehvi240` | — |
| 联合条件–时间 | `joint_time_curve240` | `joint_time_qlognehvi240` | — |

另有 `random` 全剩余候选池随机对照。十个 GP 预设都固定 Adam240、MC128；Random 不拟合 GP，也不使用 MC 样本，记录中的相同预算字段只是统一配置格式。

主矩阵的八项都以五时点产率–时间折中为目标：同一 GP 下比较两种采集函数，同一采集函数下比较四种 GP。两个终点对照优化 120 min 产率，虽然也记录全部五点、使用相同评价器，但目标不同，不应当据此直接宣称某一采集函数普遍更好。

Role-mix 在当前空间按操作因素与电极类别分块；不是把分子 DFT 描述符方案原样迁移。输入是五个归一化操作变量、时间和电极类别，电极类别在模型内部编码；本版不会生成或伪造 DFT 描述符。

历史预设仍可选，包括 role_add、role_product、time_fusion、tube_noise、平滑采集、RB 和 V11 训练精修。它们保留原有设置与兼容性限制，不属于 V12 正式 11 项矩阵。自定义 JSON 同样通过后端校验，非法组合会报错，不会暗中替换策略。

## 同一推荐接口

真实实验和界面 benchmark 都经过 `v12opt.strategy.propose_batch`，随后调用已经保留的科学实现。八项科学设置统一传递：

```python
model, policy, fit_steps, mc_samples,
tau_pp, chunk_size, fit_method, polish_evals
```

每批记录模型、采集、拟合预算、实际拟合诊断、预测及其用时。模型只接收已经揭晓的测量值。若有选中条件的预测，先保存揭晓前预测，再回填产率；Random 没有伪造的 GP 预测。

## 真实实验闭环

新建或恢复项目 → 核实条件空间、库存和共享电流约束 → 推荐并保存本批完整条件 → 导出五时点 HPLC 模板 → 填入校准产率 → 校验保存 → 下一轮。

一根物理管对应一个 `tube_id`；相同配方的重复实验也要有不同管号。每管要求 40、60、80、100、120 min 完整五点，不补零、不插值。可填 `actual_time`，训练使用真实采样时刻，候选预测仍使用名义网格。`yield_se` 当前只保存，不当作已知测量噪声。峰面积不能直接替代校准后的 `yield_percent`。

初始批可以覆盖各电极；初始化后在整个剩余可行池选点，不强制均分。真实设备模式仅施加库存、槽位、共享电流 / 温度等限制；电流密度用于共享电流排程前必须确认有效浸没面积一致。还有待测批次时不能再次推荐或更换策略。

真实实验不知道全空间最优值，因此不显示虚构 Goal；可以显示已有测量的 Pareto 点。

## 界面 benchmark

上传同一固定反应物体系的完整条件 CSV 和完整五时点产率 CSV。策略比较默认选择上述 11 项；也保留初始化比较和 batch 5 / 10 / 15 比较，此两类比较固定一个策略。

不同策略共享候选池、起点、配对 seed、轮数和 batch。默认首批 12 管、随后每轮 10 管、总 4 轮（含初始化）。通量比较默认显示 7 轮。策略页明确列出 GP × 采集矩阵和完整参数，避免将 Adam、MC 数或终点目标混为模型名称。

先点击校验完整数据与计划，再显式启动后台任务。读取页面和校验数据不会拟合。上传的完整测量表不额外添加合成噪声。表内 Goal 只表示该已知表的最优值，不能冒充真实未知全空间最优。

每条后台轨迹有独立进程和超时、原始 JSON、日志、轮次与终态证明。启动前核对源码、条件表和 spec 哈希；失败保留原始记录，不自动重跑。取消会停止后续轨迹，并在当前阶段结束或短时等待后终止进程。

结果页可展示本批完整条件，避免只显示编号。可读取旧版时间曲线记录，不能把历史端点数据补造成五点曲线。跨世界正式比较请看研究报告；普通回放比较要求同一冻结计划、相同数据与共同 seed。

## 正式研究报告

V12 只读取以下当前版本路径：

- `v12_results/development/report/report.html`
- `v12_results/heldout/report/report.html`

开发技术门槛读取 `v12_results/development/development_gate.json`：`proceed` 表示技术 / 资源检查允许进入验证；`stop` 表示未通过。开发阶段不按性能淘汰候选，也不据此选赢家；验证比较完整矩阵。

概览与研究报告页可读取 `v12_results/heldout/report/default_decision.json` 的正式推荐卡片：只接受 `formal_inference=true` 的本版记录，推荐变更必须属于同目标八项矩阵并有 Holm 合格列表支持。卡片仅展示报告结论；新建项目仍使用基线，用户需主动选择推荐预设，已有项目不自动修改。

缺报告时明确显示未完成，绝不以旧版报告冒充。V10 恢复报告仅在单独标记的历史下载区。正式报告中的合成世界是预 benchmark，不等于真实电化学 HPLC 数据；具体执行状态和结论以本版报告、审计记录与结论文档为准。

## 验证边界

`tests_v12/test_ui.py` 使用手写小表、模拟推荐 / 进程和 Streamlit AppTest 检查矩阵、参数传递、项目迁移、数据隔离、后台冻结计划、页面访问与报告路径。测试不运行模型性能 benchmark。本次环境为 Linux；AppTest 不是浏览器视觉验收，也不等于 Windows 原生启动验证。
