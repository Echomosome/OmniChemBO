# Reaction Optimizer Workbench v10

v10 在保留 v9 基线实现的基础上，比较同管相关测量误差模型与整曲线采集的条件解析积分。新模型和采集策略已接入界面、真实实验 SMBO 与统一 benchmark 入口。

本轮的研究协议在开发运行前固定。开发结果用于选出一个候选；随后使用独立参数世界验证，不能将开发成绩当成最终证明。正式成绩与结论以 `v10_results/heldout/report/` 为准；若该阶段未满足预设执行条件，应阅读最终交付说明，不能把缺失阶段解释为通过。

## Windows 启动

把 `reaction_optimizer_workbench_v10` 与原 v9 文件夹并列放置，双击 `START_V10_WINDOWS.bat`。它支持复用旁边的 `.venv-workbench313`，也支持设置 `WORKBENCH_PYTHON` 指向现有 `python.exe`。

没有已安装依赖的环境时，先运行 `SETUP_V10_WINDOWS.bat`。普通 CPython 3.13 可使用本项目固定依赖；本次交付的功能和性能检查在 Linux / Python 3.12 / CPU 上执行，并非 Windows 原生验证。

界面使用本机端口 8510。v10 项目与后台任务独立保存在 `workbench_data/v10_projects` 和 `workbench_data/v10_jobs`。导入旧项目会建立新副本，不覆盖原文件。

## 从哪里开始读

- `docs/V10_FROM_SCRATCH.md`：从实验输入、GP、采集到 benchmark 与统计解释。
- `docs/V10_PROTOCOL.md`：固定研究问题、160 条开发与 576 条留出计划、选优与停止规则。
- `docs/V10_TUBE_NOISE.md`：同管噪声矩阵、训练、潜在后验与数学约束。
- `docs/V10_RB_MATH.md`：整曲线硬超体积与五坐标条件解析积分。
- `docs/V10_WORKBENCH.md`：界面操作、迁移与真实 SMBO 数据格式。
- `V10_DELIVERY.md`：文件分包、检查点与证据归档方式。

## 本轮的实验合同

固定反应物，2160 个配方；每管在 40、60、80、100、120 min 取样。首轮 12 管覆盖四种电极，此后每轮 10 管，初始化后没有电极配额。四轮共 42 管、210 个观测。模型只看到已测数据；全池真值与最高产率 Goal 只供评估。

本轮输入是条件、时间与电极类别，不是 DFT 描述符；测试数据是四种解析曲线家族的合成参数世界，不是真实化学或 HPLC 实测。新噪声模型的收益如被验证，也仅支持所测试的噪声假设。

## 代码和结果

`v10opt/strategy.py` 是界面与 benchmark 共用入口。旧组合直接委托原 v9；新增 `tube_noise` 与 `curve_rb`。`v10bench/` 负责固定计划、有限时执行、只读证据审计、选优收据和报告。

默认方案仍保留 ordinary / curve_nehvi / MC128 / 240 步。候选尚未获得适用范围内的验证时，不因其名称更新而自动替代基线。原始错误、超时和未完成记录均保留。

所有分包解压到同一父目录，合入同名 `reaction_optimizer_workbench_v10` 文件夹；它们是普通独立 ZIP，不需要二进制拼接。主包可启动界面并阅读现有报告，证据包用于逐条核查和离线重建报告。不要重新执行 benchmark 只是为了查看报告。
