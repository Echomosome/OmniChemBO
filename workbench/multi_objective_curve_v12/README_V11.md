# Reaction Optimizer Workbench v11

V11 已完成本轮开发评测：**168 条轨迹全部完成、无失败，两种 hybrid 候选均未通过事先规定的改进门槛。** 按冻结协议，本轮不启动独立验证阶段，保留普通 GP、Adam240、原整曲线采集与 MC128 作为默认设置。

这次检验的是：在相同 GP、先验和采集目标下，进一步优化超参数训练，能否改善预测和实验推荐。新增的 Adam240＋L-BFGS 精修和揭晓前预测记录已接入界面；新增方法可以使用，但不标成已经验证更优。

## 本轮得到了什么

开发评测包含 8 个新参数世界、每个世界 3 次配对重复和 7 个方案，共 168 条完整轨迹。每次初始 12 管，随后 3 轮、每轮 10 管。普通 GP 和同管相关噪声 GP 都比较 Adam240、连续 Adam360、Adam240 后接最多 120 次目标函数评估的 L-BFGS 精修；另有普通 GP 的 MC512 对照。

两种 hybrid 的最终平均 HVR 都为 **0.0446046691**，与普通 GP 的 Adam240 和各自 Adam360 对照相同。HVR 越小越好；这里是开发世界上的平均值，并不表示模型参数、预测或所有逐轮轨迹相同。两个候选均未严格优于所有规定对照，选择收据因此为 `no_candidate`。没有独立验证结果，也不据此宣称普遍等效或稳定领先。

一次只读科学审计通过，错误数为 0，核对了 **504 份揭晓前预测证明、672 份逐轮证明、168 份终止证明**。完整解释见 [V11_CONCLUSIONS.md](V11_CONCLUSIONS.md)，检查范围及限制见 [V11_VALIDATION.md](V11_VALIDATION.md)。本轮未做 Windows 原生运行验证。

## 下载与启动

先下载主包。如果另有 `main_p02` 等主包补充文件，一起解压到同一父目录。按世界分开的原始证据包用于复核或重建研究记录，日常使用界面和阅读报告通常只需主包。所有包均为普通 ZIP，不用二进制合并；不要混用不同留档标签。

让 `reaction_optimizer_workbench_v11` 与旧 V9／V10 文件夹并列，并保留同一父目录下现有的 `.venv-workbench313`。双击 `START_V11_WINDOWS.bat`，打开 `http://127.0.0.1:8511`。启动器复用已有环境，启动本身不安装、升级依赖或自动重跑正式 benchmark。

若环境没有被自动找到，在 V11 项目目录的 PowerShell 执行：

```powershell
$env:WORKBENCH_PYTHON = (Resolve-Path ..\.venv-workbench313\Scripts\python.exe).Path
.\START_V11_WINDOWS.bat
```

尚未安装依赖时才使用 `SETUP_V11_WINDOWS.bat`。它优先选择普通 CPython 3.13，失败时尝试 3.12，并创建项目内 `.venv-v11`。无需删除旧环境。

新项目与任务分别保存在 `workbench_data/v11_projects`、`workbench_data/v11_jobs`。导入旧项目会创建新副本，并保留原模型设置。真实 SMBO 根据已经导入的实测数据推荐条件，不会把合成 benchmark 当成真实观测。

## 阅读与使用入口

| 路径 | 内容 |
|---|---|
| [V11_CONCLUSIONS.md](V11_CONCLUSIONS.md) | 本轮结论、负结果及解释范围 |
| [V11_VALIDATION.md](V11_VALIDATION.md) | 已完成检查与未验证事项 |
| [V11_RESEARCH_PLAN.md](V11_RESEARCH_PLAN.md) | 为什么进行这轮研究 |
| [docs/V11_PROTOCOL.md](docs/V11_PROTOCOL.md) | 冻结设计、筛选门槛和统计单位 |
| [docs/V11_FROM_SCRATCH.md](docs/V11_FROM_SCRATCH.md) | 从输入到 GP、训练、采集和评测的完整数学推导 |
| [docs/V11_FITTING.md](docs/V11_FITTING.md) | 训练目标、算法、预算与预测数学 |
| [docs/V11_WORKBENCH.md](docs/V11_WORKBENCH.md) | 界面操作与配置 |
| [v11_results/development/report/report.html](v11_results/development/report/report.html) | 可离线打开的完整开发报告、曲线、Goal 和条件回放 |
| [v11_results/development/selection_receipt.json](v11_results/development/selection_receipt.json) | `no_candidate` 及每项筛选门槛的记录 |
| [V11_DELIVERY.md](V11_DELIVERY.md) | 小包清单、留档、恢复和启动方法 |

本轮正式证据只位于 `v11_results/`。用户提供的 V10 冻结代码和开发 HTML 保存在 `provenance/v10_recovery/` 等来源目录；恢复这些材料不等于恢复或重新验证了 V10 最终独立验证记录。保留的 V10 说明仍属于旧版本。

评测数据是固定反应物、完整候选池上的**合成时间曲线**；输入为操作条件、时间和电极类别，**不是 DFT 描述符**。初始 12 管覆盖电极，之后每轮 10 管不设电极配额。合成评测中的全局最高产率 Goal 来自已知参考表；真实 SMBO 中没有已知的全局最高产率，界面不会伪造这个 Goal。
