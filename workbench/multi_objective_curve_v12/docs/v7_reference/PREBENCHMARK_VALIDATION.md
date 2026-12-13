# 本轮预 benchmark：验证记录与边界

日期：2026-10-04。本文区分旧版留存测试、本轮已执行检查与最终交付检查。本文编写过程只读取已有日志，没有启动测试、拟合或 benchmark。

## 本轮实际完成的功能检查

| 检查 | 已有日志结果 | 证据 |
|---|---:|---|
| 合成世界、噪声与生成器契约 | 12 passed，1.88 s | `prebenchmark_results/worlds_unit.log` |
| 预 benchmark runner 契约 | 5 passed，2.03 s | `prebenchmark_results/runner_unit.log` |
| 含噪声回放、遮罩、配对与旧记录兼容 | 5 passed，0.76 s | `prebenchmark_results/ui_unit.log` |
| 历史嵌套归档解包工具：解包一次，再确认相同文件不重写 | 两次返回码均为 0；原始字节一致；没有运行 benchmark | `prebenchmark_results/restore_validation.json` |

以上前三项是本轮 **22 项功能检查**。它们验证数据与程序契约，不能代替性能比较。dashboard 检查使用手写数值，确认默认图不会把潜在真值当作模型收到的含噪声反馈。

`validation/`、根目录 `VALIDATION.md`、既有 `validation_gp_acquisition.log` 属于用户上传的 **原始 v7 重建版留存材料**，其中 51 项是当时分组检查的汇总。本轮没有将它们作为“重新完整运行 51 项”的证据，也不能把原先的界面检查算作本次截图验收。

## 本轮环境

实际运行平台为 Linux、Python 3.12.14、CPU、float64，每个工作进程限制为 1 个计算线程。运行记录的 `runtime` 保存平台信息；完整包版本见 `prebenchmark_results/environment/runtime_freeze_full.txt`。核心实际版本为 Torch 2.8.0+cpu、GPyTorch 1.14、BoTorch 0.15.1、NumPy 2.3.5、Pandas 2.2.3、SciPy 1.17.0。

安装过程没有隐藏失败：

- `prebenchmark_results/environment/dependency_install_initial_failure.log` 保留最初下载哈希不符的失败，不能当作安装成功记录。
- `prebenchmark_results/environment/torch_verified_install.log` 记录后续官方 CPU wheel 安装成功。
- `prebenchmark_results/environment/dependencies_pypi.log` 记录其余依赖安装结果。

本轮没有在 Windows 本机或用户的 Python 3.13 环境执行。历史模拟 Windows 文件占用错误的测试不等同于 Windows 原生验证。当前环境缺少可用的 headless browser，因此没有声称完成浏览器截图、像素布局或交互图表的视觉渲染 QA。

## 资源筛选、性能评测和异常记录

开发试跑位于 `prebenchmark_results/pilot/`，使用独立场景 `transient_degradation_w31415`；正式冻结计划位于 `prebenchmark_results/campaign/frozen_plan.json`，使用 world seed 27182。开发试跑与正式评测不混合排名。

真正的 BoTorch qLogNEHVI（`policy=pareto`）在开发试跑中超过 **150 s** 的硬限时，尚未完成首个自适应轮。正式评测开始前已按资源预算将它排除：这是**计算成本限制，不是收敛性能失败，也不是低产率证据**。原始 `pilot/ordinary_pareto.json` 仍保留最后落盘的 `running/acquisition` 状态；外层 `pilot/pilot_status.json` 与 `pilot/README.md` 明确记录超时，未伪改为 completed。

正式评测曾发现一条原始 record 落盘异常：

`induction_regime_w27182__ordinary__curve_nehvi__coverage_maximin__q5__r7__free__s6100`

这条记录已根据**原始临时文件中严格可解析、已完整序列化的前缀**恢复到独立 sidecar。恢复得到原始14个事件、7轮指标；完整条件、潜在真值、带噪声观测仍取原先完整JSON。原文件、临时文件、标准输出与副本均保留。没有重跑或重算来填补结果，也没有覆盖原证据。一次只读审计验证了恢复来源并纳入分析；并非仅凭进程exit code 0认定完成。最终落盘状态与stdout不一致的根因尚未确定。

最终性能结果属于四类冻结合成场景的算法预评测。它们不能表述为真实电化学实验结果，也没有恢复旧 v7 未随附件提供的历史轨迹。

## 归档失败与改用 ZIP

两次不同阶段的 XZ checkpoint 失败都留有具体证据，没有进入 archive validation 循环：

| 阶段 | 实际失败 | 最终包内证据路径（validation/archive_failures/） |
|---|---|---|
| 150 checkpoint | 一次完整性检查报压缩流缺少结束标记；`validation_attempts=1`、`retry=false` | `checkpoint_150_failure.json` |
| 300 checkpoint | GNU tar 写入阶段报告目录在读取时变化，退出码 1；没有继续完整性检查，`retry=false` | `checkpoint_300_failure.json`、`checkpoint300_console.log` |

150 阶段之前还有一次 Torch 临时目录在复制期间消失的错误，见 `validation/archive_failures/checkpoint_150_prior_copy_error.json`；排除动态临时目录后仅作一次修正复制。这与重复运行 benchmark 无关。

中间 `reaction_optimizer_v7_prebench_checkpoint_200.zip` 的一次检查已有记录：744 个文件、53,061,208 bytes、`bad_member=null`，见 `validation/archive_failures/checkpoint_200_validation.json`。**这是中间包验证，不是最终包验证。** 最终交付采用普通 ZIP；最终结果使用独立记录，不能沿用中间包或旧版结果。

## 最终已完成的记录检查

| 项目 | 实际结果 | 证据 |
|---|---|---|
| 一次sanity check | 60秒硬上限；退出码0，passed；检查Python语法、核心导入、2160配方、编码形状与12管首批；不拟合、不benchmark | `prebenchmark_results/final_sanity_check.json` |
| 一次只读完整性审计 | 22.27秒，180秒上限；452条全部访问；原始completed 451，原始running 1；经验证后completed 451＋completed_recovered 1；错误0、缺失0、无未完成科学轨迹 | `prebenchmark_results/campaign/final_record_audit.json`及同名`.log` |
| 审计覆盖 | 冻结计划与列出的科学源码摘要、场景摘要、初始与噪声配对、全池选择、事件顺序、已观测样本数、设备排程、HV与阈值复算；64659次逐项判断 | 同上；这不是64659个独立测试 |
| 报告生成 | 完整六组比较：models/ablation/initialization/throughput各10seed，policy 3seed，device 5seed；每组四个固定场景 | `prebenchmark_results/campaign/report/comparison_coverage.json` |
| 最终ZIP | 压缩完成后仅执行一次有180秒上限的CRC检查，不做失败重试；实际结果、成员数、大小和SHA-256记录于随附外部receipt | `reaction_optimizer_v7_prebenchmark_complete_validation.json` |

本文件在封包前写入，ZIP自身的SHA-256及封包后校验结果不能在ZIP内自引用。请以同名外部validation JSON及交付说明为准；不沿用中间包结果。

审计SHA-256：`ef3a59facb88c123d392bb5e945d63b5df1cfa2cfb46e092a91bb3f537b9d82f`。

异常记录的文件名均以上述完整run_id开头；相对campaign目录：

- 原始记录：`runs/<run_id>.json`，SHA-256 `9cd9fec51bc8b82ee9073b8e294655e058d179f9799a2b70a1597b215c08bcf5`。
- 原始临时文件：`runs/<run_id>.json.df77fb33ab234a1b900434300cb26a9b.tmp`，SHA-256 `5c50a0fb930316770398d9e42a933193e7266c60a98083cea97782d3d982624c`。
- 独立恢复文件：`recovered_runs/<run_id>.json`，SHA-256 `c7d1bc23249ee2040ab13c4f73c4a4862186afcb72503e5247d63202584fbf33`；状态为`completed_recovered`，终止时间戳和末端RSS未知，保留null。
- 原始字节副本：`recovery_evidence/<run_id>/`。临时文件另存`.bin`，原`.tmp`也保留。
- 恢复命令记录：`recovery_creation.log`。恢复脚本只允许该固定来源、拒绝覆盖，不会重跑模型。

主报告保留原始与恢复后状态两列。通量敏感性分析整组排除seed6100的四个场景、三种batch，保留9个完整配对seed；均值顺序不变，但q5−q10第7轮HVR区间开始跨零，具体见结论文档与`sensitivity_paired_differences.csv`。

执行过的命令：

```text
python sanity_check.py
python -m prebench.recover_record --root prebenchmark_results/campaign
python -m prebench.audit_records --root prebenchmark_results/campaign --output prebenchmark_results/campaign/final_record_audit.json --max-seconds 180
python -m prebench.report --root prebenchmark_results/campaign --output prebenchmark_results/campaign/report
```

这些检查未新增benchmark、拟合或模拟。源码摘要审计只覆盖冻结清单明确列出的文件；记录审计核对可见输入与事件，模型没有读取未揭晓目标的语义隔离另由源码审查和契约检查支撑。没有声称Windows原生测试或浏览器像素验收通过。
