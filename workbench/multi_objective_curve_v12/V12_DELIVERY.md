# V12：交付、留档与恢复

本版使用小主包和按阶段、世界分开的原始证据包。每个包都是普通 ZIP，大小不超过 **20,000,000 字节**，内部根目录统一为 `reaction_optimizer_workbench_v12`；不用拼接文件或运行合并程序。

V12 的主比较矩阵是 4 种 GP × 2 种整曲线采集策略，另加 2 个终点 qLogNEI 对照和 Random，共 11 个方案。开发计划 44 条，实际 11 条 completed、4 条 timeout、6 条 cancelled_stop、23 条 not_started_stop，整个阶段耗时 1,236.2236 秒。观察到硬超时后，操作员停止整个阶段；首次超时触发停止是操作决定，不是冻结协议中的自动首错停止规则，具体记录保存在 `v12_results/development/operator_resource_stop.json`。

一次只读审计返回 `incomplete`、exit 2：计划44、访问21、缺少23、错误数0；这只说明已有记录没有被该审计检出完整性错误，**不等于完整 benchmark 通过**。开发门槛为 `stop`，原因为 `incomplete_or_invalid_development`，运行时间估计为 null。528 条独立验证未启动；不据已有子集给 GP 排名，也不更换默认模型。结论详见 `V12_CONCLUSIONS.md`、`V12_VALIDATION.md`。

## 下载清单

| 文件 | 内容 |
|---|---|
| `标签_main.zip` | 程序、界面、文档、冻结计划、统计报告、CSV、审计、测试源码与已有检查记录。通常先下载主包即可使用程序和阅读结果。 |
| `标签_main_p02.zip` 等（若有） | 主包超过大小预算时生成的补充普通 ZIP，须和主包一起解压。 |
| `标签_development_世界名.zip` | 该开发世界的输入、运行配置、原始轨迹、逐轮证明、揭晓前预测证明、终止证明、进程结果与日志。 |
| `标签_heldout_世界名.zip` | 同类独立验证原始证据；只在真实执行后存在。 |
| `*_p02.zip` 等（若有） | 同一证据组过大时的普通补充 ZIP；单文件完整保存。 |
| `DELIVERY_RECEIPT.json` | 每个 ZIP 的大小、SHA256、单次 CRC 结果和实际保存的阶段状态。 |
| `*_validation.json` | 单个 ZIP 的验证附表；总收据也包含同样信息。 |

所有包解压到同一父目录，使 V12 文件夹与 V11 等旧版并列。不要放进旧文件夹，也不要混用不同交付标签。

每个原始文件只进入一个 ZIP。主包的 `DELIVERY_INDEX.json` 记录文件路径、SHA256 和所属包；每包含其唯一的 `delivery_manifests/*.json`。新生成的索引与清单明确标注，不称为原始研究证据。归档自己的 SHA256 写在外部收据，避免自引用。

## 保留范围

保留 V12 的优化器、benchmark、界面、协议、数学说明、测试源码和全部新结果；同时保留其依赖的历史源码与按原版本标记的来源文档。主要允许目录包括 `v12opt`、`v12bench`、`v12workbench`、`tests_v12`、`validation_v12`、`v12_results`，以及 V11/V10/V9/V8/curve/prebench 依赖、`docs`、`examples_curve`、`provenance`。

V11 的完整原始证据继续由 V11 已生成的不可变归档保存；V12 的 `provenance/v11_reference` 只保留摘要、报告、冻结计划、审计和检查记录，具体范围见其 `COPY_SCOPE.json`。这不删除、覆盖或重跑旧研究。

最终包保留新研究的失败、超时、未启动、部分文件与 `.tmp` 证据。可重建缓存、字节码、虚拟环境不打包。项目内 `pytest-of-*` 原始测试记录保留；pytest 的 `current` 符号别名只记录映射并保留真实目标，其他未知符号链接会明确报错。省略项逐个写入索引。

## 检查点与最终包

- **冻结检查点**保存已有代码、协议、计划、世界和检查记录，未运行任务明确记为未开始。
- **运行中检查点**只读取一次外层状态；仅归档已经返回 completed、进程退出码为 0、原始文件大小与哈希匹配终止证明，并有完整逐轮及适用的 forecast 证明的轨迹。Random 不生成 GP 预测证明。正在写入的轨迹与控制台暂不复制，遗漏 run ID 会列出，之后进入最终包。
- **最终包**要求所有已创建的冻结阶段结束，计划中的每个任务都有外层状态，包括失败或未启动。若开发门槛为 proceed，必须存在并完整记账 528 条独立验证任务；若为 stop，必须有与开发计划、审计及冻结源码相匹配的门槛收据，才能交付没有独立验证的版本。

检查点只证明该时刻保存了什么，不能代替最终结论。打包器只检查文件与元数据，不再次运行科学审计、模型拟合、模拟、报告或测试。

## 单次、有界构建

构建器先快照文件、计算 SHA256 和压缩大小，再规划分包。创建任何 ZIP 前检查大小预算，清单也计入。单文件超限、源文件在快照期间变化或已有同名输出目录时，直接报告具体路径，不自动重试。

每个 ZIP 只创建一次，随后只做一次 CRC，默认最多 120 秒。失败保留已有 ZIP、快照及验证记录，写入 `BUILD_FAILURE.json`，不清理原始证据、不循环重打包。CRC 只验证归档可读性，不代表统计有效、模型领先或 Windows 已验证。

构建脚本位于 `/workspace/scratch/c75bca6413b2/v12_development/build_v12_delivery.py`，最终包也包含其原样副本 `validation_v12/helpers/build_v12_delivery.py`。

```bash
python3 /workspace/scratch/c75bca6413b2/v12_development/build_v12_delivery.py --checkpoint v12_frozen_checkpoint
```

每次检查点使用新标签。最终构建入口为：

```bash
python3 /workspace/scratch/c75bca6413b2/v12_development/build_v12_delivery.py --final --label v12_final
```

默认输出 `output/v12_packages/<标签>/`。最终必需文件为 `README.md`、`V12_DELIVERY.md`、`workbench_v12.py`、`START_V12_WINDOWS.bat`、`V12_CONCLUSIONS.md`、`V12_VALIDATION.md`；检查点要求前四项。最终文件数量、大小与 CRC 均以实际生成的 `DELIVERY_RECEIPT.json` 为准。

## 使用入口

保留相邻的 `.venv-workbench313`，双击 `START_V12_WINDOWS.bat`，打开 `http://127.0.0.1:8512`。启动器不重跑正式 benchmark。详细使用方式见主包 `README.md` 与 `docs/V12_WORKBENCH.md`。

从 V12 项目文件夹打开 PowerShell，明确指定既有普通 Python 3.13 虚拟环境的启动命令为：

```powershell
$env:WORKBENCH_PYTHON = (Resolve-Path ..\.venv-workbench313\Scripts\python.exe).Path
.\START_V12_WINDOWS.bat
```

`WORKBENCH_PYTHON` 优先于自动搜索；该命令固定到相邻环境，不使用系统默认 3.13t，也不安装依赖。启动失败时保留完整窗口输出。`SETUP_V12_WINDOWS.bat` 只用于尚无兼容环境的情况；它用 `py -3.13` 创建本版 `.venv-v12`，依赖固定在随包的 `requirements-v7.txt`，不会迁移或覆盖旧项目。

实际读取冻结检查点的现有文件索引可确认：`v12_code_frozen_main.zip` 已包含启动器、`requirements-v7.txt`、V12 入口和全部继承的优化器源码。其余四个开发世界包保存原始世界输入，日常启动界面无需下载它们；对正式研究做原始记录复核时则需相应证据包。后续最终包使用自己的清单，若出现 `main_p02` 等主包补充件，必须一并解压。缺少世界包不会阻止真实 SMBO，缺少主包代码或既有 Python 依赖则会阻止对应功能运行。

这次仅阅读启动脚本、依赖清单、源码和已有交付索引；没有导入或拟合模型，没有重跑 benchmark，也没有打开 ZIP 做 CRC 或重新校验归档。Windows 原生执行仍未验证。

不完整开发描述报告已一次生成，路径为 `v12_results/development/report/report.html`，其 `complete=false`、`formal_inference=false`。报告生成退出码为0，但日志保留6次 `Mean of empty slice` 警告，不能称其无警告，也不能将报告生成成功当成完整研究通过。本轮不存在独立验证报告，界面按 `stop` 收据显示未启动。历史报告保留版本名。

## 构建器验证记录

构建器已完成一次 AST 与纯内存 sanity，11 项检查通过，耗时 0.053 秒。未创建归档、未导入 GP、未运行模型或 benchmark。被检查脚本 SHA256 为 `10b66f77e56604cb14552c2258ea6d13fe83605e34b6533c31c3b2ba4567a9c1`。原始输出与调用记录分别存于 `v12_results/validation/delivery_helper_sanity.log`、`delivery_helper_command.json`；后续真实归档检查各自只有一次 CRC。尚未生成的收据不预先声称通过。

构建前发现协议测试源码位于独立的 `tests_v12_protocol/`，因此仅补入允许目录。原 11 项 sanity 原始记录不修改、不重跑。变更后只执行一次针对该目录的 AST 允许范围断言，通过；记录为 `v12_results/validation/delivery_helper_allowlist_check.json`。当前脚本 SHA256 为 `270c9b4b809d2efe32f435fef76c0444bd9d22ee69658baaacf897d0c38ab416`。此次检查仍未创建归档或运行模型。

## 结果阅读边界

阅读 [docs/V12_LIMITATIONS.md](docs/V12_LIMITATIONS.md) 中的次要检验家族勘误及不完整矩阵展示限制。缺失组合不能当作零收益；回放须核对实际 `run_id`，避免把页面保留的前一张图视为未执行组合。最终文件数量和单次 CRC 只由最终 `DELIVERY_RECEIPT.json` 记录，在该收据生成前不声明最终归档验证通过。
