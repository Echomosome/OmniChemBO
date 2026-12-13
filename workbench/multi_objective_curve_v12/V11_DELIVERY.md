# V11：交付、留档与恢复

本版采用小主包和按阶段、世界分开的原始证据包。每包是可独立解压的普通 ZIP，大小上限为 **20,000,000 字节**，内部根目录统一为 `reaction_optimizer_workbench_v11`。不需要拼接文件或运行合并脚本。

本轮开发评测已结束：168/168 条轨迹完成、无失败，两个 hybrid 候选均未通过严格改进门槛，选择收据为 `no_candidate`。按冻结协议不启动独立验证阶段；默认仍为普通 GP、Adam240、原整曲线采集与 MC128。结论见 `V11_CONCLUSIONS.md`，检查范围见 `V11_VALIDATION.md`。恢复的旧文件仍保留原版标签，不作为 V11 新结果。

## 下载哪些文件

| 文件 | 内容与用途 |
|---|---|
| `标签_main.zip` | 代码、界面、说明、协议、报告及 CSV、冻结计划、审计、执行源码快照、测试源码与已有检查记录。通常先下载它即可使用界面和阅读结果。 |
| `标签_main_p02.zip` 等（若有） | 主包超出上限时产生的普通补充 ZIP，需要和主包一起解压。 |
| `标签_development_世界名.zip` | 该开发世界的输入、配置、原始轨迹、逐轮证明、预测揭晓前的 forecast 证明、终止证明、进程结果及日志。 |
| `标签_heldout_世界名.zip` | 同类的独立验证证据。若开发筛选没有合格候选，则不会虚构这些文件。 |
| `*_p02.zip` 等（若某世界较大） | 该世界证据的普通补充包；每个原始文件完整保存。 |
| `DELIVERY_RECEIPT.json` | 所有 ZIP 的文件大小、SHA256、各自单次 CRC 结果及实际保存的阶段状态。 |
| `*_validation.json` | 单个 ZIP 的验证附表；信息也包含在总收据中。 |

同一交付版本的所有包解压到**同一父目录**。V11 文件夹与原来的 V9/V10 文件夹并列，不放进旧版本里面。不要把不同留档标签的证据包混在一起。

每个原始文件只分配给一个 ZIP。主包中的 `DELIVERY_INDEX.json` 记录路径、SHA256 与所属包；每包也含唯一命名的 `delivery_manifests/*.json`。清单本身新增的索引和单包清单会明确标注，避免声称它们来自原始研究记录。

## 恢复材料与新研究分开标识

本次恢复的是用户提供的 `code_frozen_main(1).zip` 及 `v10_development_report(1).html`。其中 V10 冻结计划、旧模型代码、旧文档、原 HTML 和提取记录保留为来源证据。**这不等于恢复了 V10 最终独立验证原始记录。** 不重跑旧研究来冒充恢复证据。

V11 新研究只写入 `v11_results`，使用新冻结计划和新参数世界。构建器检查开发计划为 168 条轨迹；若筛选出 ordinary hybrid，则独立验证为 384 条，若选出 tube-noise hybrid，则为 480 条。人数、次数或成功率不由打包器推算成实验结论。

保留所有运行依赖：`v11opt`、`v11bench`、`v11workbench`，以及继承使用的 V10/V9/V8/curve/prebench 源码；同时保留 `docs`、`examples_curve`、`provenance`、各版测试目录、`validation_v10`、`validation_v11`、`v10_results` 和 `v11_results`。V10 目录标签保持原样，以免把旧记录误标成 V11。恢复包自带的旧 `DELIVERY_INDEX.json` 按其 SHA256 另存到 `provenance/delivery_indexes/`，避免被新交付索引覆盖。

最终包保留失败、超时、取消、未启动、部分写入及 `.tmp` 证据。虚拟环境、可重建缓存和字节码不装进 ZIP。根目录的 `pytest-of-*` 原始测试记录也保留。pytest 的内部 `current` 别名只记录映射，并保留真实目标；未知符号链接直接报出，不盲目跟随。允许范围以构建器常量为准，省略项逐个写入索引。

## 检查点与最终包的区别

1. **冻结后检查点**：保存已有代码、协议、计划、世界、来源和测试记录。还没运行的任务明确写为未开始。
2. **运行中检查点**：只读取一次外层状态。只有已经被外层返回为 completed、退出码为 0、raw 大小与 SHA256 匹配终止证明，并且逐轮及 forecast 文件匹配原始记录中哈希的轨迹，才归档为已完成。正在变化的轨迹与控制台日志暂不复制，省略的 run ID 会列出；它们仍保留在工作区，进入最终包。
3. **最终交付**：所有存在的冻结阶段都须终止，并为全部计划任务提供外层状态，包括失败、超时和未启动。若不存在独立验证阶段，则须有与开发计划和审计文件哈希一致的 `no_candidate` 选择收据；不得悄悄跳过已选候选的验证。

检查点只说明当时保存了什么，不能当成最终成功证明。归档中的状态取自读取时刻，因此即使研究继续运行，这份检查点也保持自身一致。

## 有界构建，不循环重试

构建器只处理文件，不运行模型、benchmark、模拟实验、报告生成、单元测试或科学审计。

- 每次使用新标签、新目录；已有同名目录会拒绝覆盖。
- 逐文件快照、计算 SHA256 和 deflate 大小，然后预先分包。每个单文件完整保存，不做二进制分片。
- 创建任何 ZIP 前检查各包预计大小，清单也计入；若单文件无法装入上限，直接报告具体路径。
- 快照时源文件变化会停止并报告路径，不自动重试。
- 每个 ZIP 只写一次，只执行一次有时间上限的 CRC，默认 120 秒。
- 失败会保留已完成 ZIP、快照、验证附表，并写 `BUILD_FAILURE.json`；不会清理原始证据或重新打包。

CRC 只检查归档是否可读，不能替代科学审计、统计证据或 Windows 运行验证。

## 构建入口

本次工作区脚本：

```bash
python3 /workspace/scratch/c75bca6413b2/v11_development/build_v11_delivery.py --checkpoint v11_frozen_checkpoint
```

运行中或开发完成后，用不同标签创建新检查点，例如 `--checkpoint v11_development_complete`。已保存的同名目录不能再次使用。

最终构建：

```bash
python3 /workspace/scratch/c75bca6413b2/v11_development/build_v11_delivery.py --final --label v11_final
```

默认输出：`output/v11_packages/<标签>/`。最终构建要求根目录存在且非空：`README.md`、`V11_DELIVERY.md`、`workbench_v11.py`、`START_V11_WINDOWS.bat`、`V11_CONCLUSIONS.md`、`V11_VALIDATION.md`。检查点仅要求前四项。

脚本也随包保存在 `validation_v11/helpers/build_v11_delivery.py`。从解压后的项目目录调用该副本时，明确指定目录：

```powershell
python .\validation_v11\helpers\build_v11_delivery.py --project . --output ..\v11_packages --checkpoint my_unique_checkpoint
```

## 启动界面

先阅读主包 `README.md`。将 `reaction_optimizer_workbench_v11` 解压到旧版本旁边，保留相邻的 `.venv-workbench313`。双击 `START_V11_WINDOWS.bat`，打开 `http://127.0.0.1:8511`。启动脚本只启动界面，不会自动重跑正式 benchmark。

若双击后提示找不到环境，可在项目目录的 PowerShell 明确指定已有解释器：

```powershell
$env:WORKBENCH_PYTHON = (Resolve-Path ..\.venv-workbench313\Scripts\python.exe).Path
.\START_V11_WINDOWS.bat
```

只有尚未安装依赖时才运行 `SETUP_V11_WINDOWS.bat`：它先尝试普通 CPython 3.13，再尝试 3.12，并在项目内创建 `.venv-v11`。现有虚拟环境和旧结果都不用删除。脚本保留窗口和错误信息，安装失败后应保留输出，不要反复重新安装。

解压后的主要路径如下。本次开发报告位于 `v11_results/development/report/report.html`，可离线打开；本轮没有独立验证报告。

| 路径 | 内容 |
|---|---|
| `README.md`、`V11_CONCLUSIONS.md`、`V11_VALIDATION.md` | 入口、结论及验证范围 |
| `docs/` | 冻结协议、数学原理及操作说明 |
| `v11opt/`、`v11bench/`、`v11workbench/` | 优化器、评测流程、界面 |
| `v11_results/development/` | 开发阶段计划、选择收据、统计报告及原始轨迹 |
| `v11_results/heldout/`（仅实际执行时） | 独立验证阶段证据 |
| `v11_results/validation/`、`validation_v11/`、`tests_v11/` | 原始检查日志、检查辅助源码及测试源码 |
| `provenance/`、`v10_results/` | 恢复材料与历史来源，保留旧版标签 |
| `DELIVERY_INDEX.json`、`delivery_manifests/` | 文件归属包、大小和哈希索引 |

## 当前构建器验证状态

已完成一次 AST 与纯内存 helper sanity，8 项记录检查通过：AST、小文件分包、路径互不重复、单文件超限拒绝、raw/round/forecast/tmp 按世界归属、未匹配证据保留、分析快照纳入主包、根目录允许范围。该检查未执行模型、未创建归档、未运行 CRC。

- 被检查脚本 SHA256：`843ee38648d0e216c3065b878f8f0ac7a950e85b9047e71cccfff715f45c48e2`。
- 原始输出：`v11_results/validation/delivery_helper_sanity.log`。
- 调用记录：`v11_results/validation/delivery_helper_command.json`。

随后 `v11_code_frozen` 检查点已单次构建完成：340 个原始文件，9 个 ZIP（1 个主包、8 个世界包），各包单次 CRC 均通过。主包大小 5,229,300 字节，SHA256 为 `30f4b4c44df80e30494894ff98fcbc4bcd439bf3402475cedd3b2e529d3e4553`。9 个 ZIP、总收据及9份单包验证附表共19份文件已经留档。

这些事实说明冻结检查点可读且已经保存，不代替最终包自身的检查。现在开发研究已完成：168/168 条轨迹完成、无失败，一次只读审计通过，错误数为 0，核对了 504 份 forecast、672 份 round 和168份 terminal 证明。两个候选未通过严格改进门槛，因此按协议不启动 heldout，不是漏跑后续任务。

最终包的文件数量、大小和 CRC 结果以最终 `DELIVERY_RECEIPT.json` 为准，本文不预填尚未生成的归档结果。未做 Windows 原生运行验证，也不宣称新模型领先。后续交付各使用自己的独立收据，不重做已完成检查；本文状态更新不改写已保存的冻结包。
