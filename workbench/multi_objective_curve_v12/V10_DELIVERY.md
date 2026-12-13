# v10：小文件交付与留档

本版从开始就采用“较小的代码/报告主包＋按阶段和世界分开的证据包”。每个文件都是普通 ZIP，内部根目录统一为 `reaction_optimizer_workbench_v10`；把需要的包解压到同一父目录即可，不需要二进制拼接或合并脚本。原 v9 交付包保持原样。

本文描述交付流程，不预先声明 v10 评测已完成或模型更好。科学结果以最终结论、统计报告和原始审计为准。

## 包的组成

| 包类型 | 内容 | 什么时候需要 |
|---|---|---|
| `*_main.zip` | 当前代码、界面、README、数学和协议、测试源码/日志、来源说明、统计报告、冻结计划、执行和分析源码快照、完整文件索引 | 使用界面、阅读结论和图表 |
| `*_main_p02.zip` 等（若存在） | 主包内容较多时的普通补充包；原文件仍各存一份 | 与所有 main 包一起解压 |
| `*_development_<world>.zip` | 对应开发世界的输入、spec、raw、逐轮和终止证明、外层结果、日志 | 复核或重建该世界的科学证据 |
| `*_heldout_<world>.zip` | 对应留出世界的同类证据 | 复核或重建该世界的科学证据 |
| `*_p02.zip` 等（若某世界较大） | 同一世界证据的普通补充包，按完整文件分配 | 与该世界其他部分一起解压 |
| `DELIVERY_RECEIPT.json` | 所有 ZIP 的字节数、SHA256 和单次 CRC 结果 | 核对收到的文件 |

每个原始文件只分配到一个 ZIP。原始 JSON、CSV、日志不会被切成需要重新拼接的字节片段。每包包含唯一命名的 `delivery_manifests/*.json`，解压多个包也不会互相覆盖这些清单。主包的 `DELIVERY_INDEX.json` 可以按原始路径查询所属 ZIP；ZIP 自身的 SHA256 放在外部 receipt 中，避免自指哈希。

默认每包小于 **20,000,000 字节**。构建器在创建 ZIP 之前，一边快照原始文件一边计算 SHA256 和流式 deflate 大小，预先分组并给清单预留空间。它不会先做一个大包再反复拆分重试。如果某个单文件压缩后仍超过限制，会明确报告该文件并停止，不悄悄生成超大包或切碎文件。

## 保留范围

保留 `v10opt`、`v10bench`、`v10workbench` 以及运行它们需要的 v9/v8/curve/prebench 模块；保留 `docs`、`examples_curve`、`provenance`、`tests_v10`、`validation_v10`，以及 `tests_prebench`、`tests_rebuild`、`tests_v8`、`tests_v9` 的原测试源码和已有记录。所有 `v10_results` 中的科学结果、测试日志、开发选择收据、执行快照和分析快照均在最终包范围内。

特别包括 `README_V10.md`、`validation_v10/diagnose_v9_zero_gain.py`、`v10_results/validation/v9_zero_gain_diagnosis.json` 和 `v10_results/rb_acquisition_validation.log`。这些文件存在时按原字节保存，不重新生成或执行。

排除可重建缓存、虚拟环境和未列入允许范围的旧大型结果目录。科学或测试目录中的 `.tmp` 失败证据保留。pytest 的 `current` 内部链接若出现在允许目录中，记录链接映射，同时保留实际目标文件；不盲目遍历未知符号链接。其他来源文件与旧版归档通过 provenance 引用，不在本次打包时重新运行旧研究。

## 三个留档时点

1. **冻结代码检查点**：有冻结计划后立即保存代码、协议、世界与测试记录，尚未产生的结果不伪装为已完成。
2. **开发完成/中期检查点**：状态只读取一次。只有外层 outcome 为 completed、进程退出码为 0，且 raw 的大小/SHA256 与终止证明一致的轨迹，才连同逐轮证明归档为完成。未完成或失败的轨迹留在工作区，检查点索引明确列出省略的 run ID。
3. **最终交付**：现有冻结阶段必须终止，并为每个计划任务记录结果，包括失败、超时、取消和未启动条目。最终包保留所有这些证据及临时文件。若开发门未通过而没有留出阶段，应交付已有开发证据并在结论中明确说明，不伪造留出结果。

每次构建使用独立标签和目录，禁止覆盖前一检查点。文件在快照过程中发生变化会报出具体路径；不自动重试，也不改写科学记录。每个 ZIP 仅执行一次有时间上限的 CRC；失败时保留已完成的 ZIP、receipt 和快照，同时写入 `BUILD_FAILURE.json`。

## 构建入口（由本次工作流显式调用）

源脚本位于项目上一级的 `build_v10_delivery.py`，最终也会作为 `validation_v10/helpers/build_v10_delivery.py` 收录。构建器只读取/保存文件，不运行模型、benchmark、实验模拟、报告生成或单元测试。

```bash
python3 /workspace/scratch/c75bca6413b2/v10_development/build_v10_delivery.py --checkpoint v10_frozen_checkpoint
```

开发后以新的标签再次保存，例如 `--checkpoint v10_development_checkpoint`；这不是重跑研究。

最终显式调用：

```bash
python3 /workspace/scratch/c75bca6413b2/v10_development/build_v10_delivery.py --final --label v10_final
```

默认输出为 `output/v10_packages/<label>/`。每个 ZIP 的 CRC 时间上限默认 120 秒，可用 `--crc-timeout-seconds` 明确指定。最终构建不要求审计或模型比较的结果有利，只要求如实完成交付所需文件；CRC 通过仅说明归档可读。

## 当前脚本验证记录

下面仅记录一次 AST 与纯内存 helper fixture；不包含归档构建、CRC、模型或性能 benchmark。正式归档的验证由各自 receipt 另行记录。

```json
{
  "passed": true,
  "checks": [
    "AST",
    "bounded small-file partition",
    "disjoint original paths",
    "oversized single-file refusal",
    "raw/round/tmp world routing",
    "unmatched evidence retained",
    "analysis snapshot in main",
    "root allowlist"
  ],
  "source_sha256": "77a15327f937273381724c604f704b153020d64a2222dddd77749c63784d56e6",
  "model_runs": 0,
  "archive_writes": 0,
  "archive_crc_checks": 0,
  "fixture_kind": "pure in-memory"
}
```

退出码：`0`。该检查只执行一次。
