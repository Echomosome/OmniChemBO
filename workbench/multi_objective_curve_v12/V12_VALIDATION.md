# V12 验证范围与原始记录

**V12 本轮研究已停止，完整 benchmark 未通过完成门槛。** 已保存的代码与流程检查合计 **76 项 pytest 用例通过**；交付构建器另有 **11 项纯内存 sanity + 1 次针对性目录检查**，二者分别统计。本文只整理已有日志与收据，没有重新触发任何检查。

开发44条的外层结果为完成11、硬超时4、停止后取消6、停止后未启动23。一次只读审计结果 `incomplete`（exit 2），错误数0；门槛为 `stop`，独立验证未启动。代码测试通过与研究矩阵完成是两件事，不能相互代替。

## 1. 已完成的代码与流程检查

下表数字来自 `v12_results/validation/` 的现存原始输出与调用收据。76 是这些既有执行的通过项之和，不是一场重新运行的全量套件，也不包含历史 V11 的测试数。

| 检查范围 | 通过数 | 实际执行范围 | 原始记录 |
|---|---:|---|---|
| 统一策略与 runner 接口 | 15 | API、预设、分派、预测保存和接口一致性。小型实际 GP 检查仅用 2 步 Adam、8 个 MC 样本、4 个候选、q=2，不能作为模型性能证据。 | `strategy_tests.log`、`strategy_test_receipt.json` |
| V12 界面、项目与任务 | 26 | 手写小表、模拟策略与进程、Streamlit AppTest；检查矩阵展示、参数传递、迁移、数据隔离及报告路径。 | `ui_tests.log`、`ui_test_receipt.json` |
| 正式报告推荐卡片 | 1 | 只读字面 JSON 与默认配置；确认报告推荐不会暗中修改项目默认值。 | `ui_recommendation_test.log`、`ui_recommendation_receipt.json` |
| 只读审计实现 | 11 | 手写元数据、训练诊断、预测、校准和不可变证明样例；未运行 GP 拟合或合成世界。 | `audit_tests.log`、`audit_test_receipt.json` |
| 报告和统计实现 | 11 | 先有 10 项测试通过；源码复核发现继承的 V11 初始集基线 ID 后，修正并仅增加执行 1 项针对性回归。没有重复全套测试。 | `report_tests.log`、`report_test_receipt.json` |
| 冻结协议、矩阵与资源门槛 | 12 | 标准库元数据、继承源码身份、人工时间样例和 AST 检查；未生成世界、拟合模型或运行 benchmark。 | `protocol_metadata_tests.log`、`protocol_metadata_test_receipt.json` |
| **合计** | **76** | **15 + 26 + 1 + 11 + 11 + 12** | |

报告收据还保留了一次最初命令在工作目录读取阶段退出的说明：该命令没有进入 pytest，因此不计作执行或重跑。UI 原始 pytest 用时与外层进程收据用时分别表示测试内部和整次进程耗时，不能混成同一项时间。

## 2. 交付构建器检查（单独计数）

构建器 `/workspace/scratch/c75bca6413b2/v12_development/build_v12_delivery.py` 先完成一次 AST 和纯内存 sanity，共 11 项检查，耗时 0.053 秒。覆盖分包预算、单文件超限拒绝、原始文件互斥分配、raw/round/forecast/tmp 世界归属、未匹配证据保留、分析快照、根目录允许范围、开发 stop/proceed 与阶段关联、审计快照身份和 11 项矩阵元数据。

- 当时脚本 SHA256：`10b66f77e56604cb14552c2258ea6d13fe83605e34b6533c31c3b2ba4567a9c1`。
- 原始输出：`v12_results/validation/delivery_helper_sanity.log`。
- 调用收据：`v12_results/validation/delivery_helper_command.json`。
- 未运行模型，未创建归档，未做 CRC。

构建前发现协议测试位于独立目录 `tests_v12_protocol/`，因此只把该目录加入允许清单。原检查记录保留；修正后只做一次 AST 允许范围断言，确认目录存在且被纳入，耗时 0.0066 秒，没有重跑前述 11 项。

- 修正后脚本 SHA256：`270c9b4b809d2efe32f435fef76c0444bd9d22ee69658baaacf897d0c38ab416`。
- 针对性记录：`v12_results/validation/delivery_helper_allowlist_check.json`。

这些检查不等于任何具体 ZIP 已验证。各归档实际单次 CRC、文件数量、SHA256 与失败信息只认各自的 `DELIVERY_RECEIPT.json`、单包验证记录或 `BUILD_FAILURE.json`；最终包验证状态待交付时补充。

## 3. 执行环境与平台边界

环境原始记录为 `v12_results/validation/execution_environment.json`：

| 项目 | 记录值 |
|---|---|
| 系统 | Linux 6.18.44，x86_64 |
| Python | 3.12.14 |
| PyTorch | 2.8.0+cpu |
| BoTorch / GPyTorch | 0.15.1 / 1.14 |
| NumPy / SciPy / pandas | 2.3.5 / 1.17.0 / 2.2.3 |
| Streamlit / Plotly / pytest | 1.50.0 / 6.3.0 / 8.4.2 |
| 数值设置 | CPU，float64 |
| 正式任务执行配置 | 6 个 worker，每个进程 1 个数学计算线程 |
| 本轮依赖升级 | 无 |

Windows 启动器和包结构已经做源码与现存清单层面的只读核对：支持显式指定 `WORKBENCH_PYTHON`，自动搜索父目录 `.venv-workbench313`，在 `127.0.0.1:8512` 启动。**尚未做原生 Windows / 普通 Python 3.13 的 V12 实际启动、安装或完整运行验证。** 用户此前环境安装成功不能替代本版的 Windows 测试。

Streamlit AppTest 验证的是页面逻辑与控件行为，不是浏览器截图或视觉验收。本轮也没有 GPU 性能评测；CPU 结果不能用作 5060 Laptop 的速度结论。

## 4. 实际研究状态与最终交付

外层 `campaign_status.json` 已为全部 44 个计划任务给出终态，阶段总耗时 **1,236.2236 秒**（约20.6分钟）。终态分解如下：

| 外层状态 | 条数 | 含义 |
|---|---:|---|
| `completed` | 11 | 完整结束的轨迹。 |
| `timeout` | 4 | 达到单条任务硬超时限制。 |
| `cancelled_stop` | 6 | 操作员发出整个阶段停止后终止的运行中任务。 |
| `not_started_stop` | 23 | 停止时尚未启动，未虚构原始轨迹。 |
| **合计** | **44** | **所有计划任务均有外层记账，不代表全部成功。** |

观察到硬超时后，操作员决定停止整个阶段。`operator_resource_stop.json` 明确记录：**首次超时即停止不是预注册的自动规则**，而是在全44条完成门槛已经无法满足之后作出的资源停止决定；没有读取目标值筛选模型，没有缩减为成功方案子集继续研究。

| 项目 | 实际状态 | 依据 |
|---|---|---|
| 开发完整矩阵 | 未完成，11/44条完整结束 | `v12_results/development/campaign_status.json`、外层 outcomes 与已有原始轨迹 |
| 开发一次只读科学审计 | `incomplete`，exit 2；计划44、访问21、缺失23、错误数0 | `v12_results/development/final_record_audit.json` |
| 已核对的证明数 | forecast 44、round 68、terminal 11 | 同一实际审计收据；包含部分运行中已保存的预测与轮次 |
| 开发技术 / 资源门槛 | `stop`；`incomplete_or_invalid_development`；资源估计 `null` | `v12_results/development/development_gate.json` |
| 独立验证528条 | 未启动，没有独立验证结论 | 开发 gate stop；无 heldout 阶段 |
| 部分开发报告 | 单次生成成功，exit 0，耗时1.223秒；`complete=false`、`formal_inference=false` | `v12_results/development/report/` 与原始生成日志 |
| 最终归档的单次检查与保存 | 待最终构建和保存；本文不预称通过 | 最终外部 `DELIVERY_RECEIPT.json`、单包记录及保存记录 |

审计中的原始状态计数为 `completed=11`、`running=10`、`missing=23`：10条被超时或停止终止的进程保留了最后一次写入的原始 `running` 记录，而外层已标明 timeout / cancelled_stop。两种状态来自不同层次，不能把它们当作10条仍在计算，也不能改写原始记录使其看起来成功。23条尚未启动任务没有运行文件，外层停止记录仍然保留。

现有完整轨迹按方案分解：四种 GP 的自定义整曲线方案各2条，ordinary 与 role-mix 的终点方案各1条，Random 1条；四种 qLogNEHVI 方案均没有完整轨迹，各有1条 timeout、1条 cancelled_stop、2条 not_started_stop。这种覆盖不平衡不支持整体排名，也不能把没有完整结果解释成预测或选点质量差。

报告生成成功仅指不完整开发描述报告已写出。其正式推断关闭，推荐记录为 `selected_default=ordinary_curve240`、`qualified_arms=[]`；这是保留基线而非新胜者。原始报告日志保留 **6 次 `Mean of empty slice` 警告**，对应不完整数据下的空切片计算；不将它们删除或写成无警告成功，也不以缺失均值替代观察结果。

**错误数0只表示已有记录未被这一审计检出完整性错误，不表示研究完成、模型有效或统计比较通过。** 完整矩阵缺失，不能按不等世界覆盖的局部均值给 role-mix 等 GP 作公平总体排名。默认保留 Ordinary GP + Adam240 + 自定义整曲线 MC NEHVI + MC128，不据此声称它优于其他候选。

源码中 qLogNEHVI 的时间开销机制另有只读说明 `v12_results/validation/QLOG_RUNTIME_SOURCE_REVIEW.md`。它是源码分析，没有新增模型拟合、性能 profiling 或 benchmark，不能作为耗时因果归因的实验结果。

## 5. 尚未验证的研究范围

当前预 benchmark 使用固定反应物、完整候选池上的合成时间曲线，输入为操作条件、时间和电极类别。它不是 DFT 数据，也不是本组真实 HPLC 结果。**尚未验证真实电化学实验的优化收益、跨真实反应泛化、实际设备排程通量或测量误差模型。**

预测校准仅针对各策略自己选中的新反应管，是 on-policy 诊断，不能当成所有模型共用的固定测试集。开发技术门槛与代码检查不能证明某个 GP 或采集函数稳定领先；这种结论必须来自冻结的完整比较及实际统计结果，并保留其合成世界适用范围。

相关勘误和展示限制见 [docs/V12_LIMITATIONS.md](docs/V12_LIMITATIONS.md)：次要检验家族的协议 / 实现差异未通过修改冻结文件消除；不完整热图和不存在组合的回放不能作为缺失实验的证据。
