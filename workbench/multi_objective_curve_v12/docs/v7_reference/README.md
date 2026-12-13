# Reaction Optimizer Workbench — v7 预benchmark版

这是在2026-10-04重建版基础上完成的**合成时间曲线性能评测**。它可以独立使用，不需要旧v7，未恢复的历史结果也没有被冒充为本次结果。

本次452条计划运行已全部返回：451条原始正常完成，1条从已序列化的完整事件和指标恢复为独立副本，未经补跑；全部记录通过一次只读审计。新增22项功能检查和一次sanity check通过。完整结果见下方入口。Role Mix的主指标均值最好，但相对普通GP的配对区间跨零；请同时阅读不确定性和合成数据的适用范围。

## 先看哪里

- **离线图表**：打开 `prebenchmark_results/campaign/report/report.html`。不联网，不启动训练。
- **结论及限制**：`PREBENCHMARK_CONCLUSIONS.md`。
- **从零了解比较协议**：`docs/PREBENCHMARK_PROTOCOL.md`，再读 `docs/PREBENCHMARK_READING_GUIDE.md`。
- **GP、核函数和采集的数学**：`docs/MODEL_MATH.md`。
- **合成数据公式**：`docs/SYNTHETIC_WORLDS.md`；每个场景的参数保存在 `worlds/*.json`。
- **后续v8方向**：`docs/V8_RESEARCH_DECISION.md`。这是研究建议，不能当成已经验证的新算法。

## 这次实际比较了什么

主比较使用6种策略：Random、ordinary GP、signed GP、Role Mix、加和核与乘积核；后五种使用相同整曲线采集策略。每种在4个固定合成场景中做10个配对seed，第1轮12管，第2—4轮各10管。主指标为第4轮的归一化HV遗憾，越低越好。

此外分别改变初始化、采集策略、batch和设备约束。总计划452条独立轨迹；普通GP的7轮轨迹按前4轮复用，不重复计作独立重复。具体数量、状态和结果以冻结计划及结果报告为准。

所有初始化都不读取产率。主比较首批四种电极各3管，以满足早期覆盖；之后从剩余完整候选池选择，不设电极配额。K-means比较使用电极内的覆盖式版本，不能称为网站全局K-means的原样复现。

**这些曲线不是Nature测量，也不是HPLC实测。** 固定底物、2160个配方、每管40/60/80/100/120分钟五个产率。模型只读已经揭晓的带噪声观测；潜在真值只用于评价。观测噪声约1个百分点，含同管相关项；本次GP似然未显式建模该相关噪声。

本版输入是5个归一化操作参数、时间与电极类别，**没有使用DFT描述符**。这与此前以分子描述符输入的公开数据benchmark是不同的问题。

终点策略调用真正的BoTorch qLogNEI；轻量整曲线策略为自定义网格MC NEHVI，先算平均改进再取log，不能把它叫成qLogNEHVI。真正qLogNEHVI在独立开发场景的150秒选点限时内未完成，被排除在正式性能矩阵之外；这不是其收敛性能较差的证据。

## 真实实验界面怎么启动

把本目录与已有 `.venv-workbench313` 并列，保留原v5/v6/v7目录，双击 `START_V7_WINDOWS.bat`。浏览器地址 `http://127.0.0.1:8507`。如环境尚未安装，使用 `SETUP_V7_WINDOWS.bat`；它会先尝试普通版Python3.13，再尝试3.12，并在本目录新建 `.venv-v7`。

PowerShell等效命令（在本目录内）：

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv-workbench313\Scripts\python.exe -m streamlit run workbench_v7.py --server.address 127.0.0.1 --server.port 8507
```

CPU可运行，无需配置独显。本次评测使用Linux / Python3.12；原有Windows Python3.13环境的依赖组合沿用。这里没有替用户执行Windows原生测试，不能保证跨系统产生逐位相同的轨迹。

## 真实实验的使用顺序

1. 创建项目，确认底物固定、设备、电极库存、浸没面积、模型和采集策略。
2. 生成并核对完整条件与设备排程，下载反馈模板。
3. 回填经过校准的HPLC产率百分数，不能把峰面积直接当产率。
4. 预览并提交完整反馈，导出项目JSON留档。
5. 用累计数据重新拟合，推荐下一批。

15个槽位与可用阴极数是两项限制。按目前四种阴极各3支的库存，最多同时12管；batch15的自由池评测并不表示现有设备能执行15管。共享电流只有在有效浸没面积相同且已确认时，才能按共享电流密度排程。

筛选阶段仍需获取完整五点至120分钟；本版用这些曲线寻找可在较短时间达到高产率的配方，没有实现在线提前停反应。短时间条件需要后续确认。

真实实验不知道全空间最高产率，界面不显示虚构Goal。合成回放默认仅显示已揭晓带噪声观测，显式切换评估者视角才显示潜在真值。

## 原始记录直接查看

最终交付使用普通ZIP。所有原始 `runs/*.json`、`recovered_runs/*.json`、日志与配置文件都已直接展开；解压ZIP后即可在界面中加载记录或重新汇总报告，不需要再运行恢复脚本，也没有嵌套的XZ数据包。

原先用于嵌套归档的 `RESTORE_RAW_RECORDS.py` 仅作为历史辅助脚本保存在 `historical_helpers/`，本版无需执行。精确恢复所依据的原始 `.tmp` 记录以及 `recovery_evidence/` 下的二进制副本也按原样保留，不能当作普通临时文件删除。

两次中途归档失败的记录位于 `validation/archive_failures/`；这些失败没有被隐藏或计作验证通过。原始上传v7包在 `original_uploads/`，最终打包、冻结计划与pilot控制脚本在 `validation/helpers/`。本次结果仍以直接展开的JSON原始轨迹为依据，没有用汇总值替代。

## 如何复核本次结果

`prebenchmark_results/campaign/frozen_plan.json` 保存配置、源码摘要、世界参数摘要、所有计划run_id。`runs/*.json` 保存每轮完整条件、揭晓值、拟合与采集诊断；`logs/` 保存原始输出。超时、失败记录保留，不能删掉后宣布胜出。完整参考表是给评估者使用的，不会传入GP的训练目标。

只重画报告，不运行模型：

```powershell
..\.venv-workbench313\Scripts\python.exe -m prebench.report --root prebenchmark_results/campaign --output prebenchmark_results/campaign/report
```

如确实要从头复现，先复制整个campaign目录到一个新目录，只保留该目录的 `frozen_plan.json` 与 `worlds/`，再执行：

```powershell
..\.venv-workbench313\Scripts\python.exe -m prebench.orchestrate --root prebenchmark_results/campaign_NEW --workers 4
```

这条命令会运行完整452条研究轨迹，耗时明显长于打开报告。每条有900秒硬限时，不自动重试失败记录；已存在且manifest一致的记录会跳过，避免覆盖原始证据。不要删原始结果来“重新生成”。放置 `STOP` 文件可让未开始的任务停止，并在运行任务的阶段边界退出。

## 文件与验证

`FILE_MANIFEST.json` 为本次交付的文件清单和摘要。原始重建版说明保存在 `docs/REBUILT_RELEASE_README.md`；其“尚未benchmark”描述仅对应当时的发布状态。旧重建版验证记录仍在 `validation/`；新增的预benchmark测试记录在 `prebenchmark_results/`。最终已执行验证项目见 `PREBENCHMARK_VALIDATION.md`。

`results_curve/NOT_RUN.md` 指原始的完整实测曲线重放尚未进行。本次合成结果统一在 `prebenchmark_results/`，两种数据来源不混放。
