# Reaction Optimizer Workbench — v7 重建版

**本包可以独立运行，不需要旧 v7。** 解压后把 `reaction_optimizer_workbench_v7_rebuilt` 放在 v6 旁边，保留 v6。重建日期：2026-10-04。

这次交付重新实现了时间曲线优化、真实实验闭环和可视化。旧 v7 的代码、168 条轨迹及原始测试记录未恢复；本次没有重跑 benchmark、模拟实验或模型比较，也没有把对话中的旧分数当作新结果。`results_curve/` 为空是有意的。

## 快速启动

如果此前 `.venv-workbench313` 已装好依赖，把本目录放在它旁边，双击 `START_V7_WINDOWS.bat`。浏览器地址为 `http://127.0.0.1:8507`，与 v6 的 8501 分开。

PowerShell 等效命令（在本目录内）：

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv-workbench313\Scripts\python.exe -m streamlit run workbench_v7.py --server.address 127.0.0.1 --server.port 8507
```

没有环境则双击 `SETUP_V7_WINDOWS.bat`，先尝试普通版 Python 3.13，再尝试 3.12，创建本目录的 `.venv-v7`。它不会改写原虚拟环境。依赖锁在 `requirements-v7.txt`；CPU 可运行，暂不需要配置独显。已有环境如果路径不同，用 `WORKBENCH_PYTHON` 指向其 `python.exe`。

启动器优先顺序：`WORKBENCH_PYTHON` → 本目录 `.venv-v7` → 本目录 `.venv-workbench313` → 上一级 `.venv-workbench313` → 上一级 `.venv-workbench`。

## 这版做什么

| 环节 | 实现与边界 |
|---|---|
| 候选配方 | 阴极 × 电流密度 × TEMPOL × 乙腈比例 × 温度 × TBAOAc，共 2160；底物固定 |
| 一个实验单位 | 一管、一个配方，获取 40/60/80/100/120 min 五个 HPLC 产率 |
| 初始化 | 默认首周既定 12 管；也有 Random、Maximin、K-means 与电极覆盖版本 |
| 编码 | 5 个归一化操作参数 + 时间 + 电极类别；没有假造电极 DFT |
| 模型 | ordinary、signed、role_mix、role_add、role_product GP，共用拟合预算 |
| 终点目标 | 真正的 BoTorch qLogNEI，优化 120 min 产率，训练仍使用所有时间点 |
| 时间—产率目标 | 真正的 qLogNEHVI，或较轻的整曲线 MC NEHVI；后者不是 qLogNEHVI |
| 每批选择 | 从剩余完整候选池逐管贪心选择，整条曲线加入 pending；首批后无电极配额 |
| 实测闭环 | 条件表、待测模板、完整反馈、历史重复实验导入、项目 JSON 导出/恢复 |
| 排程 | 设备共享电流与温度、槽位和电极库存；等有效浸没面积必须明确确认 |
| 离线评测 | 用户提供完整实测时间曲线参考表后，可显式启动；本轮不运行 |

默认三台设备、每台五个可用槽位，四种阴极各三支。**15 个槽位只有 12 支阴极可用，所以当前默认最多同时 12 管。** 库存增加后可修改。设备内相同电流不能自动视为相同电流密度：只有确认有效浸没面积一致，程序才按相同 J 分组。

## 实测使用顺序

1. 创建项目，确认设备、库存、等面积和模型设置；检查完整候选条件。
2. 生成首批，检查每管配方及设备/槽位，下载反馈模板。
3. 填入已校准 HPLC 产率百分数，不能直接填峰面积。
4. 预览 CSV；完整五点、完整待测批验证通过后提交。
5. 导出项目 JSON 留档，再生成下一批。新批会使用累计观测重新拟合。

缺测不会被填成零。实际采样时间可单独记录，并用于训练。`yield_se` 保存但当前未作为异方差噪声输入；同管共享的系统测量误差也没有单独建模。软件运行正确不等于这些统计假设已经获得实验验证。

真实实验不知道全空间的最高产率，界面不会画虚构 Goal。离线评测可以画参考表中的最高产率、各时间点最高产率、Pareto 前沿及距 Goal 1/2/5 个百分点的达到情况。

## Benchmark 从哪里开始

`examples_curve/candidate_conditions.csv` 是条件表；`trajectory_truth_EMPTY_TEMPLATE.csv` 是空的五点参考表，**不能直接运行**。v6 的 Nature 数据大多是静态终点表，不能转换成真实时间轨迹。本版没有提供冒充实测的合成曲线。

先阅读 `docs/BENCHMARK_FROM_SCRATCH.md`。CLI 默认只校验并显示计划，执行必须额外带 `--execute`。同模型比较使用同样的首批和种子；初始化后的选择不均分电极。设备受限评测与自由池评测分开。初始批计作第 1 轮；默认模型比较 4 轮，通量研究可到 7 轮。新协议以共同初始 12 管起步，再比较后续 batch=5/10/15，和 v6 的预算定义不完全相同，图中必须标明。

本次没有模型优越性的新增证据。默认配置是工作起点，不能把 ordinary、signed 或 role_mix 的任意默认值写成“本版 benchmark 冠军”。

## 文件索引

| 文件/目录 | 内容 |
|---|---|
| `workbench_v7.py`、`curve_opt/dashboard.py` | 可视化入口与页面 |
| `curve_opt/space.py` | 空间、编码、初始选点、设备排程 |
| `curve_opt/models.py`、`acquisition.py` | GP 和整管采集 |
| `curve_opt/real.py`、`store.py` | 实测事务、版本检查、原子写入及备份 |
| `curve_opt/metrics.py`、`runner.py` | 参考表评测、指标、轨迹及来源记录 |
| `docs/MODEL_MATH.md` | 从零讲解数学、核函数、训练和采集 |
| `docs/BENCHMARK_FROM_SCRATCH.md` | 数据、初始化、每轮动作和评测边界 |
| `docs/EXPERIMENT_PROTOCOL.md` | 实验单位、HPLC 回填和物理约束 |
| `docs/UI_GUIDE.md` | 页面操作 |
| `docs/PROVENANCE.md`、`RECOVERY_AND_BACKUP.md` | 来源、旧版缺失范围与备份 |
| `validation/`、`VALIDATION.md` | 本轮实际验证记录和限制 |
| `FILE_MANIFEST.json` | 发布文件大小及 SHA-256 |

原 v6 与 batch10 已完成研究在独立的 `reaction_optimizer_recovered_delivery.tar.xz` 中保留，不混入新的时间曲线结果目录。本包也没有覆盖它们。

## 功能检查

```powershell
..\.venv-workbench313\Scripts\python.exe sanity_check.py
..\.venv-workbench313\Scripts\python.exe -m pytest tests_rebuild -q
```

`sanity_check.py` 只检查语法、导入、空间尺寸和首批定义；不拟合、不运行 benchmark。`tests_rebuild` 使用小型数学和接口夹具，部分会执行极小 GP 拟合以验证采集接口，均不产生研究结果。实际已执行项目以 `VALIDATION.md` 为准。
