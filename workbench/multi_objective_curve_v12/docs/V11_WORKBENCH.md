# v11 工作台：拟合方法、benchmark 与真实实验

v11 在原有时间曲线工作台中加入拟合方法对照。它沿用完整条件表、逐轮回放、Goal 曲线和热图，不根据开发阶段均值自动更换默认模型。

## 启动和版本隔离

将 `reaction_optimizer_workbench_v11` 与旧版本文件夹并列。Windows 双击 `START_V11_WINDOWS.bat`，打开 `http://127.0.0.1:8511`。启动器优先使用 `WORKBENCH_PYTHON` 指定的解释器，或本版 / 相邻目录已有环境；可复用父目录 `.venv-workbench313`。启动器不安装软件。没有兼容环境时才运行 `SETUP_V11_WINDOWS.bat`：优先普通 CPython 3.13，次选 3.12，沿用 `requirements-v7.txt` 的锁定依赖。

项目位于 `workbench_data/v11_projects`，后台任务位于 `workbench_data/v11_jobs`。旧版本入口、数据目录和源码不变。导入 v7 / v9 / v10 项目会生成新的 v11 项目 ID，保留旧策略、实测值、待测管、批次和历史。旧设置新增 `fit_method="adam"`、`polish_evals=0`；旧项目的 60 步不会自动改为 240 步。

## 七个研究预设

| ID | 模型 | 拟合 | MC 样本数 |
|---|---|---|---:|
| `ordinary_legacy240` | ordinary | Adam 240 | 128 |
| `ordinary_adam360` | ordinary | Adam 360 | 128 |
| `ordinary_hybrid240_120` | ordinary | Adam 240 + L-BFGS，最多 120 次目标评估 | 128 |
| `tube_noise240` | 管内相关噪声 | Adam 240 | 128 |
| `tube_noise_adam360` | 管内相关噪声 | Adam 360 | 128 |
| `tube_noise_hybrid240_120` | 管内相关噪声 | Adam 240 + L-BFGS，最多 120 次目标评估 | 128 |
| `ordinary_mc512_240` | ordinary | Adam 240 | 512 |

七项都使用 `curve_nehvi` 整管时间曲线采集。旧 Signed、Role Mix、时间核及 RB 预设保留。**新建项目默认仍是 ordinary / Adam 240 / MC128。**

混合拟合从 Adam 保存的最佳参数出发，使用 `torch.optim.LBFGS`；这里不是 L-BFGS-B。120 是目标函数评估次数上限，包含线搜索试探，优化器迭代最多 60 次。Adam 360 与混合拟合用于区分增加计算量和改变优化方法，但两者不保证相同耗时。更低的训练目标函数值也不保证更好的下一批推荐。

`adam_lbfgs` 仅允许 ordinary 或 tube_noise 搭配 curve_nehvi，并且 `polish_evals` 必须为 120；Adam 单独运行时必须为 0。界面提示不兼容组合，JSON 导入、项目保存和 benchmark 后端也会明确拒绝，不会偷偷换成别的方法。

## 同一科学接口

实测推荐和 benchmark 都调用 `v11opt.strategy.propose_batch`：

```python
propose_batch(train_X, train_y, tube_ids, candidate_X,
              X_baseline, q, settings, seed, allowed_callback=None)
```

设置包含八项：`model`、`policy`、`fit_steps`、`mc_samples`、`tau_pp`、`chunk_size`、`fit_method`、`polish_evals`。这八项进入项目 JSON、设置导出、冻结 benchmark 计划和后台子进程 spec。`fit_steps` 是 Adam 步数，不能拿它代替实际总评估次数。

每批推荐记录拟合方法、实际目标 / 梯度评估次数、L-BFGS 评估次数、最佳阶段和停止原因。界面只展示记录中存在的值；旧记录没有这些字段时不推算。达到预算、优化器返回、数值失败后恢复最佳点均不能自动解释为“已经充分收敛”。新推荐的拟合对象还会为选中条件保存揭晓前的预测及预测用时，随后获得实测值时可作后续校准检查；它不使用未来产率。

## 实测操作

新建 / 导入项目 → 核实设备与库存 → 推荐并保存整批条件 → 导出五时点回填模板 → 导入校准产率 → 校验并保存 → 下一批。

每根物理管有独立 `tube_id`，重复配方也使用不同管号。每管提供 40、60、80、100、120 min 的完整曲线；缺失值不补零。可填 `actual_time`，模型训练使用真实采样时刻，候选预测仍以名义五点为网格。`yield_percent` 是校准后的产率；峰面积不能直接替代。`yield_se` 当前只记录，不作为已知噪声方差。

首批覆盖电极；初始化后不强行均分阴极。真实设备模式只施加共享电流 / 温度、浸没面积确认、槽位与库存约束。未完成待测批次前不能再推荐或更换策略。真实实验不知道全空间最高值，不画虚构的 Goal。

## 界面 benchmark

上传同一固定反应物体系的完整条件 CSV 和完整五时点产率 CSV，选择策略、初始化、batch、配对 seeds 和轮数，校验后点击启动。界面读取页面和校验输入不会执行拟合。上传测量表不再添加合成噪声。

默认策略列表是以上七个研究预设。不同策略共享起点和预算；初始化比较或 batch 比较固定一个策略。方法和预算允许作为整套配置变化，若要单因素归因需使用对应配对对照。条件编号始终可展开为完整的实验条件。

后台启动前核对计划、源码、spec 和数据哈希；每条轨迹有超时、原始 JSON、日志、轮次证明和终态证明。失败轨迹不自动重跑。取消请求保留已有结果，最多等待当前阶段 5 秒后终止进程。

## 研究报告的来源

本版正式入口分别读取：

- `v11_results/development/report/report.html`：开发阶段；
- `v11_results/heldout/report/report.html`：独立验证。

缺文件时显示未完成，不能用历史报告冒充本版结果。开发筛选收据若明确为 `no_candidate`，验证页提示“未启动：开发候选未通过预定门槛”。本次恢复来源只有 v10 冻结代码和开发 HTML；可选历史下载位于 `provenance/v10_recovery/development_report.html`，不表示恢复到了 v10 最终验证原件。

## 验证范围

`tests_v11/test_workbench.py` 使用手写数据、模拟策略 / 进程和 Streamlit AppTest，检查八字段传递、非法组合拒绝、历史项目迁移、独立路径、记录回放和页面访问；不运行性能 benchmark。当前运行环境为 Linux，Windows 启动脚本未作 Windows 原生执行验证。
