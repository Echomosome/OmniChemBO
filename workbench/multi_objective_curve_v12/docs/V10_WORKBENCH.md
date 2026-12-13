# v10 界面与真实实验流程

v10 将管内相关噪声模型 `tube_noise` 与 `curve_rb` 采集策略接入真实实验和 benchmark 的同一接口。新候选尚未证明领先；项目不会根据预 benchmark 均值自动改用新模型。

## 入口与版本隔离

Windows 启动入口为 `START_V10_WINDOWS.bat`，本地地址为 `http://127.0.0.1:8510`。安装器 `SETUP_V10_WINDOWS.bat` 优先使用普通 CPython 3.13，其次使用 3.12，沿用已有锁定依赖。也可以由 `WORKBENCH_PYTHON` 指定现有兼容解释器。Python 入口是 `workbench_v10.py`。

v10 项目保存在 `workbench_data/v10_projects`，GUI benchmark 保存在 `workbench_data/v10_jobs`。v9 入口和原文件未修改。恢复 v7 / v9 项目会创建新的 v10 ID 副本，保留原观测、批次、待测条件和原策略参数；不会把旧项目的 60 步拟合静默改成 240 步。每次保存保留 revision 历史及上一版备份。

新建项目默认配置是 ordinary GP、`curve_nehvi`、240 步拟合、128 MC 样本。首批默认 12 管，后续 batch 默认 10；设备和阴极库存约束可能降低可行管数。初始化之后没有人为阴极均分配额。

## 新模型和采集策略

菜单保留 v8 / v9 预设，并加入 `ordinary_rb240`、`tube_noise240`、`tube_noise_rb240`、`ordinary_mc512_240`。`ordinary_mc512_240` 是更高 MC 预算的对照，并非新核。

`tube_noise` 当前只允许 `curve_nehvi` 或 `curve_rb`。界面过滤不兼容选项，服务器与 JSON 导入也会拒绝 `tube_noise` 配合 `endpoint`、`pareto` 或 `curve_log_softplus`，防止旧采集缓存错误假定独立噪声。其他兼容组合由统一 `v10opt.strategy.validate_strategy` 验证。

真实推荐和 benchmark 都调用：

```python
propose_batch(train_X, train_y, tube_ids, candidate_X,
              X_baseline, q, settings, seed, allowed_callback=None)
```

科学设置仍为六项：`model`、`policy`、`fit_steps`、`mc_samples`、`tau_pp`、`chunk_size`。改变下一轮策略只能在没有待测批次时进行；旧批次保留当时设置。

## 实测 SMBO

在“实测 SMBO”页建立项目或恢复导出的项目，核实条件空间、设备、阴极库存与有效浸没面积，再点击推荐。页面展示每管完整条件和排程，并导出 HPLC 回填模板。

每根物理反应管必须有唯一 `tube_id`，每个观测必须携带同一管的该 ID。每管必须完整记录 40、60、80、100、120 min 五个名义时点；缺失数据拒绝写入，不能补零。不同物理重复管须用不同 ID，即使配方相同也保留为独立管。

`actual_time` 可以记录真实采样时刻；在 40–120 min 内严格递增，训练使用它，候选预测和采集仍使用名义五点网格。`yield_percent` 是校准后的产率，不能直接填 HPLC 峰面积。`yield_se` 当前只记录，不作为已知测量方差传入似然。观察行按批次和选管顺序构建训练数据，不按随机 UUID 排序。

回填先校验再保存；本批未完成时禁止继续推荐或更换设置。真实全空间最优未知，真实实验页不画虚构最高产率 Goal。

## GUI benchmark 与结果

“benchmark 配置与运行”页上传完整条件 CSV 与五时点曲线 CSV，选择策略、统一起点、seed、轮数及 batch；校验后显式启动后台任务。上传表必须来自同一固定反应物体系并覆盖声明的配方池。固定测量表不额外加合成噪声，不将端点数据插值成曲线。

默认四策略形成同一拟合和 MC 预算下的模型 / 采集对照：ordinary 原采集、ordinary + RB、管噪声原采集、管噪声 + RB。初始化和 batch 比较固定一个策略。

每条轨迹单独子进程执行，保留原始记录、每轮证明、终态证明、日志和外层 outcome。工作进程启动前核对冻结计划、数据、spec 和源码哈希；完成状态要求子进程正常退出且终态文件身份、大小和哈希匹配。取消会先写 STOP，最多等待当前阶段 5 秒后终止该子进程；不自动重跑失败轨迹。

“结果回放”保留完整条件表、遮蔽热图、逐轮曲线及 Goal / 1、2、5 个百分点参考。固定表 Goal 只代表该表最高值；随包合成研究使用明确标记的“研究报告”，不冒充实测数据。打开页面不启动优化或 benchmark。

## 验证范围

功能验证使用手写测试数据、模拟策略边界和 Streamlit AppTest，检查新预设、输入约束、迁移、保存与后台任务身份。它不属于性能 benchmark，也不证明新候选优于旧方案。当前环境不是原生 Windows；Windows 脚本沿用已有解释器选择和本地启动方式。
