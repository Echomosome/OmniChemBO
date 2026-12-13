# v9：Windows 启动与文件位置

## 打开方式

将整个压缩包解压成独立目录，与原 v5／v7／v8 目录并列；不要覆盖旧目录。只查看已有结果，直接打开 `v9_results\heldout\report\report.html`，不需要安装环境。

要用界面，双击解压目录的 `START_V9_WINDOWS.bat`。它以当前解压目录为工作目录，启动 `workbench_v9.py`，监听 `127.0.0.1:8509`。窗口中应出现 Streamlit 的本地地址；关闭这个命令窗口会结束服务。页面仅在本机运行，打开页面不会自动开始 benchmark。

启动器按以下次序寻找 Python：

1. 环境变量 `WORKBENCH_PYTHON` 指向的 `python.exe`；
2. 当前目录的 `.venv-v9\Scripts\python.exe`；
3. 旁边 `reaction_optimizer_workbench_v7_rebuilt` 目录中的 `.venv-v7`；
4. 当前目录或上一级目录中的 `.venv-workbench313`；
5. 上一级目录中的 `.venv-workbench`。

因此原来的 `.venv-workbench313` 可以复用，不需要为了 v9 自动升级 BoTorch。依赖仍列在 `requirements-v7.txt`，文件名表示原兼容环境；项目和界面已是 v9。

若启动器显示没有环境，保留窗口中的错误。`SETUP_V9_WINDOWS.bat` 可在本目录创建 `.venv-v9`，优先普通 CPython 3.13，找不到时尝试 3.12，再按固定依赖安装 CPU 包。它会下载依赖并占用磁盘。已有可用环境时不必运行安装器，也不要把 3.13t 当作普通 3.13。安装脚本的执行成功与否应以本机输出为准；本次开发环境是 Linux，没有声称 Windows 原生验收已通过。

## 在界面中选择新策略

真实项目设置中选择策略预设，或明确选择 GP 模型、采集方法和拟合步数。Joint Time 对应 `joint_time`，Time Fusion 对应 `time_fusion`；v8 平滑采集对应 `curve_log_softplus`。保存的项目包含这些配置，后续建议通过同一 `v9opt.strategy.propose_batch` 入口执行。

拟合和选点会消耗 CPU 时间。新建项目、打开历史记录、浏览图表均不等于已经开始拟合；以界面按钮和状态为准。主界面中的新模型并不因为被列出就代表已证明优于原模型。

## 项目文件在哪里

真实项目保存在本解压目录的 `workbench_data\v9_projects\`。建议在每批反馈保存后同时导出项目 JSON；条件表、待填反馈表可单独导出为 CSV。移动软件目录时，应保留 `workbench_data`，不能只复制 `.py` 文件。

随包研究结果位于 `v9_results`；通过界面新建的 benchmark 任务及其原始记录位于 `workbench_data\v9_jobs\`。两者均与真实项目目录 `workbench_data\v9_projects\` 分开。查看回放时，正常实验者视图只显示已揭晓的观测；全池 Goal 属于离线评估者信息。真实项目没有已知全池真值，不应人为补一条最高产率目标线。

旧 v7 项目通过显式导入与迁移进入 v9，会保留原设置和数据来源；旧文件原样留在旧目录。已有 pending 批次时应先处理该批反馈，不能通过改模型设置使已开出的实验条件悄然变化。

## 提供错误信息

如果不能启动或某次建议失败，保留命令窗口输出，以及当前项目 JSON／失败日志；不要删除原项目或覆盖历史结果。向协作者提供 Python 版本、启动命令窗口最后的完整 traceback，以及失败操作名称即可。独立项目文件可能包含真实实验数据，分享前检查内容。
