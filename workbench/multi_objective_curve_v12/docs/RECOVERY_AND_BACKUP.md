# 版本、保存与恢复

## 本版与旧文件

- `reaction_optimizer_workbench_v7_rebuilt`：本次重新实现的独立工作台，不依赖旧 v7。
- v6 和 batch10 补充：保持原文件；可与本目录并列，不要覆盖。
- 旧 v7：原始代码、168 条轨迹及原始验证日志未恢复。本版不生成替代记录冒充旧结果。

## Windows 目录示例

```
Feasibility Report/
    .venv-workbench313/
    reaction_optimizer_workbench_v6/
    reaction_optimizer_workbench_v7_rebuilt/
```

已有 Python 3.13 普通版虚拟环境可以继续使用。双击 `START_V7_WINDOWS.bat`，或在 PowerShell 中明确指定该环境。不要使用 free-threaded 的 3.13t 作为本版默认环境。

## 实测记录

每次提交反馈后，立即用界面导出项目 JSON，同时保留原始 HPLC 数据与 CSV。项目 JSON 包含完整条件、待测批、观测记录和版本。工作台还会在项目目录中保存更新前的历史副本；这不替代电脑之外的备份。

恢复时导入项目 JSON 为一个新项目，不覆盖已有项目。多个浏览器窗口写同一项目时以 revision 检查阻止静默覆盖；发生冲突应刷新后确认当前记录。锁文件异常遗留时，先确认程序已经退出，再处理锁，不在运行中强行删除。

## 发布归档

包内 `FILE_MANIFEST.json` 记录发布文件大小及 SHA-256。`validation/` 保存本次真正执行的检查输出。功能检查与历史研究结果分开保存；新 benchmark 目录为空是有意行为，不是结果遗漏。
