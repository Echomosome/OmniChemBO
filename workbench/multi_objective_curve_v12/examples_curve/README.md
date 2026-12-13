# 输入表

`candidate_conditions.csv`：2160 个条件，不含任何产率。

`planned_week1_conditions.csv`：既定首周的 12 个条件。此表没有证明这些条件的产率。

`trajectory_truth_EMPTY_TEMPLATE.csv`：完整参考数据的空模板。所有产率均为空；必须有对应的实测数据才可填。该表**不能直接运行 benchmark**。没有从文献静态数据虚构时间序列。

实测项目的反馈模板应在创建项目并生成待测批后从界面下载；它带唯一 tube_id，不能用此参考表替代。
