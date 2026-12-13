# 接入模型：配置与算法是两回事

只想改变已有 GP 的设置：在“模型管理”导入 JSON，不需要写 Python。
想加入新的 surrogate / kernel / acquisition：在本目录增加适配器，再通过 JSON 注册。这里的 Python 是用户自己安装的可信代码，会在本机执行；界面没有任意代码上传或 pickle 反序列化入口。

示例 JSON：
```json
{"id":"adapter_demo","name":"适配器示例 · Signed GP","backend":"plugin:example","method":"signed_qlog","encoding":"dft","settings":{"fit_steps":100,"mc_samples":64},"version":1}
```
这只是演示把已有模型接入，不能当成新算法性能成果。

`build_optimizer(*, space, method, config, seed)` 返回对象约定：

- `observations`：记录列表，字段 experiment_id / measurement_id / yield，可整批提供 yield_se。yield 是百分数。
- `pending`：待反馈 experiment_id 列表。
- `round`：已完成批数；从 0 开始，observe 成功后加 1。
- `seed`：由统一引擎设置；随机性必须只依赖 seed、round 和已观测数据，不能依赖调用顺序。
- `suggest(q)`：只用观测数据，返回 q 个未测 ID。统一引擎再检查组间配额、模块容量、重复 ID。初始批由统一引擎产生，适配器不能自行更换初始点。
- `observe(rows)`：接收恰好整个 pending 批次，追加 observations、清空 pending、round 加 1。错误时抛异常。
- `recommend()`：返回最终推荐的合法候选 ID。
- 可选 `fit().predict(indices)`：返回产率原始单位上的均值、方差；用于不确定性图。fit 应幂等，不得消耗影响选点的全局随机状态。

`space` 包含 `frame` 条件表、`ids`、`index`、`z` 特征矩阵、`role_dims` 分组特征下标、`groups`、`blocks` 等。模型不会收到 benchmark 真值表。

**恢复状态的边界**：当前接口只保存配置、seed、round、observations、pending。模型需能据此从头重建。若算法依赖额外的训练权重、优化器动量、RNG 游标或隐藏缓存，必须自行实现可重建状态，或扩展工作台序列化协议；直接丢入任意 .pt/.pkl 权重并不兼容。

验证新适配器时，先使用不同目标值但同一条件空间检查初始点不变；检查重建后建议不变；再与内置模型共用相同 batch / budget / seeds 比较。严禁在 fit 中读取公开答案文件。答案隔离是代码接口约定，不是恶意插件的操作系统沙箱。
