# v9 的模型改动：联合条件–时间核，以及共享推荐接口

本文解释实际代码；性能结论由冻结后的新世界留出结果决定。`v9opt/models.py` 定义新核，`v9opt/strategy.py` 是网页真实 SMBO 与 benchmark 共用的推荐入口。原有 `curve_opt` 和 `v8opt` 源码保持不变。

## 1. 一管实验与输入究竟是什么

固定反应物，一管由五个数值条件和阴极材料决定。五个数值条件依次为电流密度、TEMPOL 用量、乙腈比例、温度和 TBAOAc 用量。每个值按既定上下限缩放到 [0,1]。同管在 40、60、80、100、120 min 测量，时间缩放为 0、0.25、0.5、0.75、1。

模型接受一行七列：

\[
X=(x_1,x_2,x_3,x_4,x_5,t,e).
\]

最后一列的 0、1、2、3 仅是材料标签，核内部转换为四维 one-hot 并除以 \(\sqrt2\)。没有材料数字距离，也没有 DFT 描述符。每管五行输入；每次选一管，五个时间点整体进入 pending 与后续观测。`tube_ids` 记录来源，目前未建立同管残差项。真实工作台可另存实际采样时间：训练使用`actual_time`，候选及基准后验仍在五个名义时间点上比较；本次合成benchmark的实际与名义时间相同。

## 2. Matérn 函数和原 ordinary 核

对 ARD 距离

\[
r(z,z')=\sqrt{\sum_j\frac{(z_j-z'_j)^2}{\ell_j^2}},
\]

代码使用 Matérn-5/2：

\[
M_{5/2}(r)=(1+\sqrt5r+5r^2/3)\exp(-\sqrt5r).
\]

原 ordinary 核先对五个条件与四维材料 one-hot 建立九维核，再乘一个时间核：

\[
k_{\mathrm{ordinary}}((x,t,e),(x',t',e'))
=\sigma_f^2 M_{5/2}(r_c((x,e),(x',e')))M_{5/2}(r_t(t,t')).
\]

共有九条条件长度尺度、一条时间长度尺度，总计十条。它是可分离协方差结构，但并不意味着 GP 无法拟合诱导期、降解或条件相关动力学。核的含义是我们在观测之前如何规定相似性，而不是对所有拟合函数施加“曲线必须同形”的硬限制。

## 3. 新主候选 joint_time：同样十条长度尺度，改变耦合方式

令

\[
z=[x_1,\ldots,x_5,t,\mathrm{onehot}(e)/\sqrt2],
\qquad
k_{\mathrm{joint}}(X,X')=\sigma_f^2M_{5/2}(r(z,z')).
\]

它仍是平稳 ARD 核，仍有十条长度尺度。不同之处在于条件差异与时间差异共同进入一次 Matérn 函数：一般不等于两个 Matérn 函数的乘积。因此跨条件、跨时间的协方差几何发生变化。

**它不是显式的条件依赖时间长度尺度模型。** 相同条件下改变时间，仍然使用同一条 \(\ell_t\)。我们检验的是联合距离是否更适合本项目的少样本曲线学习，不声称它解决了所有非平稳动力学问题。

预定主比较是 `joint_time240 − ordinary_legacy240`：同样的 240 步、同一原整曲线采集、同一噪声与初始点，只改变核结构。两个模型均有十三个可训练标量：十条长度尺度、一个输出尺度、一个常数均值和一个噪声方差。

## 4. time_fusion：允许两个核共同解释数据

原 Role Mix 条件核是六个分量的加法与乘法混合：五个单变量条件核及一个四维材料 one-hot 核。

\[
k_R(x,e;x',e')
=\alpha\frac16\sum_{j=1}^{6}k_j
 +(1-\alpha)\prod_{j=1}^{6}k_j,
\qquad\alpha=\operatorname{sigmoid}(a).
\]

新 fusion 把它的时间乘积与 joint 核混合：

\[
k_{\mathrm{fusion}}
=\sigma_f^2\left[w\,k_Rk_t+(1-w)k_{\mathrm{joint,unit}}\right],
\qquad w=\operatorname{sigmoid}(b).
\]

两个分量的对角线均为 1，外层只使用一次 `ScaleKernel`。正权重和、PSD 核的乘积均保持半正定，因此这是一种合法协方差核。`a=b=0`，即两个混合权重都从 0.5 开始，由已揭晓数据的边际似然学习。

它包含二十条长度尺度和两个混合权重，加上均值、输出尺度与噪声，共二十五个可训练标量。它比 ordinary/joint 明显复杂，可能需要更多数据、带来更高拟合成本，故列为探索候选；不能把它的成绩解释为等复杂度下的纯核结构改进。

当 w 接近 1 或 0 时，分别接近 Role Mix 时间乘积或 joint 核。Sigmoid 在有限参数下权重严格位于 (0,1)，所以准确说是极限退化，不是初始化后自动择一。

## 5. GP 观测、拟合与预测

观测模型保持不变：

\[
y_i=f(X_i)+\epsilon_i,\quad f\sim\mathcal{GP}(m,k),
\quad\epsilon_i\overset{\mathrm{iid}}{\sim}\mathcal N(0,\sigma_n^2).
\]

每轮仅使用已揭晓产率，由 `Standardize(m=1)` 对训练目标标准化。长度尺度初始化 0.5，先验 Gamma(3,6)；输出尺度初始化 1，先验 Gamma(2,2)；标准化噪声方差初始化 0.05，先验 Gamma(2,40)，正值下限 \(10^{-6}\)。Gamma 参数沿用 GPyTorch 的 concentration/rate 约定。

每轮从头拟合，Adam 学习率 0.05，固定 60 或 240 次参数更新；记录更新前及每次更新后的负边际对数似然，总计 steps+1 次评估，最后恢复最低损失状态。这里实际优化的是 GPyTorch `ExactMarginalLogLikelihood` 返回的带先验目标；不是忽略先验的裸数据似然，也不是全局收敛保证。

若 \(K_{XX}\) 是训练核矩阵，\(C=K_{XX}+\sigma_n^2I\)，则标准化尺度的潜在预测为：

\[
\mu_*=m_*+K_{*X}C^{-1}(y-m_X),\qquad
\Sigma_*=K_{**}-K_{*X}C^{-1}K_{X*}.
\]

`_PosteriorCache` 使用同一公式，分块构造候选后验，避免构造全部 10800 点的方阵。新核保持 `SingleTaskGP` 与标量独立噪声契约，因此可继续复用该缓存；测试直接与 BoTorch 联合后验对照。

## 6. 此轮没有同时改动采集目标

新核正式对照默认使用原自定义整曲线 `curve_nehvi`。同一个候选包含五个时间点；以联合后验抽样，同时考虑基线和本批 pending，计算能在各时间截止前达到的最高产率所增加的面积。候选按贪心方式加入本批，每步在完整剩余可行池上评分，没有后续电极均分。

v8 的 `curve_log_softplus` 也接入同一入口，只平滑正部函数，温度 `tau_pp=0.5` 个百分点。它不是 BoTorch qLogNEHVI；原始硬 MC 增益为零与平滑后评分为正必须分开解释。`endpoint` 仍是真正的 120 min qLogNEI，`pareto` 仍是真正的整曲线 BoTorch qLogNEHVI。不同目标不应只凭一个 HVR 排名宣称算法普遍优劣。

## 7. 网页与 benchmark 为什么不会各跑一套策略

两条流程都调用：

```python
positions, diagnostics = propose_batch(
    train_X, train_y, tube_ids, candidate_X, X_baseline,
    q, settings, seed, allowed_callback=None,
)
```

`settings` 的科学字段恰为 `model, policy, fit_steps, mc_samples, tau_pp, chunk_size`；`validate_strategy` 输出完整六字段。调用者的其余项目元数据不会传入模型。`seed` 是调用者已计算好的当前轮种子，本接口不再次改写。返回的 `positions` 对应传入的剩余候选表位置，因此页面可展示真实条件而非只有编号。

`diagnostics` 返回 `fit`、`acquisition`、`fit_seconds`、`acquisition_seconds`、`strategy`。接口不读文件、不写文件、不接受未知真值；项目读写、运行审计及评估留给外层。历史 GP 类型直接实例化原 `curve_opt.models.CurveGP`，而不是复制一份可能逐渐分叉的实现。

Random 对照也在同一入口：使用当前轮种子对完整剩余池作排列，依次接受满足整批可行性检查的候选；它不拟合 GP。参数验证与 API 小样本测试不是性能 benchmark。

## 8. 结果应回答什么

首先检验预指定主比较 joint 与相同 240 步 ordinary 的第 4 轮 HVR 差；然后解释旧核 60→240 步、Role Mix 的拟合预算、v8 平滑候选及 fusion 的探索比较。所有方案共享世界、噪声表和首批，不根据留出结果调整参数。

四种解析曲线家族提供不同形状的合成压力测试，新参数世界提供留出评估；这些数据均不是实测电化学或 Nature 2021 数据。拟合噪声仍独立，而合成数据含同管偏移，这一假设差异如实保留，不用生成器已知噪声参数给新模型额外信息。最终是否切换真实实验默认策略，不能只由合成排名决定。
