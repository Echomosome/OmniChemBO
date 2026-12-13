# v10：同一反应管的测量误差为何相关，以及代码怎样处理

这项候选改动保留 Ordinary GP 的反应函数，只改变观测模型：同一管的多次 HPLC 结果可以带有一个共同偏差。它是否提高优化性能，必须看事先固定的 benchmark；本文件中的小测试只证明数学与代码一致。

## 1. 数据单位与输入

一根物理反应管对应一种反应条件，在多个时间取样。一根管的 5 次测量不是 5 根独立反应管。训练矩阵每行是一条测量，列顺序固定为：

| 列 | 输入 | 处理 |
|---|---|---|
| 0–4 | 电流密度、TEMPOL、乙腈比例、温度、TBAOAc | 用预先规定的候选范围缩放到 [0,1] |
| 5 | 实际采样时间 | \((t-40)/80\)，允许 40–120 min 内实际时间 |
| 6 | 阴极类别 | 0/1/2/3 仅作类别索引，进入核前展开为 one-hot / \(\sqrt 2\) |

没有 DFT 输入，也没有从产率反推的描述符。模型另接收与行逐一对应的 `tube_ids`，它不成为可复用反应函数的输入特征。

```python
from v10opt.models import CurveGP

gp = CurveGP(kind="tube_noise", steps=240, seed=seed).fit(
    train_X, observed_yield, tube_ids=physical_tube_ids
)
R = gp.model.training_noise_covariance()  # 标准化尺度，可微 n×n 矩阵
posterior = gp.model.posterior(candidate_X)  # 原始产率尺度的潜在函数后验
```

`tube_ids` 必须提供。非空字符串和整数可用，整数 `1` 与字符串 `"1"` 是不同标识。缺失、空白、浮点数、布尔值、嵌套列表均拒绝。一根管的五项条件和电极必须一致，时间可变。**相同条件的平行管必须使用不同 ID。** 模型不会因为条件相同而合并其噪声。

## 2. 从独立误差到管内相关误差

旧 Ordinary GP 的观测假设是

\[
y_{it}=f(x_i,t)+\epsilon_{it},\qquad
\epsilon_{it}\overset{\mathrm{iid}}\sim\mathcal N(0,\sigma^2).
\]

v10 的候选假设是

\[
y_{it}=f(x_i,t)+b_i+\epsilon_{it},\qquad
b_i\sim\mathcal N(0,\sigma^2\rho),\quad
\epsilon_{it}\sim\mathcal N(0,\sigma^2(1-\rho)).
\]

不同物理管的 \(b_i\) 独立，所有 \(b_i\) 与 \(\epsilon_{it}\) 独立。\(b_i\) 表示测量残差中的共同偏差，不是可迁移到新管的化学反应规律。

把所有测量排成向量，令 \(Z_{ai}=1\) 表示第 \(a\) 条测量来自第 \(i\) 根管，则

\[
R=\operatorname{Cov}(\mathbf b+\boldsymbol\epsilon)
 =\sigma^2[(1-\rho)I+\rho ZZ^\top].
\]

由此可直接检查：

- 每条观测的总残差方差始终为 \(R_{aa}=\sigma^2\)。
- 同管不同时间有 \(R_{ab}=\sigma^2\rho\)。
- 不同管的残差协方差为 0，即便反应条件相同。
- 当 \(\rho\to0\)，恢复独立误差的协方差 \(\sigma^2 I\)。
- \(ZZ^\top\) 半正定且 \(1-\rho>0\)，所以 \(R\) 正定。

例如两根各测两次的管，其噪声矩阵为

\[
R=\sigma^2
\begin{bmatrix}
1&\rho&0&0\\
\rho&1&0&0\\
0&0&1&\rho\\
0&0&\rho&1
\end{bmatrix}.
\]

代码使用 `tube_codes[:, None] == tube_codes[None, :]` 直接构造 \(ZZ^\top\)，不需要读取任何未观测产率或模拟世界的噪声参数。

## 3. 保持不变的反应函数

\[
f\sim\mathcal{GP}(m,k),\qquad
k((x,t),(x',t'))=s^2k_c(x,x')k_t(t,t').
\]

`k_c` 是 9 维 ARD Matérn-5/2：5 个条件数值和 4 个 one-hot 坐标。`k_t` 是单独的一维 Matérn-5/2。两者定义为

\[
r=\sqrt{\sum_j (z_j-z'_j)^2/\ell_j^2},\qquad
k_{5/2}(r)=\left(1+\sqrt5r+\frac53r^2\right)e^{-\sqrt5r}.
\]

这部分直接实例化旧 `curve_opt.models.TrajectoryKernel("ordinary")`。均值、核、输出尺度、10 个长度尺度、其先验与初值均保持不变。v10 只是增加一个 likelihood 参数 \(\rho\)：新模型共 14 个可训练标量，Ordinary 为 13 个。

## 4. 先验、标准化和拟合

所有产率先由同一 `Standardize(m=1)` 按已观测数据标准化。下表的方差均在标准化尺度上：

| 参数 | 初值 | 先验 / 约束 |
|---|---:|---|
| 每个长度尺度 \(\ell_j\) | 0.5 | Gamma(3,6)，第二项为 rate |
| 输出尺度 \(s^2\) | 1 | Gamma(2,2) |
| 总残差方差 \(\sigma^2\) | 0.05 | Gamma(2,40)，下界 \(10^{-6}\) |
| 管内残差相关比例 \(\rho\) | 0.1 | Beta(1,4)，sigmoid 参数化至 \([0,1-10^{-6}]\) 的数值范围 |

Beta(1,4) 的密度为 \(p(\rho)=4(1-\rho)^3\)。其作用是向较小的管相关误差收缩，不是预先指定真实相关强度。固定的 GPyTorch 1.14 没有 `BetaPrior`，所以新文件中的 `RhoBetaPrior` 明确实现 `log(4) + 3*log1p(-rho)`，而不是换成另一个分布。先验施加在 \(\rho\)，不是 raw logit；MAP 目标不加 logit 变换的 Jacobian。

令标准化观测为 \(\tilde y\)，\(C=K+R\)。拟合目标是

\[
\mathcal L(\theta)=-\frac1n\left[
 -\frac12(\tilde y-m)^\top C^{-1}(\tilde y-m)
 -\frac12\log|C|-\frac n2\log(2\pi)
 +\sum_j\log p(\theta_j)\right].
\]

每轮从相同规则重新初始化，Adam 学习率 0.05，正式候选预算为 240 个更新。与旧代码一样，包含更新前初值在内共评估 241 次目标，最后恢复目标最小的迭代。`loss_history`、`best_step`、拟合参数、标准化/原始产率尺度噪声标准差均写入 `diagnostics`。

不要把 5 个同管点简单当成 5 个独立误差样本。反过来，这个候选仍只是一个统计假设：共同残差不一定真是测量误差，也可能包含模型未解释的实验波动；若每管只测一次，数据不能分辨 \(\rho\)，代码会在诊断中说明这一点。

## 5. 后验：偏差帮助解释旧数据，但不能成为新管的收益

给定待预测输入 \(X_*\)，潜在反应函数的后验为

\[
\mu_*=m_*+K_{*X}(K+R)^{-1}(\tilde y-m),
\]

\[
\Sigma_*=K_{**}-K_{*X}(K+R)^{-1}K_{X*}.
\]

若产率标准化均值和标准差为 \(\bar y,s_y\)，输出会还原为

\[
\mu_y=\bar y+s_y\mu_*,\qquad\Sigma_y=s_y^2\Sigma_*.
\]

**训练协方差必须用完整的 \(K+R\)，预测交叉协方差必须仍用潜在核 \(K\)。** 把管噪声加进预测目标会让模型把“这一管偶然偏高”当成可复用收益；只在拟合时使用 \(R\)、采集函数缓存却继续用 \(\sigma^2 I\)，又会造成拟合与推荐不一致。

本实现的两个调用入口返回相同可微矩阵：

```python
gp.training_noise_covariance()
gp.model.training_noise_covariance()
```

新采集函数使用第二个入口建立训练求解系统；BoTorch 的 `SingleTaskGP` 则通过自定义 joint Gaussian likelihood 使用相同的 \(R\)。已测 baseline、pending 候选与其他候选的采样目标都是潜在函数，不包括未来测量误差。

没有未来物理管 ID 的 `posterior(..., observation_noise=True)` 或张量形式的 `observation_noise` 会明确拒绝。`fantasize` 和 `condition_on_observations` 也明确拒绝；新增实测点应带着完整 tube IDs 重新拟合。likelihood 的 pointwise variational 接口没有被错误地当成 joint likelihood 使用。

## 6. 兼容性与验证边界

`v10opt.models.CurveGP(kind="ordinary", ...)` 直接返回旧 `curve_opt.models.CurveGP` 对象；历史 Joint Time / Fusion 也委托给原 v9 工厂。本文件不修改 `curve_opt`、`v8opt`、`v9opt` 源码。新候选默认是 240 steps；正式调用仍应显式传入冻结预算，不能靠默认值混淆对照。

2026-10-04，`tests_v10/test_tube_noise.py` 只执行一次，**19 passed in 5.10s**，日志位于 `v10_results/validation/tube_noise_tests.log`。测试包含：

1. 噪声矩阵对角线、同管/异管项和 PSD。
2. \(R\) 对 \(\sigma^2\)、\(\rho\) 保持可微。
3. BoTorch 后验均值/完整协方差对 dense 手工求解，公差 \(10^{-8}\)。同一 fixture 明确拒绝误用对角噪声的结果。
4. Exact MLL 使用完整 \(R\)，并包含注册先验。
5. \(\rho\to0\) 独立噪声极限及接近上界的 PSD。
6. 多种非法 IDs、同 ID 不同条件、字符串/整数区分。
7. 不支持的预测噪声和 fantasy 入口明确报错。
8. Beta(1,4) 密度与梯度核对。
9. 一次 3-step 最小功能拟合，检查 best-iterate 与诊断。
10. 历史 Ordinary 工厂仍返回原 class。

这些是实现正确性验证，不是算法性能证据；没有使用它们挑选策略或超参数。
