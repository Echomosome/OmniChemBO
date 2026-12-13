# v10：保留硬 HV 目标，对高斯尾部做解析积分

代码：`v10opt/acquisition.py`。策略名 `curve_rb`；它是五坐标平均的 Rao–Blackwell 条件期望估计，不是 BoTorch qLogNEHVI，也不是 v8 softplus 采集。

## 1. 先明确没有修复什么

原整曲线采集已经联合抽样潜在基线、pending 和候选五个时间点，已经积分了潜在基线的不确定性。v10 不把这些已有性质重新命名为创新。目标仍是五个截止时间之前所能获得的最高产率包络面积；新方法只改变这个期望的估计器。

所有产率先除以100。五个时间点依次对应40、60、80、100、120分钟，固定面积权重为 \(\omega=(0.2,0.2,0.2,0.2,0.1)\)。给定已抽样的基线与pending曲线，截止时间 k 的基线包络记为 \(b_k\ge0\)。候选管曲线为 \(F=(F_1,\ldots,F_5)\)。一次联合样本的硬增益是

\[
G(B,F)=\sum_{k=1}^5\omega_k\left(\max(0,F_1,\ldots,F_k)-b_k\right)_+.
\]

原估计器直接计算128个样本的 G 并取平均。有限样本可能没有一次超过 b，得到精确零；这不代表高斯后验下的真实期望一定为零。

## 2. 从联合 GP 到候选的五维条件高斯

训练噪声为 R 时，标准化目标的训练协方差为 \(C=K_{XX}+R\)。潜在后验为

\[
\mu_*=m_*+K_{*X}C^{-1}(y-m_X),\qquad
\Sigma_*=K_{**}-K_{*X}C^{-1}K_{X*}.
\]

普通 GP 使用原 \(R=\sigma_n^2I\) 路径；同管噪声 GP 通过 `model.training_noise_covariance()` 提供完整 R。R 只进入训练条件化，候选和基线的化学信号核仍是 K；不能把同管测量偏移当成可复用的化学产率。

令 B 包含潜在已测基线与本批已经选中的pending整管曲线，先联合抽样 B，再利用高斯块条件公式得到

\[
F\mid B\sim\mathcal N(m(B),S).
\]

现有 cache 保留全部交叉协方差，以 Cholesky 解线性系统，而不是独立抽样五个时间点。后验分块只降低内存占用，不删减剩余候选池。

## 3. 解析积分一个候选坐标

设 \(Q=S^{-1}\)。给定 B 与除了第 j 个时间点之外的候选值，

\[
F_j\mid B,F_{-j}\sim\mathcal N(\mu_{j|-j},s_{j|-j}^2),
\quad s_{j|-j}^2=Q_{jj}^{-1},
\]

\[
\mu_{j|-j}=m_j-\frac{\sum_{i\ne j}Q_{ji}(F_i-m_i)}{Q_{jj}}.
\]

代码显式排除对角项，避免写成 \(F_j-(Q(F-m))_j/Q_{jj}\) 后产生不必要的数值相消。精度矩阵由5×5条件 Cholesky 求得。

对截止时间 k：若 j>k，第 j 个值尚未进入包络，增益无需改变。若 j≤k，令

\[
a_{jk}=\max\bigl(0,\{F_i:i\le k,i\ne j\}\bigr),\qquad
c_{jk}=\max(a_{jk},b_k).
\]

则有恒等式

\[
E[(\max(a_{jk},F_j)-b_k)_+\mid B,F_{-j}]
=(a_{jk}-b_k)_++EI(\mu_{j|-j},s_{j|-j};c_{jk}),
\]

其中一维正态 EI 为

\[
EI(\mu,s;c)=(\mu-c)\Phi(u)+s\phi(u),\qquad u=(\mu-c)/s.
\]

该式同时包含“其他时间点已经改进”的确定部分与“第 j 个时间点还可能进一步改进”的高斯尾部部分，没有替换 max，也没有改变正部函数。

## 4. 为什么平均五种积分仍对应原目标

对每个坐标计算完整 HV 的条件期望 \(H_j=E[G\mid B,F_{-j}]\)，再平均：

\[
H=\frac15\sum_{j=1}^5H_j,\qquad
\widehat\alpha_{RB}=\frac1M\sum_{r=1}^M H(B^{(r)},F^{(r)}).
\]

每个 \(E[H_j]=E[G]\)，故 \(E[H]=E[G]\)。五个条件期望必须针对**整个 HV**积分；不能只取第 j 个deadline的EI便宣称是同一算法。

在独立同分布的单个联合样本层面，由条件期望的方差收缩以及平方的凸性，

\[
\operatorname{Var}(H)\le\frac15\sum_j\operatorname{Var}(H_j)
\le\operatorname{Var}(G).
\]

实际实现沿用 scrambled Sobol 样本及有限精度 Cholesky。上述推导不自动保证每一个有限 QMC 表的误差更小，也不保证选点排名、实验收敛或真实化学结果更好；这些仍需冻结后评测。它也不是128个样本下已完全计算出精确采集值，只是解析积分了部分随机维度。

## 5. 对数空间数值实现

直接计算高斯负尾部的 \((\mu-c)\Phi(u)+s\phi(u)\) 会相消。实现调用锁定版本 BoTorch 0.15.1 的 `_log_ei_helper`，计算

\[
\log EI=\log s+\log\{\phi(u)+u\Phi(u)\}.
\]

确定增益与EI使用 `logaddexp` 相加，再用 `logsumexp` 聚合截止时间、五个坐标及 MC 样本。精确零确定项保留为 \(-\infty\)，没有人为EI下限或softplus温度。有限阈值与正条件方差下，高斯尾部期望可为严格正数，即使当前所有原硬MC样本都为零；这不是伪造观测改善，而是对同一高斯模型做解析积分。

Cholesky仍使用原有有界jitter序列；若添加jitter，抽样根与RB精度矩阵都使用同一修正后的条件协方差，记录最大jitter。任何非有限分数直接报错，不用隐藏回退策略替代。

## 6. Batch、条件表与诊断

每个贪心步骤仍遍历全部剩余可行配方；已有pending整管的五点一起进入基线联合抽样。所有候选与chunk使用相同标准正态基准表，种子派生方式保持原样。设备约束通过整批前缀callback检查，没有初始化之后的电极配额或候选预分组。

API与旧采集一致：

```python
positions, diagnostics = suggest(
    gp, candidate_X, q, X_baseline, seed=0, mc_samples=128,
    policy="curve_rb", allowed_callback=None, chunk_size=32,
)
```

同模块 `curve_nehvi` 路径使用相同完整训练R与原硬MC评分，便于隔离“噪声模型”与“积分估计器”两个因素。历史独立噪声基线仍可由共享策略直接调用原模块，保持旧路径。

`all_mc_zero_count` 与 `raw_hard_mc_zero_count` 都记录未经RB积分的原始硬MC零值次数；不能把RB后没有零分等同于已经发现高产率。新增 `estimator`、`objective_smoothing=False`、`rb_coordinate_count=5` 和 `training_noise_covariance` 说明实际路径。日志仍保留各步分数、并列、完整候选数、jitter与可行前缀信息。

## 7. 验证边界

单一有效随机坐标的解析退化、固定小维高斯积分与直接MC对照、极端尾部、原cache路径一致、完整训练R手工条件化、BoTorch潜在后验一致、chunk与候选顺序不变性以及随机种子重复性属于功能正确性检查。固定高斯数值积分不是SMBO性能benchmark，也不参与模型胜负结论。性能评估必须同时记录计算成本，因为五坐标积分比直接取样的每个采集步骤更贵。
