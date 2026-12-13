# v7 重建版：从一管反应到下一批推荐

本文对应 `curve_opt/models.py` 和 `curve_opt/acquisition.py`。这是重新实现的代码说明，**不表示旧 v7 的源代码或 168 条轨迹已经恢复**。本次交付仅运行微型数学与接口检查，没有重做 benchmark，因此本文不宣布某种 GP 胜出。

## 1. 一次实验究竟是什么

一管反应固定六项条件：阴极、电流密度、TEMPOL 用量、乙腈比例、温度和 TBAOAc 当量。它在 40、60、80、100、120 min 各提供一次 HPLC 产率。

记一套非时间条件为 \(c\)，其潜在产率曲线为 \(f(c,t)\)。一次实验返回

\[
\boldsymbol y(c)=[y(c,40),y(c,60),y(c,80),y(c,100),y(c,120)].
\]

因此，15 管是 15 次实验、75 个观测点。程序选的是整个 \(c\)，不会把五个采样时刻拆成五次可独立分配的实验。本轮还没做的已选管称为 pending；它们也以整条曲线参与下一管的选择。

“时间”在这里是产率与停止时间之间的优化目标，不是每个 HPLC 点单独收一次实验预算。当前策略并没有自动命令真实实验在 40 min 提前停下：为了建立曲线，本版回填仍要求完整五点。得到足够数据后，操作者才能依据验证过的曲线选择停止时刻。

## 2. 数据如何变成模型输入

`space.encode` 输出 \((N,5,7)\) 数组。展平后，每一行有七列：

| 列 | 含义 | 变换 |
|---|---|---|
| 0 | 电流密度 \(J\) | \((J-8)/(20-8)\) |
| 1 | TEMPOL mol% | \((a-10)/(30-10)\) |
| 2 | 乙腈体积分数 % | \((v-20)/(40-20)\) |
| 3 | 温度 ℃ | \((T-30)/(60-30)\) |
| 4 | TBAOAc equiv | \((b-1)/(2-1)\) |
| 5 | 时间 min | \((t-40)/(120-40)\) |
| 6 | 电极类别 | Graphite、Ni、Sn、Mg 分别存为 0、1、2、3 |

最后一列的数字只是索引。核函数会把它换成 one-hot 或查询类别相关矩阵，**不会使用“Mg 比 Ni 远两倍”这样的有序距离**。本版新反应空间没有冒称电极类别和操作参数是 DFT 描述符。原 v6 静态文献数据中的 DFT 编码属于另一个已保留的工作流。

训练时允许实际采样时间在 40–120 min 内偏离名义时间；该时刻参与 GP 拟合。推荐和 benchmark 的目标统一在名义五点网格上评价。名义网格上的 baseline 是后验预测位置，不是把实际时间的数据强行改写到名义时间。

## 3. GP 学的是什么

先用本轮已经测过的数据计算产率均值 \(\bar y\) 和标准差 \(s_y\)，由 BoTorch `Standardize` 转换为

\[
z_i=(y_i-\bar y)/s_y.
\]

近乎常数的输入由 `Standardize` 自身处理，程序也会输出信息不足的提醒。只使用已观测产率；未测配方的真实产率不能进入标准化、训练或推荐。

潜在函数和测量噪声分别建模为

\[
f\sim\mathcal{GP}(m,k),\qquad z_i=f(x_i)+\epsilon_i,
\qquad \epsilon_i\overset{\mathrm{iid}}\sim\mathcal N(0,\sigma_n^2).
\]

同一管的五点通过潜在函数的时间核相关，但测量残差目前仍假设独立、同方差。`tube_ids` 用于追溯和计数，没有暗中加入一个“同管共享误差”参数；`yield_se` 若由实测界面保存，也尚未用于逐点异方差似然。这是明确的模型假设，不能把相关采样当成独立重复实验的证据。

设训练集协方差 \(K_{ij}=k(x_i,x_j)\)，\(A=K+\sigma_n^2I\)，则新位置 \(X_*\) 的条件分布为

\[
\mu_*=m_*+K_{*X}A^{-1}(\boldsymbol z-\boldsymbol m),
\]
\[
\Sigma_*=K_{**}-K_{*X}A^{-1}K_{X*}.
\]

返回原产率单位时，均值为 \(s_y\mu_*+\bar y\)，协方差为 \(s_y^2\Sigma_*\)。采集函数抽的是**潜在产率后验**，不再人为给未来产率叠加一遍 HPLC 测量误差。已有观测的噪声已经通过 \(A\) 影响后验。

## 4. 五种核的区别在哪里

所有模型使用相同总结构：

\[
k((c,t),(c',t'))=\sigma_f^2\,k_c(c,c')\,k_t(t,t').
\]

时间核 \(k_t\) 为 Matérn-5/2。对于长度尺度 \(\ell_d\)，

\[
r=\sqrt{\sum_d[(x_d-x'_d)/\ell_d]^2},\qquad
k_{5/2}(r)=\left(1+\sqrt5r+\frac53r^2\right)e^{-\sqrt5r}.
\]

这些是平滑、平稳、可分离的时间核，没有强制产率单调上升，也不是显式反应动力学方程。它允许产率后期下降，却不能保证满足任何机理守恒约束。

### 4.1 Ordinary

五个数值条件与四维电极 one-hot 拼成九维向量：

\[
\phi(c)=[u_1,\ldots,u_5,\operatorname{onehot}(e)/\sqrt2],
\quad k_c=k_{5/2}(\phi(c),\phi(c')).
\]

除以 \(\sqrt2\) 使两个不同类别在初始相同长度尺度下的 one-hot 欧氏距离为 1。ARD 会学习各坐标长度尺度；类别始终没有次序。这个核是普通基线，不含“电极之间一定相似”的化学先验。

### 4.2 Signed

五个数值条件用一个 Matérn 核；电极用可学习相关矩阵：

\[
k_c(c,c')=k_{5/2}(\boldsymbol u,\boldsymbol u')C_{ee'},
\quad C=(1-\rho)UU^\mathsf T+\rho I.
\]

每行 \(U_e\in\mathbb R^2\) 归一化为单位向量，\(\rho=0.001+0.998\operatorname{sigmoid}(a)\)。因此 \(C\) 半正定、对角线为 1，而且类别间相关性可以为负。负相关并非“预测负产率”，而是某电极条件相对于均值偏高时，另一个可能偏低。初始化的各向量角度较近，初始相关为正；数据可以改变它们。它并不保证比普通核更强。

### 4.3 Role add、role product、role mix

这里的 role 指六个条件块：五个数值变量各一个块，电极 one-hot 为第六块。每块都有自己的 Matérn 核 \(k_j\)：

\[
k_{\rm add}=\frac16\sum_{j=1}^6k_j,
\quad k_{\rm product}=\prod_{j=1}^6k_j,
\]
\[
k_{\rm mix}=w k_{\rm add}+(1-w)k_{\rm product},
\quad w=\operatorname{sigmoid}(b).
\]

加和形式允许某些条件不同而整体仍相关；乘积形式要求各块同时相似，能够表达更强的交互。混合形式学习两者比例。正权重求和和乘积都保持核的半正定性。此处的“组分”是条件块，而非本实验改变了反应物。

## 5. `CurveGP.fit` 每轮怎样从头训练

所有模型统一使用 CPU、float64；每轮新建 GP，并重新拟合，不复用上一轮的超参数。默认配置为：

| 参数 | 初始值 / 先验 |
|---|---|
| 每个 Matérn 长度尺度 | 0.5；Gamma(shape=3, rate=6) |
| 输出方差 \(\sigma_f^2\) | 1；Gamma(2,2) |
| 标准化噪声方差 \(\sigma_n^2\) | 0.05；Gamma(2,40)，下界 \(10^{-6}\) |
| 均值 | 可学习常数 |
| 混合权重 | \(w=0.5\) |
| 拟合器 | Adam，学习率 0.05，默认 60 次更新 |

训练目标是带上述先验的精确边缘对数似然，而不是只压低训练误差：

\[
\log p(\boldsymbol z\mid X,\theta)=
-\tfrac12(\boldsymbol z-\boldsymbol m)^\mathsf T A^{-1}(\boldsymbol z-\boldsymbol m)
-\tfrac12\log|A|-\tfrac n2\log(2\pi).
\]

GPyTorch `ExactMarginalLogLikelihood` 将注册先验计入目标，并按数据数量归一化。代码保存每次目标值，最后一次更新后再评价一次，共 61 次评价，然后恢复损失最小的状态。它没有承诺达到全局最优，也没有给复杂核额外搜索轮数。诊断包含损失轨迹、所选迭代、噪声、电极相关矩阵或加和权重。

## 6. 时间与产率怎样共同评价

两个最大化目标定义为

\[
o_1=y/100,\qquad o_2=(130-t)/100,
\quad \boldsymbol r=(0,0).
\]

第二项随时间缩短而增加。130 min 是固定参考点，保证 120 min 仍有正的目标坐标；它不是反应的实际停止时刻。这个选择影响不同时间的权重，必须在模型比较前固定，不能看完结果后再修改。

对于已经得到的配方集合 \(S\)，令

\[
B_j=\max\left(0,\max_{c\in S,\,k\le j} y(c,t_k)/100\right).
\]

意思是“截至该时刻，所有已做反应能够达到的最好产率”。使用 \(k\le j\) 而非仅第 \(j\) 个时刻，是因为较早达到的高产率可以选择较早停止。五点网格上的二维超体积恰好是

\[
HV(S)=0.2B_1+0.2B_2+0.2B_3+0.2B_4+0.1B_5.
\]

例如一条曲线为 10/20/30/40/50%，则 HV 为 0.25；若 40 min 已达 50% 而后来下降，则可选择早停，HV 为 0.45。负产率后验样本对参考点无贡献；模型并不在 100% 处截断后验，因此统计诊断中偶尔会出现大于 100% 的预测。

这是一种明确偏好较早高产率的 Pareto 效用，不等同于“产率除以时间”，也不等同于“在产率至少 80% 的前提下最短时间”。若将来采用硬性目标，应另行定义并验证策略，不能把这三种目标混为一谈。

## 7. 三种采集函数分别做什么

### 7.1 `endpoint`：真正的 qLogNEI

调用 BoTorch `qLogNoisyExpectedImprovement`，只优化 120 min 产率。简化地写，单个后验样本的收益为

\[
I_s=\max\left(0,\max_{x\in P\cup C}f_s(x,120)
-\max_{x\in B}f_s(x,120)\right).
\]

其中 \(B\) 是已测配方，\(P\) 是本批 pending，\(C\) 为正在评估的下一管。BoTorch 使用其平滑、稳定的 log-EI 实现，不能把它简单称为“普通 EI 算完再取 log”。GP 训练仍使用五个时间点，但此目标下 pending 的价值位置只保留 120 min。最终推荐、做实验和回填的单位仍是整管。

### 7.2 `pareto`：真正的 qLogNEHVI

调用 BoTorch `qLogNoisyExpectedHypervolumeImprovement`，把候选管的五个点一起送入上述二维目标。收益是已有集合和 pending 所形成的随机 Pareto 前沿之外的新增超体积。已有数据有测量噪声，所以 baseline 的潜在值也要从后验采样，不能把观测最大值当成无噪声常数。

本实现设置 `cache_pending=True`、`max_iep=0` 和 `incremental_nehvi=True`，把整条 pending 曲线并入缓存 baseline。每次只评估新一管的五点，避免把越来越多 pending 点都放进一个指数级包含–排除展开。全部剩余配方仍参与评分；没有先挑一个小子池。

### 7.3 `curve_nehvi`：固定网格上的自定义 MC NEHVI

这是默认的高效整曲线策略，**不是**上一个 BoTorch qLogNEHVI。它利用五个固定时间点直接算 HV：

\[
\widehat\alpha(c\mid P)=\frac1M\sum_{s=1}^M
\left[HV(F_s(B\cup P\cup\{c\}))-HV(F_s(B\cup P))\right].
\]

每个 \(F_s\) 是 baseline、pending、候选整条曲线的联合潜在后验样本。baseline 并未替换成预测均值或已知真值。代码最后取

\[
\operatorname{score}=\log\max(\widehat\alpha,\mathrm{tiny}_{64}).
\]

这里 log 在样本平均之后，只是排序和数值表示；它没有 BoTorch log-EI 那套平滑近似。若所有 MC 样本都没有产生改进，分数会相同。程序记录每步全零候选数及其比例；若整步全部为零，会明确提示本次选择按固定顺序打破平局。它不会把顺序选出的点解释成模型已经发现改进。

默认 \(M=128\) 是本次交付的运行设置。本次没有重新证明 128 比其他样本数有更高优化效率，更不能用丢失的旧轨迹替它背书。

## 8. 如何既联合采样又不构建巨大的全池矩阵

2160 管一共有 10800 个潜在网格点。`_PosteriorCache` 不构建这些点之间完整的 \(10800\times10800\) 协方差矩阵。

先对训练协方差做 Cholesky：\(A=LL^\mathsf T\)，缓存每个候选五点与训练集的交叉项 \(V_C=L^{-1}K_{XC}\)、后验均值及 \(5\times5\) 方差块。每轮贪心选择的基准集合为 \(D=B\cup P\)。计算

\[
S_D=K_{DD}-V_D^\mathsf T V_D=L_D L_D^\mathsf T,
\quad S_{DC}=K_{DC}-V_D^\mathsf T V_C,
\]
\[
R=L_D^{-1}S_{DC},\qquad
S_{C\mid D}=S_C-R^\mathsf T R=L_C L_C^\mathsf T.
\]

用共同的标准正态样本 \(Z_D,Z_C\) 生成

\[
F_D=\mu_D+Z_D L_D^\mathsf T,
\quad F_C=\mu_C+Z_D R+Z_C L_C^\mathsf T.
\]

这样候选五点之间、候选与 baseline/pending 之间的相关性都被保留。每个候选评分需要的仅是其与同一个基准集合的联合分布，不必同时采样所有未选候选之间的相关性。选中一管后，它加入 pending，下一步重新建立该基准集合。

同一步对所有候选使用相同的 scrambled Sobol 正态样本，以减少候选排序中的 MC 差异；分块大小只改变内存占用，不改变随机样本。默认每块 32 管。Cholesky 最多尝试五种 jitter：0、\(10^{-10}\)、\(10^{-8}\)、\(10^{-6}\)、\(10^{-4}\)。仍失败就报错，不无限重试。日志记录实际最大 jitter。

## 9. 一批是怎样逐管选出的

`suggest` 的步骤为：

1. 校验候选与 baseline 都是同一配方下按顺序排列的完整五点。
2. 建立 pending 空集合。
3. 对所有尚未选中的候选，调用设备/库存检查。检查的是“已有 pending 加这一管”的完整安排。
4. 为每个可行候选算采集函数，选分数最高者；完全并列时按稳定的候选位置排序。
5. 将这一管的整条曲线加入 pending，重复至 \(q\) 管或没有可行候选。

初始化后的选择没有强行给每种电极分名额。设备共享电流、库存数量等是物理可行性约束，和人为配额不同。如果约束令整批无法填满，函数返回已获得的可行前缀并给出提醒。贪心可行前缀不是全局最优排程；在复杂设备约束下，它可能比存在的最大可行批量更少。

## 10. 代码函数对照和已验证边界

| 函数 / 类 | 作用 |
|---|---|
| `validate_X` | 检查七列、有限值、归一化范围及类别索引 |
| `_matern` | 建立统一初始化和先验的 Matérn-5/2 |
| `electrode_onehot` | 无序类别映射 |
| `ConditionKernel` | 五种可选非时间核 |
| `TrajectoryKernel` | 条件核乘时间核 |
| `CurveGP.fit` | 从头标准化、拟合并保留最优 MLL 状态 |
| `_normal_samples` | 可复现的 scrambled Sobol 标准正态样本 |
| `_envelope` / `_grid_hv` | 截至各时刻的产率包络及精确网格 HV |
| `_PosteriorCache.base/score` | 缓存精确 GP 代数并计算整管 MC 改进 |
| `_time_objective` | 产率、停止时间的二维目标映射 |
| `_botorch_scores` | 调用两个真正的 BoTorch log 采集函数 |
| `_check_curve_grid` | 防止把不同配方或错位时间拼成曲线 |
| `suggest` | 全池、受约束、整管贪心选择和诊断 |

`tests_rebuild/test_gp_acquisition.py` 使用手写的小型矩阵和一条手写曲线：检查核半正定、类别无序、负相关、HV 手算值、缓存后验与 BoTorch 一致、分块不改变得分，以及三种策略的整管与 pending 可行性。它们是程序正确性检查，不是反应模拟、模型优劣比较或 benchmark 证据。原始运行日志保留为 `validation_gp_acquisition.log`。

本次执行环境为 Python 3.12、PyTorch 2.8.0 CPU、GPyTorch 1.14、BoTorch 0.15.1。Windows 启动脚本适配与真正 Windows 下的 GP 数值运行不是同一项验证，后者不能由 Linux 测试替代。

## 官方实现参考

- BoTorch 0.15.1，`qLogNoisyExpectedImprovement`：[官方源代码文档](https://botorch.readthedocs.io/en/v0.15.1/_modules/botorch/acquisition/logei.html)。
- BoTorch 0.15.1，`qLogNoisyExpectedHypervolumeImprovement`：[官方源代码文档](https://botorch.readthedocs.io/en/v0.15.1/_modules/botorch/acquisition/multi_objective/logei.html)。
- BoTorch 0.15.1，noisy HV 的 baseline/pending 缓存：[官方源代码文档](https://botorch.readthedocs.io/en/v0.15.1/_modules/botorch/utils/multi_objective/hypervolume.html)。

这里提供接口和原理出处，不把采用一个已有类视为算法创新，也不以公式说明代替新的实验验证。
