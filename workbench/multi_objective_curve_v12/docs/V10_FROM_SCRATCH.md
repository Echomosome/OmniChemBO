# v10：从实验数据到新策略、开发筛选与新世界验证

v10检验两项具体改动：**同管五次测量的误差是否应相关；能否对原硬超体积改进做部分解析积分，减少有限MC评分波动。**这次将“选择方法的开发数据”和“验证选定方法的新参数世界”分开，并增加MC512作为计算预算对照。不能预先把新方法称为更优。

## 1. 一次实验和一个样本分别是什么

固定反应物，一管由六个条件决定：阴极、电流密度、TEMPOL、乙腈体积分数、温度、TBAOAc。四种阴极与其他离散水平组成2160个配方。每管在40、60、80、100、120 min测五次HPLC，得到五点曲线。

模型每行输入为

\[
X=(z_J,z_{\mathrm{TEMPOL}},z_{\mathrm{ACN}},z_T,z_{\mathrm{TBAOAc}},s,e),
\quad z_j=\frac{x_j-a_j}{b_j-a_j},\quad s=\frac{t-40}{80}.
\]

电极索引\(e\)仅用于查类别，核内部变成\(\mathrm{onehot}(e)/\sqrt2\)，不是材料的连续物理距离。这些是操作条件，**不是DFT描述符**。模型另收到每行所属物理管的`tube_id`。

第1轮12管，`coverage_maximin`让四种阴极各出现3次，同时尽量分散条件。之后每轮从统一剩余池推荐10管，不再按电极均分。4轮总计\(12+3\times10=42\)管、210个观测；第2/3/4轮推荐前分别只有12/22/32管数据。增加benchmark重复次数不增加单次推荐可用的数据。

## 2. SMBO完整流程

1. 在只含条件的候选表中选共同初始12管。
2. 实验或评估器揭晓这12管的五点观测。
3. 用已经揭晓的条件、产率和管ID重新拟合GP。
4. 对所有未做配方评估“下一管可能增加多少产率–时间收益”。
5. 贪心构造10管：选入一管后，将其五点作为pending，再选下一管；pending没有真实产率。
6. 整批确定后才揭晓本批五点观测，进入下一轮。

模型不接收完整真值表、Goal或未来观测。真值表只用于benchmark评估；真实SMBO只接收已测产率。每次揭晓保存不可变记录，最终状态另有文件摘要证明，不以“控制台显示完成”替代文件保存成功。

## 3. 普通GP保持什么不变

反应函数为\(f\sim\mathcal{GP}(m,k)\)。普通核仍是

\[
k((x,t),(x',t'))=\sigma_f^2M_{5/2}(r_c)M_{5/2}(r_t),
\]

\[
M_{5/2}(r)=\left(1+\sqrt5r+\frac53r^2\right)e^{-\sqrt5r},\qquad
r=\sqrt{\sum_j\frac{(z_j-z'_j)^2}{\ell_j^2}}.
\]

条件核有5个连续条件加4维one-hot，共9条长度尺度；时间另有1条，总计10条。不是v9 Joint Time或Fusion核。五个v10研究臂都保留这一潜在函数核，以便把变化定位到噪声模型和采集估计器。

所有方法每轮用`Standardize(m=1)`按当前已知产率标准化，Adam学习率0.05，240次更新，保存负边际对数似然最低状态。长度尺度先验Gamma(3,6)、初值0.5；输出方差Gamma(2,2)、初值1；总残差方差Gamma(2,40)、初值0.05。Gamma第二参数是rate。注册先验参与拟合目标，更多更新或更低拟合损失不自动保证选点更好。

## 4. 新噪声模型：一管可能整体偏高或偏低

旧观测模型为\(y_a=f(X_a)+\epsilon_a\)，误差独立同方差。新增候选写为

\[
y_a=f(X_a)+b_{g(a)}+\epsilon_a,
\]

\[
b_g\sim\mathcal N(0,\sigma^2\rho),\qquad
\epsilon_a\sim\mathcal N(0,\sigma^2(1-\rho)).
\]

\(g(a)\)是第\(a\)条测量所属的物理管；不同管的\(b_g\)独立。它描述一管共有的残差，不是可迁移到下一管的真实产率提升。

令\(G_{ab}=\mathbf1[g(a)=g(b)]\)，则

\[
R=\operatorname{Cov}(b+\epsilon)=\sigma^2[(1-\rho)I+\rho G].
\]

每点总残差方差是\(\sigma^2\)，同管两点协方差是\(\sigma^2\rho\)，不同管为0。同条件平行管必须用不同ID；tube ID不作为化学描述符输入潜在函数核。

总方差初始化及先验与旧GP一致，仅新增\(\rho\)：初值0.1，Beta(1,4)先验，使用sigmoid约束到低于\(1-10^{-6}\)。其密度为\(4(1-\rho)^3\)，倾向较小相关性；不是给模型提供合成器的真实噪声比例。新模型有14个可训练标量，旧模型13个，因而不是严格参数数量匹配的比较。

## 5. 拟合与采集必须使用同一完整噪声矩阵

训练系统为

\[
C=K_{XX}+R.
\]

对标准化观测\(\tilde y\)，拟合包含数据项和先验项：

\[
\log p(\tilde y\mid X,\theta)
=-\tfrac12(\tilde y-m)^TC^{-1}(\tilde y-m)
-\tfrac12\log|C|-\tfrac n2\log(2\pi).
\]

潜在后验为

\[
\mu_*=m_*+K_{*X}C^{-1}(\tilde y-m),\qquad
\Sigma_*=K_{**}-K_{*X}C^{-1}K_{X*}.
\]

训练条件化使用完整\(R\)，预测交叉协方差仍是信号核\(K\)。如果拟合用了管内相关噪声，而采集缓存仍用\(\sigma^2I\)，两步会相互矛盾；如果把新管测量偏移加进采集目标，会把偶然偏高当成可复用收益。

`v10opt.models`提供`model.training_noise_covariance()`，新采集缓存调用它构建\(C\)。baseline、pending和候选都采样潜在函数，不追加未来测量噪声。原独立噪声路径仍直接委托旧实现。详细约束、标准化还原与不支持的预测噪声入口见`V10_TUBE_NOISE.md`。

## 6. 产率与时间怎样合成目标

每个时间–产率点表示为两项越大越好的目标：

\[
u=y/100,\qquad v=(130-t)/100.
\]

以\((0,0)\)为参考点，超体积HV是已发现点到参考点矩形的并集面积。记\(b_k\)为截至时间\(t_k\)已经取得的最高非负产率除以100，则

\[
HV=0.2b_{40}+0.2b_{60}+0.2b_{80}+0.2b_{100}+0.1b_{120}.
\]

这些权重来自时间轴区间宽度；更早达到高产率会获得更大面积。它不是五个时间产率的简单平均，也不是把采集值除以CPU耗时。

评估者知道完整候选池\(\mathcal X\)，因此可计算

\[
HVR(S)=\frac{HV(\mathcal X)-HV(S)}{HV(\mathcal X)}.
\]

HVR越低越好，0表示发现的条件集已覆盖该池最佳前沿。不同时间的最好产率可以来自不同配方；Goal包络不是一管的动力学曲线。HVR没有产率百分点单位。

## 7. 原MC估计为什么可能全零

令\(B\)为已测baseline和本批pending的潜在后验样本，\(b_k\)为其累计包络；候选曲线\(F=(F_1,\ldots,F_5)\)也已除以100。一次样本的硬HV改进为

\[
G(B,F)=\sum_{k=1}^5\omega_k
\left[\max(0,F_1,\ldots,F_k)-b_k\right]_+,
\quad\omega=(.2,.2,.2,.2,.1).
\]

原采集以128个联合后验样本的\(G\)平均估计期望。若有限样本没有一次超过基线，样本均值就是0；这不表示高斯后验下的真实期望一定为0，也不必然是浮点下溢。

原方法已联合抽样baseline、pending和候选五点，也已考虑有噪声观测对应的潜在基线不确定性。v10保留这些性质，不把它们重新包装成新贡献。

对既有v9记录的只读诊断提供了一个必要的尺度：160条ordinary运行、480次批量采集、4800次贪心选点中，10,240,800个候选评分有4,327,773个硬MC零值（42.260%）；但某一步**所有候选都为零**只出现9次（0.1875%），最高分近似并列也只有9次。因此不能把候选零值比例解释成“原方法经常卡住”；多数零值属于没有被选中的低收益候选。v10要检验的是部分解析积分能否减少有限MC评分波动，并由此改善选点，而不是预设它修复了一个频繁发生的故障。计数及文件出处保存在`v10_results/validation/v9_zero_gain_diagnosis.json`，对应脚本为`validation_v10/diagnose_v9_zero_gain.py`；该诊断没有运行新的benchmark，也不是v10性能证据。

## 8. 新估计器：先解析积分一个时间坐标

给定已抽取的\(B\)，候选五点服从条件高斯：

\[
F\mid B\sim\mathcal N(m,S).
\]

令\(Q=S^{-1}\)。进一步给定除第\(j\)个坐标之外的\(F_{-j}\)，则

\[
F_j\mid B,F_{-j}\sim\mathcal N(\mu_{j|-j},s_{j|-j}^2),
\]

\[
\mu_{j|-j}=m_j-\frac{\sum_{i\ne j}Q_{ji}(F_i-m_i)}{Q_{jj}},
\qquad s_{j|-j}=Q_{jj}^{-1/2}.
\]

对截止时间\(k\ge j\)，将其他已进入包络的候选值固定为

\[
a_{jk}=\max(0,\{F_i:i\le k,i\ne j\}),\qquad c_{jk}=\max(a_{jk},b_k).
\]

利用高斯EI恒等式，得到

\[
E[(\max(a_{jk},F_j)-b_k)_+\mid B,F_{-j}]
=(a_{jk}-b_k)_++EI(\mu_{j|-j},s_{j|-j};c_{jk}),
\]

\[
EI(\mu,s;c)=(\mu-c)\Phi(u)+s\phi(u),\qquad u=(\mu-c)/s.
\]

当\(j>k\)时，第\(j\)个时间点尚未进入该截止时间的包络，直接保留原确定增益。这一步对**整个HV**做条件期望，不是只取某个deadline的EI替代原目标。

## 9. 五种条件期望再平均，仍优化原硬目标

记\(H_j=E[G\mid B,F_{-j}]\)，定义

\[
H=\tfrac15\sum_{j=1}^5H_j,\qquad
\widehat\alpha_{RB}=\tfrac1M\sum_{r=1}^MH^{(r)}.
\]

迭代期望给出\(E[H_j]=E[G]\)，所以\(E[H]=E[G]\)。独立同分布单个联合样本层面还满足

\[
\operatorname{Var}(H)
\le\tfrac15\sum_j\operatorname{Var}(H_j)
\le\operatorname{Var}(G).
\]

这就是Rao–Blackwell化的作用：把部分随机变化通过条件期望积分掉。实际代码使用scrambled Sobol QMC、有限精度及有界jitter；上述IID方差关系**不保证每个有限QMC样本表的误差更小，更不保证BO选点或真实实验更好**。

v8用softplus近似正部函数，会改变采集目标；本次`curve_rb`保留硬max与硬正部目标，只改变期望的估计方式。它不是“整项期望已经精确算完”，仍对其余随机维度取128个样本，也不是BoTorch的qLogNEHVI函数。

## 10. 高斯尾部为什么要在log域计算

直接计算\((\mu-c)\Phi(u)+s\phi(u)\)在负尾部容易相消。代码用固定BoTorch版本的`_log_ei_helper`计算稳定形式

\[
\log EI=\log s+\log\{\phi(u)+u\Phi(u)\}.
\]

确定增益与EI用`logaddexp`相加，时间权重、五坐标和MC平均使用`logsumexp`。确定项的精确零保存为\(-\infty\)，没有人为EI下限，也没有softplus温度。有限阈值、正条件方差时，解析高斯尾部期望可以为正，即使同一批原硬MC样本全零；这不是伪造了实验结果。

原硬MC零计数仍保留供诊断。它表示未经积分的样本是否看到了改进，不能用来判定RB最终分数是否为零。逐步方程、精度矩阵、候选分块及实现测试见`V10_RB_MATH.md`。

## 11. 为什么还要MC512对照与2×2开发矩阵

| 方案 | 噪声 | 采集估计 | MC | 用途 |
|---|---|---|---:|---|
| ordinary_legacy240 | 独立 | 原硬MC | 128 | 主基线 |
| ordinary_mc512_240 | 独立 | 原硬MC | 512 | 更多计算能否获得类似收益 |
| ordinary_rb240 | 独立 | 条件解析积分 | 128 | 单独改估计器 |
| tube_noise240 | 同管相关 | 原硬MC | 128 | 单独改噪声模型 |
| tube_noise_rb240 | 同管相关 | 条件解析积分 | 128 | 两项合用 |

所有方案都是240步，输入、管数、轮数与硬HV目标相同。新积分每次计算更贵，不能只与少计算的基线比较后宣称全部收益来自数学结构。计算成本单列，不假装MC512和RB一定具有相同墙钟开销。

开发2×2可描述积分效应、噪声效应和交互。例如

\[
E_{\rm interaction}=HVR(\mathrm{tube+RB})-HVR(\mathrm{tube})
-HVR(\mathrm{RB})+HVR(\mathrm{ordinary}).
\]

这些开发差值用于理解和选候选，不是独立的最终优越性证据。

## 12. 数据如何分开，候选怎样锁定

开发：四家族各2个新参数世界，共8世界；每世界4次配对；5臂，共160条。家族为快速平台、慢速高产、短暂高产后降解、诱导期。

三个新候选必须各自32条完整、有效、无数值失败；两个基线也必须完整。先检查冻结资源门，再在合格候选中选择第4轮平均HVR最低者。顺序是世界内重复平均、再跨8世界等权；完全相同则按variant ID字典序。不得因为开发“不显著”而追加重复或调参。

资源门使用外层运行墙钟P90，预测

\[
\widehat T=1.5\frac{192(T_c+T_{128}+T_{512})}{6}+1200\ \mathrm{s},
\]

要求\(\widehat T<10800\)秒。预测有误差，不保证实际准时。完整定义、失败处理和阶段时限以冻结`V10_PROTOCOL.md`为准。

选模收据记录所有候选、资源门、分数、选中配置及源码摘要。留出阶段开始前锁定候选，只跑它和两个基线：四家族各6个新参数世界，共24世界，每世界8次配对，3臂，共576条。

开发与留出不共享参数世界，不使用v9旧世界。不同world与重复使用不同实际seed；同一world、同一重复的各方案共享seed及噪声表。重复编号不是跨世界共同起点。旧实验成绩不混入新统计。

## 13. 主统计单位是新世界，不是重复轨迹

令\(d_{fwr}\)为第4轮“锁定候选−ordinary MC128”的配对HVR差，\(f=1..4\)、\(w=1..6\)、\(r=1..8\)。先得到

\[
\bar d_{fw}=\tfrac18\sum_r d_{fwr},\qquad
\bar d_f=\tfrac16\sum_w\bar d_{fw},\qquad
\widehat\Delta=\tfrac14\sum_f\bar d_f.
\]

以家族内部六个世界均值的样本方差\(s_f^2\)构造\(v_f=s_f^2/6\)，则

\[
SE=\frac{\sqrt{\sum_fv_f}}4,\qquad
\nu=\frac{(\sum_fv_f)^2}{\sum_fv_f^2/5},\qquad
CI=\widehat\Delta\pm t_{.975,\nu}SE.
\]

四个家族是固定分层、等权；随机单位是24个新参数世界。192组配对不能写成192个独立世界。该Welch区间是有限样本近似，世界均值仍含8次重复带来的误差；若估计方差为零，标记退化，不能称未来无不确定性。

主比较只有第4轮候选−MC128。候选−MC512、其他轮次、达标率、耗时和各家族结果均为探索性，未作多重比较校正。无预设实用等效界值，因此区间跨零不能证明等效或非劣效。

## 14. 另外显示固定24世界的重复区间

为观察起点、噪声和MC重复波动，另计算固定世界区间。令每个世界内配对方差为\(s_w^2\)，\(m=8\)，\(u_w=s_w^2/8\)：

\[
SE_{\rm fixed}=\frac{\sqrt{\sum_wu_w}}{24},\qquad
\nu_{\rm fixed}=\frac{(\sum_wu_w)^2}{\sum_wu_w^2/7}.
\]

这是探索性、条件于这24个世界的区间，不包含新世界差异，不能替换主家族分层区间。两种区间不保证谁更宽，不得择有利者报告。

## 15. Goal、噪声及真实实验边界

Goal是完整合成候选池的最大潜在产率及产率–时间前沿，只给评估器。主指标使用潜在真值；`identified_yield_gap`先按最高带噪观测选优，再查其潜在质量。严格/较好/较宽标准分别为距各世界最高产率1/2/5个绝对百分点，不是相对百分比。

生成器本轮只使用既有moderate假设：截断前管级SD0.6pp、点级SD0.8pp，再裁到0–100%。模型不会读取这些常数。即使同管噪声模型匹配了生成器结构，也不能推断对独立误差、其他噪声幅度、异方差或真实HPLC普遍有效。

24个新世界仍来自已知四类解析公式。因此本研究最多支持这些家族参数分布内的泛化，不是新的化学机制或真实反应验证。真实SMBO没有已知全池Goal，界面不能假造最高产率基线。

## 16. 从代码到界面，再到可复核记录

统一入口为`v10opt.strategy.propose_batch(train_X, train_y, tube_ids, candidate_X, X_baseline, q, settings, seed, allowed_callback=None)`。它只接收已测产率及候选条件；输出候选位置和诊断，界面将位置还原为阴极、J、TEMPOL、乙腈比例、温度、TBAOAc的完整条件。

| 代码 | 职责 |
|---|---|
| `v10opt/models.py` | 同管噪声、完整训练R、与旧核一致的拟合 |
| `v10opt/acquisition.py` | 完整R缓存、原硬MC与坐标平均条件解析积分 |
| `v10opt/strategy.py` | UI与benchmark共享策略分派，旧配置委托旧实现 |
| `v10bench/runner.py` | 只揭晓已选管，保存原始轨迹及逐轮/终态证明 |
| `v10bench/report.py` | 只读统计、分层区间、Goal曲线、热图和完整条件回放 |
| `V10_PROTOCOL.md` | 预先冻结的开发、选择、留出、失败与时限规则 |

真实训练可用实际采样时间，但候选与baseline仍预测五个名义时间网格。相同配方的不同物理管必须有不同ID。同管模型仅支持已明确适配完整R的`curve_nehvi`和`curve_rb`；不能未经适配直接切到假设独立噪声的其他BoTorch缓存路径。

正式留出任一计划运行缺失或失败，主分析标记未完成；可展示已完成配对，但不删掉不利世界后当成原主分析，不补零、不重抽seed、不静默重试。报告图只是重放保存的记录，不会再次训练模型或生成实验。

## 17. 相关文献如何使用

以下论文提供潜在前沿积分和数值稳定性的背景；本包五坐标条件期望公式在上文单独推导，不能把它冒充成论文中的现成实现，也不据此宣称新颖性。

1. Samuel Daulton, Maximilian Balandat, and Eytan Bakshy. *Parallel Bayesian Optimization of Multiple Noisy Objectives with Expected Hypervolume Improvement*. Advances in Neural Information Processing Systems, 2021. https://proceedings.neurips.cc/paper/2021/hash/11704817e347269b7254e744b5e22dac-Abstract.html
2. Sebastian Ament, Samuel Daulton, David Eriksson, Maximilian Balandat, and Eytan Bakshy. *Unexpected Improvements to Expected Improvement for Bayesian Optimization*. Advances in Neural Information Processing Systems, 2023. https://proceedings.neurips.cc/paper/2023/hash/419f72cbd568ad62183f8132a3605a2a-Abstract-Conference.html
