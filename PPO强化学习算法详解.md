# PPO 强化学习算法详解

> 本文讨论 Proximal Policy Optimization（PPO，近端策略优化）的理论、数学直觉和训练实现，重点是常见的 **PPO-Clip**。文中算法公式依据 PPO、GAE 原论文；Stable-Baselines3（SB3）默认参数依据 **2.4.1 版 API 文档**，不把其他版本的文档或源码默认值混入该参数表。资料核对日期：2026-12-01。本文不含具体机器人或自动驾驶项目、CPU 部署及实测结果。

## 1. PPO 解决什么问题

策略梯度方法直接调整参数化策略，使高回报动作更可能出现。但它的更新效果依赖步长：更新太小，学习缓慢；更新太大，当前批次的梯度可能把策略推向表现很差的区域。与监督学习不同，策略改变后还会改变之后采集到的数据分布，因此不能简单地把一次梯度下降理解为在固定数据集上取得一点进步。

TRPO 用新旧策略之间的平均 KL 散度约束更新，并采用二阶近似求解。PPO 希望保留“每次更新不要离旧策略太远”的思想，同时主要使用一阶优化器和小批量随机梯度下降，降低实现与计算复杂度。PPO 原论文提出了两类主要方法：

- **PPO-Penalty**：在目标中加入自适应 KL 惩罚。
- **PPO-Clip**：对重要性采样比值进入目标的方式进行裁剪。现代 SB3、CleanRL 的常用 PPO 实现属于这一类。

PPO 的关键不是发明了新的神经网络，也不是简单地“把动作限制在范围内”，而是：

1. 用固定的旧策略采集一批数据；
2. 保存每个动作在旧策略下的对数概率；
3. 用新旧策略概率比构造代理目标；
4. 通过 clipped surrogate、有限个 epoch、小批量更新及可选的 KL 早停控制更新幅度。

### 1.1 PPO 在算法谱系中的位置

PPO 通常具有以下属性：

- **基于策略（policy-based）**：显式学习随机策略 $\pi_\theta(a\mid s)$，而不是只学习 Q 表或 Q 网络。
- **Actor-Critic**：Actor 是策略 $\pi_\theta$，Critic 是状态价值近似 $V_\phi(s)$。Critic 用于估计优势、降低策略梯度方差，也提供回报目标。
- **同策略（on-policy）**：用于一轮更新的数据由这一轮开始时的当前策略采集；更新若干次后，该批次被丢弃，再用最新策略重新采样。
- **无模型（model-free）**：不要求已知状态转移概率和奖励函数。
- **可处理离散或连续动作**：离散动作常用 Categorical 分布，连续动作常用高斯分布。
- **批量、同步更新**：先收集一批 rollout，再对该批数据做有限次复用。多个环境可以并行采集，但它们仍应处于同一个 rollout 策略版本之下。

“PPO 每批数据训练多个 epoch”并不使其自动成为 off-policy 算法。重要性采样可以修正部分分布差异，但不能无限延长旧数据的有效寿命。

## 2. 符号与基本对象

本文用 $t$ 表示一条轨迹中的时间，用 $k$ 表示一次 PPO 迭代的编号。$\theta_{\mathrm{old}}$ 在一次 rollout 开始前固定，在一整批数据的 epoch/minibatch 更新中不变；$\theta$ 则随优化器更新。

| 符号 | 含义 |
| --- | --- |
| $s_t,a_t,r_t$ | 时刻 $t$ 的状态、动作和由该转移得到的奖励 |
| $\gamma$ | 折扣因子，通常 $0\leq\gamma\leq1$ |
| $\pi_\theta(a\mid s)$ | 参数为 $\theta$ 的随机策略 |
| $\pi_{\mathrm{old}}$ | 采集当前 rollout 时固定下来的旧策略，即 $\pi_{\theta_{\mathrm{old}}}$ |
| $G_t$ | 折扣回报，$G_t=\sum_{l=0}^{\infty}\gamma^l r_{t+l}$，实际计算受终止和 rollout 边界影响 |
| $V^\pi(s)$ | 状态价值，$\mathbb E_\pi[G_t\mid s_t=s]$ |
| $Q^\pi(s,a)$ | 动作价值，$\mathbb E_\pi[G_t\mid s_t=s,a_t=a]$ |
| $A^\pi(s,a)$ | 优势，$Q^\pi(s,a)-V^\pi(s)$ |
| $V_\phi(s)$ | Critic 对状态价值的近似，参数为 $\phi$ |
| $\hat A_t$ | 用采样和 Critic 计算的优势估计；作为策略损失权重时视为常数 |
| $\delta_t$ | TD 残差，未终止时 $\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)$ |
| $\lambda$ | GAE 参数，不是 PPO 的 clip 系数 |
| $\epsilon$ | PPO-Clip 的裁剪宽度，常见写法为 $[1-\epsilon,1+\epsilon]$ |
| $r_t(\theta)$ | 新旧策略概率比，注意它与奖励 $r_t$ 使用了相同字母但含义不同 |
| $H(\pi(\cdot\mid s))$ | 策略在状态 $s$ 下的熵 |
| $N$ | 并行环境数 |
| $T$ | 每个环境每次 rollout 的步数 |
| $B$ | rollout 样本总数，$B=NT$ |
| $M$ | 一个训练 minibatch 的样本数 |
| $K$ | 每批 rollout 重复优化的 epoch 数 |
| $c_v,c_e$ | 总损失中的价值损失系数和熵系数 |

当比值与奖励可能混淆时，可把概率比写成 $\rho_t(\theta)$；本文仍沿用 PPO 论文的 $r_t(\theta)$。

## 3. 从策略梯度到 PPO

### 3.1 折扣回报与 vanilla policy gradient

以最大化折扣回报为目标：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{\infty}\gamma^t r_t\right].
$$

策略梯度定理给出如下常用估计形式：

$$
\nabla_\theta J(\theta)
=\mathbb E_{\tau\sim\pi_\theta}\left[
\sum_t \gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t
\right].
$$

实际文献和实现可能把折扣吸收进价值、优势或状态 visitation 分布中，因此公式表面上不一定都保留显式 $\gamma^t$。重要的是：**对数策略概率的梯度乘以一个衡量动作好坏的权重**。如果把 $G_t$ 换成与当前动作无关的基线 $b(s_t)$，期望梯度不变，却可降低方差：

$$
G_t-b(s_t).
$$

取 $b(s_t)=V^\pi(s_t)$，权重就成为优势 $A^\pi(s_t,a_t)$。实际用 $V_\phi$ 和有限轨迹估计它，得到 $\hat A_t$。最基本的策略梯度损失可写成

$$
L_{\mathrm{PG}}(\theta)
=\hat{\mathbb E}_t\left[\log\pi_\theta(a_t\mid s_t)\hat A_t\right].
$$

这里最大化 $L_{\mathrm{PG}}$，等价于最小化 $-L_{\mathrm{PG}}$。$\hat A_t>0$ 时提高该动作概率；$\hat A_t<0$ 时降低该动作概率。$\hat A_t$ 在当前这次梯度计算中被当作常数，不对它反向传播。

### 3.2 为什么引入 importance sampling ratio

假设数据来自旧策略 $\pi_{\mathrm{old}}$，但希望评估新策略 $\pi_\theta$ 对同一批状态动作的重视程度。对动作分布做重要性采样：

$$
\mathbb E_{a\sim\pi_\theta}[f(a)]
=\mathbb E_{a\sim\pi_{\mathrm{old}}}
\left[\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{old}}(a\mid s)}f(a)\right].
$$

定义

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}
=\exp\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{old}}(a_t\mid s_t)\right).
$$

于是无裁剪代理目标为

$$
L^{\mathrm{CPI}}(\theta)
=\hat{\mathbb E}_t\left[r_t(\theta)\hat A_t\right].
$$

在 rollout 尚未用于更新时，$\theta=\theta_{\mathrm{old}}$，所以 $r_t(\theta)=1$。此时

$$
\nabla_\theta r_t(\theta)\hat A_t
=r_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\hat A_t
=\nabla_\theta\log\pi_\theta(a_t\mid s_t)\hat A_t,
$$

与在旧策略数据上估计普通策略梯度一致。

但多轮更新后 $r_t(\theta)$ 不再等于 1。若优势为正，无裁剪目标会不断奖励“继续提高这个动作的概率”；若优势为负，则不断奖励继续压低概率。样本少、优势有噪声时，这会造成过大更新。

### 3.3 Clipped surrogate objective

PPO-Clip 的单样本目标及批量目标为

$$
\ell_t^{\mathrm{CLIP}}(\theta)
=\min\left(
 r_t(\theta)\hat A_t,
 \operatorname{clip}\big(r_t(\theta),1-\epsilon,1+\epsilon\big)\hat A_t
\right),
$$

$$
L^{\mathrm{CLIP}}(\theta)
=\hat{\mathbb E}_t\left[\ell_t^{\mathrm{CLIP}}(\theta)\right].
$$

`clip` 只作用于概率比进入目标的那一项，不是裁剪参数、梯度、动作或 KL 散度。$\min$ 取两项中较悲观的一项，使目标不会因策略朝“有利方向”无限改变而继续上升。

### 3.4 正优势与负优势：分段看 $\min$

设 $\hat A_t=A>0$，概率比记作 $r$，并令 $\bar r=\operatorname{clip}(r,1-\epsilon,1+\epsilon)$。目标为 $\min(rA,\bar rA)$。

- $r<1-\epsilon$：$r<\bar r=1-\epsilon$，所以 $\ell=rA$，仍有普通策略梯度。
- $1-\epsilon\leq r\leq1+\epsilon$：$r=\bar r$，所以 $\ell=rA$。
- $r>1+\epsilon$：$r>\bar r=1+\epsilon$，所以 $\ell=(1+\epsilon)A$，达到常数上限。

因此正优势样本鼓励提高动作概率，但当 $r>1+\epsilon$ 后，**继续提高概率不会增加这个样本的目标值，其该样本的代理目标梯度为零**。

设 $\hat A_t=A<0$：

- $r<1-\epsilon$：$r<\bar r=1-\epsilon$，乘负数后有 $rA>\bar rA$，所以 $\ell=(1-\epsilon)A$，达到常数上限。
- $1-\epsilon\leq r\leq1+\epsilon$：$\ell=rA$。
- $r>1+\epsilon$：$r>\bar r=1+\epsilon$，乘负数后有 $rA<\bar rA$，所以 $\ell=rA$，仍有普通策略梯度。

因此负优势样本鼓励降低动作概率，但当 $r<1-\epsilon$ 后，**继续降低概率不再增加目标值**。

可用下表总结真正被采用的分支：

| 优势符号 | 比值范围 | 单样本目标 | 是否还有直接策略梯度 |
| --- | --- | --- | --- |
| $A>0$ | $r<1-\epsilon$ | $rA$ | 有 |
| $A>0$ | $r>1+\epsilon$ | $(1+\epsilon)A$ | 无 |
| $A<0$ | $r<1-\epsilon$ | $(1-\epsilon)A$ | 无 |
| $A<0$ | $r>1+\epsilon$ | $rA$ | 有 |

边界内部均为 $rA$。这是一种**单边、依优势符号而定的悲观裁剪**，不是对所有越界样本一律停止更新。

### 3.5 手算 clipping

令 $\epsilon=0.2$，裁剪区间为 $[0.8,1.2]$。以下每个样本独立计算，彼此无关。

**例 1：正优势，越过上界。**

若 $\hat A_t=2$，$r_t=1.5$：

$$
r_t\hat A_t=1.5\times2=3.0,
$$

$$
\operatorname{clip}(r_t,0.8,1.2)\hat A_t=1.2\times2=2.4.
$$

所以 $\ell_t=\min(3.0,2.4)=2.4$。继续把概率比从 1.5 增到 2.0，目标仍是 2.4。

**例 2：负优势，越过下界。**

若 $\hat A_t=-2$，$r_t=0.5$：

$$
r_t\hat A_t=0.5\times(-2)=-1.0,
$$

$$
\operatorname{clip}(r_t,0.8,1.2)\hat A_t=0.8\times(-2)=-1.6.
$$

所以 $\ell_t=\min(-1.0,-1.6)=-1.6$。继续降低概率不会带来更高目标。

**例 3：负优势，越过上界。**

若 $\hat A_t=-2$，$r_t=1.5$：

$$
\ell_t=\min(1.5\times(-2),1.2\times(-2))
=\min(-3.0,-2.4)=-3.0.
$$

该项没有被压成常数。优化器仍可通过降低 $r_t$ 改善目标。

实现若采用梯度下降，常写

$$
L_{\mathrm{policy}}=-\hat{\mathbb E}_t[\ell_t^{\mathrm{CLIP}}].
$$

这与把两个带负号的候选损失取 `max` 等价。

## 4. GAE：优势函数如何估计

### 4.1 TD 残差与 $k$ 步优势

先忽略回合边界，用近似价值函数 $V$ 定义

$$
\delta_t^V=r_t+\gamma V(s_{t+1})-V(s_t).
$$

若 $V=V^\pi$，对下一状态取期望：

$$
\mathbb E[\delta_t^V\mid s_t,a_t]
=Q^\pi(s_t,a_t)-V^\pi(s_t)
=A^\pi(s_t,a_t).
$$

若 $V$ 不准确，单步残差会引入偏差，但它只依赖一步奖励，方差通常较低。

$k$ 步优势估计可写成

$$
\hat A_t^{(k)}
=\sum_{l=0}^{k-1}\gamma^l\delta_{t+l}^V
=-V(s_t)+\sum_{l=0}^{k-1}\gamma^l r_{t+l}+\gamma^k V(s_{t+k}).
$$

这是望远镜求和：中间的 $V(s_{t+l})$ 相互抵消。$k=1$ 是 TD(0) 风格的一步优势；$k\to\infty$ 时变成经验回报减去价值基线：

$$
\hat A_t^{(\infty)}=\sum_{l=0}^{\infty}\gamma^l r_{t+l}-V(s_t).
$$

### 4.2 GAE 定义与递推

GAE 对各个 $k$ 步估计做指数加权：

$$
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=(1-\lambda)\sum_{k=1}^{\infty}\lambda^{k-1}\hat A_t^{(k)}
=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}^V.
$$

有限长度轨迹中，求和在终止状态或 rollout 边界按规则停止。实现通常从后向前递推：

$$
\hat A_t=\delta_t+\gamma\lambda\,m_{t+1}\hat A_{t+1},
$$

其中 $m_{t+1}$ 是回合连续性掩码；真实终止后为 0，普通进行中的转移为 1。配合带掩码的 TD 残差，就能正确阻断跨回合传播。

两个极端：

- $\lambda=0$：$\hat A_t=\delta_t$。更依赖当前 Critic，通常低方差；Critic 不准时偏差更大。
- $\lambda=1$：$\hat A_t=\sum_l\gamma^l\delta_{t+l}$；在完整终止轨迹上等价于折扣回报减去基线。通常较少依赖未来 bootstrap 的准确性，但回报求和方差更大。

因此常说“较小的 $\lambda$ 偏向低方差、高偏差；较大的 $\lambda$ 偏向低偏差、高方差”。这句话需加限定：**GAE 的偏差来自近似价值函数及有限 bootstrap，不应把 $\lambda=1$ 在任何有限实现中都绝对说成零偏差、零方差以外的完美估计**。

$\gamma$ 和 $\lambda$ 不是同一个旋钮。$\gamma$ 定义折扣价值尺度及远期奖励的权重，也影响偏差—方差；$\lambda$ 控制不同步长优势估计的混合。有效时间尺度可粗略看作 $1/(1-\gamma)$ 与 $1/(1-\gamma\lambda)$，但它们并非可以相互替代。

### 4.3 Critic 的回报目标

SB3、CleanRL 常用

$$
\hat R_t=\hat A_t+V_{\phi_{\mathrm{old}}}(s_t)
$$

作为价值回归目标，再最小化

$$
L_V(\phi)=\hat{\mathbb E}_t\left[\left(V_\phi(s_t)-\hat R_t\right)^2\right].
$$

$\hat R_t$ 是当前 rollout 下固定计算出的目标，不应在每个 minibatch 中随新 Critic 重新生成。价值网络与策略网络可以共享部分特征，也可以完全分离；共享时总损失会同时影响共享参数。

### 4.4 终止、截断与 rollout 边界：三种情况不能混为一谈

Gymnasium 用 `terminated` 表示 MDP 语义上的终止，用 `truncated` 表示时间限制等外部截断。它们对 bootstrap 的处理不同。

**真实终止（terminated=True）。** 终止状态之后没有原任务的后续回报：

$$
\delta_t=r_t+\gamma(1-d_{t+1})V(s_{t+1})-V(s_t),
\qquad d_{t+1}=1,
$$

所以 $V(s_{t+1})$ 被屏蔽，GAE 递推也在此停止。不能把下一个自动 reset 回合的初始状态价值接进来。

**时间限制截断（truncated=True，terminated=False）。** 任务本身未必到达吸收状态，只是本次交互被外部停止。若仍在学习该截断状态之后的延续价值，应使用最终观测 $s_t^{\mathrm{final}}$ 做 bootstrap：

$$
\delta_t=r_t+\gamma V(s_t^{\mathrm{final}})-V(s_t).
$$

但当前回合的 GAE 递推不能连接到自动 reset 后的新回合。因此需要分别表达“**TD 目标里是否 bootstrap**”和“**GAE 是否跨回合继续递推**”，仅有一个 `done` 布尔值往往不够。

**rollout 恰好用完，但回合未结束。** 这不是 MDP 终止，应在缓冲区最后一个实际下一状态 $s_T$ 上估计 $V(s_T)$：

$$
\delta_{T-1}=r_{T-1}+\gamma V(s_T)-V(s_{T-1}).
$$

若最后一个状态恰好真实终止，则该 bootstrap 值置零；若恰好时间截断，则按上一条处理。

SB3 的 on-policy rollout 源码对带 `TimeLimit.truncated` 和 `terminal_observation` 的完成转移，将 $\gamma V(\text{terminal\_observation})$ 加到该步奖励中，再以 episode-start/done 掩码阻断跨回合 GAE；rollout 末尾另外计算 `last_values`。这是一种等价的实现组织方式，而不是把截断当真实终止。

**一句话校验：真实终止不 bootstrap；时间截断通常 bootstrap 最终观测；普通 rollout 末尾 bootstrap 下一观测；任何情况下都不要把新回合当成旧回合的下一状态。**

## 5. Actor、Critic、熵与总损失

常见的联合训练损失为

$$
L(\theta,\phi)
=-L^{\mathrm{CLIP}}(\theta)
+c_v L_V(\phi)
-c_e\hat{\mathbb E}_t\left[H\left(\pi_\theta(\cdot\mid s_t)\right)\right].
$$

使用梯度下降最小化该式。

### 5.1 熵项的意义

离散策略熵为

$$
H(\pi(\cdot\mid s))=-\sum_a\pi(a\mid s)\log\pi(a\mid s).
$$

熵越大，动作分布通常越均匀。加上 $-c_eH$ 到最小化损失，相当于在最大化目标中加 $+c_eH$，鼓励保留探索，避免策略过早变得过于确定。

$c_e$ 不是越大越好：

- 太小：某些任务中策略可能过早收敛，探索不足。
- 太大：持续随机性可能压过回报信号，使最终策略不够果断。
- 不同动作空间熵的尺度不同，离散与高斯策略不能直接照搬同一个系数。

### 5.2 价值损失系数的意义

$c_v$ 控制 Critic 回归在联合损失中的相对权重。它不改变监督目标本身，而是改变共享优化器更新中价值梯度的相对贡献。

- 太小：Critic 学不好，优势噪声或偏差较大，策略更新失去可靠基线。
- 太大：若 Actor/Critic 共享网络，价值回归可能主导共享特征，削弱策略学习。
- 若两者完全分离并使用独立优化器，系数的作用和共享网络情形不完全相同。

价值损失数值还受奖励尺度、回报尺度和网络初始化影响，不能仅凭绝对值跨任务比较。

## 6. 连续高斯策略与离散策略

### 6.1 离散动作

若动作空间有 $n$ 个离散动作，Actor 输出 logits $z_1,\ldots,z_n$：

$$
\pi_\theta(a=i\mid s)=
\frac{\exp z_i}{\sum_{j=1}^{n}\exp z_j}.
$$

采样用 Categorical 分布，评估旧动作时用同一组 logits 计算该动作的 `log_prob`。数值实现应使用 `log_softmax` 或框架的分布对象，避免直接先算概率再取对数导致下溢。

熵为

$$
H=-\sum_i p_i\log p_i,
$$

范围是 $0$ 到 $\log n$。确定性评估通常选择概率最大的动作。

### 6.2 连续对角高斯策略

设动作维数为 $d$。常见 Actor 输出均值向量 $\mu_\theta(s)\in\mathbb R^d$，并学习对数标准差 $\ell\in\mathbb R^d$：

$$
\sigma=\exp(\ell),\qquad
a\sim\mathcal N(\mu_\theta(s),\operatorname{diag}(\sigma^2)).
$$

学习 `log_std` 而非直接学习 `std` 的好处是：

- $\sigma=\exp(\ell)>0$ 自动满足标准差为正；
- 对数参数化便于跨数量级调整；
- 避免网络直接输出负标准差。

`log_std` 可以是全局可学习参数，即**状态无关**，每个动作维一个；也可以由网络根据状态输出，即**状态相关**。SB3 的普通 Box Actor-Critic 策略和 CleanRL 连续 PPO 都采用状态无关的可学习 `log_std`；CleanRL 源码中 `actor_logstd` 初始化为 0，所以初始标准差为 1。SB3 对应策略文档的 `log_std_init=0.0` 也是这一含义。gSDE 是另一种探索参数化，不应与这里的基本高斯混为一谈。

第 $i$ 维的高斯概率密度是

$$
p(a_i\mid s)=
\frac{1}{\sqrt{2\pi}\sigma_i}
\exp\left(-\frac{(a_i-\mu_i)^2}{2\sigma_i^2}\right).
$$

对数密度为

$$
\log p(a_i\mid s)
=-\frac{(a_i-\mu_i)^2}{2\sigma_i^2}
-\log\sigma_i
-\frac12\log(2\pi).
$$

若各维条件独立，联合对数密度必须对维数求和：

$$
\log\pi_\theta(a\mid s)
=\sum_{i=1}^{d}\left[
-\frac{(a_i-\mu_i)^2}{2\sigma_i^2}
-\ell_i
-\frac12\log(2\pi)
\right].
$$

少写 $-\ell_i$ 会让标准差学习错误；忘记对动作维求和，会让概率比、熵和动作维数定义不一致。

对角高斯熵为

$$
H=\sum_{i=1}^{d}\frac12\log\left(2\pi e\sigma_i^2\right)
=\sum_{i=1}^{d}\left(\ell_i+\frac12\log(2\pi e)\right).
$$

连续分布的微分熵可以为负，这与“离散熵非负”不矛盾。因此不能仅凭高斯熵为负就判定实现错误，也不能把离散动作熵的正常范围套到连续动作上。

若需要数值例子：取一维 $\mu=0$，$\ell=0$，所以 $\sigma=1$。在 $a=0$ 处

$$
\log p(0)=-\frac12\log(2\pi)\approx-0.91894.
$$

概率密度可大于 1，因为它是密度而不是离散概率；真正有意义的是密度在区间上的积分。

### 6.3 动作尺度、裁剪与存储哪个动作

无界高斯可能产生超出环境 `Box(low, high)` 的动作。常见办法有两种。

**直接裁剪后执行。** 环境执行

$$
a_{\mathrm{exec}}=\operatorname{clip}(a_{\mathrm{sample}},a_{\mathrm{low}},a_{\mathrm{high}}).
$$

SB3 默认非 squash 的 Box PPO 采用这种思路：对环境执行裁剪后的动作，但 rollout 保存未裁剪采样动作及它当时的高斯 `log_prob`。更新时仍对保存的未裁剪动作计算高斯对数密度。

这保持了内部采样与概率计算的一致性，但必须意识到：环境实际看到的是经过非线性裁剪的动作，大量采样落在边界外时，学习分布与真实执行分布之间会有差异。

**归一化动作再反归一化。** 先在 $[-1,1]^d$ 附近建模，执行前映射：

$$
a_{\mathrm{exec}}=b+\operatorname{scale}\odot u,
$$

其中 $b=(a_{\mathrm{high}}+a_{\mathrm{low}})/2$，$\operatorname{scale}=(a_{\mathrm{high}}-a_{\mathrm{low}})/2$。若 $u$ 未经过非线性变换，仿射缩放的密度修正为

$$
\log p_a(a\mid s)=\log p_u(u\mid s)-\sum_i\log|\operatorname{scale}_i|,
\qquad u=(a-b)/\operatorname{scale}.
$$

常数项在同一组固定尺度下有时不影响某些梯度比较，但写通用概率模型、比较不同尺度或计算熵时不应随意省略。

### 6.4 tanh-squashed Gaussian 的密度修正

若先采样 $u\sim\mathcal N(\mu,\operatorname{diag}(\sigma^2))$，再令 $a=\tanh u$，不能直接把 $a$ 代入原高斯密度。根据变量变换公式：

$$
p_a(a\mid s)=p_u(u\mid s)\left|\det\frac{\partial a}{\partial u}\right|^{-1},
\qquad u=\operatorname{artanh}a.
$$

逐维形式为

$$
\log p_a(a_i\mid s)
=\log p_u(u_i\mid s)-\log(1-a_i^2).
$$

$d$ 维独立动作：

$$
\log\pi(a\mid s)
=\sum_{i=1}^{d}\left[\log p_u(u_i\mid s)-\log(1-\tanh^2u_i)\right].
$$

因为 $\tanh'(u)=1-\tanh^2u$，两式相同。再映射到实际动作范围时，还要减去 $\sum_i\log|\operatorname{scale}_i|$。

数值实现不应直接对接近 $\pm1$ 的 $a$ 算 `log(1-a*a)`，否则容易得到负无穷；更稳定的方式是由 $u$ 使用

$$
\log(1-\tanh^2u)=2\left(\log2-u-\operatorname{softplus}(-2u)\right),
$$

或采用框架已经实现的 TanhTransform/缓存逆变换。采样的旧策略和更新的新策略必须使用**同一个变换约定**。

squash 后的熵一般没有上述对角高斯的简单闭式，通常可用 $-\log\pi(a\mid s)$ 的样本均值估计。不要把原高斯熵直接当作 tanh 后分布的精确熵。

## 7. 一次 PPO 更新究竟怎样组织

### 7.1 Rollout、epoch 与 minibatch

若有 $N$ 个环境，每个环境采集 $T$ 步，一轮共有

$$
B=NT
$$

条状态—动作转移。每条通常保存：

$$
(s_t,a_t,r_t,d_t,\log\pi_{\mathrm{old}}(a_t\mid s_t),V_{\phi_{\mathrm{old}}}(s_t))
$$

以及终止/截断、最终观测等边界信息。

- **rollout**：当前旧策略与环境交互得到的一段批数据，不是从模型想象出的规划轨迹。
- **epoch**：将整个 rollout 批次重新打乱并完整遍历一次。
- **minibatch**：一次前向、反向和优化器更新使用的子集，大小为 $M$。
- **gradient updates**：每轮约为 $K\lceil B/M\rceil$，若要求整除则约为 $K B/M$。KL 早停可能减少更新次数。

例如 $N=4,T=256$，则 $B=1024$。若 $M=256,K=4$，每轮把 1024 条样本分成 4 个 minibatch，重复 4 个 epoch，最多 16 次优化器更新。**环境的总交互步数仍是 1024，不是 4096**；重复的是样本消费，不是新增采样。

`total_timesteps` 通常按所有环境实际步数之和计数，而非按向量环境调用的 `step` 次数计数。

### 7.2 为什么 `log_prob` 必须来自旧策略

概率比分母是

$$
\log\pi_{\mathrm{old}}(a_t\mid s_t),
$$

它必须在**产生 $a_t$ 的那个策略版本**下计算并立即保存。之后在若干 epoch 中，用当前网络重新计算的是分子 $\log\pi_\theta(a_t\mid s_t)$，分母始终不变。

错误做法包括：

- 更新后才补算并把它当旧策略 `log_prob`；
- 每个 minibatch 同时覆盖旧 `log_prob`；
- 用新策略的均值重新采样一个动作再计算比值；
- 连续动作中保存裁剪后的动作，却按未裁剪高斯的约定评估，或反过来；
- tanh 策略的旧策略有密度修正，新策略计算却漏掉修正。

若分子、分母都来自同一个新网络，则每轮比值恒为 1，PPO 的新旧机制就失效了。实现检查的第一条是：**每个 rollout 的第一次更新前，比值应约为 1，`log_ratio` 应约为 0**。之后随着 minibatch 更新，比值逐渐偏离 1 是正常现象。

优势 $\hat A_t$、回报目标 $\hat R_t$ 和旧 `log_prob` 都应在这批数据的训练阶段固定。当前网络只负责重新评估策略、价值和熵。

### 7.3 多环境采集不等于多份旧策略

并行环境主要提高采样吞吐和状态覆盖。同一轮通常用同一组参数对所有环境采样，再合并为 $B$ 条数据。异步实现若允许不同 worker 用明显不同的策略版本，就必须额外考虑策略滞后，不能仍把它当作最简单的同步 PPO。

`DummyVecEnv` 在同一进程中顺序执行环境，`SubprocVecEnv` 用子进程并行。这个差别影响运行方式，不改变 PPO 数学定义。

### 7.4 优势、观测和奖励的归一化与裁剪

**优势归一化。** 常在 minibatch 内计算：

$$
\tilde A_i=\frac{\hat A_i-\operatorname{mean}(\hat A)}
{\operatorname{std}(\hat A)+10^{-8}}.
$$

它让不同 minibatch 的梯度尺度更稳定，但会改变原始优势的相对尺度，不是 PPO 原论文目标不可缺少的定义。样本数为 1 时归一化无意义并可能产生 NaN。

**观测归一化。** 用训练时运行均值和方差调整输入尺度，常再裁剪极端标准化观测。评估时必须冻结并复用同一统计量，不能重新 fit，也不能让训练与评估使用不同变换。

**奖励缩放或裁剪。** 可控制回报量纲和异常大奖励，但也可能改变任务本身的偏好。例如裁剪会抹平超过阈值的奖励差异。若 `VecNormalize` 用折扣回报的运行统计缩放奖励，其 $\gamma$ 应与算法的折扣设定保持一致。

**价值损失裁剪。** 一些实现限制新价值相对旧价值的变化：

$$
V_{\mathrm{clip}}
=V_{\mathrm{old}}+
\operatorname{clip}(V_\phi-V_{\mathrm{old}},-\epsilon_v,\epsilon_v),
$$

$$
L_V^{\mathrm{clip}}
=\hat{\mathbb E}_t\left[
\max\left((V_\phi-\hat R)^2,(V_{\mathrm{clip}}-\hat R)^2\right)
\right].
$$

它与策略 ratio clipping 是不同机制，且依赖奖励/回报尺度。SB3 默认不启用；CleanRL 的对应单文件实现默认启用。不能把二者默认值互换。

**梯度范数裁剪。** 是限制反向传播梯度大小、改善数值稳定性的另一项机制，也不等于限制策略 KL。

### 7.5 学习率衰减与 KL 早停

训练过程中可线性衰减学习率：

$$
\alpha_j=\alpha_0\frac{N_{\mathrm{updates}}-j}{N_{\mathrm{updates}}}
$$

或按剩余训练进度计算。其目的通常是前期较快学习、后期减小震荡。学习率衰减不是 PPO-Clip 的定义要求；CleanRL 对应脚本默认开启，而 SB3 的浮点学习率参数默认是常数，需显式传 schedule 才会衰减。

可监测近似 KL 并提前停止该批次的 epoch。SB3 源码采用样本估计

$$
\widehat D_{\mathrm{KL}}
=\operatorname{mean}\left[(r-1)-\log r\right],
$$

对应从旧策略样本估计 $D_{\mathrm{KL}}(\pi_{\mathrm{old}}\Vert\pi_\theta)$ 的非负 $k_3$ 形式。它不是精确在整个状态空间积分得到的 KL。另一个简单量 $-\operatorname{mean}(\log r)$ 可能有偏且出现负值，不宜误认为严格 KL。

## 8. PPO-Clip 伪代码

下面伪代码强调数据版本与边界处理，不绑定某个库的张量形状。

```text
初始化策略参数 θ，价值参数 φ
为 N 个环境分别 reset，保留每个环境的回合状态

重复直到达到采样预算：
    # 1. 固定本轮回合的策略与价值版本
    θ_old ← θ
    φ_old ← φ
    清空 rollout buffer

    # 2. 只由 π_θ_old 采样
    对每个环境并行采集 T 步：
        用当前观测 s：
            a ~ π_θ_old(·|s)
            old_logp ← log π_θ_old(a|s)   # 采样当时立即保存
            old_value ← V_φ_old(s)
        将策略动作按统一动作约定送入环境
        获得 reward、terminated、truncated、下一观测和 info

        若时间截断且需要 bootstrap：
            保存 info 中的最终观测 final_obs
            为该转移保留 γ V_φ_old(final_obs) 的 bootstrap 信息
        若真实终止：
            该转移的未来价值为 0
        保存 s、a、reward、old_logp、old_value、回合边界和动作变换所需信息

        回合结束后环境可 reset，但最终观测不可被 reset 后的新初始观测替代

    # 3. 普通 rollout 末尾不是终止，需 bootstrap
    对每个尚未结束的环境计算 last_value = V_φ_old(next_obs)

    # 4. 沿各环境自己的时间轴反向计算 GAE
    真实终止：TD 未来价值和 GAE 后续项均置 0
    时间截断：TD 可用 final_obs 价值，GAE 不连到新 reset 回合
    普通边界：TD 用 last_value，GAE 在已有 rollout 范围内递推
    returns[t] ← advantages[t] + old_value[t]

    # 5. 整个训练阶段固定 old_logp、advantages、returns、old_value
    重复 K 个 epoch，或直到满足 KL 早停：
        打乱 B=N*T 条样本，按大小 M 划分 minibatch
        对每个 minibatch：
            用当前 θ、φ 重新评估保存的观测与保存的动作
            new_logp ← log π_θ(a|s)
            ratio ← exp(new_logp - old_logp)

            可选：在该 minibatch 内标准化 advantages，之后视为常数
            unclipped ← ratio * advantage
            clipped ← clamp(ratio, 1-ε, 1+ε) * advantage
            policy_loss ← -mean(min(unclipped, clipped))

            value_loss ← mean((V_φ(s)-returns)^2)  # 或明确的 value clipping 变体
            entropy_loss ← -mean(H[π_θ(·|s)])
            loss ← policy_loss + c_v*value_loss + c_e*entropy_loss

            清空梯度；loss 反向传播
            可选：按全局梯度范数裁剪
            优化器更新 θ、φ（共享参数时统一处理）

        可选：估计新旧策略 KL，超过阈值就停止剩余 epoch

    丢弃本批 rollout；下一轮用最新 θ 重新采样
```

若 Actor 与 Critic 完全分离，可以用两个优化器分别最小化策略损失（含熵）和价值损失。若参数共享，应避免对同一梯度图错误地连续两次 backward；联合损失或正确保留计算图是常见处理方式。

## 9. 常见误区与理论边界

### 9.1 “Clip 把新旧策略比值硬限制在 $[1-\epsilon,1+\epsilon]$”——错误

代码中的 `clamp(ratio, ...)` 只构造目标的第二项；原始 $r_t(\theta)$ 完全可能越界。越界后有些样本梯度变成零，但同 minibatch 其他样本、价值损失、熵损失和共享参数仍可继续改变策略，后续更新还会继续扩大差异。

因此 **PPO-Clip 不是硬信赖域，也不保证每次更新 KL 小于某个值**。它是一种削弱继续偏离旧策略激励的代理目标。需要额外保护时，可使用 KL 早停、减小学习率、减少 epoch、调整 minibatch 等。Spinning Up 和 SB3 文档都明确指出 clipping 后仍可能出现过大更新。

### 9.2 “重要性采样让旧数据可以永久复用”——错误

比值修正的是特定动作分布的期望，不等于可以无限修正整个轨迹 visitation 分布。多 epoch 后数据相对当前策略越来越旧，$\hat A_t$ 也由旧 Critic 和旧策略轨迹计算。epochs 太多、学习率太大时可能严重过拟合该批次或产生过大 KL。

### 9.3 “PPO 使用 buffer，所以是 replay-based off-policy”——错误

PPO 的 rollout buffer 是短期批次存储，通常在一轮有限次训练后清空。SAC 等 off-policy 算法的 replay buffer 则长期保存来自许多历史策略的转移，并不断随机采样重用。两者名字里都有 buffer，数据生命周期和学习目标不同。

### 9.4 “PPO 一定单调提升，或一定收敛到最优”——错误

TRPO 的理论动机与近似约束不能被直接继承为 PPO-Clip 的单调提升保证。函数逼近、GAE 偏差、有限采样、非凸优化、clipping 和实现技巧都会破坏理想化假设。训练曲线上升也不是数学证明。

### 9.5 “On-policy 就是每条样本只能用一次”——不准确

严格的数据生成语义是当前策略采样；PPO 允许在一个短期批次内做少量复用。判断重点不是“恰好一次梯度”，而是是否长期依赖任意旧策略数据，以及更新是否仍围绕近期当前策略 rollout。

### 9.6 “价值越准，策略回报日志就越高”——不一定

价值损失下降可能只说明 Critic 更拟合当前 rollout 的回报目标；若策略同时在变化，目标也在变化。策略熵、KL、clip fraction、episode return、成功率等需要共同观察。

### 9.7 “奖励归一化只是无害的数值技巧”——错误

缩放正奖励通常主要改变尺度，但折扣、终止处理和优势归一化会共同影响梯度；裁剪更会改变原始奖励排序。归一化统计量的保存、冻结与复现是训练正确性的一部分。

## 10. 与 TRPO、A2C、SAC 的比较

以下比较针对这些算法的典型形式，不表示所有扩展变体。

| 维度 | PPO-Clip | TRPO | A2C | SAC |
| --- | --- | --- | --- | --- |
| 基本类型 | on-policy Actor-Critic | on-policy 策略优化，常配 Critic/GAE | on-policy Actor-Critic | off-policy 最大熵 Actor-Critic |
| 数据复用 | 当前 rollout 内少量 epoch | 当前批次用于近似约束更新 | 通常近期批次少量更新，常见同步多 worker | 长期 replay buffer，多历史策略数据 |
| 控制更新方式 | ratio clipped surrogate，一阶优化 | 平均 KL 约束，二阶近似、共轭梯度与线搜索 | 普通策略梯度和价值回归，一阶优化 | 最大化回报与熵，使用软 Q 学习目标 |
| KL 性质 | 无硬 KL 保证，可另加早停 | 核心是近似 KL 信赖域 | 无 PPO 式信赖域机制 | 不是 PPO 式新旧策略信赖域 |
| 动作空间 | 离散、连续均可 | 离散、连续均可 | 离散、连续均可 | 常见形式面向连续动作；也有离散变体 |
| 探索来源 | 随机当前策略与可选熵奖励 | 随机策略 | 随机策略与熵奖励 | 随机策略和显式最大熵目标 |
| 实现/计算特点 | 比 TRPO 简洁，需权衡复用次数 | 实现和每轮计算更复杂 | 简单直接，通常较少重复利用每批数据 | 样本复用充分，但 replay、目标网络和软价值更新更复杂 |

**PPO 与 TRPO。** 两者都关心新旧策略变化，但 TRPO 把 KL 作为约束并近似求解约束优化；PPO-Clip 把它替换为简单的一阶代理目标。不能把“目的相似”写成“约束等价”。

**PPO 与 A2C。** 两者都可使用同步多环境 Actor-Critic、GAE、熵和价值损失。PPO 增加固定旧策略比值、clipped surrogate 和一轮内多 minibatch/epoch 复用。把 PPO 的 `n_epochs` 设为 1 也不必然在所有实现细节上与某库 A2C 完全等价，因为网络、优化器、优势处理和更新频率仍可能不同。

**PPO 与 SAC。** PPO 当前批次训练后重采样，SAC 长期 replay；PPO 常用高斯或离散随机策略直接优化 clipped surrogate，SAC 通过软 Bellman 目标学习 Q，并最大化期望 Q 与熵。不能仅凭“都输出高斯动作”就说它们算法相近。

## 11. SB3 2.4.1 PPO 默认参数与实现说明

### 11.1 版本口径

本节以 [SB3 2.4.1 PPO API 文档](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)为版本锚点。master 文档会随开发分支变化，其页面版本号、参数或源码行为不应倒填到 2.4.1。复现训练时还应记录实际 `stable_baselines3.__version__`、依赖版本、完整构造参数及策略参数，而不是仅引用本节默认值。

SB3 2.4.1 的 PPO 构造签名为：

```python
PPO(
    policy, env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    clip_range_vf=None,
    normalize_advantage=True,
    ent_coef=0.0,
    vf_coef=0.5,
    max_grad_norm=0.5,
    use_sde=False,
    sde_sample_freq=-1,
    rollout_buffer_class=None,
    rollout_buffer_kwargs=None,
    target_kl=None,
    stats_window_size=100,
    tensorboard_log=None,
    policy_kwargs=None,
    verbose=0,
    seed=None,
    device="auto",
    _init_setup_model=True,
)
```

### 11.2 主要参数

| 参数 | 2.4.1 默认值 | 含义与注意事项 |
| --- | --- | --- |
| `learning_rate` | `3e-4` | Adam 学习率；可传常数或随剩余训练进度变化的 schedule |
| `n_steps` | `2048` | **每个环境**每轮 rollout 步数，即 $T$ |
| `batch_size` | `64` | 优化时 minibatch 大小 $M$，不是总 rollout 大小 |
| `n_epochs` | `10` | 每轮 rollout 最多完整遍历 10 次；`target_kl` 可提前终止 |
| `gamma` | `0.99` | 折扣因子 $\gamma$ |
| `gae_lambda` | `0.95` | GAE 的 $\lambda$ |
| `clip_range` | `0.2` | 策略比值裁剪宽度 $\epsilon$，也可为 schedule |
| `clip_range_vf` | `None` | 默认不做价值函数裁剪；启用后该值与回报尺度有关 |
| `normalize_advantage` | `True` | 默认在训练 minibatch 中标准化优势 |
| `ent_coef` | `0.0` | 默认不额外加熵奖励；策略自身仍是随机策略 |
| `vf_coef` | `0.5` | 价值损失在联合损失中的系数 |
| `max_grad_norm` | `0.5` | 梯度全局范数裁剪阈值，不是 ratio 或动作裁剪 |
| `use_sde` | `False` | 默认不使用 generalized State-Dependent Exploration |
| `sde_sample_freq` | `-1` | gSDE 噪声采样频率；`-1` 表示只在 rollout 开始采样 |
| `target_kl` | `None` | 默认不做 KL 早停；不是硬 KL 约束 |
| `stats_window_size` | `100` | 日志中回合回报、长度和成功率等滑动平均窗口 |
| `device` | `"auto"` | 自动选设备；纯算法理论不因此改变 |
| `seed` | `None` | 不设置时未固定随机种子；固定种子也不必然跨硬件完全可复现 |

总 rollout 大小是 `n_steps * env.num_envs`，不是单独的 `n_steps`。若 `n_envs=1`，默认一轮是 2048 条；若 `n_envs=4`，一轮是 8192 条，而 `batch_size=64` 仍表示每次优化取 64 条。官方建议让 `batch_size` 整除总 rollout 大小，避免最后一个不完整 minibatch。启用优势归一化时，`batch_size` 和总样本数都应大于 1。

### 11.3 与策略对象有关的默认值

SB3 2.4.1 PPO 文档列出的 `ActorCriticPolicy` 还包含：

- `activation_fn=Tanh`；
- `ortho_init=True`；
- `log_std_init=0.0`；
- `full_std=True`；
- `use_expln=False`；
- `squash_output=False`；
- `share_features_extractor=True`；
- `optimizer_class=Adam`。

这些属于**策略对象**的默认参数，不要与 PPO 构造器的算法参数混成一层。普通连续 Box 策略默认不做 tanh squash；无界高斯采样在环境执行前进行范围裁剪。是否启用 gSDE 会改变分布与动作处理方式。

`ent_coef=0` 不表示熵为 0，也不表示采样变成确定性；只是目标中熵奖励系数为零。`predict(..., deterministic=True)` 是评估/推理时的动作选择方式，不会改变已保存训练 rollout 的旧策略概率定义。

### 11.4 与 CleanRL 默认脚本不要混淆

CleanRL 是教学上很有价值的单文件实现，但默认值不是 SB3 的默认值。已核对的 CleanRL 源码中：

- `ppo.py`：4 个环境、每环境 128 步、4 个 minibatch、4 个 epoch、`learning_rate=2.5e-4`、`ent_coef=0.01`，默认学习率衰减和价值损失裁剪开启。
- `ppo_continuous_action.py`：1 个环境、每环境 2048 步、32 个 minibatch、10 个 epoch、`learning_rate=3e-4`、`ent_coef=0.0`，默认学习率衰减和价值损失裁剪开启。

CleanRL 连续脚本用独立 Actor/Critic MLP、状态无关 `actor_logstd`，还对动作做环境范围裁剪，对观测和奖励应用归一化及裁剪。它展示的是一套完整工程配方，而不是“PPO 数学定义必须包含的全部组件”。

## 12. 训练诊断与调参

调参前先确认数据、终止、概率密度和日志正确。否则更大的网络或更多样本只会掩盖实现错误。

### 12.1 首先核对不变量

1. **新旧比值初值**：每轮第一次计算，`ratio` 应接近 1，`old_log_prob` 在该轮训练内不变。
2. **张量形状**：多动作维的 `log_prob` 是否按分布定义求和；价值是否去掉多余的单例维；minibatch 是否混合了错误的时间或环境数据。
3. **回报方向**：GAE 是否从后往前，是否在真实终止处清零，是否未跨 reset 回合传播。
4. **截断 bootstrap**：自动 reset 后能否仍从 `final_obs`/`terminal_observation` 取最终观测。
5. **回报目标**：`returns = advantages + old_values` 是否在整个 epoch 中固定。
6. **动作一致性**：保存动作、执行动作和概率密度计算是否符合裁剪、缩放、tanh 的同一约定。
7. **评估协议**：训练回报是否被 wrapper 缩放；评估是否使用独立环境、固定统计量及明确的成功标准。

### 12.2 应同时观察哪些指标

- **独立评估回合回报与任务成功率**：最终关注对象，不能只看训练 loss。
- **回合长度**：在赛车、导航或控制任务中，变长可能代表进步，也可能只是“拖延不终止”；需结合奖励设计。
- **`approx_kl`**：更新是否过猛的重要信号；应看趋势和相对量级，不迷信单一通用阈值。
- **`clip_fraction`**：比值越界样本比例。过高常提示更新太快或 epochs 太多，但它不是 KL 的替代单位。
- **熵或标准差**：熵迅速崩溃可能表示过早确定；持续很高可能表示探索强但利用不足。连续高斯还应直接看 `std`。
- **价值损失和 explained variance**：帮助诊断 Critic。explained variance 接近 1 表示对当前回报目标拟合较好，接近 0 表示接近简单均值预测，负值表示很差；它不直接等于策略质量。
- **梯度范数、NaN/Inf**：定位数值爆炸、动作密度、归一化和学习率问题。

SB3 与 CleanRL 对 `clip_fraction` 的统计都依据 $|r-1|>\epsilon$，它表示比值越界比例，不逐一等价于“所有样本中真正因优势符号而被截成常数梯度的比例”。读日志时应明确这个定义。

### 12.3 常见现象与排查方向

**回报突然大幅下降，KL 或 clip fraction 同时飙升。**

优先怀疑更新过猛或旧概率处理错误。可减少学习率、`n_epochs`、单次有效 rollout 复用，增大每次采样的数据量，或启用合理 `target_kl` 早停。先确认首步 ratio=1，再调参；否则可能只是 bug。

**回报长期不升，KL 和梯度都很小。**

可能学习率过小、奖励太稀疏、优势几乎全部相同、网络表达能力不足，或 episode 太长导致信用分配困难。检查探索、奖励尺度和 GAE，再考虑增大学习率或网络。不要盲目增大 epochs，因为梯度小也可能是没有有效信号。

**价值损失很大或震荡。**

检查回报是否出现 NaN、终止/截断是否错误、奖励尺度和观测尺度是否失衡。可尝试观测/奖励归一化、调整 `vf_coef`、减少价值更新幅度或分离网络。不要只看 value loss 就加裁剪；价值裁剪的阈值与回报尺度相关。

**高斯标准差迅速趋近零，策略过早固定。**

可能熵奖励不足、学习率过大、优势尺度异常或任务本身容易陷入局部解。可检查 `log_std` 学习、适当增加熵系数、降低更新幅度。过小的标准差还会导致密度比值极端，应同时监控 KL。

**高斯标准差过大，大量动作被边界裁剪。**

说明策略采样分布与执行动作分布差距可能很大。检查动作归一化、`log_std_init`、奖励是否鼓励边界动作，考虑合适的动作参数化或 tanh 方案。若采用 tanh，必须完整实现密度修正。

**熵很高、行为始终随机。**

可能熵系数太大，或回报信号弱、价值估计差、学习率不足。熵高本身不是错误；应结合任务回报和标准差轨迹判断。

**不同随机种子结果差异很大。**

这在深度强化学习中并不罕见。应使用多个种子、报告独立评估分布，而不是挑选最好的一条训练曲线。还要区分“算法不稳定”和“环境本身高方差”。

### 12.4 参数之间的联动

- **增大 `n_steps` 或 `n_envs`**：每轮样本更多，优势估计通常更稳，但单次更新消耗更多交互，策略版本更新频率降低。
- **增大 `batch_size`**：梯度噪声通常较小，但每轮 minibatch 数减少；相同 `n_epochs` 下优化器步数也减少。
- **增大 `n_epochs`**：提高当前数据复用，不增加环境交互，却会增加过拟合和偏离旧策略的风险。
- **增大 `clip_range`**：允许目标在更宽比值范围内保留普通梯度，通常更激进；不是直接“把 KL 设为该值”。
- **增大 `gamma`**：更重视长期回报，回报方差和价值尺度可能增加；需要与 episode 长度和任务信用分配相匹配。
- **增大 `gae_lambda`**：更多长程回报信息、较少依赖短期 Critic bootstrap，但通常方差更大。
- **学习率、epoch、minibatch 和 KL 应一起调**：它们共同决定每批数据的实际更新量，单独解释某一个参数往往不充分。

一次只改少数相关参数，保存完整配置和种子，用独立评估比较。不要把某一任务的“最佳参数”当成 PPO 的普适定理。

## 13. 实现前的精简检查表

1. 明确策略分布、动作维度、动作尺度和 `log_prob` 求和方式。
2. 采样时同步保存旧 `log_prob` 和旧价值，整轮训练不可覆盖。
3. 第一轮 minibatch 前验证 ratio 约为 1。
4. GAE 沿每个环境独立时间轴反向计算，不跨 reset 回合。
5. 区分真实终止、时间截断和普通 rollout 末尾。
6. 固定优势和回报目标，再开始多个 epoch。
7. 区分 ratio clipping、动作 clipping、value clipping 和 gradient clipping。
8. 不用“clip”宣称硬信赖域、单调提升或收敛保证。
9. 联合损失中正确处理 $-L^{CLIP}$、$+c_vL_V$、$-c_eH$ 的符号。
10. 记录实际库版本和完整参数；SB3、CleanRL、原论文的默认配方不混用。
11. 同时日志记录回报、成功率、KL、clip fraction、熵/std、价值指标与数值异常。
12. 训练 wrapper 的统计量与评估保持一致，比较使用独立回合和多个种子。

## 14. 权威参考与出处

以下来源用于核对本文公式和实现差异；URL 均为论文或官方项目资料。

1. **Schulman et al., 2017, _Proximal Policy Optimization Algorithms_**：PPO 的 KL penalty、clipped surrogate、概率比和通用算法来源。  
   https://arxiv.org/abs/1707.06347
2. **Schulman et al., 2015/2018, _High-Dimensional Continuous Control Using Generalized Advantage Estimation_**：TD 残差、$k$ 步优势、GAE 指数加权和 $\lambda$ 偏差—方差解释。  
   https://arxiv.org/abs/1506.02438
3. **Stable-Baselines3 2.4.1 官方 PPO 文档**：本文 SB3 参数默认值和 PPO policy 默认值的版本依据。  
   https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html
4. **Stable-Baselines3 官方 PPO 源码**：clipped loss、优势归一化、价值损失、熵项、近似 KL、可选价值裁剪和 `target_kl` 早停。  
   https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py
5. **Stable-Baselines3 官方 on-policy rollout 源码**：旧 `log_prob` 收集、Box 动作裁剪与保存、时间截断的 terminal observation bootstrap、rollout 末尾价值。master 链接会变化，严格复现应切换到对应版本 tag。  
   https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/on_policy_algorithm.py
6. **CleanRL 官方 PPO 文档**：向量化、GAE、minibatch、优势归一化、学习率衰减、价值裁剪、熵及连续动作工程细节。  
   https://docs.cleanrl.dev/rl-algorithms/ppo/
7. **CleanRL 官方离散 PPO 单文件源码**：Categorical 策略、旧 logprob、GAE、完整训练循环和日志定义。  
   https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py
8. **CleanRL 官方连续 PPO 单文件源码**：状态无关 `actor_logstd`、对角高斯、动作维 logprob/entropy 求和、观测/奖励归一化及连续动作处理。  
   https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py
9. **OpenAI Spinning Up: PPO**：PPO-Clip 正负优势直觉、clip 不保证更新不会过大、KL 早停和 on-policy 说明。  
   https://spinningup.openai.com/en/latest/algorithms/ppo.html
10. **Gymnasium 环境 API**：`terminated` 与 `truncated` 的语义，时间截断和最终观测处理的基础。  
    https://gymnasium.farama.org/api/env/#gymnasium.Env.step

---

理解 PPO 最稳妥的方式，是同时抓住三条线：**策略梯度决定要提高或降低哪些动作的概率；GAE 决定动作好坏如何估计；clipped surrogate 与有限批次复用决定一轮更新如何不过度依赖旧数据。** 其余归一化、早停、价值裁剪、动作参数化都是重要实现选择，但不应与这三条主线混为一谈。
