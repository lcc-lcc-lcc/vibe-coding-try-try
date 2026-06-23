# 从自编码器到盲走机器人的大脑——VAE 在 DWAQ 中的理论与实战

> **语言要求**：默认中文回复（教程、文档、解释）；代码、命令、变量名、文件路径保持英文。

用户希望通过 5 节课程理解 VAE（Variational Autoencoder，变分自编码器）的数学原理，并能在 DWAQ（Deep Variational Autoencoder for Walking）项目中定位、理解和调试 VAE 相关代码。有 RL 经验，没接触过自编码器。

---

标准自编码器做的只有一件事：把输入复制到输出。这听起来毫无用处——直接抄一遍不就行了？但关键在中途：bottleneck z 的维度远小于输入 x。网络被**迫**从数据中提取最重要的特征，扔掉无关细节。

类比：你给朋友描述一只猫。你不会逐像素复述——你说"橙色的、圆脸、短腿"。朋友从 3 个词在脑海里重建画面。Encoder 是你，Decoder 是朋友，z = "橙色、圆脸、短腿"。

---

训练完成后，你尝试生成新图片：随机采样一个 z，放进 decoder。结果大概率是垃圾。

为什么？标准 AE 不对 z 的分布做任何约束。训练数据的 z 散落在隐空间各处，中间有大片"空洞"。从空洞里采样的 z，decoder 从未见过——它不知道怎么解码。

修复方案一句话：把概率引入进来。不是学"x 映射到某个 z"，而是学"给定 x，z 服从什么分布"。

---

隐变量生成模型的视角：先有 z，再有 x。

z ~ p(z)          ← 从先验采样（例如 N(0,I)）
x ~ p(x|z)        ← 从条件分布生成（decoder）
p(x) = ∫ p(x|z) p(z) dz  ← 数据的边缘分布

但问题是这个积分遍历了 z 的全部可能取值。z 是连续高维向量（比如 16 维），没解析解，数值积分也完全不可行。

更糟糕的是，p(z|x) 也依赖这个积分：p(z|x) = p(x|z) p(z) / ∫ p(x|z) p(z) dz。要训练模型需要 p(z|x)，要算 p(z|x) 又需要已经训练好的模型。两难。

---

变分推断的核心思路：既然 p(z|x) 算不出来，就用一个神经网络来近似它。q_φ(z|x) ≈ p(z|x)。Encoder 网络输出一个分布（高斯分布的均值和方差），而不是一个确定的点。这就是 AE 到 VAE 的质变。

通过展开 KL 散度然后移项，得到 VAE 最核心的一个公式：

log p(x) = E_q[log p(x|z)] − KL(q(z|x) || p(z)) + KL(q(z|x) || p(z|x))

最后一项 KL ≥ 0，所以 log p(x) ≥ E_q[log p(x|z)] − KL(q(z|x) || p(z))。这个下界就是 ELBO（Evidence Lower BOund，证据下界）。

ELBO = 重建项 + 正则项。去掉正则项 → AE，加上正则项 → VAE。VAE 的全部增量就是那个 KL 项。

---

KL 正则化是 VAE 生成能力的来源。

训练前：各样本的 q(z|x) 散落各处，彼此不重叠 → 从 p(z) 采样大概率落在空洞。
训练后：所有 q(z|x) 被拉向 N(0,I)，彼此靠近 → 从 p(z) 采样大概率落在"已知区域" → decoder 能解码。

---

ELBO 中 E_q[log p(x|z)] 需要对 z ~ q(z|x) 采样。但采样操作不可导——梯度无法从 decoder 穿过采样节点传到 encoder。

Kingma & Welling 2013 年的核心贡献：重参数化技巧。

z = μ(x) + σ(x) ⊙ ε，ε ~ N(0, I)

把"采样"拆成"标准噪声 ε + 确定性放缩平移"。ε 是外部注入的，不在梯度路径上。μ 和 σ 通过确定性运算产生 z，梯度无阻碍穿过。

这就是 VAE 最精妙的设计。

---

β-VAE：给 KL 项加一个系数 β。

L = E_q[log p(x|z)] − β · KL(q(z|x) || p(z))

β=0 → 退化为 AE。β=1 → 标准 VAE。β>1 → 隐空间更规整，各维度更独立（disentanglement），但重建可能变模糊。β<1 → 重建更准，生成能力下降。

DWAQ 中 β 默认取 4，强调 disentanglement，让 16 维 latent 的各维度编码分离的地形属性。

---

当 q(z|x) 是对角高斯、p(z) = N(0,I) 时，KL 散度有闭合解析解：

KL(N(μ,σ²) || N(0,I)) = −½ Σ_j (1 + log σ_j² − μ_j² − σ_j²)

不需要采样，不需要估计——直接用 μ 和 σ 算。选择高斯作为先验和后验族，一半是为了数学优美，一半就是为了这个闭合形式的便利。

---

为什么 Encoder 输出 log σ² 而非直接输出 σ？σ 必须严格 > 0。log σ² 无需任何约束——exp(log σ²) 自然恒正，且 log 空间优化更稳定。这是 VAE 实现里最容易被忽略但最影响训练稳定性的设计选择。

---

一段 PyTorch 代码胜过千言万语。重参数化的实现只有三行：

std = torch.exp(0.5 * logvar)
eps = torch.randn_like(std)
z = mu + std * eps

VAE 的 loss：

recon = F.binary_cross_entropy(x_hat, x, reduction='sum') / x.size(0)
kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
loss = recon + beta * kl

就这些。20 年前需要一篇博士论文的东西，现在 30 行代码。

---

训练完成后生成新样本：torch.randn(64, 16) → decoder → 64 张新图片。VAE 的生成能力来自一个事实——KL 项训练时迫使 q(z|x) 逼近 N(0,I)，所以从 p(z)=N(0,I) 采样的任何 z 都是"合法的"，decoder 知道怎么解码。

沿着 latent space 某一维度线性插值，你能看到该维度编码的视觉属性：这条控制笔划粗细，那条控制数字倾斜度。β=4 时这种 disentanglement 特别明显。

---

MNIST VAE 的重建损失为什么用 BCE 而非 MSE？MNIST 像素 ∈ [0,1]，BCE = −[y log ŷ + (1−y) log(1−ŷ)]，正好是伯努利分布的负对数似然。MSE 隐含假设高斯噪声，对二值像素不合适。选 loss 就是选噪声模型。

---

现在来看真实代码。DWAQ 的核心问题：G1 人形机器人在看不到地形的情况下稳定行走。它靠什么判断脚下是平地还是台阶？答案来自 VAE——一种从 5 帧本体感觉历史中"推断"地形信息的神经网络。

DWAQ 的非对称 Actor-Critic 设计：Actor 只收本体感觉（IMU 角速度、重力方向、关节状态、上一步动作，约 100 维）——不包含地形高度扫描或真实速度。Critic 在训练时能看到一切：高度扫描 187 维、真实速度 3 维、足底接触力 6 维。训练结束，Critic 被丢弃。部署时只有 Actor。

---

在 deploy_dwaq.py 中，VAE Encoder 的网络结构是这样的：

encoder(480) → shared features(64)
  ├── encode_mean_latent(64)  → μ_latent(16)
  ├── encode_logvar_latent(64)→ logvar_latent(16)
  ├── encode_mean_vel(64)     → μ_vel(3)
  └── encode_logvar_vel(64)   → logvar_vel(3)

推理时不用 logvar——直接取 μ。code = [μ_vel | μ_latent] = 19 维。然后 Actor 接收 [code | current_obs] = 19 + 96 = 115 维 → 输出 29 个关节目标位置。

---

DWAQ 的 loss 是三项的复合：L_recon + L_vel_MSE + β·KL。速度估计有直接监督信号（Critic 可见真实速度），16 维 latent z 则是无监督的——我们不知道"地形状态"的正确答案应该长什么样。这是半监督设计的精髓：能标注的就直接学，不能标注的让 VAE 自己组织。

---

为什么需要 5 帧历史？单帧本体感觉无法区分"踩到石头"和"被推了一把"。关节力矩的变化率、加速度序列、角速度的响应模式——这些时间动态才是地形交互信息的载体。VAE Encoder 从 5 帧 × 96 维 = 480 维的窗口中学到的不是"当前姿态"，而是"最近发生了什么以及这意味着地形是什么样的"。

---

历史缓冲区管理，最简洁的实现：np.roll(history, shift=-1, axis=0)；history[-1] = new_obs。FIFO 滚动窗口，每帧新观测到来，最老的帧被丢弃。训练时这个缓冲区在 Runner 侧维护，环境侧的 history_length 只提供 2 帧——环境负责原始观测，算法负责历史窗口。职责分离。

---

VAE 的隐空间连续性有一个直接的实际后果：相似地形产生相近的 latent code。机器人从平地过渡到斜坡时，z 不是跳跃而是平滑移动，Actor 收到的是连续变化的输入。这对于物理机器人控制至关重要——不连续的隐空间意味着不连续的动作，意味着摔倒。

---

推理用均值 μ 而非采样的原因：机器人控制需要确定性。你不想让 G1 在同一个地形上两次走出不同的步态——采样引入的随机性在安全关键场景中不可接受。μ 是给定观测下 z 的最可能值（后验分布的 mode），不牺牲安全性，也不需要随机噪声。

---

deploy_dwaq.py 的 act_inference 方法只有三件事：

code = self.cenet_forward(obs_history)       # VAE Encoder：历史 → latent
actor_input = torch.cat((code, observations), dim=-1)  # 拼接：latent + 当前观测
return self.actor(actor_input)               # Actor：115 → 29 关节目标

网络定义 200 行，推理逻辑 3 行。深度学习项目的常态。

---

VAE 不只是生成手写数字的玩具。它是"从可观测信号推断不可观测状态"的通用框架。在 DWAQ 里，不可观测状态是地形。换成自动驾驶，它可能是路面摩擦系数。换成医疗，它可能是病灶类型。框架不变，只是换数据。

---

整个 VAE 的设计哲学可以总结为两句话。让隐空间连续——KL 正则化。让采样可导——重参数化。搞定这两个，剩下的都是工程量。

