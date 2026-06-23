# 从猫的比喻到盲走机器人——VAE 的原理与 DWAQ 实战

你给朋友描述一只猫。你不会逐像素复述，你说"橙色的、圆脸、短腿"。朋友从三个词在脑海里重建了猫。你刚刚完成了一次编码：高维的猫被压成三个形容词，然后被解码回高维。这就是自编码器。

不看脚下的路，你能稳定走路吗？你能。脚底、脚踝、膝盖每一步感受到的力和角度变化，编码了你脚下是什么。大脑从时间序列中推断出了地形。Unitree G1 人形机器人面临一样的问题。它没有地形传感器，只有关节编码器和 IMU（Inertial Measurement Unit，惯性测量单元）。怎么在碎石地上不摔倒？

中间只多了两个设计。加起来不到三十行 PyTorch。本文从自编码器出发，穿过 β-VAE（β-Variational Autoencoder）的核心，最后在 DWAQ（Deep Variational Autoencoder for Walking，深度变分自编码器行走）的部署代码里看它怎么让机器人实现盲走。

## 1. 自编码器及其不满

自编码器做一件事：学恒等映射。输入 x 经 Encoder 压成低维 z，Decoder 从 z 重建 x̂。训练目标是最小化 ‖x − x̂‖²。整个过程不用标签，x 自己就是标签。

关键在中途。z 的维度必须远小于 x。如果维度相同，网络可以直接学 f(x)=x、g(z)=z，什么都没学到。把 784 维的手写数字压到 32 维，网络被逼着从数据里抓最重要的特征，扔掉无关细节。这就是无监督降维，主成分分析（Principal Component Analysis, PCA）的非线性推广。

你试图用训练好的自编码器生成新图片。从隐空间随机采样一个 z，塞进 decoder，出来的是垃圾。

原因很直观：标准 AE 对 z 的分布不做任何约束。训练数据的 z 散落成孤立的点，点之间是大片空洞。从空洞里采样出来的 z，decoder 在训练中从没见过。它不知道怎么解码。

修复方案一句话：引入概率。学"给定 x，z 服从什么分布"，而不是"x 映射到 z"。这引出第一个设计。

## 2. 第一个设计：让隐空间服从高斯分布

翻转方向。别看成"压缩再重建"。看成一个生成过程：先从简单分布采样 z，再让 z 经过某个复杂变换（decoder）生成 x。

需要三个部件。先验 p(z)：z 该服从什么分布。似然 p(x|z)：给定 z 生成 x 的概率，也就是 decoder。后验 p(z|x)：看到 x 后反推 z 的分布，也就是 encoder。目标是最大化 p(x) = ∫ p(x|z) p(z) dz。

这里有个要命的问题。积分遍历了 z 的全部取值，z 是连续高维向量（比如 16 维），没解析解，数值积分也跑不动。更糟的是，p(z|x) = p(x|z) p(z) / p(x) 依赖同一个积分。训练需要 p(z|x)，算 p(z|x) 又需要训练好的模型。死循环。

变分推断的做法：算不出来，就近似。用一个神经网络 q_φ(z|x) 去逼近真正的 p(z|x)。Encoder 不再输出一个确定的 z，而是输出一个分布，高斯的均值 μ 和方差 σ²。这是 AE 到 VAE 的关键一步。

从 q 和 p 的 KL 散度（Kullback-Leibler Divergence，衡量两个分布差异的量）出发，展开：

```
KL(q(z|x) || p(z|x)) = E_q[log q(z|x) - log p(x|z) - log p(z)] + log p(x)
                        ↑
                      展开 p(z|x) = p(x|z)p(z)/p(x)
```

移项：

```
log p(x) = E_q[log p(x|z)] − KL(q(z|x) || p(z)) + KL(q(z|x) || p(z|x))
           └──────────────┬─────────────────┘   └────────┬────────┘
                      ELBO（证据下界）                 ≥ 0
```

最后一列 KL ≥ 0 恒成立，所以 log p(x) ≥ ELBO。最大化 ELBO 就是最大化数据似然的下界。

ELBO = 重建项 + 正则项。去掉正则 → AE。加上正则 → VAE。VAE 的增量就是那个 KL 项。

E_q[log p(x|z)] 是重建：给定 z，decoder 能不能还原 x。AE 也做这件事。−KL(q(z|x) || p(z)) 是正则：逼 encoder 的输出分布靠近先验 p(z) = N(0, I)。

正则化的效果不是微调，是结构性的。训练前，各样本的 q(z|x) 互不重叠，从 p(z) 采样大概率落在空洞。训练后，所有 q(z|x) 被拉向 N(0,I)，彼此靠近，从 p(z) 采样大概率落在 decoder 认识的区域。VAE 的生成能力来自这一步，不是别的地方。

当 q 是对角高斯、p = N(0,I) 时，KL 有闭合解：

```
KL(N(μ,σ²) || N(0,I)) = −½ Σⱼ (1 + log σⱼ² − μⱼ² − σⱼ²)
```

把 μ 和 σ 代进去就行，不需要采样。选高斯族当先验和后验，一半因数学干净，一半因为这个闭合形式省事。

## 3. 第二个设计：让采样可导

ELBO 看起来挺好了。但重建项 E_q[log p(x|z)] 需要对 z ~ q(z|x) 采样。采样不可导。梯度穿不过随机抽签的节点，encoder 的 μ 和 σ 更新不了。整个网络训不起来。

Kingma & Welling 在 2013 年给了解决方案，叫重参数化技巧（Reparameterization Trick）。不直接从 N(μ, σ²) 采样，而是从标准高斯 N(0,I) 采样一个 ε，然后做确定性变换：

```
z = μ(x) + σ(x) ⊙ ε   其中 ε ~ N(0, I)
```

这和从 N(μ, σ²) 采样是等价的，但 ε 的随机性和网络参数无关。∂z/∂μ = 1，∂z/∂σ = ε，梯度没有阻碍地从 decoder 穿过 z 流回 encoder。噪声来自外部，放缩平移由网络控制。就这点事。

β-VAE（Higgins et al., 2017）在上面加了一个小 twist：KL 项乘 β。

```
L_β-VAE = E_q[log p(x|z)] − β · KL(q(z|x) || p(z))
```

β 控的是"重建质量"和"隐空间规整度"的此消彼长。β=1 就是标准 VAE。β > 1，各 latent 维度更独立（disentanglement），但重建可能糊一点。β < 1，重建更准。DWAQ 里 β 取了 4，让 16 维 latent 各维度编码分离的地形属性。

## 4. 三十行 PyTorch

理论就是这样。代码很直接。

**Encoder。** 和标准 AE 一样，只是输出头从一个 z 变成了 μ 和 log σ² 两个向量。

```python
class Encoder(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)
```

为什么输出 log σ² 而不是 σ？σ 必须大于 0。log σ² 不用加激活函数，exp(log σ²) 天然恒正，log 空间梯度也更稳。很小的事，但训练稳定性全靠它。

**Decoder。** 和 AE 完全一样。

```python
class Decoder(nn.Module):
    def __init__(self, latent_dim=16, hidden_dim=400, output_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim), nn.Sigmoid(),
        )
    def forward(self, z):
        return self.net(z)
```

**重参数化。** 三行。

```python
std = torch.exp(0.5 * logvar)
eps = torch.randn_like(std)
z = mu + std * eps
```

**Loss。** ELBO 直译。

```python
recon = F.binary_cross_entropy(x_hat, x, reduction='sum') / x.size(0)
kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
loss = recon + beta * kl
```

BCE（Binary Cross-Entropy，二元交叉熵）等价于伯努利的负对数似然。MSE 隐含假设高斯噪声，对二值像素不合适。选 loss 就是在选噪声模型。

**生成。** 训练完之后：

```python
z = torch.randn(64, 16)
samples = model.decoder(z)
```

能从 N(0,I) 随机采样并生成有意义图片，只因为训练时 KL 把隐空间拉成了 N(0,I)。VAE 和 AE 的区别就这么点。

沿 latent 维度线性插值，你能看到这个维度编码了什么。这条管粗细，那条管倾斜。β=4 时维度之间的分离特别明显。

## 5. DWAQ：当 VAE 控制一台真机器人

把这些放回真实场景。G1 人形机器人，29 个关节，站在碎石地上。没有地形传感器，只有关节编码器和 IMU。

**非对称 Actor-Critic。** 训练时有两套观测。Actor 只收本体感觉（proprioception）：IMU 角速度（3）、重力方向（3）、速度指令（3）、步态相位 sin/cos 左右腿（4）、关节位置（29）、关节速度（29）、上一步动作（29）。总共 100 维。没有地形高度，没有真实速度。

Critic 训练时能看到全部：Actor 那 100 维加上高度扫描 187 维、真实速度 3 维、足底接触力 6 维、腾空时间 2 维，总共约 302 维。训练结束，Critic 丢弃。部署时只剩 Actor 和 VAE Encoder。

**VAE Encoder：从时间序列推断。** 在 `deploy_dwaq.py` 里，Encoder 接收的不是单帧，是 5 帧历史，5×96=480 维（部署时不含 phase）。单帧分不清"踩到石头"和"被推了一把"。力矩变化率、加速度序列、角速度响应模式，这些动态才编码了地形信息。

```python
self.encoder = nn.Sequential(
    nn.Linear(cenet_in_dim, 128), ELU,   # 480 → 128
    nn.Linear(128, 64), ELU,             # 128 → 64
)
self.encode_mean_latent   = nn.Linear(64, 16)   # μ_latent
self.encode_logvar_latent = nn.Linear(64, 16)   # logvar_latent
self.encode_mean_vel      = nn.Linear(64, 3)    # μ_vel
self.encode_logvar_vel    = nn.Linear(64, 3)    # logvar_vel
```

和 MNIST VAE 的结构一样，共享特征加多输出头。输入从手写数字像素换成了关节时间序列，输出拆成速度估计（有监督 MSE）和 latent code（无监督 KL）。

**推理用均值，不采样。** 机器人要确定性。你不能让 G1 在同一地形上两次走出不同步态。

```python
def cenet_forward(self, obs_history):
    h = self.encoder(obs_history)
    ml = self.encode_mean_latent(h)      # 直接用 μ
    mv = self.encode_mean_vel(h)         # 直接用 μ
    return torch.cat((mv, ml), dim=-1)   # 19 维
```

μ 是给定历史下隐状态的最可能值。不需要随机噪声。

**Actor 的输入。** 19 维 latent code + 96 维当前观测，拼成 115 维，进 3 层 MLP（Multi-Layer Perceptron，多层感知机），出 29 个关节目标。

```python
def act_inference(self, observations, obs_history):
    code = self.cenet_forward(obs_history)
    actor_input = torch.cat((code, observations), dim=-1)
    return self.actor(actor_input)
```

网络定义两百行，推理三行。

**5 帧 FIFO 缓冲区。**

```python
if self.first_run:
    for i in range(5):
        self.dwaq_obs_history[i] = current_obs.copy()
else:
    self.dwaq_obs_history = np.roll(self.dwaq_obs_history, shift=-1, axis=0)
    self.dwaq_obs_history[-1] = current_obs.copy()
```

`np.roll(shift=-1)` 就是 FIFO（First-In-First-Out，先进先出）。新帧来，最老帧丢。训练时缓冲在 Runner 侧，环境侧只管原始观测。各管各的。

**隐空间连续性和物理安全。** KL 正则化保证了相似地形产生相近的 latent code。机器人从平地切到斜坡，z 平滑移动。不连续的 z 就是不连续的动作，就是摔。对机器人来说，连续性是硬要求，不是锦上添花。

## 6. 两招

VAE 就做了两件事。

让隐空间服从高斯分布。KL 正则化。散点图变光滑高斯球，空洞没了。在 MNIST 上，随机采样的向量变手写数字。在 G1 上，从本体感觉推断出的地形编码连续可插值。

让采样可导。重参数化。把掷骰子变成工厂造骰子加你扔骰子。工厂管 μ 和 σ，你管 ε。梯度无阻碍回流。

VAE 不是只能生成手写数字。它是"从可观测信号推断不可观测状态"的框架。DWAQ 里不可观测的是地形。自动驾驶里可能是路面摩擦系数。医疗里可能是病灶类型。框架不变，换数据就行。

剩下的是工程量。

---

*本文基于 5 节交互式课程的素材整理。项目代码见 `unitree_rl_mjlab/` 和 `G1DWAQ_Lab/LeggedLabDeploy/deploy_dwaq.py`。*
