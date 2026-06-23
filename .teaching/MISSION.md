# Mission: VAE 原理与 DWAQ 项目实战

## Why
理解 VAE（变分自编码器）的数学原理和工程实现，掌握 DWAQ 项目中 β-VAE 如何从本体感觉历史推断隐环境状态实现盲走。最终能独立阅读 DWAQ 论文、调试 VAE 相关代码，并将这项技术迁移到其他机器人 RL 项目。

## Success looks like
- 能手推 VAE 的核心公式（ELBO、重参数化技巧、KL 散度），并解释每一步的物理含义
- 能在 PyTorch 中实现一个 β-VAE 并正确训练
- 能读通 DWAQ 项目中 VAE Encoder 的代码，理解每个维度的含义（500 维输入→3维速度估计+16维 latent code）
- 能独立调整 β 值、latent dim 等超参，并解释对训练的影响

## Constraints
- 有 RL 经验，但未接触过自编码器
- 学习形式：通过 agent 交互式教学，self-paced

## Out of scope
- 标准 VAE 之外的生成模型（GAN、扩散模型、VQ-VAE 等）— 暂不涉猎
- DWAQ 中 PPO 训练循环本身的细节
- MuJoCo 物理仿真引擎原理
