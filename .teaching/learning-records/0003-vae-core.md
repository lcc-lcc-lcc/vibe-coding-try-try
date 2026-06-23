# Learning Record 0003: VAE 核心机制——重参数化与 β-VAE

## 日期
2026-06-22

## 学到的内容
- 重参数化技巧：z = μ + σ ⊙ ε，ε ~ N(0,I)，把采样拆成"标准噪声 + 确定性变换"
- 这是 VAE 可训练的工程关键——梯度通过确定性路径 μ + σ·ε 从 decoder 传到 encoder
- β-VAE：在 KL 项前加 β 系数。β>1 更规整但重建可能模糊，β<1 重建更准但生成能力下降
- DWAQ loss = L_recon + L_vel_MSE + β·KL，三合一
- DWAQ 的速度估计用 Critic 的特权信息做 MSE 监督，16 维 z 自行学习剩余信息

## 关键洞察
- 重参数化 = 把随机性移到计算图外部，ε 不参与梯度，μ 和 σ 通过确定性路径获得梯度
- 为什么用 log σ² 而非 σ：避免 σ 在优化中变负（exp(log σ²) 恒正）
- DWAQ 的 3 维速度估计有监督 + 16 维 z 无监督是半监督设计

## 待复习
- [ ] 手推一遍 KL(N(μ,σ²)||N(0,I)) 的闭合形式
- [ ] 在 PyTorch 中实现完整的 VAE 训练循环

## 下一步
[Lesson 0004](../lessons/0004-pytorch-implementation.html) — PyTorch 实现：Encoder/Decoder、训练循环、latent 可视化
