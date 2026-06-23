# Learning Record 0004: PyTorch 实现——训练一个 β-VAE

## 日期
2026-06-22

## 学到的内容
- Encoder 输出 μ 和 log σ²（非 z 非 σ），用两个独立的 Linear 头从共享特征中投影
- Decoder 对 MNIST 用 Sigmoid 输出层约束像素到 [0,1]，用 BCE 作为重建损失
- 重参数化代码实现：z = μ + exp(0.5·logvar) * randn_like(logvar)
- β-VAE loss = BCE(reduction='sum')/batch + β * KL闭合形式
- 生成：torch.randn(batch, latent_dim) → decoder → 新图片
- Latent traversal：沿单一维度插值可观察该维度学到的视觉属性

## 关键洞察
- 输出 log σ² 而非 σ：exp(log σ²) 恒正，无需激活函数，log 空间优化更稳定
- BCE 对 MNIST 等价于伯努利似然 −log p(x|z)，比 MSE（隐含高斯假设）更准确
- β 越大 → disentanglement 越好但重建可能模糊；这是一个显式的超参数权衡

## 待练习
- [ ] 复制完整脚本运行 20 epoch，观察 loss 收敛
- [ ] 尝试 β=1/4/10 三种值，对比生成质量和 latent traversal
- [ ] 把 MNIST 换成 Fashion-MNIST 看 latent space 学到的属性变化

## 下一步
[Lesson 0005](../lessons/0005-dwaq-code-walkthrough.html) — DWAQ 代码走读：在项目中定位 VAE 相关实现
