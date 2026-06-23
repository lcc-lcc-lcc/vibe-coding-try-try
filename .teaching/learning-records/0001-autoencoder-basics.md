# Learning Record 0001: 自编码器基础

## 日期
2026-06-22

## 学到的内容
- 自编码器 = Encoder + Bottleneck + Decoder，通过低维 bottleneck z 强制网络学习数据的核心特征
- 训练目标是最小化重建损失 L = ||x - x̂||²，无监督
- 标准 AE 的根本局限：不对 z 的分布做约束，隐空间不规则有空洞 → 无法做生成

## 关键洞察
- Bottleneck 维度的绝对值不重要，重要的是"约束"——d < D 是约束，d > D + 稀疏也是约束
- AE 学的是数据的低维流形（PCA 的非线性推广）
- 从 AE 到 VAE 的自然过渡：唯一差一个对 z 的概率约束

## 待复习
- [ ] 尝试自己手写一个 MNIST AE 并训练

## 下一步
[Lesson 0002](../lessons/0002-probability-perspective.html) — 概率视角：隐变量模型与 ELBO 直觉
