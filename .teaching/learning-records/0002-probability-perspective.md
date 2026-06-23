# Learning Record 0002: 概率视角——隐变量模型与 ELBO

## 日期
2026-06-22

## 学到的内容
- 生成模型视角：p(x) = ∫ p(x|z) p(z) dz，先采样 z 再生成 x
- 核心难题：积分遍历所有 z 不可计算 → 需要变分推断
- ELBO = E_q[log p(x|z)] - KL(q(z|x) || p(z))，是 log p(x) 的下界
- 重建项 = AE 的延续；KL 项 = VAE 的增量（正则化隐空间）
- 为什么去掉 KL 项 VAE 就退化为 AE

## 关键洞察
- p(z|x) 是 encoder 的"概率版"——不输出一个点，而输出一个分布
- KL(q||p) 把所有样本的 q(z|x) 拉向 N(0,I)，这是 VAE 生成能力的来源
- ELBO 最大化等价于最小化 KL(q(z|x) || p(z|x))，即让近似后验逼近真实后验

## 待复习
- [ ] 手推一遍 ELBO 展开过程
- [ ] 搞懂 KL 散度为什么 ≥ 0

## 下一步
[Lesson 0003](../lessons/0003-vae-core.html) — VAE 核心机制：重参数化技巧 + β-VAE
