# ADR-0001: 采用 DWAQ 架构实现崎岖地形盲走

## Status

Accepted

## Context

mjlab 当前的 `unitree_g1_rough_env_cfg` 使用标准非对称 Actor-Critic + PPO，Actor 接收 187 维 `height_scan`（射线投射地形高度）。这导致两个问题：

1. **Sim2real gap**：真实 G1 没有环绕式射线投射传感器，无法复制仿真中的 `height_scan` 输入
2. **策略依赖地形感知**：Actor 学会"看地形走"，而非"凭感觉走"——当高度扫描不准确或缺失时表现严重退化

Isaac Sim 的 `G1DwaqEnvCfg` 已成功实现崎岖地形盲走。其核心是 **DWAQ（β-VAE 隐环境推断）**：Actor 仅接收本体感觉（100 维），VAE 编码器从 5 帧历史中推断隐藏的地形/速度状态。

## Decision

分两阶段将 DWAQ 架构迁移到 mjlab：

- **Phase 1**：迁移环境配置 + Reward 体系。Actor 盲走，Critic 特权高度扫描，使用标准 PPO 训练 baseline
- **Phase 2**：实现 VAE Encoder + ActorCritic_DWAQ 网络 + DWAQPPO 算法

## Alternatives considered

### A: 保持标准 AC，只调 reward/domain randomization

- **Pro**：不需要改网络和算法，工作量小
- **Con**：Actor 仍然依赖 `height_scan`，sim2real gap 无法解决；缺乏隐环境推断，崎岖地形泛化能力受限
- **结论**：拒绝——不解决根本问题

### B: 完全重写（抛开现有 mjlab 框架）

- **Pro**：最大自由度，不受现有抽象约束
- **Con**：丢失与 mjlab 生态的互操作性（传感器、地形、MDP、训练运行器）
- **结论**：拒绝——不必要的成本

### C: 仅去 height_scan，不改 reward（最小改动）

- **Pro**：最快看到盲走效果
- **Con**：reward 体系未对齐盲走需求（缺少 alive、idle_penalty、gait_phase_contact 等），策略容易坍塌到偷懒策略
- **结论**：拒绝——虽然比 A 好，但 reward 体系不足

## Consequences

- **Positive**：Actor 盲走能力增强，sim2real gap 缩小；reward 体系更适合崎岖地形训练
- **Negative**：Phase 2 需要实现 DWAQPPO（VAE 训练），增加算法复杂度
- **Risk**：Phase 1（标准 PPO + 盲走）可能收敛慢或坍塌，需要 reward 调优迭代
