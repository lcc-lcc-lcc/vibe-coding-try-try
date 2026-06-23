# Learning Record 0005: DWAQ 代码走读

## 日期
2026-06-22

## 学到的内容
- DWAQ 代码分布：训练端 (`g1_dwaq_env_cfg.py`)、注册端 (`__init__.py`)、部署端 (`deploy_dwaq.py`)
- 盲走观测设计：Actor 只收本体感觉 (100维)，Critic 收特权信息 (302维)
- 非对称 Actor-Critic：训练时 Critic 通过特权观测辅助 Actor，部署时丢弃 Critic
- 部署端 `ActorCritic_DWAQ`：完整的 VAE Encoder (480→64→μ/logvar) + Actor (115→29)
- 推理用均值 μ：`cenet_forward()` 不使用 `logvar`，确定性编码
- 历史缓冲区：`np.roll(shift=-1, axis=0)` 实现 FIFO 滚动窗口，5 帧展平 → 480 维
- VAE Encoder 输入 480 维 (96×5)，输出 19 维 (3 速度 + 16 latent)
- Actor 输入 115 维 (19 code + 96 当前观测)

## 关键洞察
- 训练时 VAE Encoder 的 5 帧历史在 Runner 侧管理，环境侧的 `history_length=1` 只提供 2 帧——职责分离
- 部署代码比训练代码更完整地体现了 VAE 结构——这是"先有部署需求，后有训练实现"的开发顺序
- Phase 1 通过观测设计 + 奖励体系实现盲走；Phase 2 的 DWAQPPO (VAE loss 注入 PPO) 尚未在代码中实现
- 速度有监督 (MSE) + latent 无监督 (KL) 是巧妙的半监督设计：可标注的就直接学，不可标注的让 VAE 自己组织

## 待练习
- [ ] 追踪一次完整的部署推理路径：传感器 → 观测组装 → 历史更新 → Encoder → Actor → 动作执行
- [ ] 理解 CONTEXT.md 中 Phase 1/Phase 2 的差异，思考如果实现 DWAQPPO 需要改哪些文件

## 课程完成
全部 5 节完成。里程碑 1→5 全部覆盖。
