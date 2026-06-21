# G1DWAQ2mjlab

> 使用 AI 辅助编程（vibecoding），从零搭建 Unitree G1 人形机器人 DWAQ 盲走训练环境。

## 项目背景

**G1DWAQ2mjlab** 是一个强化学习项目，目标是在 mjlab 训练框架上实现 G1 人形机器人的**盲走（Blind Walking）**——不依赖激光雷达等外部传感器，仅凭本体感觉（IMU + 关节编码器）在崎岖地形上稳定行走。

核心算法是 **DWAQ**（Deep Variational Autoencoder for Walking），通过 β-VAE 编码器从本体感觉历史中推断隐环境状态。

| 项目信息 | 详情 |
|----------|------|
| 机器人 | Unitree G1，29 自由度（双腿 12 + 双臂 14 + 腰部 3） |
| 训练框架 | mjlab（基于 MuJoCo MJLabs API） |
| 核心算法 | DWAQ — Asymmetric Actor-Critic + β-VAE |
| 任务 | 盲走速度跟踪（纯本体感觉，无 terrain scanning） |

## 开发流程

本项目使用 **Matt Pocock 开发工作流**，全流程 AI 辅助：

### 1. /grill-with-docs — 领域建模

与 AI 进行多轮深度访谈，得到三份核心文档：
- **CONTEXT.md** — 领域语言字典
- **CLAUDE.md** — 行为准则与核心规则
- **ADRs** — 架构决策记录

### 2. /to-prd — 生成 PRD

将访谈内容综合为正式 PRD，明确两阶段迁移计划：
- **Phase 1**：环境配置 + Reward 函数（用标准 PPO 跑 baseline）
- **Phase 2**：网络结构 + DWAQPPO 算法（VAE + KL 散度）

### 3. /to-issues — 垂直切片

将 PRD 拆分为可独立实现的 vertical slice issues：
```
.scratch/dwaq-migration/issues/
├── 01-obs-config-skeleton.md
├── 02-dwaq-rewards.md
└── 03-domain-rand-integration.md
```

### 4. /tdd — 逐步实现验证

每个 issue 走 red-green-refactor 循环：先写测试 → 确认失败 → 实现代码 → 确认通过 → 重构优化。

### 5. /diagnose — 系统化调试

遇到问题时：Reproduce → Minimise → Hypothesise → Instrument → Fix → Regression-test。

### 6. git-with-changelog — 规范化提交

自定义 Skill，每次提交自动遵循 conventional commits 格式、维护 CHANGELOG.md。

## 最终交付

| 指标 | 结果 |
|------|------|
| 新增文件 | 3 个核心文件，0 个已有文件被修改 |
| Actor 观测 | 100 维，纯本体感觉（无 height_scan） |
| Reward 函数 | 10 个 DWAQ 专属 + 11 个复用 |
| 测试覆盖 | 3 组测试全部通过 |
| 地形支持 | ROUGH_TERRAINS 课程 + Plane flat 变体 |

```bash
$ python -c "from src.tasks.velocity.config.g1.g1_dwaq_env_cfg \
  import unitree_g1_dwaq_env_cfg; cfg = unitree_g1_dwaq_env_cfg(); print('OK')"
OK
```

## 核心经验

1. **grill-with-docs 是 0→1 的关键** — 强迫把模糊想法变成精确定义，AI 理解准确度直线上升
2. **to-issues 的垂直切片让并行成为可能** — 独立 issue 可用不同 Agent 同时推进
3. **TDD 在 RL 项目中同样有效** — reward 函数测试提前暴露符号错误和边界 bug
4. **自定义 Skill 让流程持续优化** — 把规范从"靠自觉"变成"自动执行"

## 相关链接

- 📖 [vibecoding 入门指南（飞书文档）](https://gcn7imo74co8.feishu.cn/docx/GeIed5LWKoeBdPxsI4kcg06pnje)
- 🛠️ [Superpowers 方法论](https://github.com/obra/superpowers)
- 📝 [Matt Pocock Skills](https://github.com/mattpocock/skills)
