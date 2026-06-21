# 第三部分：实战 — G1 双足机器人强化学习训练

> 使用 Matt Pocock 开发工作流，从零搭建 Unitree G1 人形机器人的 DWAQ 盲走训练环境。

## 项目背景

**G1DWAQ2mjlab** 是一个强化学习项目，目标是在 mjlab 训练框架上实现 Unitree G1 人形机器人的**盲走**（Blind Walking）——即不依赖激光雷达等外部传感器，仅凭本体感觉（IMU + 关节编码器）在崎岖地形上稳定行走。

核心算法是 **DWAQ**（Deep Variational Autoencoder for Walking），通过 β-VAE 编码器从本体感觉历史中推断隐环境状态。

## 工作流实战

### Step 1: 安装 Matt Pocock Skills

在工作空间根目录下：

```bash
npx skills@latest add vinvcn/mattpocock-skills-zh-CN
```

在界面中用上下键移动，空格选择，回车确定。然后初始化：

```
/setup-matt-pocock-skills
/reload-skills
```

### Step 2: /grill-with-docs — 领域建模

使用 `/grill-with-docs` 与 AI 进行多轮深度访谈。AI 会围绕项目拷问你：

- "G1 机器人有多少自由度？"
- "什么是盲走？和普通行走的区别是什么？"
- "DWAQ 的 VAE Encoder 输入输出是什么？"
- "Asymmetric Actor-Critic 的训练和部署差异？"

几轮下来，得到了三份关键文档：

| 文档 | 内容 |
|------|------|
| **CONTEXT.md** | 领域语言字典：G1、DWAQ、Blind walking、Terrain curriculum 等核心术语的精确定义 |
| **CLAUDE.md** | 行为准则 + 核心规则：先检查 skill、设计先于编码、TDD、验证先于完成 |
| **ADRs** | 架构决策记录：为什么选 mjlab 而非 Isaac Sim、为什么分两阶段迁移 |

### Step 2.1: /to-prd — 生成 PRD

用 `/to-prd` 将访谈内容综合为正式 PRD，发布到 issue tracker：

```
.scratch/dwaq-migration/PRD.md
```

PRD 明确了：
- **Phase 1**：环境配置 + Reward 函数（用标准 PPO 跑 baseline）
- **Phase 2**：网络结构 + DWAQPPO 算法（VAE + KL 散度）
- Actor 盲走观测 100 维（无地形扫描），Critic 特权观测含 height_scan
- 10 个 DWAQ 专属 reward 函数规格
- 三层验证标准

### Step 3: /to-issues — 垂直切片

用 `/to-issues` 将 PRD 拆分为可独立实现的 vertical slice issues：

```
.scratch/dwaq-migration/issues/
├── 01-obs-config-skeleton.md   ← 观测配置骨架
├── 02-dwaq-rewards.md          ← DWAQ 奖励体系
└── 03-domain-rand-integration.md ← 域随机化集成
```

### Step 4: /tdd — 逐步实现

用 `/tdd` skill 逐个 issue 走 red-green-refactor 循环：

```
b265b1c feat(dwaq): 完成G1 DWAQ盲走环境第一阶段迁移
eb21c2b feat: 新增DWAQ训练完整奖励体系与配套测试
4d3fc49 feat(g1 dwaq): 为 Unitree G1 DWAQ 环境添加了地形和速度课程配置
eeed8e0 feat: DWAQ Phase 1 完成 + Flat 变体 + git skill
```

每个 commit 都经过：
1. 先写测试 → 确认测试失败（red）
2. 实现代码 → 确认测试通过（green）
3. 审视代码 → 消除重复、改善结构（refactor）

### Step 5: /diagnose — 解决问题

遇到问题时用 `/diagnose` 系统化定位：

- **地形课程配置校验失败** → Reproduce → Minimise → 定位到 `CurriculumCfg` 的 `min_max` 范围错误 → 修复 → 回归测试通过

### Step 6: 创建 git-with-changelog Skill

日常 `git commit` 不够规范，于是创建了一个自定义 Skill：

```
git-with-changelog
```

每次提交自动：
1. 遵循 conventional commits 格式（`feat:` / `fix:` / `chore:`）
2. 自动维护 `CHANGELOG.md`
3. 追加 `Co-Authored-By: Claude <noreply@anthropic.com>`

## 最终交付

| 指标 | 结果 |
|------|------|
| **文件** | 3 个新文件，0 个已有文件被修改 |
| **Actor 观测** | 100 维，纯本体感觉（无 height_scan） |
| **Reward 函数** | 10 个 DWAQ 专属 + 11 个复用 |
| **测试** | 3 组测试全部通过 |
| **地形支持** | ROUGH_TERRAINS + Plane flat 变体 |

```bash
$ python -c "from src.tasks.velocity.config.g1.g1_dwaq_env_cfg \
  import unitree_g1_dwaq_env_cfg; cfg = unitree_g1_dwaq_env_cfg(); print('OK')"
OK
```

## 核心经验

1. **grill-with-docs 是 0→1 的关键**：它不只是生成文档，而是强迫你把模糊的想法变成精确的术语和决策。CONTEXT.md 写清楚之后，AI 的理解准确度直线上升。

2. **to-issues 的垂直切片让并行成为可能**：三个 issue 互相独立，可以用不同 Agent 同时推进。

3. **TDD 在 RL 项目中同样有效**：reward 函数的测试提前暴露了符号错误和边界条件 bug，比训练到一半发现 loss 不收敛高效得多。

4. **自定义 Skill 让流程持续优化**：git-with-changelog 把 commit 规范从"靠自觉"变成了"自动执行"。

---

🖥️ **远程仓库：** https://github.com/lcc-lcc-lcc/vibe-coding-try-try
