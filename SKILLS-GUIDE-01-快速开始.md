# Matt Pocock Skills 快速开始

## 这套东西是什么？

28 个与 Claude Code 协作的 **agent skills**，覆盖软件开发全流程：从需求讨论、原型验证、TDD 实现、代码评审、issue 管理，到文章写作。

每个 skill 是一个**可复用的工作流**——它告诉 Claude 在特定场景下该按什么步骤走、遵守什么规则、产出什么结果。

## Skill 的两种触发方式

### 1. 手动触发：`/skill-name`

在对话中输入 `/` 后面跟 skill 名字，Claude 就会加载那个 skill。例如：

```
/grill-me          # 让 Claude 追问你的设计方案
/tdd               # 启动 TDD 红-绿-重构循环
/prototype          # 快速搭建 throwaway 原型
```

### 2. 自动匹配：说关键词

当你的话匹配了某个 skill 的触发条件时，Claude 会自动加载它。例如：

- 你说 "我这个设计靠不靠谱，帮我审一下" → 自动触发 `grill-me`
- 你说 "先写测试再实现" → 自动触发 `tdd`
- 你说 "这块代码太乱了，帮我看看怎么改进" → 自动触发 `improve-codebase-architecture`

**建议**：刚开始用的时候，主动用 `/skill-name` 明确触发，等熟悉了再依赖自动匹配。

## 这套 skills 的三大场景

围绕最常见的开发工作流，本指南覆盖三条核心路径：

| 场景 | 链条 | 什么时候走这条 |
|------|------|---------------|
| **开发新功能** | `grill-me → prototype → tdd → review → (to-prd → to-issues)` | 从零开始实现一个 feature |
| **改进已有架构** | `grill-with-docs → improve-codebase-architecture → request-refactor-plan → tdd` | 重构、优化现有代码结构 |
| **写一篇文章** | `writing-fragments → writing-shape → edit-article` | 从碎片想法到打磨成型 |
| **学习新技术/概念** | `teach → (deep-research)` | 系统学一个新 topic，建长期记忆 |
| **把学到的写成教程** | `teach → writing-fragments → writing-shape → edit-article` | 把 learning 转成可分享的教程 |

> **怎么读这些链条**：`A → B` 表示 A 的产出是 B 的输入。括号 `(...)` 表示可选步骤。

## 如何使用本指南

1. **先决定你要做什么**——新功能？重构？写文章？
2. **跳进对应的场景文档**（[SKILLS-GUIDE-02-场景.md](./SKILLS-GUIDE-02-场景.md)）——从头走到尾
3. **需要查某个 skill 时**——看 [SKILLS-GUIDE-03-高级参考.md](./SKILLS-GUIDE-03-高级参考.md) 附录 A 速查表
4. **遇到"这一步能不能跳过"时**——看附录 B 的 what-if

## 你需要知道的基础概念

### Skill 的分类

所有的 skills 按用途分成六类（来自 `skills-lock.json`）：

| 分类 | 用途 | 例子 |
|------|------|------|
| `engineering` | 工程实践 | tdd, diagnose, prototype, improve-codebase-architecture |
| `productivity` | 效率工具 | grill-me, handoff, caveman, teach |
| `personal` | 个人管理 | edit-article, obsidian-vault |
| `misc` | 杂项/配置 | setup-pre-commit, git-guardrails-claude-code |
| `deprecated` | 已废弃 | design-an-interface, qa, request-refactor-plan, ubiquitous-language |
| `in-progress` | 开发中 | review, writing-beats, writing-fragments, writing-shape |

### 状态标签

- **deprecated**：已被替代或不再维护，不建议使用
- **in-progress**：功能可用但可能不稳定，留意变化
- 无标记：稳定可用

### 什么是 Throwaway / Prototype

很多 skill（prototype、diagnose）强调 "throwaway code"——写完就扔的临时代码。目的是**快速验证一个想法**，不是为了进生产。别花时间抛光它；问题回答了就删。

### 什么是 Tracer Bullet / Vertical Slice

很多 skill（tdd、to-issues）强调 "vertical slice"——一条从顶到底的窄路径，穿过所有层（schema → API → UI → tests），端到端可跑。与之相对的是 "horizontal slice"——先写完所有 tests，再写所有代码。后者是反面模式。

## 现在开始

→ [SKILLS-GUIDE-02-场景.md](./SKILLS-GUIDE-02-场景.md)
