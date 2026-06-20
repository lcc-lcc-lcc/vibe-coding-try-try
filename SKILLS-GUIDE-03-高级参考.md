# 高级参考：跨场景组合 + 速查表 + What-If

## 1. 跨场景的组合模式

### 1.1 tdd：两条链的交汇点

`tdd` 同时出现在场景一（新功能）和场景二（改进架构）的结尾。它不是"只属于某一条链"——它是所有需要写代码的工作的终点。

```
场景一: grill-me → prototype → tdd → review
场景二: grill-with-docs → improve-codebase-architecture → request-refactor-plan → tdd
                                                  两条不同的"想清楚"路径
                                                         ↓
                                                  最终都汇入 tdd
```

**这意味着**：不管你是从需求出发（场景一）还是从架构反思出发（场景二），只要你需要写/改代码，`tdd` 就是你的实现工具。它和前面的 skill 是正交的——前面决定"做什么"，tdd 决定"怎么做"。

---

### 1.2 grill-me vs grill-with-docs：什么时候用哪个

| | grill-me | grill-with-docs |
|---|---|---|
| **追问** | ✓ | ✓ |
| **对照 CONTEXT.md 术语挑战你** | ✗ | ✓ |
| **即时更新 CONTEXT.md** | ✗ | ✓ |
| **提议写 ADR** | ✗ | ✓ |
| **探索 codebase 验证你说的话** | ✗ | ✓ |
| **适合** | 新功能设计、纯需求讨论 | 架构重构、领域建模、术语收窄 |

**一个实用的启发式**：

- 讨论"还没有的东西" → `grill-me`
- 讨论"已经存在但想改的东西" → `grill-with-docs`

**它们可以串行**：先用 `grill-with-docs` 把领域术语纠正了（更新 CONTEXT.md），再对新的设计方案用 `grill-me` 做需求追问。

---

### 1.3 prototype 和 improve-codebase-architecture 的关系

两者的共同点是"探索"，但方向不同：

| | prototype | improve-codebase-architecture |
|---|---|---|
| **探索什么** | 一个具体设计问题 | 整个 codebase 的架构 friction |
| **产出** | throwaway 代码 + 答案 | HTML 报告 + deepening candidates |
| **保留什么** | 只保留结论，删代码 | 保留报告和决策 |
| **什么时候** | 实现前，验证一个不确定的点 | 任何想改进架构的时候 |

它们可以互相触发：

- `improve-codebase-architecture` 建议 deepen 某个 module → 用 `prototype` 先验证新 interface 是否好用
- `prototype` 中发现架构阻止了某些使用方式 → 触发 `improve-codebase-architecture`

---

### 1.4 写作 skills + 工程 skills 的交叉

你不需要只在"写文章"时用写作 skills。工程工作也有很多写作场景：

- 用 `writing-fragments` 收集技术决策的理由和取舍（作为后续 ADR 的素材）
- 用 `edit-article` 打磨一份技术文档或 RFC
- 用 `teach` 在 workspace 里系统学习一个新 topic（比如你想深入学习某个框架）

另外，`handoff` 也是"写作类"skill——把当前对话压缩成交接文档，让下一个 agent 可以继续工作。适合长时间、跨 session 的任务。

---

## 附录 A：速查表（按分类排列）

### Engineering（工程实践）

| Skill | 一句话 | 触发方式 |
|-------|--------|----------|
| **diagnose** | 纪律化的 6 阶段 debug 流程：构造反馈环 → 复现 → 假设 → 插装 → 修复 → 清理 | 说 "diagnose this" / "debug this" / 报告 bug |
| **grill-with-docs** | 用领域语言挑战你的方案，决策成形时即时更新 CONTEXT.md 和 ADRs | `/grill-with-docs` |
| **improve-codebase-architecture** | 找 shallow modules 和架构摩擦点，给出 deepening 方案，产 HTML 报告 | `/improve-codebase-architecture` 或 "帮我改进架构" |
| **prototype** | 搭 throwaway 原型验证一个设计问题（logic 或 UI） | `/prototype` 或 "让我试试看" |
| **setup-matt-pocock-skills** | 一次性配置：issue tracker、triage labels、domain docs 路径 | 第一次用 engineering skills 前运行 |
| **tdd** | Red-Green-Refactor 循环，vertical slices，测试描述行为不测实现 | `/tdd` 或 "先写测试再实现" |
| **to-issues** | 把 plan/PRD 拆成 tracer bullet vertical slices，发布到 issue tracker | `/to-issues` |
| **to-prd** | 把对话 context 综合成 PRD 并发布到 issue tracker | `/to-prd` |
| **triage** | 通过 state machine 管理 issue 生命周期（needs-triage → ready-for-agent → ...） | `/triage` |
| **zoom-out** | 上升一层抽象，给相关 modules 和 callers 的地图 | 对不熟悉的代码说 "zoom out" |

### Productivity（效率工具）

| Skill | 一句话 | 触发方式 |
|-------|--------|----------|
| **caveman** | 超压缩通信模式，砍掉 ~75% tokens，保留全部技术精度 | 说 "caveman mode" / "be brief" |
| **grill-me** | 围绕你的设计持续追问，直到决策树每个分支都达成共识 | `/grill-me` 或 "帮我审设计方案" |
| **handoff** | 把当前对话压缩成交接文档，让下一个 agent 继续工作 | `/handoff` |
| **teach** | 在 workspace 中创建 lessons、reference docs，系统教你一个 topic | `/teach <你想学什么>` |
| **write-a-skill** | 创建结构正确的 agent skill（SKILL.md + 可选 reference files） | `/write-a-skill` |

### Personal（个人管理）

| Skill | 一句话 | 触发方式 |
|-------|--------|----------|
| **edit-article** | 按 sections 重组文章，提升 clarity 和 flow | `/edit-article` |
| **obsidian-vault** | 在 Obsidian vault 中用 wikilinks 搜索、创建、管理笔记 | 提到 Obsidian / vault / wikilinks |

### Misc（杂项/配置）

| Skill | 一句话 | 触发方式 |
|-------|--------|----------|
| **git-guardrails-claude-code** | 设置 PreToolUse hook 阻止危险 git 操作（push、reset --hard 等） | "防止 git 误操作" |
| **migrate-to-shoehorn** | 把 test 中的 `as` 断言迁移到 `@total-typescript/shoehorn` 的 `fromPartial` | "迁移到 shoehorn" |
| **scaffold-exercises** | 创建 exercise 目录结构（problem/solution/explainer），通过 lint | `/scaffold-exercises` |
| **setup-pre-commit** | 设置 Husky pre-commit hooks（lint-staged + Prettier + typecheck + test） | "加 pre-commit hooks" |

### Deprecated（已废弃，不建议使用）

| Skill | 原因 |
|-------|------|
| **design-an-interface** | 已被 `prototype`（更轻量）和 `improve-codebase-architecture`（更系统）覆盖 |
| **qa** | 功能被 `triage` 吸收——后者有更完整的 state machine |
| **request-refactor-plan** | 仍然可用，但功能与 `improve-codebase-architecture` + `grill-with-docs` 有重叠 |
| **ubiquitous-language** | 功能已被 `grill-with-docs` 吸收（即时更新 CONTEXT.md） |

### In-Progress（开发中，可能不稳定）

| Skill | 一句话 | 状态 |
|-------|--------|------|
| **review** | 双轴审查（Standards + Spec），并行 sub-agent 运行 | 可用，留意变化 |
| **writing-beats** | 叙事型文章，beat-by-beat choose-your-own-adventure | 可用，writing-shape 的替代方案 |
| **writing-fragments** | 碎片采集，不设结构，为后续写作准备 raw material | 可用 |
| **writing-shape** | 从碎片到文章，逐段生长，论证驱动 | 可用 |

---

## 附录 B：你可能会问的 What-If

### "如果不需要 prototype 呢？"

完全跳过。场景一链条变成 `grill-me → tdd → review`。prototype 只在有具体设计问题需要验证时才用——它不是必选项。

### "如果我不想走 grill-me，直接开始写代码？"

可以，但要意识到代价：grill-me 的价值是**在编码前暴露理解偏差**。跳过它意味着你承担"写了一半发现方向错了"的风险。如果你对需求非常确定（比如改动很小、边界清晰），跳过是合理的。

### "如果 review 发现了严重问题，回到哪一步？"

- **Standards fail** → 回到 `tdd` 的 Refactor 阶段
- **Spec fail**（实现了错误的东西）→ 回到 `grill-me`，重新对齐需求
- **两者都 fail** → 回到 `grill-me`，然后重新走完整链条

### "如果项目没有 CONTEXT.md，grill-with-docs 还能用吗？"

能用，但价值打折扣。`grill-with-docs` 的核心武器是对照已有 glossary 挑战你。没有 glossary 时它退化成 `grill-me` + "你刚才说的那个词要不要定下来？"。如果项目没有 CONTEXT.md，它会懒创建——第一个术语被解决时就会生成。

### "grill-with-docs 和 improve-codebase-architecture 谁先？"

`grill-with-docs` 先。先把领域语言对齐了，再去做架构探索——否则 `improve-codebase-architecture` 可能在错误的术语基础上做分析。

### "写文章场景能不能用 writing-beats 而不是 writing-shape？"

可以。两者都接收碎片文件产出文章，选哪个取决于文章类型：

- **论证型**（有明确 thesis、要说服读者）→ `writing-shape`
- **叙事型**（journey、故事线、经验分享）→ `writing-beats`

### "如果诊断 bug 时 diagnose 搞不定？"

`diagnose` 自带 escalation：Phase 6 会问 "什么本可以防止这个 bug？"如果答案是架构问题，它会建议你带着具体信息进入 `improve-codebase-architecture`。如果连 feedback loop 都建不起来（Phase 1 失败），它会明确告诉你尝试了什么，并向你请求帮助。

### "如果我想两个人（或两个 agent）一起 review？"

`review` 本身已经用了两个并行 sub-agent（Standards + Spec），但这只是单角度 × 双轴。如果需要多角度交叉验证，可以用 `Workflow` 工具做 adversarial verify——但这是高级用法，超出了本指南范围。

### "teach 和场景三的写作 skills 有什么关系？"

没有直接关系。`teach` 不是写作工具——它是在当前 workspace 里创建教学材料（lessons + reference docs），教你学一个 topic。它的产出是结构化的课程文件（`lessons/*.html`、`reference/*.html`），不是 markdown 文章。

### "caveman mode 什么时候用？"

当你关心 token 消耗、或者觉得 Claude 说话太啰嗦的时候。说 "caveman mode" 即刻生效，说 "normal mode" 恢复。注意它会在整个 session 中保持 active——不会自动关。
