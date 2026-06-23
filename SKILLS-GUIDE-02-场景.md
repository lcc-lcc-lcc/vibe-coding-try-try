# 场景驱动的 Skills 使用指南

三条核心链条，每条从头走到尾。每个 skill 都按**操作级**展开：是什么 → 怎么触发 → 产出什么 → 下一步去哪。

---

## 场景一：开发新功能

**链条**：`grill-me → prototype → tdd → review → (to-prd → to-issues)`

### 1.1 grill-me —— 需求还没写代码前，先被追问

**是什么**：Claude 围绕你的功能设计持续追问，每次一个决策，直到你们对方案达成共同理解。它会沿着 design tree 每个分支往下走，给你推荐答案，让你确认或反驳。

**典型触发**：

```
/grill-me
```

或直接说："帮我审一下这个功能的设计方案"

**过程**：
1. 你用一两句话描述想做的功能
2. Claude 每次只问一个问题，提供推荐答案
3. 你确认/纠正，Claude 记下决策，进入下一个问题
4. 重复直到决策树走完所有分支
5. 最终汇总所有决策，形成一份共识文档

**产出**：一份口头或书面的设计共识——功能边界、取舍、关键设计决策都已经对齐。

**衔接下一步**：grill-me 结束后，问自己——"有没有什么行为或 UI 不太确定？"如果有，进 prototype；如果很清楚，直接进 tdd。

**如果跳过会发生什么**：可能导致"边写边想"，写到一半发现需求理解错了，返工代价大。

---

### 1.2 prototype —— 用一个问题驱动的 throwaway 验证不确定的事

**是什么**：针对一个具体设计问题搭建一次性原型。有两种模式：
- **Logic 模式**：交互式 terminal app，验证 state machine、数据模型、业务流程
- **UI 模式**：单页面多个差异化的 UI 变体，通过 URL param 切换

**什么时候用**：grill-me 结束后，如果对某些行为或交互不确定，用 prototype 快速试。**如果已经很清楚，跳过这步直接进 tdd。**

**典型触发**：

```
/prototype 用户登录的 state machine 对不对
```

或："帮我快速搭一个 checkout 流程的原型试试看"

**过程**：
1. Claude 先确认你在回答什么问题（logic？UI？）
2. 在目标 module 旁边生成 throwaway 代码，文件名明确标记为原型
3. 一个命令即可运行（`pnpm dev`、`python app.py` 等）
4. 你运行、试用、感受
5. 把结论记录下来（commit message、ADR 或 NOTES.md），删掉原型代码

**产出**：一个可运行的临时代码 + 一个设计决策的答案。**原型代码本身不保留。**

**衔接下一步**：原型验证完设计问题后，答案记下来，进 tdd。

**如果跳过会发生什么**：不确定的设计问题会拖到实现阶段才暴露，那时候改的代价远大于现在。

---

### 1.3 tdd —— Red-Green-Refactor 循环实现

**是什么**：测试驱动开发。先写一个描述行为的测试 → 看它失败（RED）→ 写最少代码让它通过（GREEN）→ 重构（REFACTOR）。一个 test → 一个 impl → 重复。**不做 horizontal slicing（批量写所有测试再批量实现）。**

**典型触发**：

```
/tdd
```

或："先写测试再实现"

**过程**：

**Planning 阶段**（开始编码前）：
1. 确认 public interface 应该长什么样
2. 列出要测试的 behaviors，和用户确认优先级
3. 识别 deep modules 的机会

**Tracer Bullet**（第一条路径）：
```
RED:   写第一个测试 → 失败
GREEN: 写最少代码通过 → 通过
```
这一步证明端到端路径可工作。

**Incremental Loop**（逐个 behavior）：
```
RED:   写下一个测试 → 失败
GREEN: 最少代码通过 → 通过
```
每个循环后问：下一个 behavior 是什么？

**Refactor**（所有测试通过后）：
- 提取重复
- Deepen modules
- 每个 refactor 步后运行测试
- **RED 状态下绝不 refactor**

**产出**：通过 public interface 测试的代码 + 一套经得起重构的测试套件。

**衔接下一步**：所有测试通过后，用 review 做双轴检查。

**如果跳过会发生什么**：没有测试保护的代码在下一次改动时容易引入回归。没有 red-green-refactor 纪律的编码容易过度设计（"反正以后可能用到"）。

---

### 1.4 review —— 双轴检查：代码写对了吗？代码写得好吗？

**是什么**：对比 `HEAD` 和一个固定点（commit/branch/main）之间的 diff，做两条独立的审查线：
- **Standards**：代码是否遵守项目记录下来的编码规范？
- **Spec**：代码是否忠实实现了来源 issue/PRD？

两条线以并行 sub-agent 运行，互不污染，最后汇总到一个报告。

**典型触发**：

```
/review main
```

或："review 一下我这次的改动"，"对比 main 看看有什么问题"

**过程**：
1. Claude 确定 fixed point（你没说的话会问你："Review against what？"）
2. 自动寻找 spec source（commit message 中的 issue ref、PRD 文件等）
3. 自动寻找 standards source（CLAUDE.md、CONTEXT.md、eslint config 等）
4. 并行运行两个 sub-agent：Standards review + Spec review
5. 汇总展示两个报告，保持分离不混合

**产出**：一份双轴报告——每个轴上发现了多少个问题，最严重的是什么。

**衔接下一步**：如果 review 过了，功能完成。如果需要正式跟踪，走 to-prd → to-issues。

**如果跳过会发生什么**：可能写出了符合标准但不符需求的代码（Spec fail），或符合需求但违反项目约定的代码（Standards fail）。两种错误都容易被忽略。

---

### 1.5 to-prd（可选）—— 把口头讨论转成正式 PRD

**是什么**：把当前 conversation context（grill-me 的共识、prototype 的结论、tdd 中的决策）综合成一份正式 PRD，发布到项目 issue tracker。

**典型触发**：

```
/to-prd
```

**过程**：
1. Claude 基于已有的对话和 codebase 理解，直接起草 PRD（不访谈——因为你已经在前面几步聊过了）
2. 使用模板：Problem Statement → Solution → User Stories → Implementation Decisions → Testing Decisions → Out of Scope
3. 与你确认 testing seams
4. 发布到 issue tracker，打上 `ready-for-agent` 标签

**产出**：一份发布到 issue tracker 的正式 PRD。

**衔接下一步**：PRD 有了，用 to-issues 拆成可执行的 vertical slices。

---

### 1.6 to-issues（可选）—— 把 PRD 拆成可领取的 Issues

**是什么**：把 plan/spec/PRD 拆成 **tracer bullet vertical slices**——每条 slice 穿过所有层（schema → API → UI → tests），端到端可验证。每个 slice 标记为 HITL（需要人类交互）或 AFK（agent 可独立完成）。

**典型触发**：

```
/to-issues
```

**过程**：
1. Claude 基于 PRD 起草 vertical slices
2. 展示给用户审查：granularity 合适吗？依赖关系对吗？HITL/AFK 标记对吗？
3. 用户批准后，按依赖顺序发布到 issue tracker

**产出**：一组在 issue tracker 上可独立领取的 issues，按依赖关系排列。

---

### 场景一小结

```
grill-me         → 追问设计，拉齐认知
  ↓
prototype        → （可选）验证不确定的行为/UI
  ↓
tdd              → Red-Green-Refactor 实现
  ↓
review           → 双轴检查（Standards + Spec）
  ↓
to-prd           → （可选）正式化 PRD
  ↓
to-issues        → （可选）拆成可领取的 issues
```

---

## 场景二：改进已有代码架构

**链条**：`grill-with-docs → improve-codebase-architecture → request-refactor-plan → tdd`

### 2.1 grill-with-docs —— 用领域语言挑战你的重构想法

**是什么**：和 grill-me 一样的追问模式，但多了两层能力：(1) 用项目 CONTEXT.md 中的术语挑战你——"你的 glossary 定义 X 是 A，但你现在说的 X 像是 B——到底是哪个？"；(2) 决策成形时即时更新 CONTEXT.md 和 ADRs。

**什么时候用**：当你有一个重构或架构改进的想法，想被挑战时。**前提是你的项目有 CONTEXT.md 或至少有一些领域术语。**

**典型触发**：

```
/grill-with-docs
```

**过程**：
1. 你描述想改进什么
2. Claude 追问，但每次都会对照已有 domain glossary
3. 发现术语模糊时立刻指出并收窄
4. 用具体场景做 stress test——"如果 X 发生，你的设计怎么处理？"
5. 交叉验证代码——"你的代码里是这样做的，但你刚刚说的是那样——哪个对？"
6. 决策成形时即时更新 CONTEXT.md 和 ADR

**产出**：一份经过挑战的设计共识 + 更新后的 CONTEXT.md 和/或 ADRs。

**衔接下一步**：带着清晰的领域语言共识，进 improve-codebase-architecture 找 deepening opportunities。

**如果跳过会发生什么**：术语漂移——你和 Claude 用同一个词描述不同概念，后续讨论基于错误理解。重构方向可能偏离真实意图。

---

### 2.2 improve-codebase-architecture —— 找到 shallow modules 并给出 deepening 方案

**是什么**：探索 codebase，找出架构摩擦点（shallow modules、tight coupling、难以测试的区域），并给出 deepening opportunities——把小 interface 背后塞进更多 complexity，把 shallow modules 变成 deep modules。产出是一份 HTML 报告。

**典型触发**：

```
/improve-codebase-architecture
```

或："帮我看看哪些地方架构可以改进"

**过程**：

**Explore 阶段**：
1. Claude 读取项目的 domain glossary 和相关 ADRs
2. 遍历 codebase，记录感到摩擦的地方：
   - 理解一个概念需要在许多小 modules 之间跳来跳去？
   - 哪些 modules 是 shallow——interface 几乎和 implementation 一样复杂？
   - 哪些 tightly-coupled modules 在跨 seam 泄漏？
   - 哪些部分是未测试或难以通过当前 interface 测试的？

**Report 阶段**：
1. 生成一个自包含的 HTML 文件（Tailwind + Mermaid），打开在浏览器中
2. 每个 candidate 以卡片展示：涉及文件、问题、方案、好处、before/after 对比图、推荐强度
3. 附 Top Recommendation

**Grilling Loop 阶段**：
1. 你选中一个 candidate
2. Claude 跟你走完 design tree：constraints、dependencies、deepened module 形状
3. 决策成形时更新 CONTEXT.md，必要时提议创建 ADR

**产出**：一份可视化的架构评审报告（HTML）+ 对选定 candidate 的深入讨论 + 更新的 CONTEXT.md。

**衔接下一步**：选定要 deep 的 module 后，用 request-refactor-plan 制定安全的分步实施计划。

**如果跳过会发生什么**：凭直觉重构可能只改了表面问题；没有 systematic exploration 会漏掉真正的摩擦点。

---

### 2.3 request-refactor-plan —— 拆成 tiny commits 的安全重构计划

**是什么**：把 improve-codebase-architecture 选定的 deepening 方案，拆成一个 tiny commits 序列——每一步都保持 working state。按 Martin Fowler 的原则："make each refactoring step as small as possible, so that you can always see the program working."

**典型触发**：

```
/request-refactor-plan
```

**过程**：
1. 详细访谈你的问题和方案想法
2. Claude 探索 codebase，验证你的断言
3. 讨论你有没有考虑过别的方案，展示替代 options
4. 围绕 implementation 深入访谈——非常详细、彻底
5. 敲定 exact scope——改什么，不改什么
6. 检查 test coverage；不够的话讨论 testing 计划
7. 拆成 tiny commits 序列，每一步都是 working state

**产出**：一份 refactor plan（口头或书面），包含 tiny commits 列表和实施细节。你选择不发布到 GitHub issue（口头讨论就够）。

**衔接下一步**：按 plan 的 commits 顺序，用 tdd 逐个实现。

**如果跳过会发生什么**：重构步子太大容易引入 bug；没有 tiny commits 的回滚粒度太粗，"回退一个 commit 等于丢掉半天工作"。

---

### 2.4 tdd —— 按 tiny commits 逐个实现

和场景一的 tdd 完全一致。这里特别适合的场景是：每 commit 一个 test → impl → green 的循环，刚好和 request-refactor-plan 的 tiny commits —— 对应。

---

### 场景二小结

```
grill-with-docs                  → 领域术语对齐 + 挑战重构想法
  ↓
improve-codebase-architecture    → 找出 shallow modules + deepening 方案
  ↓
request-refactor-plan            → 拆成 tiny commits 的安全计划
  ↓
tdd                              → Red-Green-Refactor 逐个实现
```

---

## 场景三：写一篇文章

**链条**：`writing-fragments → writing-shape → edit-article`

### 3.1 writing-fragments —— 碎片采集，不要结构

**是什么**：围绕你想写的主题，Claude 持续访谈你，把产生的碎片追加到一个 markdown 文件中。碎片是异质的：sharp sentence、claim、vignette、half-thought、quote、observation cluster……什么都行。**这个阶段刻意不做结构和排序。**

**典型触发**：

```
/writing-fragments
```

或："我想写一篇关于 X 的文章，先帮我收集材料"

**过程**：
1. Claude 问你文章保存路径（只问一次，记住）
2. 第一行写入 working title（之后可以改）
3. 对话中产生的每个碎片用 `---` 分隔，追加到文件中
4. Claude 安静追加——不请求许可，不停下来问"Is this okay?"
5. 你随时可以编辑文件、删除碎片、说 "cut the last one" 或 "rewrite that"
6. Claude 每次写入前重新读文件，保留你的手工编辑

**产出**：一个包含异质碎片的 markdown 文件。没有结构，没有顺序，只有 raw material。

**衔接下一步**：素材够了之后（不需要"用完"），用 writing-shape 开始成型。

**如果跳过会发生什么**：直接开始写文章容易陷入"空白页恐惧"。碎片阶段让你把想法先卸下来，之后再组织——分离了"生成素材"和"组织结构"两件事。

---

### 3.2 writing-shape —— 从碎片到文章，逐段生长

**是什么**：把碎片文件当作 quarry（采石场），通过对话式 session 把素材塑造成文章。先写 2-3 个不同的 opening → 你选一个 → 逐段生长 → 每段讨论格式（prose/list/table/callout/quote/code block）→ 追加到独立的 article 文件。

**典型触发**：

```
/writing-shape
```

**过程**：
1. Claude 先完整读取碎片文件
2. 起草 2-3 个 **candidate openings**——每个暗示不同的 thesis/角度
3. 你选择一个 opening（或混合），它定义了整篇文章必须完成什么
4. **逐段生长**：每写完一段，Claude 问"以这个 opening 为基础，读者接下来需要知道什么？"
5. 每个格式选择都 deliberate——"这里是 prose 还是 list？为什么？""这个 callout 会打断主线吗？"
6. 每段达成一致后立即追加到文章文件
7. 当碎片不够用时会告诉你："这里需要一个例子，碎片里没有——要么你现在给一个，要么我们删掉这一节"
8. 你决定何时完成

**产出**：一份结构完整、论证清晰的文章文件。

**衔接下一步**：文章初稿完成，用 edit-article 打磨。

**如果跳过会发生什么**：碎片一直是碎片，不会自动变成文章。writing-shape 的价值在于它帮你做"读者需要先知道什么、后知道什么"的结构决策——这是写作中最难的部分。

---

### 3.3 edit-article —— 重组 + 打磨

**是什么**：把已有的文章草稿按 sections 重组，修剪 prose，提升 clarity。不会从零生成内容——它假设你已经有一个 draft。

**典型触发**：

```
/edit-article
```

**过程**：
1. Claude 按 headings 拆分文章 sections
2. 思考每个 section 想表达的 main points
3. 把信息看作 DAG（有向无环图）——确保 sections 顺序尊重依赖关系
4. 与你确认 sections 结构
5. 逐 section 重写：提升 clarity、coherence、flow
6. 每段控制在 240 字符以内

**产出**：一份经过打磨的最终文章。

---

### 场景三小结

```
writing-fragments  → 碎片采集，不设结构
  ↓
writing-shape      → 从碎片到文章，逐段生长
  ↓
edit-article       → 重组 sections + 打磨 prose
```

---

---

## 场景四：学习一门新技术、技能或概念

**链条**：`teach → (deep-research)`

### 4.1 teach —— 围绕你的目标构建结构化学习系统

**是什么**：不是"回答问题"，而是围绕一个 **mission**（你为什么要学这个）建立完整的教学 workspace——lesson、reference、quiz、learning record。每次 lesson 10-30 分钟，带 quiz 加固长期记忆。支持跨 session 无缝继续。

**什么时候用**：你想**真正学会**一个东西，不只是"了解"。有具体目标（比如"实现 DWAQ Phase 2"而非"学 VAE"）。愿意花时间做练习。

**典型触发**：

```
/teach
```

或："教我 VAE""我想学 Rust""帮我系统学一下 transformer"

**过程**：

1. **写下 MISSION**：为什么学？Success looks like 什么？（比如"能实现 DWAQ Encoder"）
2. **Claude 评估 ZPD**（最近发展区）——你目前会什么，下一步该学什么
3. **出第一课**：自包含 HTML lesson，围绕一个 tightly-scoped 内容。包含：
   - Knowledge 讲解（概念、原理、为什么）
   - 代码示例（如果有的话）
   - 每个概念绑回 mission
   - Quiz（加固 storage strength）
   - Primary source 引用
4. **你学完一课** → Claude 记录到 `learning-records/`
5. **产出 reference**（速查表、glossary）供你反复查阅
6. **下次 session**：先读 learning-records，再出下一课

**产出**：一个 `teaching workspace/` 包含：
- `MISSION.md` — 学习目标
- `lessons/0001-*.html` — 课程文件（漂亮排版，你会回来复习）
- `reference/` — 速查表、cheat sheet
- `learning-records/` — 你学会了什么
- `RESOURCES.md` — 高质量外部资源

**衔接下一步**：如果某个概念需要深入了解推导或前沿研究，用 deep-research。如果学完了想输出，走场景五（写教程）。

**如果跳过会发生什么**：碎片化学习——今天查一下、明天问一下，没有结构化进度，没有长期记忆巩固。两周后忘了大半。

---

### 4.2 deep-research（可选）—— 对某个概念做深度调研

**是什么**：fan-out web 搜索 → 获取多源资料 → 对抗性验证 → 合成一份有引用的调研报告。

**什么时候用**：teach 过程中遇到一个需要深入了解的概念（比如"β-VAE 的 β 到底用什么值？"），或者你想验证 Claude 给的信息是否准确。

**典型触发**：

```
/deep-research β-VAE 的最优 β 值选择
```

**过程**：
1. Claude 多路并行搜索
2. 获取原始论文/文档
3. 对抗性验证（不同源的结论是否一致？）
4. 合成一份带引用的报告

**产出**：一份多源、事实核查过的调研报告。

**衔接下一步**：把调研结果反馈回 teach——更新 lesson 或加一份 reference。

---

### 场景四小结

```
teach             → Mission 驱动，结构化 lesson + quiz + reference
  ↓
deep-research     → （可选）对关键概念做多源调研验证
```

---

## 场景五：把学到的东西写成教程

**链条**：`teach → writing-fragments → writing-shape → edit-article`

这个场景是场景四 + 场景三的组合：先用 teach 学会一个 topic，然后把 learning 转成可分享的教程。

### 5.1 teach —— 先学会（同学场景四）

先通过 teach 系统掌握这个 topic。产出：MISSION、lessons、reference、learning-records——这些都是后续写教程的 raw material。

### 5.2 writing-fragments —— 把 learning 碎片化

**触发**：

```
/writing-fragments
```

从 teach workspace 里提取碎片：你记得最清楚的概念、最让你恍然大悟的 insight、最有用的代码片段、quiz 里答错过的问题。**不需要完整覆盖——挑最有价值的。**

### 5.3 writing-shape —— 塑形成教程结构

**触发**：

```
/writing-shape
```

关键决策：教程的 **读者是谁**？（你的同行？新手？未来的你？）这决定了解释的粒度和前提知识。然后逐段生长：概念 → 为什么 → 代码 → 练习，像 teach 的 lesson 结构一样。

### 5.4 edit-article —— 打磨发布

**触发**：

```
/edit-article
```

重组 sections、修剪冗余、统一术语、给代码示例加注释。目标：另一个初学者能照着走完。

### 场景五小结

```
teach              → 先系统学
  ↓
writing-fragments  → 碎片提取（挑最有价值的）
  ↓
writing-shape      → 塑形成教程结构
  ↓
edit-article       → 打磨发布
```

---

## 场景速查

| # | 场景 | 链条 | 产出 |
|---|------|------|------|
| 1 | 开发新功能 | `grill-me → prototype → tdd → review → (to-prd → to-issues)` | 可上线 feature |
| 2 | 改进已有架构 | `grill-with-docs → improve-codebase-architecture → request-refactor-plan → tdd` | 重构后的干净代码 |
| 3 | 写一篇文章 | `writing-fragments → writing-shape → edit-article` | 经打磨的文章 |
| 4 | 学习新技术 | `teach → (deep-research)` | 结构化知识 + 长期记忆 |
| 5 | 学到的东西写成教程 | `teach → writing-fragments → writing-shape → edit-article` | 可分享的教程 |

## 下一步

→ [SKILLS-GUIDE-03-高级参考.md](./SKILLS-GUIDE-03-高级参考.md) —— 跨场景组合模式 + 速查表 + what-if
