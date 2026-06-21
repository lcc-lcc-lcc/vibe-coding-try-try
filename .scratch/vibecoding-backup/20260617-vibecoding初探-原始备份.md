# 20260617 vibecoding初探

> 原始备份时间：2026-06-21
> 来源：飞书云文档 https://gcn7imo74co8.feishu.cn/wiki/TZ5ewLiqqiOD5sk5oYLcJCHkncg
> document_id: GeIed5LWKoeBdPxsI4kcg06pnje
> revision_id: 1131

---

## 1 ubuntu24.04 安装 claude并接入多种国产模型

### 1.1 安装claude code

直接安装，无需node.js

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

安装完成，验证版本：
```bash
claude --version
```

---

### 1.2 热门大模型选型对比

[嵌入电子表格: sheet-id=bRScb8, token=XZlisJ4fJhyAy5te83Jcp5p5nMe]

建议包月套餐。

### 1.3 接入deepseek

获取deepseek的api：直接在官网购买：https://platform.deepseek.com/api_keys

用 `settings.json` 文件把模型配置成deepseek，先创建目录：
```bash
mkdir -p ~/.claude
nano ~/.claude/settings.json
gedit ~/.claude/settings.json
```

参考 https://api-docs.deepseek.com/zh-cn/quick_start/agent_integrations/claude_code ，填入：
```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "https://api.deepseek.com/anthropic",
    "ANTHROPIC_AUTH_TOKEN": "你的 DeepSeek API Key",
    "ANTHROPIC_MODEL": "deepseek-v4-pro[1m]",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "deepseek-v4-pro[1m]",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "deepseek-v4-pro[1m]",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "deepseek-v4-flash",
    "CLAUDE_CODE_SUBAGENT_MODEL": "deepseek-v4-flash",
    "CLAUDE_CODE_EFFORT_LEVEL": "max"
  }
}
```

> ⚠️ 注意：原文档包含 API Key 明文，备份时已移除。请妥善保管你的 API Key。

> **Anthropic 模型映射**
> - claude-opus 开头的模型 → 映射到 deepseek-v4-pro
> - claude-haiku、claude-sonnet 开头的模型 → 映射到 deepseek-v4-flash

### 1.4 接入智谱GLM

直接在官网购买：https://bigmodel.cn/special_area

参考 https://docs.bigmodel.cn/cn/guide/develop/claude#方式三手动配置 ，填入：
```json
{
  "env": {
    "ANTHROPIC_AUTH_TOKEN": "your_zhipu_api_key",
    "ANTHROPIC_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
    "API_TIMEOUT_MS": "3000000",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": 1
  }
}
```

> ⚠️ 注意：原文档包含 API Key 明文，备份时已移除。

### 1.5 claude code 常用快捷键总结

[嵌入电子表格: sheet-id=QdTaul, token=XZlisJ4fJhyAy5te83Jcp5p5nMe]

Shift+Tab 循环的三种模式：

| 模式 | 图标 | 说明 |
|------|------|------|
| Accept Edits | ⏵⏵ | 自动接受所有文件编辑修改（无需手动确认） |
| Plan Mode | ⏸ | 进入计划模式，先规划再执行，不直接修改代码 |
| Auto Mode | ⏵⏵ | 自动模式，AI 会评估操作并自动批准安全的权限请求 |

### 1.6 vibecoding

（此节为空）

---

## 2 git 版本控制

UI命令和CMD命令是相通的。回退通过reset命令来实现：

回退到上一刻：
```bash
git reset --hard HEAD~1
```

或者直接写commit的id：
```bash
git reset --hard ffdf8b9
```

输入（终极后悔日志）：
```bash
git reflog
```
可以看到所有id，通过 `git reset --hard <id>` 就可以在所有commit间反复横跳。

---

在新分支中加入新功能，修改完成后，要先切回main分支，然后再合并：
```bash
git merge add-new-function-1
```

> 最后main分支也有了add-new-function-1分支中的功能。

---

## 3 CLAUDE.md

> 什么都没有，直接让ai：帮我创建并设计一个鲜花店的落地页，叫做lcc的鲜花坊

使用大佬的CLAUDE.md，链接：https://github.com/multica-ai/andrej-karpathy-skills/blob/main/README.zh.md

> 使用大佬的CLAUDE.md，再让ai：帮我创建并设计一个鲜花店的落地页，叫做lcc的鲜花坊

（好像也差不多。。。）

---

## 4 SKILL.md

工作空间vibecoding的目录结构应该如下：

参考这个结构，创建目录和skill。

记得加载skills：
```
/reload-skills
```

具体的前端设计结构，是大佬Github上的：https://github.com/anthropics/skills/blob/main/skills/frontend-design/SKILL.md

> 使用大佬的CLAUDE.md+前端的SKILL.md，再让ai：帮我创建并设计一个鲜花店的落地页，叫做lcc的鲜花坊

可以看到skill触发了，有动图效果，确实高级了一点。

---

## 5 收集大佬的CLAUDE.MD和SKILL.MD

### 5.1 Superpowers skills

https://github.com/obra/superpowers

Superpowers 是一套完整的软件开发方法论，适用于您的编码代理，它建立在一组可组合的技能和一些初始指令之上。

加载：`/reload-skills`

显示的skills：
- **brainstorming** — 写代码前先探索需求、意图和设计方案
- **writing-plans** — 有 spec 后、写代码前，制定实现计划
- **executing-plans** — 在独立 session 中按计划分步执行，带检查点
- **subagent-driven-development** — 用多个子 agent 并行执行实现计划
- **test-driven-development** — 先写测试，再写实现代码
- **systematic-debugging** — 遇到 bug/测试失败时，系统化定位而非猜测
- **verification-before-completion** — 声称完成前必须先跑验证命令
- **finishing-a-development-branch** — 实现完成后的合并/PR/清理决策
- **requesting-code-review** — 完成大功能或合并前请求代码审查
- **receiving-code-review** — 收到审查反馈后，严谨验证而非盲目采纳
- **using-git-worktrees** — 用 git worktree 隔离 feature 开发
- **using-superpowers** — 引导如何发现和使用 skill
- **dispatching-parallel-agents** — 并行派发多个独立子任务

### 5.2 卡帕西 claude.md

https://github.com/multica-ai/andrej-karpathy-skills/blob/main/README.zh.md

### 5.3 查找 Skill

https://github.com/vercel-labs/skills/tree/main/skills/find-skills

> 该 Skill 主要作用帮助你发现并安装 Agent Skill。它依托名为 `skills` 的命令行工具（CLI），让你可以从开放的 Agent Skill 生态中搜索、安装与管理各类模块化技能包。

### 5.4 技术文档更新

https://github.com/vercel/next.js/tree/canary/.agents/skills/update-docs

> 该 Skill 是一套用于更新 Next.js 项目文档的引导式工作流，核心作用是帮助你根据源代码的变更，来分析、更新和创建相关的文档，确保代码和文档保持同步。

### 5.5 科学代理人技能

连接：https://isaac-sim.github.io/IsaacLab/main/index.html

涵盖领域：生物信息学、化学信息学、蛋白质组学、临床研究、医疗AI、医学影像、ML/AI、材料科学、物理学、工程仿真、数据分析、地理空间科学、实验室自动化、科学交流、多组学、蛋白质工程、代理平台、研究方法论

作者选取的有用skill：
- https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/scientific-brainstorming/SKILL.md — 科学头脑风暴

### 5.6 mattpocock

- https://juejin.cn/post/7634508738561409059
- https://github.com/mattpocock/skills

中文社区版本安装：
```bash
npx skills@latest add vinvcn/mattpocock-skills-zh-CN
```

日常开发流程：
```bash
1. /grill-with-docs     ← 先让它拷问你，把领域语言落到 CONTEXT.md
2. /to-prd              ← 把对话凝结成 PRD 提交 issue
3. /to-issues           ← 拆成垂直切片 issue，可以并行干
4. 选一个 issue：
     /tdd              ← red-green-refactor 实现它
     /diagnose         ← 遇到难 bug 切到这个
     /zoom-out         ← 走进陌生模块时
5. 每周跑一次：/improve-codebase-architecture
```

#### 总结

**1. 安装和初始化**

在工作空间根目录下：
```bash
npx skills@latest add vinvcn/mattpocock-skills-zh-CN
```
在界面中用上下键移动，摁空格选择，摁回车确定。

然后初始化skill：
```
/setup-matt-pocock-skills
/reload-skills
```

**2. 生成任务文档**

用 `/grill-with-docs` 经过详细询问，得到3个文档。

**(2.1 加一步：/to-prd)**

`to-prd` 把对话上下文综合成正式 PRD（Problem Statement + User Stories + Implementation Decisions + Testing Decisions），发布到 issue tracker。

**3. 拆分成更细的步骤**

用 `/to-issues` 切成垂直切片，得到几个issues。

**4. 逐步实施验证**

用 `/tdd` skill逐个实现issues。

**5. 用 /diagnose 解决 bug**

### 5.7 本地变更和远程拉取请求

https://github.com/google-gemini/gemini-cli/blob/main/.gemini/skills/code-reviewer/SKILL.md

该 Skill 的核心作用是引导并自动化创建高质量、符合规范的拉取请求（PR）。

---

## 6 飞书 CLI：给 Agent 一双操作飞书的手

https://open.feishu.cn/document/mcp_open_tools/feishu-cli-let-ai-actually-do-your-work-in-feishu
