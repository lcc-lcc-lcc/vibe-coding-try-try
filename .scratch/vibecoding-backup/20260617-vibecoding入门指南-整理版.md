<title>vibecoding 入门指南</title>

# vibecoding 入门指南

*从环境搭建到工具链配置，再到实战交付——用 AI 辅助编程完成一个完整的落地页项目。*

---

# 第一部分：环境搭建

## 1.1 安装 Claude Code

Claude Code 是 Anthropic 官方出品的 AI 编程助手 CLI，支持直接在终端中与 AI 对话并操作代码。Ubuntu 24.04 下安装非常简单——无需提前安装 Node.js，一行命令即可完成：

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

安装完成后，验证版本：

```bash
claude --version
```

## 1.2 大模型选型对比

Claude Code 默认使用 Anthropic 官方模型，但通过配置 `ANTHROPIC_BASE_URL` 可以接入国产大模型。下表对比了当前热门选项：

<sheet sheet-id="sJOZhU" token="XZlisJ4fJhyAy5te83Jcp5p5nMe"></sheet>

建议选择包月套餐，性价比高于按量付费。

## 1.3 接入 DeepSeek

首先在 DeepSeek 官网获取 API Key：[https://platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)

创建 Claude Code 配置目录并编辑 `settings.json`：

```bash
mkdir -p ~/.claude
gedit ~/.claude/settings.json
```

参考 [DeepSeek 官方文档](https://api-docs.deepseek.com/zh-cn/quick_start/agent_integrations/claude_code)，填入以下配置：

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

<callout emoji="🌰">
### Anthropic 模型映射规则
当你使用 Anthropic API 兼容端点时，DeepSeek 会自动映射模型名：
- `claude-opus-*` → `deepseek-v4-pro`
- `claude-haiku-*` / `claude-sonnet-*` → `deepseek-v4-flash`
这意味着你只需改 `base_url` 和 `api_key`，无需修改任何模型名即可接入。
</callout>

配置完成后打开 Claude Code，可以看到已成功接入 DeepSeek：

![](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=MjZhYmYwNzg3NjY4NjU1NjAzMDNkNTU2ZTNjMmJmYjFfYzU4NmM3OWVjNjI3MjkzNDZhM2FlY2RlNWM0YWIzYThfSUQ6NzY1Mzc2OTAxOTExMjY3MjQ2NV8xNzgyMDMxOTgxOjE3ODIwMzU1ODFfVjM)

## 1.4 接入智谱 GLM

在智谱官网购买 API 额度：[https://bigmodel.cn/special_area](https://bigmodel.cn/special_area)

参考 [智谱官方文档](https://docs.bigmodel.cn/cn/guide/develop/claude)，修改 `settings.json`：

```json
{
  "env": {
    "ANTHROPIC_AUTH_TOKEN": "你的智谱 API Key",
    "ANTHROPIC_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
    "API_TIMEOUT_MS": "3000000",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": 1
  }
}
```

<callout emoji="💡">
**安全提醒：**API Key 是敏感信息，切勿将其提交到 Git 仓库或分享给他人。建议使用环境变量或密钥管理工具存储。
</callout>

## 1.5 常用快捷键

以下是 Claude Code 交互中的核心快捷键，掌握它们能大幅提升效率：

<sheet sheet-id="t8FjDs" token="XZlisJ4fJhyAy5te83Jcp5p5nMe"></sheet>

`Shift+Tab` 可在以下三种模式间循环切换：

| 模式 | 图标 | 说明 |
|-|-|-|
| Accept Edits | ⏵⏵ | 自动接受所有文件编辑修改（无需手动确认） |
| Plan Mode | ⏸ | 进入计划模式，先规划再执行，不直接修改代码 |
| Auto Mode | ⏵⏵ | 自动模式，AI 评估操作并自动批准安全的权限请求 |

---

# 第二部分：开发工具链

## 2.1 Git 版本控制基础

GUI 和命令行本质上相通——理解底层命令才能灵活运用。以下是日常最高频的 Git 操作。

### 回退操作

回退到上一个 commit：

```bash
git reset --hard HEAD~1
```

回退到指定 commit：

```bash
git reset --hard ffdf8b9
```

### 终极后悔日志

即使 reset 之后，Git 也保留了所有操作记录：

```bash
git reflog
```

通过 `git reflog` 可以看到所有历史 commit ID，然后用 `git reset --hard <id>` 在任意版本间自由穿梭——Git 世界里没有真正的"丢失"。

### 分支与合并

在新分支中开发功能，完成后切回 main 并合并：

```bash
git checkout -b add-new-feature
# ... 开发完成后 ...
git checkout main
git merge add-new-feature
```

<callout emoji="🎹">
合并后，main 分支便包含了新分支的所有改动。保持 main 稳定、在分支中实验，是 Git 工作流的核心原则。
</callout>

## 2.2 Superpowers — 软件开发方法论

[Superpowers](https://github.com/obra/superpowers) 是一套完整的 AI 辅助软件开发方法论，通过一组可组合的 Skills 将编码流程标准化。

安装后执行 `/reload-skills`，可用的核心 Skills：

<callout emoji="⚽">
- **brainstorming** — 写代码前先探索需求和设计方案
- **writing-plans** — 有 spec 后制定实现计划
- **test-driven-development** — 先写测试，再写实现（TDD）
- **executing-plans** — 按计划分步执行，带检查点
- **subagent-driven-development** — 用多个子 Agent 并行执行
- **systematic-debugging** — 遇到 bug 系统化定位而非猜测
- **verification-before-completion** — 声称完成前先跑验证
- **requesting-code-review** — 大功能完成或合并前请求审查
- **receiving-code-review** — 收到反馈后严谨验证而非盲目采纳
- **using-git-worktrees** — 用 worktree 隔离 feature 开发
- **dispatching-parallel-agents** — 并行派发多个独立子任务
- **finishing-a-development-branch** — 合并/PR/清理决策
</callout>

## 2.3 Matt Pocock — 日常开发工作流

[Matt Pocock Skills](https://github.com/mattpocock/skills) 提供了一套实战验证的开发流程。中文社区版本安装：

```bash
npx skills@latest add vinvcn/mattpocock-skills-zh-CN
```

安装后在界面中用上下键选择、空格勾选、回车确认，然后初始化：

```bash
/setup-matt-pocock-skills
/reload-skills
```

推荐日常开发节奏：

```bash
1. /grill-with-docs     ← 先让 AI 拷问你，把领域语言落到 CONTEXT.md
2. /to-prd              ← 把对话凝结成正式 PRD 提交 issue
3. /to-issues           ← 拆成垂直切片 issue，可以并行实现
4. 逐个 issue：
     /tdd              ← red-green-refactor 循环实现
     /diagnose         ← 遇到难 bug 用这个
5. 每周一次：/improve-codebase-architecture
```

<callout emoji="💡">
**提示：**实际使用中可以跳过 `/to-prd`（除非需要正式文档给他人 review）。`grill-with-docs` 的对话已包含足够的设计决策，`/to-issues` 可以直接从上下文拆 issue。
</callout>

## 2.4 更多 Skill 资源

以下资源可根据需要选用，扩展 AI 编程助手的领域能力：

| 资源 | 作者/来源 | 说明 |
|-|-|-|
| [卡帕西 CLAUDE.md](https://github.com/multica-ai/andrej-karpathy-skills/blob/main/README.zh.md) | Andrej Karpathy | AI 教父级人物的 Claude Code 配置，包含大量实用提示词技巧 |
| [查找 Skill](https://github.com/vercel-labs/skills/tree/main/skills/find-skills) | Vercel Labs | 从开放生态中搜索、安装 Skill 的命令行工具 |
| [技术文档更新](https://github.com/vercel/next.js/tree/canary/.agents/skills/update-docs) | Vercel / Next.js | 根据源码变更自动分析并更新文档，保持代码与文档同步 |
| [科学代理人](https://github.com/K-Dense-AI/scientific-agent-skills) | K-Dense-AI | 覆盖生物信息学、化学、医学影像、材料科学等 20+ 领域的专业 Skills |
| [代码审查/PR](https://github.com/google-gemini/gemini-cli/blob/main/.gemini/skills/code-reviewer/SKILL.md) | Google Gemini | 引导并自动化创建高质量、符合规范的 Pull Request |

---

# 第三部分：实战 — 鲜花坊落地页

本章记录了同一个需求（"创建 lcc 的鲜花坊落地页"）在三种不同配置下的效果对比，直观展示 CLAUDE.md 和 SKILL.md 对 AI 输出质量的影响。

## 3.1 裸奔：无 CLAUDE.md

工作空间没有任何配置文件，直接向 AI 发送需求：

<callout emoji="🍰">
"帮我创建并设计一个鲜花店的落地页，叫做 lcc 的鲜花坊"
</callout>

效果如下——一个基础页面，能用但说不上出彩：

![](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=ODM0ZTI1M2EyZmY0NjU4NWZlOTY2M2FlNGM3NTg0Y2VfNWI4NTM0MzJhNTJmZmZiYTVmZjBlODIzMzdmN2EwNDlfSUQ6NzY1Mzc2OTAxOTA3MzY3ODUzN18xNzgyMDMxOTgxOjE3ODIwMzU1ODFfVjM)

## 3.2 进阶：加入大佬的 CLAUDE.md

引入 [Andrej Karpathy 的 CLAUDE.md](https://github.com/multica-ai/andrej-karpathy-skills/blob/main/README.zh.md) 配置，再次发送同样需求：

<callout emoji="🍰">
"帮我创建并设计一个鲜花店的落地页，叫做 lcc 的鲜花坊"
</callout>

![](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=ZmYyNGVhYzA4MzY2ZjZlZWZlOGFkZWM3MDhmMjgxZGFfYjYzYzQ1OGI1MjUzMjAzZGZkNmQ3ZTg2MTU2YzczNGFfSUQ6NzY1Mzc2OTAyMjE3MzA1NjIwNV8xNzgyMDMxOTgxOjE3ODIwMzU1ODFfVjM)

坦白说，两版差距不大。CLAUDE.md 主要优化的是编码流程和规范，对纯前端视觉输出的提升有限。

## 3.3 蜕变：加入前端 SKILL.md

关键一步——引入 [Anthropic 官方前端设计 Skill](https://github.com/anthropics/skills/blob/main/skills/frontend-design/SKILL.md)。这个 Skill 包含前端设计的最佳实践，能显著提升 UI 质量。

工作空间目录结构如下：

![](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=NjBlMTE2OTJiNTY5MmZkMDNiZDQzNTgwMzk1NjM3NGZfZjQ4MDE0NDQ0YzA5MTExN2E2N2M5OTMwZTEzODBlZTBfSUQ6NzY1Mzc2OTAyMDUxMjM3Mzk2NF8xNzgyMDMxOTgxOjE3ODIwMzU1ODFfVjM)

加载 Skills：

```bash
/reload-skills
```

再次发送需求后，可以看到前端设计 Skill 被正确触发：

![](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=MTZjNmYzYmUwMzhhYjVkMWFmNWMzNGNhNmNiODg2ZjNfYTI2NjY4OTI4Y2FiYWIxZDZiNmY5OTMxZTU0MmE5ZTFfSUQ6NzY1Mzc2OTAyMjA0NzI5MjU5N18xNzgyMDMxOTgxOjE3ODIwMzU1ODFfVjM)

最终效果——带交互动效，视觉层次丰富，确实是质的飞跃：

![](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=NjA2NTA1ZDU5OTNkNWRkZmZmMzlkZDZmNjc0M2UyODdfZmQ5ZjJkNWY3YTM0Y2Y5ODgxNWNjNTAxN2FlYTQ0YzRfSUQ6NzY1Mzc2OTAyNTI0MzA3MzcyNF8xNzgyMDMxOTgxOjE3ODIwMzU1ODFfVjM)

<callout>
### 总结
- **裸奔 prompt**：能跑，但平庸
- **+ CLAUDE.md**：流程改善，视觉提升有限
- **+ SKILL.md**：质的飞跃——Skill 是让 AI 输出高质量的真正杠杆
**核心经验：**CLAUDE.md 负责"怎么做事"，SKILL.md 负责"怎么做好某件具体的事"。两者搭配，才能发挥 AI 编程助手的最大效能。
</callout>

---

## 附录：资源链接汇总

- **Claude Code 安装：**[https://claude.ai/install.sh](https://claude.ai/install.sh)
- **DeepSeek API：**[https://platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)
- **DeepSeek 接入文档：**[官方文档](https://api-docs.deepseek.com/zh-cn/quick_start/agent_integrations/claude_code)
- **智谱 GLM API：**[https://bigmodel.cn/special_area](https://bigmodel.cn/special_area)
- **智谱接入文档：**[官方文档](https://docs.bigmodel.cn/cn/guide/develop/claude)
- **Superpowers：**[github.com/obra/superpowers](https://github.com/obra/superpowers)
- **Matt Pocock Skills：**[github.com/mattpocock/skills](https://github.com/mattpocock/skills)
- **卡帕西 CLAUDE.md：**[github.com/multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills)
- **前端设计 Skill：**[github.com/anthropics/skills](https://github.com/anthropics/skills/blob/main/skills/frontend-design/SKILL.md)
