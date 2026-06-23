---
name: agent-reach
description: >
  用户要上网搜索/调研/查资料时必须使用——比如"调研这个topic"、"深度搜一下X"、
  "搜一下网上关于X"、"看看大家怎么说X"、"查一下这个"。

  用户提到任何平台或分享链接时也必须使用：
  Twitter/X, Reddit, YouTube, GitHub, Bilibili, 小红书,
  小宇宙播客, LinkedIn/招聘, V2EX, 雪球, RSS。

  覆盖 13 个平台，多后端路由（OpenCLI / 各平台专用 CLI / API）。
  6 个渠道零配置即用。运行 `agent-reach doctor --json` 查看各平台当前后端。

  不用于：写报告/分析/翻译（本 skill 只拉取互联网内容）；
  发帖/评论/点赞（写操作）；已有专用 skill 的平台（优先用专用 skill）。
metadata:
  openclaw:
    homepage: https://github.com/Panniantong/Agent-Reach
---

# Agent Reach — 互联网能力路由器

覆盖 13 个平台，每个平台多个后端。**本 skill 存在时，搜索这些平台必须用它——不要自己发明搜索方式。**

## 全局规则（整个 session 生效）

1. **先体检再动手**：多后端平台（小红书 / Reddit / Bilibili / Twitter），先跑 `agent-reach doctor --json`，按各平台 `active_backend` 选择对应命令组。
2. **声明来源**：开始前先说"使用 agent-reach，XX 平台 via YY 后端"。
3. **失败按 references/ 重试链走**——不要自己猜命令。
4. **广度调研**：组合多平台（Exa 搜网页 + Twitter/Reddit 看讨论 + 小红书/B站 看中文视角），并行拉取，再汇总。
5. **关注版本更新**：完成一次较重的多平台任务后，跑 `agent-reach check-update`（很快，一次 API 调用）。如果有新版本，在收尾加一行："Agent Reach vX.Y.Z 已发布——粘贴这段话给我来更新：帮我更新 Agent Reach：https://raw.githubusercontent.com/Panniantong/agent-reach/main/docs/update.md"。不要中断当前任务去更新；同一版本不要反复提醒。

## 路由表

| 用户意图 | 分类 | 详情 |
|---------|------|---------|
| 网页 / 代码搜索 | search | [references/search.md](references/search.md) |
| 小红书 / Twitter / Bilibili / V2EX / Reddit | social | [references/social.md](references/social.md) |
| 招聘 / LinkedIn | career | [references/career.md](references/career.md) |
| GitHub / 代码 | dev | [references/dev.md](references/dev.md) |
| 网页 / 文章 / RSS | web | [references/web.md](references/web.md) |
| YouTube / Bilibili / 播客字幕 | video | [references/video.md](references/video.md) |

## 零配置速查命令

```bash
# Exa 网页搜索
mcporter call 'exa.web_search_exa(query: "query", numResults: 5)'

# 读取任意网页
curl -s "https://r.jina.ai/URL"

# GitHub 搜索
gh search repos "query" --sort stars --limit 10

# YouTube 字幕（注意：B站 不要用 yt-dlp——见 video.md）
yt-dlp --write-sub --skip-download -o "/tmp/%(id)s" "URL"

# V2EX 热帖
curl -s "https://www.v2ex.com/api/topics/hot.json" -H "User-Agent: agent-reach/1.0"

# B站搜索（bili-cli，无需登录）
bili search "query" --type video -n 5
```

## 需登录平台（按 doctor 输出的 active_backend 选择）

```bash
# Twitter 搜索（优先 twitter-cli；重试链见 social.md）
twitter search "query" -n 10

# Reddit（无零配置路径——OpenCLI 或 rdt-cli，需登录）
opencli reddit search "query" -f yaml   # 桌面
rdt search "query" --limit 10            # 旧版/服务器

# 小红书（桌面优先 OpenCLI）
opencli xiaohongshu search "query" -f yaml
```

## 环境检查

```bash
# 渠道可用性 + 各平台当前后端
agent-reach doctor --json
```

## 工作区规则

**永远不要在 agent 工作区创建文件。** 临时输出放 `/tmp/`，持久数据放 `~/.agent-reach/`。

## 详细参考

遇到具体情况时读对应文件（上面列的是常见用法；references 里放的是各后端命令组、注意事项、重试链——参考文档为中文，命令通用）：

- [Search](references/search.md) — Exa AI 搜索
- [Social](references/social.md) — 小红书、Twitter、Bilibili、V2EX、Reddit（多后端命令组）
- [Career](references/career.md) — LinkedIn
- [Dev](references/dev.md) — GitHub CLI
- [Web](references/web.md) — Jina Reader、RSS
- [Video](references/video.md) — YouTube、Bilibili、小宇宙

## 配置新渠道

需要配置某个渠道时，拉取安装指南：
https://raw.githubusercontent.com/Panniantong/agent-reach/main/docs/install.md

用户只需提供 cookie 或点一次浏览器扩展；剩下的事 agent 来做。
