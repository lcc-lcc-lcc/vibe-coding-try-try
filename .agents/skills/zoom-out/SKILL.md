---
name: zoom-out
description: 让 agent zoom out，并给出更广的 context 或更高层 perspective。Use when you're unfamiliar with a section of code or need to understand how it fits into the bigger picture.
disable-model-invocation: true
---

> **语言要求**：默认中文回复（教程、文档、解释）；代码、命令、变量名、文件路径保持英文。

## 流程

### 1. 快速了解代码（如果项目有代码）

先确认项目是否有代码（非纯文档仓库）。如果有：

- 扫描项目目录结构，定位与当前话题相关的代码区域
- 读取关键文件的入口（入口脚本、核心模块、配置根节点），给用户一个 3-5 句话的高层概览
- 如果用户的问题涉及特定概念或模块，在代码中定位相关实现，**特别关注**这些部分

### 2. Zoom out

我不熟悉这块代码。上升一层 abstraction。给我一张所有相关 modules 和 callers 的地图。
