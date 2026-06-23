---
name: git-with-changelog
description: Git 操作（提交、分支、合并、拉取、推送、回退、暂存、标签、冲突解决），自动维护 CHANGELOG.md 版本日志。Use when 用户提到"提交"、"帮我提交"、"合并"、"拉取"、"创立分支"、"回退"、"打标签"、"暂存"、"冲突"、"撤销提交"、"清理分支"、"谁改的"、"最近改了什么"或任何 git 操作。
---

# Git with Changelog

> **语言要求**：默认中文回复（教程、文档、解释）；代码、命令、变量名、文件路径保持英文。

## 核心规则

1. **所有变更操作前必须询问用户确认**
2. **每次有意义的变更后更新 `CHANGELOG.md`**
3. **commit message: 中文描述 + `Co-Authored-By: Claude <noreply@anthropic.com>`**
4. **操作前检查工作区状态** — 是否 dirty、是否在 merge/rebase/detached HEAD

## 工作区感知（所有操作前自动执行）

```
git status --porcelain   # 检查未提交变更
git branch --show-current  # 当前分支
git rev-parse --abbrev-ref HEAD  # 是否 detached HEAD
ls .git/MERGE_HEAD 2>/dev/null  # 是否在合并中
ls .git/rebase-merge 2>/dev/null  # 是否在 rebase 中
```

## 操作速查

| 触发词 | 操作 | 参考 |
|--------|------|------|
| 提交 / 帮我提交 | 暂存 + commit + 更新 changelog | [commit](REFERENCE.md#commit) |
| 部分提交 | `git add -p` 逐块选择 | [commit](REFERENCE.md#partial-commit) |
| 推送到远程 | `git push` | [remote](REFERENCE.md#push) |
| 拉取 | `git pull --rebase` | [remote](REFERENCE.md#pull) |
| 创立分支 / 新建分支 | `git checkout -b` | [branch](REFERENCE.md#create) |
| 合并 / 帮我合并 | `git merge` + changelog | [branch](REFERENCE.md#merge) |
| 压缩提交 | squash commits | [branch](REFERENCE.md#squash) |
| 清理分支 | 列出已合并分支 | [branch](REFERENCE.md#clean) |
| 回退 / 撤销 | reset / revert 选单 | [undo](REFERENCE.md#reset) |
| 撤销提交 | soft/hard reset 选单 | [undo](REFERENCE.md#undo-commit) |
| 暂存 | `git stash` | [undo](REFERENCE.md#stash) |
| 恢复暂存 | `git stash pop` | [undo](REFERENCE.md#stash) |
| 打标签 / 发布版本 | `git tag` + changelog | [tag](REFERENCE.md) |
| 冲突 | 冲突解决辅助 | [conflict](REFERENCE.md) |
| 最近改了什么 | 按文件/作者/time range 查 | [log](REFERENCE.md#query) |
| 谁改的 | `git log --author`/`git blame` | [log](REFERENCE.md#blame) |

## 提交前自动检查

提交时自动扫描：

1. **大文件**: `find . -size +10M` — 超过 10MB 警告
2. **Debug 代码**: `grep -rn "TODO\|FIXME\|print(\|console.log\|import pdb\|breakpoint()" --include="*.py"`
3. **Secrets**: `grep -rn "password\|secret\|token\|api_key\|-----BEGIN" --include="*.py" --include="*.yaml" --include="*.json"`

## CHANGELOG.md

每次操作后追加。格式见 [CHANGELOG-FORMAT.md](CHANGELOG-FORMAT.md)。

自动维护：如果用户做了 git 操作但跳过更新 changelog，下次提交时用 `git log` 补全遗漏条目。

详见 [REFERENCE.md](REFERENCE.md) 各操作完整流程。
