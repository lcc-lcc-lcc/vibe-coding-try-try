# CHANGELOG.md 格式

```markdown
# CHANGELOG

## [YYYY-MM-DD] — 简短标题

### Added
- 新增了什么功能/文件

### Changed
- 改了什么

### Fixed
- 修复了什么

### Reverted
- 回退了什么（含原 commit hash）

### Operations
- **类型**: commit / merge / branch / tag / reset / stash
- **Commit**: `<hash>` — <message>
- **分支**: `<source> → <target>`（合并时）
- **标签**: `<tag-name>`（打标签时）
- **原因**: <为什么>
```

## 规则

- 同一天多次操作追加到同一天的 `##` 节
- `git log --oneline` 补全时的条目用 `Operations` 类型
- 标签记录到 `### Added` + `### Operations`
- 回退记录到 `### Reverted`，引用原 commit hash
