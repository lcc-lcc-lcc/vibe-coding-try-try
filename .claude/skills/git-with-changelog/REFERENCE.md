# Git 操作参考

## Commit

### 标准提交流程

```
1. git status && git diff --stat
2. 列出变更文件，向用户确认
3. 生成 commit message（格式: 类型: 简短描述）
4. 用户确认 message
5. 提交前检查（大文件/debug/secrets）
6. git add <files> && git commit -m "message"
7. 追加 CHANGELOG.md
```

### 部分提交（partial commit）

```
1. git diff 展示所有变更
2. git add -p <file> 逐块选择
3. 选择完后 git diff --cached 确认暂存内容
4. git commit（同标准流程）
```

## Remote

### Push

```
1. 检查当前分支和 upstream 状态
2. git log --oneline @{u}..HEAD 展示将推送的 commits
3. 用户确认后 git push
```

### Pull

```
1. 默认使用 git pull --rebase
2. 如有冲突，进入冲突解决流程
```

## Branch

### Create

```
1. 确认分支名和用途
2. git checkout -b <name>
3. 记录到 CHANGELOG
```

### Merge

```
1. 确认源分支和目标分支
2. git log --oneline target..source 展示待合并 commits
3. git merge --no-ff <source>
4. 如有冲突，进入冲突解决
5. 记录到 CHANGELOG
```

### Squash

```
1. git log --oneline 查看待压缩 commits
2. 确认压缩范围: git rebase -i HEAD~N
3. 编辑 squash/pick 标记
4. 合并 commit message
5. 记录到 CHANGELOG
```

### Clean

```
1. git branch --merged 列出已合并分支
2. git branch --no-merged 列出未合并分支
3. 建议可安全删除的分支
4. 用户确认后 git branch -d <name>
```

## Undo

### Reset

```
1. 确认回退模式:
   - git revert <commit> — 安全，新建反向 commit
   - git reset --soft <commit> — 保留工作区
   - git reset --hard <commit> — 丢弃工作区（危险）
2. 展示将丢失的变更
3. 用户确认后执行
```

### Undo Commit

```
1. 展示最近 N 个 commits: git log --oneline -5
2. 确认撤销方式:
   - soft: 撤销 commit 但保留暂存
   - hard: 完全丢弃
3. 展示将被撤销的 commit 内容
4. 用户确认后执行
```

### Stash

```
git stash list           # 查看现有 stash
git stash                # 暂存当前变更
git stash pop            # 恢复最近暂存
git stash drop stash@{N} # 删除指定 stash
git stash show -p        # 查看 stash 内容
```

## Tag

### 打标签

```
1. 确认标签名和版本号
2. git tag -a <name> -m "message"
3. 用户确认是否推送标签: git push origin <tag>
4. 记录到 CHANGELOG
```

## Conflict

### 冲突解决

```
1. git diff --name-only --diff-filter=U 列出冲突文件
2. 对每个冲突文件:
   a. 展示冲突标记内容
   b. 询问用户选择: 保留 ours / 保留 theirs / 手动合并
   c. 用 git add <file> 标记已解决
3. 全部解决后 git merge --continue 或 git rebase --continue
4. 记录到 CHANGELOG
```

## Log

### Query

```
git log --oneline --since="2 days ago"      # 最近两天
git log --oneline --author="用户名"          # 按作者
git log --oneline -- <file>                 # 按文件
git log --oneline --grep="关键词"            # 按 message
git log --oneline -10                       # 最近 10 条
```

### Blame

```
git blame <file>                            # 文件每行作者
git log --follow -p <file>                  # 文件完整变更历史
```
