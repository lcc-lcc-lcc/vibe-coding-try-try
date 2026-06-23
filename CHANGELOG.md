# CHANGELOG

## [2026-06-23] — Skills 扩展 + VAE 教学输出

### Added
- `.claude/skills/agent-reach/` — Agent Reach 互联网搜索 skill（13 平台），SKILL.md 已中文化
- `.claude/skills/humanizer-zh/` — 去 AI 写作痕迹 skill（基于 Wikipedia AI 写作特征指南）
- `.teaching/` — VAE 教学 workspace：5 节 HTML 交互课件、18 个文章碎片、完整文章 `vae-dwaq-article.md`
- `config/mcporter.json` — Agent Reach 搜索配置

### Changed
- `.claude/skills/teach/SKILL.md` — 新增术语规范：每个 lesson 内首次出现术语必须给出全称
- 飞书文档 section 2.4 — 重写"更多 Skill 资源"表，补充 `npx skills add` 全称、安装量、Agent-Reach/bb-browser/planning-with-files 等 GitHub 热门项目
- 飞书文档 section 4.1 — 合并 VAE 原理文章（含 5 节课件摘要 + 后记），经 `/writing-fragments` → `/writing-shape` → `/humanizer-zh` 流程产出
- `.claude/skills/agent-reach/SKILL.md` — 全文中文化

### Removed
- `.agents/skills/edit-article/`、`.agents/skills/obsidian-vault/` — 已弃用 skills 清理
- `.claude/skills/` 下 6 个已弃用 skill 软链接清理

### Operations
- **Commit**: `2328666` — feat: 新增 agent-reach skill + VAE 教学 workspace + teach skill 术语规范
- **分支**: `main`

---

## [2026-06-21] — 文档整理 + README

### Added
- `README.md` — 项目介绍（基于飞书第三部分 G1DWAQ 实战内容）
- `.scratch/vibecoding-backup/` — 飞书 vibecoding 文档原始备份与整理版

### Changed
- 飞书文档 [vibecoding 入门指南](https://gcn7imo74co8.feishu.cn/docx/GeIed5LWKoeBdPxsI4kcg06pnje)：第三部分从鲜花坊落地页替换为 G1DWAQ 实战，新增附录含远程仓库地址

### Operations
- **Commit**: `6ae258d` — docs: 新增 README + 飞书 vibecoding 文档整理备份
- **分支**: `main`

---

## [2026-06-20] — DWAQ Phase 1 完成

### Added
- `src/tasks/velocity/mdp/dwaq_observations.py` — `phase_dwaq` (4 维步态相位)
- `src/tasks/velocity/mdp/dwaq_rewards.py` — 10 个 DWAQ 专属奖励函数
- `src/tasks/velocity/config/g1/g1_dwaq_env_cfg.py` — 自包含 DWAQ 配置 (Actor 100d 盲走 / Critic 特权 / 25 reward terms)
- `unitree_g1_dwaq_flat_env_cfg()` — DWAQ 平地变体
- `.claude/skills/git-with-changelog/` — git 操作 + changelog 维护 skill
- `tests/` — 13 个测试文件, 75 tests

### Changed
- `mjlab/tasks/velocity/config/g1/__init__.py` — 注册 DWAQ/Flat-DWAQ 任务
- `src/tasks/velocity/config/g1/__init__.py` — 同上
- `.vscode/launch.json` — 添加 Rough/Flat/DWAQ/DWAQ-Flat 训练按钮
- `skills-lock.json` — 技能锁定更新

### Fixed
- `joint_deviation_l1_always` — 适配 2D `default_joint_pos` (真实环境 [B,N] vs mock [N])
- `nconmax=48` — src 机器人 HOME_KEYFRAME 需要更多接触槽位

### Operations
- **Commit**: `eeed8e0` — feat: DWAQ Phase 1 完成 + Flat 变体 + git skill
- **分支**: `main`
