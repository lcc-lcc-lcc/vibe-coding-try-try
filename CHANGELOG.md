# CHANGELOG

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
