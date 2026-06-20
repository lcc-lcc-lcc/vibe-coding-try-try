---
Status: Agent可接手
---

# 01: 观测层 + 配置骨架

## Parent

[PRD](../PRD.md)

## What to build

创建 DWAQ 盲走训练的观测基础设施和配置骨架。

新建 `phase_dwaq()` 观测函数：返回 4 维步态相位编码（sin/cos × 左右腿），周期 0.8s，offset=0.5，右腿相位偏移半个周期。

新建自包含的 `unitree_g1_dwaq_env_cfg()` 配置函数。Actor 观测 100 维（纯本体感觉，无 `height_scan` 和 `base_lin_vel`）：ang_vel(3) + gravity(3) + command(3) + phase_dwaq(4) + joint_pos(29) + joint_vel(29) + last_action(29)。Critic 特权观测约 319 维：Actor 全部 + lin_vel(3) + height_scan(187) + foot_height(2) + foot_air_time(2) + foot_contact(2) + foot_contact_forces(6) + root_height(1)。

配置骨架含基础结构：scene（ROUGH_TERRAINS_CFG + terrain_scan 传感器 + contact 传感器）、actions（JointPositionActionCfg + G1_ACTION_SCALE）、commands（UniformVelocityCommandCfg）、events（foot_friction / encoder_bias / base_com / push_robot / reset_base / reset_joints）、terminations（time_out + fell_over 70°）。

此 slice 先不填 reward（Slice 2 补），先不设 curriculum 细节（Slice 3 调）。

## Acceptance criteria

- [ ] `python -c "from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg; cfg = unitree_g1_dwaq_env_cfg(); print('OK')"` 通过
- [ ] Actor 观测不含 `height_scan` 和 `base_lin_vel`
- [ ] Critic 观测含 `height_scan`、`base_lin_vel`、`foot_height`、`foot_air_time`、`foot_contact`、`foot_contact_forces`
- [ ] `phase_dwaq` 输出 shape 为 `[B, 4]`
- [ ] 新建文件，已有代码不改动

## Blocked by

None - can start immediately.
