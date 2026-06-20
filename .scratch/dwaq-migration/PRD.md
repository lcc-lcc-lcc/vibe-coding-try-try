# PRD: 将 Isaac Sim G1DwaqEnvCfg 迁移到 mjlab

## 问题

mjlab 的 `unitree_g1_rough_env_cfg` 在崎岖地形上需要 187 维 `height_scan`（地形扫描）作为 Actor 输入，无法实现盲走。Isaac Sim 的 `G1DwaqEnvCfg` 通过 DWAQ 架构实现了纯本体感觉的崎岖地形盲走。

## 目标

将 Isaac Sim `G1DwaqEnvCfg` 的环境配置迁移到 mjlab，分两阶段实现：

### Phase 1（本次）：环境配置 + Reward 函数

- Actor 盲走（100 维，无 `height_scan`，无 `base_lin_vel`）
- Critic 特权观测（`height_scan` + foot 信息 + 速度监督）
- DWAQ reward 体系
- 可在崎岖地形上开始用标准 PPO 训练 baseline

### Phase 2（后续）：网络结构 + DWAQPPO 算法

- VAE Encoder（5 帧历史 → 19 维 latent code）
- ActorCritic_DWAQ 网络
- DWAQPPO 算法（PPO + VAE 重建 loss + 速度估计 MSE + KL 散度）

## 文件清单

| 文件 | 操作 | 内容 |
|------|------|------|
| `src/tasks/velocity/mdp/dwaq_rewards.py` | 新建 | 10 个 DWAQ 专属 reward 函数 |
| `src/tasks/velocity/mdp/dwaq_observations.py` | 新建 | `phase_dwaq` 观测函数（4 维 phase） |
| `src/tasks/velocity/config/g1/g1_dwaq_env_cfg.py` | 新建 | 自包含 `unitree_g1_dwaq_env_cfg()` 配置函数 |

所有新建文件，不改动已有代码。

## Actor 观测（100 维，盲走）

| 观测项 | 维度 | 来源 |
|--------|------|------|
| `base_ang_vel` | 3 | IMU 角速度（带噪声） |
| `projected_gravity` | 3 | 投影重力（带噪声） |
| `command` | 3 | 速度指令 |
| `phase_dwaq` | 4 | sin/cos × 左右腿，周期 0.8s，offset=0.5 |
| `joint_pos` | 29 | 相对关节位置（带噪声） |
| `joint_vel` | 29 | 相对关节速度（带噪声） |
| `actions` | 29 | 上一步动作 |

## Critic 观测（特权）

Actor 全部 100 维 +：

| 观测项 | 维度 | 用途 |
|--------|------|------|
| `base_lin_vel` | 3 | 速度监督 |
| `height_scan` | 187 | 地形高度信息 |
| `foot_height` | 2 | 左右脚离地高度 |
| `foot_air_time` | 2 | 腾空时间 |
| `foot_contact` | 2 | 是否触地 |
| `foot_contact_forces` | 6 | 触地力 |
| `root_height` | 1 | 机身高度 |

## Reward 体系

### 复用已有函数（权重对齐 DWAQ）

| Reward | 类型 | Weight | 来源 |
|--------|------|--------|------|
| `track_linear_velocity` | exp | 2.0 | 已有，改 weight |
| `track_angular_velocity` | exp | 2.0 | 已有，改 weight |
| `body_orientation_l2` | L2 | -2.0 | 已有，改 weight |
| `body_ang_vel` | L2 | -0.05 | 已有 |
| `angular_momentum` | L2 | -0.025 | 已有 |
| `is_terminated` | const | -200.0 | 已有 |
| `joint_acc_l2` | L2 | -2.5e-7 | 已有 |
| `joint_pos_limits` | L2 | -2.0 | 已有，改 weight |
| `action_rate_l2` | L2 | -0.01 | 已有，改 weight |
| `feet_slip` | L2 | -0.25 | 已有 |
| `soft_landing` | L2 | -1e-3 | 已有 |

### 新建 DWAQ 专属函数

| Reward | 类型 | Weight | 逻辑 |
|--------|------|--------|------|
| `alive` | const | 0.15 | 每步存活奖励 |
| `idle_when_commanded` | penalty | -2.0 | 命令 >0.2m/s 但实际 <0.1m/s |
| `gait_phase_contact` | reward | 0.2 | 支撑相应触地，摆动相应离地 |
| `feet_stumble` | penalty | -2.0 | 摆动相脚底意外碰撞 |
| `feet_too_near` | penalty | -2.0 | 双脚距 <0.2m |
| `feet_swing_height` | penalty | -0.2 | 摆动脚最高点偏离 0.08m |
| `energy` | penalty | -1e-3 | Σ\|torque × velocity\| |
| `fly` | penalty | -1.0 | 双脚同时离地 |
| `undesired_contacts` | penalty | -1.0 | 非脚踝 body 触地 |

## 域随机化

保持 mjlab 现有随机化项，后续根据训练效果调整范围：

- `foot_friction`: [0.3, 1.6]
- `base_com`: ±0.05m
- `encoder_bias`: ±0.015rad
- `push_robot`: 每 5-6s

## 验证标准

1. `python -c "from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg; cfg = unitree_g1_dwaq_env_cfg(); print('OK')"` 通过
2. Actor 观测不含 `height_scan` 和 `base_lin_vel`
3. Critic 观测含 `height_scan` 和 `base_lin_vel`
4. 配置结构与现有 `ManagerBasedRlEnvCfg` 兼容，字段完整无缺失
