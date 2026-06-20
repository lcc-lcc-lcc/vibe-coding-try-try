---
Status: Agent可接手
---

# 02: DWAQ Reward 函数

## Parent

[PRD](../PRD.md)

## What to build

创建 10 个 DWAQ 专属 reward 函数并接入配置。

新建 `dwaq_rewards.py`，分四组实现：

**存活 + 反偷懒：**
- `alive`：每步给常数存活奖励（weight=0.15）
- `idle_when_commanded`：命令速度 > 0.2m/s 但实际 < 0.1m/s 时惩罚（weight=-2.0）
- `fly`：双脚同时离地超过阈值惩罚（weight=-1.0）

**步态质量：**
- `gait_phase_contact`：支撑相（phase<0.55）脚应触地，摆动相应离地（weight=0.2）。通过 contact sensor 获取触地状态，phase 与 Slice1 的 `phase_dwaq` 对齐
- `feet_swing_height`：摆动相脚最高点偏离 target_height（0.08m）惩罚（weight=-0.2）
- `feet_stumble`：摆动相脚底发生意外碰撞惩罚（weight=-2.0）
- `feet_too_near`：双脚距离 < 0.2m 时惩罚（weight=-2.0）

**能耗 + 姿态 + 接触：**
- `energy`：Σ|torque × velocity| 所有关节能耗惩罚（weight=-1e-3）
- `joint_deviation_l1_always`：关节偏离默认值 L1 惩罚，分 hip/ankle/arms/legs 四组各自独立 weight（-0.3/-0.2/-0.2/-0.02）
- `undesired_contacts`：非脚踝 body 接触地面惩罚（weight=-1.0）

全部 23 个 reward terms（复用 13 个已有 + 新建 10 个）接入 `g1_dwaq_env_cfg.py`，权重对齐 PRD 中指定的值。

## Acceptance criteria

- [ ] 10 个新 reward 函数在 `dwaq_rewards.py` 中定义
- [ ] 所有新函数签名与 `RewardTermCfg` 的 `params` 参数兼容
- [ ] `unitree_g1_dwaq_env_cfg()` 中 rewards dict 含全部 23 个 term
- [ ] `python -c "from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg; cfg = unitree_g1_dwaq_env_cfg(); print(len(cfg.rewards))"` ≥ 23

## Blocked by

- [01-obs-config-skeleton](01-obs-config-skeleton.md)
