---
Status: Agent可接手
---

# 03: 域随机化 + 地形 + 集成验证

## Parent

[PRD](../PRD.md)

## What to build

完成配置的所有剩余部分，确保可投入训练。

**地形与课程：**
- 使用 ROUGH_TERRAINS_CFG + `curriculum=True`
- `terrain_levels` 课程：前进距离好的环境升级到更难地形
- `command_vel` 课程：前 5000×24 步限速（vx: -0.5~1.0, vy: -0.5~0.5），之后放开到全速（vx: -1.0~2.0, vy: -1.0~1.0）

**域随机化（保持 mjlab 现有）：**
- `foot_friction`: [0.3, 1.6]，同一只脚碰撞体共享摩擦值
- `base_com`: ±0.05m 质心偏移
- `encoder_bias`: ±0.015rad 编码器偏置
- `push_robot`: 每 5-6s 推搡，velocity_range 与现有持平

**play 模式：**
- episode 时长近似无限
- 关闭观测噪声、推搡、地形课程
- 收紧速度范围方便遥控演示

**集成验证脚本：**
- 验证 Actor 100d（具体每项 dim 拆分）
- 验证 Critic 319d（具体每项 dim 拆分）
- 验证所有 reward term 的 weight 非零
- 验证 terrain_scan 传感器存在且绑定 pelvis

## Acceptance criteria

- [ ] 配置中包含地形课程和命令课程
- [ ] play=True 模式正确关闭噪声/推搡/课程，简化地形
- [ ] 域随机化范围与现有 mjlab 保持一致
- [ ] `python verification/dwaq_config_check.py`（或等效命令）全部检查通过
- [ ] Actor obs dim = 100, Critic obs dim 含 height_scan(187)
- [ ] 配置文件不改动任何已有代码

## Blocked by

- [01-obs-config-skeleton](01-obs-config-skeleton.md)
- [02-dwaq-rewards](02-dwaq-rewards.md)
