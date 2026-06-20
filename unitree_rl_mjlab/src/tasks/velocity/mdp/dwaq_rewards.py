"""DWAQ 专属奖励函数。

这些函数与 Isaac Sim G1DwaqEnvCfg 的 reward 体系对齐。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ======================================================================
# 存活 + 反偷懒
# ======================================================================


def alive(env: ManagerBasedRlEnv) -> torch.Tensor:
    """每步给予常数存活奖励，避免策略过早放弃。

    Isaac Sim DWAQ weight: 0.15
    """
    return torch.ones(env.num_envs, device=env.device)


def idle_when_commanded(
    env: ManagerBasedRlEnv,
    cmd_threshold: float,
    vel_threshold: float,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """惩罚"收到移动命令但原地不动"的偷懒行为。

    当命令速度 norm > cmd_threshold 而实际速度 norm < vel_threshold 时触发。

    Isaac Sim DWAQ weight: -2.0
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    cmd_norm = torch.linalg.norm(command[:, :2], dim=1)  # [B]
    vel_norm = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)  # [B]

    return ((cmd_norm > cmd_threshold) & (vel_norm < vel_threshold)).float()


# ======================================================================
# 防作弊（双脚离地 / 能耗）
# ======================================================================


def fly(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """惩罚双脚同时离地。

    当接触传感器报告双脚均未触地（found == 0）时触发。

    Isaac Sim DWAQ weight: -1.0
    """
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.found is not None
    # found: [B, 2] — 两只脚的触地状态（0 or 1）
    found = sensor_data.found.squeeze(-1)
    both_airborne = (found.sum(dim=1) == 0).float()  # [B]
    return both_airborne


def energy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """能耗惩罚：Σ|τ × ω| 所有关节。

    Isaac Sim DWAQ weight: -1e-3
    """
    asset: Entity = env.scene[asset_cfg.name]
    torque = asset.data.actuator_force
    velocity = asset.data.joint_vel
    return torch.sum(torch.abs(torque * velocity), dim=1)  # [B]


# ======================================================================
# 姿态约束 + 非预期接触
# ======================================================================


def joint_deviation_l1_always(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """关节偏离默认位置的 L1 惩罚，始终生效。

    与 ``variable_posture`` 不同，此函数不根据速度阶段调整容忍度：
    所有时刻均同权重惩罚偏离。

    分为 hip/ankle/arms/legs 四组，各自独立 weight：

    - hip_yaw + hip_roll: -0.3
    - ankle: -0.2
    - arms + waist: -0.2
    - hip_pitch + knee: -0.02

    Isaac Sim DWAQ weight: varies by group
    """
    asset: Entity = env.scene[asset_cfg.name]
    actual = asset.data.joint_pos[:, asset_cfg.joint_ids]  # [B, K]
    default = asset.data.default_joint_pos  # [B, N] or [N]
    if default.dim() == 1:
        default = default[asset_cfg.joint_ids].unsqueeze(0)  # [1, K]
    else:
        default = default[:, asset_cfg.joint_ids]  # [B, K]
    return torch.sum(torch.abs(actual - default), dim=1)  # [B]


def undesired_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """惩罚非脚踝 body 接触地面。

    对每个 body，接触力幅值超过 threshold 即计一次命中。

    Isaac Sim DWAQ weight: -1.0
    """
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.force is not None
    force_mag = torch.norm(sensor_data.force, dim=-1)  # [B, N]
    hit = (force_mag > threshold).any(dim=1)  # [B]
    return hit.float()


# ======================================================================
# 步态质量
# ======================================================================


def _compute_phase(
    env: ManagerBasedRlEnv,
    period: float,
    offset: float,
    command_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算左右腿的步态相位，返回 (left_phase, right_phase, stand_mask)。"""
    global_phase = (env.episode_length_buf * env.step_dt) % period / period
    left_phase = global_phase
    right_phase = (global_phase + offset) % 1.0
    command = env.command_manager.get_command(command_name)
    stand_mask = torch.linalg.norm(command, dim=1) < 0.1 if command is not None else torch.zeros(env.num_envs, device=env.device).bool()
    return left_phase, right_phase, stand_mask


def gait_phase_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    period: float,
    offset: float,
    stance_threshold: float,
    command_name: str = "twist",
) -> torch.Tensor:
    """奖励脚在正确的步态相位触地/离地。

    - 支撑相 (phase < stance_threshold): 脚应触地
    - 摆动相 (phase >= stance_threshold): 脚应离地

    Isaac Sim DWAQ weight: 0.2
    """
    left_phase, right_phase, stand_mask = _compute_phase(env, period, offset, command_name)

    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.found is not None
    contact = sensor_data.found.squeeze(-1)  # [B, 2] — left, right

    left_stance = left_phase < stance_threshold
    right_stance = right_phase < stance_threshold

    # match: stance→contact=1 OR swing→contact=0
    left_match = (left_stance == contact[:, 0].bool()).float()
    right_match = (right_stance == contact[:, 1].bool()).float()

    reward = (left_match + right_match) / 2.0  # [B]
    reward = torch.where(stand_mask, torch.zeros_like(reward), reward)
    return reward


def feet_swing_height(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    command_name: str = "twist",
) -> torch.Tensor:
    """惩罚摆动脚高度偏离目标值。

    脚离地后，高度应接近 target_height；偏离越大惩罚越重。

    Isaac Sim DWAQ weight: -0.2
    """
    asset: Entity = env.scene[asset_cfg.name]
    # foot height = z of body position (relative to ground, approximated as z)
    foot_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]  # [B, 2]
    error = torch.abs(foot_z - target_height)  # [B, 2]
    return torch.mean(error, dim=1)  # [B]


def feet_stumble(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    period: float,
    offset: float,
    stance_threshold: float,
    command_name: str = "twist",
) -> torch.Tensor:
    """惩罚摆动相脚底发生意外碰撞（绊脚）。

    当脚在摆动相期间接触力 > 0 时触发。

    Isaac Sim DWAQ weight: -2.0
    """
    left_phase, right_phase, stand_mask = _compute_phase(env, period, offset, command_name)

    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.force is not None
    force_mag = torch.norm(sensor_data.force, dim=-1)  # [B, 2]

    left_swing = left_phase >= stance_threshold
    right_swing = right_phase >= stance_threshold

    left_hit = (left_swing & (force_mag[:, 0] > 0.0)).float()
    right_hit = (right_swing & (force_mag[:, 1] > 0.0)).float()

    penalty = (left_hit + right_hit) / 2.0
    penalty = torch.where(stand_mask, torch.zeros_like(penalty), penalty)
    return penalty


def feet_too_near(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """惩罚双脚距离过近（交叉步风险）。

    计算两脚在 xy 平面上的距离，小于 threshold 时触发。

    Isaac Sim DWAQ weight: -2.0
    """
    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # [B, 2, 3]
    diff = pos[:, 0, :2] - pos[:, 1, :2]  # [B, 2] — xy diff
    dist = torch.linalg.norm(diff, dim=1)  # [B]
    return torch.clamp(threshold - dist, min=0.0)  # [B]