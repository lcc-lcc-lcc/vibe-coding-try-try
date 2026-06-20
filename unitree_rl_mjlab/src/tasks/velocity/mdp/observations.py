"""速度任务的自定义观测项。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# 默认读取名为 `robot` 的实体；具体 site / joint / body 索引会由上层配置补齐。
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def foot_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """返回脚部 site 的世界坐标高度。

  供 critic 观测使用，帮助价值网络理解当前抬脚是否足够高。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # (num_envs, num_sites)


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """返回每只脚当前连续离地时长。"""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """返回每只脚是否接触地面的 0/1 观测。"""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """返回压缩后的接触力观测。

  原始接触力跨度很大，直接输入网络不稳定；这里先展平，再做 `sign(x)*log(1+|x|)`
  压缩，保留方向信息，同时减小大力值对观测尺度的冲击。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
  """返回步态相位的 `sin/cos` 编码。

  这相当于给策略一个“节拍器”：
  - 行走时，策略可以利用周期相位组织左右脚交替动作。
  - 站立时，把相位强制清零，避免策略在静止指令下也跟着节拍摆动。
  """
  global_phase = (env.episode_length_buf * env.step_dt) % period / period

  # 用 sin/cos 而不是直接给 [0, 1) 相位，可避免周期边界处的不连续。
  phase = torch.zeros(env.num_envs, 2, device=env.device)
  phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
  phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)

  command = env.command_manager.get_command(command_name)
  assert command is not None
  stand_mask = torch.linalg.norm(command, dim=1) < 0.1

  # 站立环境不需要节拍信息，否则策略容易在原地维持“走路节奏”。
  phase = torch.where(stand_mask.unsqueeze(1), torch.zeros_like(phase), phase)
  return phase
