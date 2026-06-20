"""速度任务的自定义终止条件。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """检测是否发生了非法接触。

  常用于“身体某些部位一旦撞地就终止”的场景；如果传感器开启了历史缓存，
  就按时间窗口内是否出现过超阈值接触来判定。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # `force_history` 记录多个子步，只要任意子步命中阈值，就判定本轮非法接触。
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    return (force_mag > force_threshold).any(dim=-1).any(dim=-1)  # [B]
  assert data.found is not None
  return torch.any(data.found, dim=-1)
