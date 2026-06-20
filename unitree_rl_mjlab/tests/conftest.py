"""共享的 mock 基础设施，供所有 DWAQ 测试使用。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


# =====================================================================
# Minimal Entity data mock
# =====================================================================

@dataclass
class _MockEntityData:
    """暴露 Entity.data 中 reward 函数需要的属性子集。"""

    root_link_lin_vel_b: torch.Tensor  # [B, 3]
    root_link_ang_vel_b: torch.Tensor  # [B, 3]
    joint_pos: torch.Tensor  # [B, N]
    joint_vel: torch.Tensor  # [B, N]
    default_joint_pos: torch.Tensor  # [N] — 单环境默认值；真实环境 [B, N]
    actuator_force: torch.Tensor  # [B, N]
    soft_joint_pos_limits: torch.Tensor  # [N, 2]

    # 可选
    projected_gravity_b: torch.Tensor | None = None

    def __post_init__(self):
        if self.projected_gravity_b is None:
            self.projected_gravity_b = torch.zeros(
                self.root_link_lin_vel_b.shape[0], 3
            )

    @staticmethod
    def make(
        num_envs: int = 4,
        num_joints: int = 29,
        device: torch.device | None = None,
    ) -> "_MockEntityData":
        """创建一个合理的默认数据实例。"""
        if device is None:
            device = torch.device("cpu")
        return _MockEntityData(
            root_link_lin_vel_b=torch.ones(num_envs, 3, device=device),
            root_link_ang_vel_b=torch.zeros(num_envs, 3, device=device),
            joint_pos=torch.zeros(num_envs, num_joints, device=device),
            joint_vel=torch.zeros(num_envs, num_joints, device=device),
            default_joint_pos=torch.zeros(num_joints, device=device),
            actuator_force=torch.zeros(num_envs, num_joints, device=device),
            soft_joint_pos_limits=torch.stack(
                [-torch.ones(num_joints), torch.ones(num_joints)], dim=1
            ).to(device),
        )


class _MockEntity:
    """模拟 mjlab.entity.Entity。"""

    def __init__(self, data: _MockEntityData):
        self.data = data


# =====================================================================
# Minimal scene mock
# =====================================================================

class _MockScene:
    """暴露 env.scene 接口，支持 __getitem__ 按实体名取用。"""

    def __init__(self, robot: _MockEntity, sensors: dict[str, Any] | None = None):
        self._robot = robot
        self._sensors = sensors or {}

    def __getitem__(self, name: str) -> _MockEntity | Any:
        if name == "robot":
            return self._robot
        if name in self._sensors:
            return self._sensors[name]
        raise KeyError(name)


# =====================================================================
# Minimal command manager mock
# =====================================================================

class _MockCommandManager:
    def __init__(self, command: torch.Tensor):
        self._command = command

    def get_command(self, name: str) -> torch.Tensor:
        return self._command


# =====================================================================
# Combined env mock
# =====================================================================

class RewardMockEnv:
    """Minimal ManagerBasedRlEnv mock for testing reward functions.

    用法::

        env = RewardMockEnv(num_envs=4, num_joints=29)
        # 修改内部数据以触发不同的 reward 行为
        env.entity_data.root_link_lin_vel_b = ...  # 修改速度
        env.command = ...  # 修改指令
    """

    def __init__(
        self,
        num_envs: int = 4,
        num_joints: int = 29,
        device: torch.device | None = None,
    ):
        if device is None:
            device = torch.device("cpu")
        self.num_envs = num_envs
        self.device = device
        self.step_dt = 0.02
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)

        self.entity_data = _MockEntityData.make(num_envs, num_joints, device)
        self._robot = _MockEntity(self.entity_data)
        self._cmd = torch.ones(num_envs, 3, device=device)
        self.command_manager = _MockCommandManager(self._cmd)
        self.scene = _MockScene(self._robot)

    @property
    def command(self) -> torch.Tensor:
        """便捷 setter：修改 command_manager 返回的指令。"""
        return self._cmd

    @command.setter
    def command(self, val: torch.Tensor):
        self._cmd = val
        self.command_manager = _MockCommandManager(val)

    # 常用传感器 mock — 按需创建
    def add_sensor(self, name: str, sensor: Any):
        self.scene._sensors[name] = sensor
