"""Cycle 2: fly + energy 的行为测试。"""

import torch
import pytest
from conftest import RewardMockEnv


@pytest.fixture
def env():
    return RewardMockEnv(num_envs=4, num_joints=29)


# ======================================================================
# fly
# ======================================================================

class _MockContactSensor:
    """模拟 ContactSensor，暴露 feet_ground_contact 的 data 接口。"""

    def __init__(self, found: torch.Tensor):
        # found: [B, 2, 1] — 两只脚是否触地
        self.data = type("Data", (), {"found": found})()


class TestFly:
    def test_penalty_when_both_feet_airborne(self, env):
        """双脚都离地 → 惩罚位 = 1。"""
        from src.tasks.velocity.mdp.dwaq_rewards import fly

        found = torch.tensor([[[0.0], [0.0]]] * 4)  # 4 envs, 2 feet, both airborne
        env.add_sensor("feet_ground_contact", _MockContactSensor(found))

        result = fly(env, sensor_name="feet_ground_contact", threshold=1.0)
        assert torch.allclose(result, torch.ones(4)), f"Expected penalty: {result}"

    def test_no_penalty_when_one_foot_grounded(self, env):
        """至少一只脚触地 → 不触发惩罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import fly

        # env 0: 左脚触地, env 1: 右脚触地, env 2: 双脚触地, env 3: 双脚离地
        found = torch.tensor([
            [[1.0], [0.0]],
            [[0.0], [1.0]],
            [[1.0], [1.0]],
            [[0.0], [0.0]],
        ])
        env.add_sensor("feet_ground_contact", _MockContactSensor(found))

        result = fly(env, sensor_name="feet_ground_contact", threshold=1.0)
        expected = torch.tensor([0.0, 0.0, 0.0, 1.0])
        assert torch.allclose(result, expected), f"Expected {expected}, got {result}"


# ======================================================================
# energy
# ======================================================================

class TestEnergy:
    def test_zero_energy_when_no_motion(self, env):
        """关节不运动时能耗为零。"""
        from src.tasks.velocity.mdp.dwaq_rewards import energy

        env.entity_data.joint_vel = torch.zeros(4, 29)
        env.entity_data.actuator_force = torch.zeros(4, 29)

        result = energy(env)
        assert torch.allclose(result, torch.zeros(4)), f"Expected zeros: {result}"

    def test_positive_energy_when_moving(self, env):
        """关节运动时能耗 > 0。"""
        from src.tasks.velocity.mdp.dwaq_rewards import energy

        env.entity_data.joint_vel = torch.ones(4, 29)
        env.entity_data.actuator_force = torch.ones(4, 29) * 0.5

        result = energy(env)
        assert torch.all(result > 0.0), f"Expected positive energy: {result}"

    def test_energy_scales_with_torque_and_velocity(self, env):
        """能耗 = Σ|τ × ω|，与力和速度成正比。"""
        from src.tasks.velocity.mdp.dwaq_rewards import energy

        # 单关节：torque=2, vel=3 → |2*3| = 6
        env.entity_data.joint_vel = torch.tensor([[3.0]])
        env.entity_data.actuator_force = torch.tensor([[2.0]])
        # 需要单关节环境
        env2 = RewardMockEnv(num_envs=1, num_joints=1)
        env2.entity_data.joint_vel = torch.tensor([[3.0]])
        env2.entity_data.actuator_force = torch.tensor([[2.0]])

        result = energy(env2)
        assert torch.allclose(result, torch.tensor([6.0])), f"Expected [6.0], got {result}"
