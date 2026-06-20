"""Cycle 3: undesired_contacts + joint_deviation_l1_always 的行为测试。"""

import torch
import pytest
from conftest import RewardMockEnv


@pytest.fixture
def env():
    return RewardMockEnv(num_envs=4, num_joints=29)


# ======================================================================
# joint_deviation_l1_always
# ======================================================================

class _MockJointCfg:
    """模拟 SceneEntityCfg 的 joint_ids 部分。"""

    def __init__(self, joint_ids: list[int]):
        self.joint_ids = joint_ids
        self.name = "robot"


class TestJointDeviationL1Always:
    def test_zero_when_at_default(self, env):
        """关节在默认位置时偏差为零。"""
        from src.tasks.velocity.mdp.dwaq_rewards import joint_deviation_l1_always

        env.entity_data.joint_pos = env.entity_data.default_joint_pos.unsqueeze(0).expand(4, -1)

        # 模拟 asset_cfg 选中所有 29 关节
        asset_cfg = _MockJointCfg(list(range(29)))

        result = joint_deviation_l1_always(env, asset_cfg=asset_cfg)
        assert torch.allclose(result, torch.zeros(4))

    def test_positive_when_deviated(self, env):
        """关节偏离默认位置时 L1 > 0。"""
        from src.tasks.velocity.mdp.dwaq_rewards import joint_deviation_l1_always

        env.entity_data.joint_pos = torch.ones(4, 29) * 0.1
        env.entity_data.default_joint_pos = torch.zeros(29)

        asset_cfg = _MockJointCfg(list(range(29)))

        result = joint_deviation_l1_always(env, asset_cfg=asset_cfg)
        # Σ|0.1| for 29 joints = 2.9
        expected = torch.full((4,), 2.9)
        assert torch.allclose(result, expected), f"Expected {expected}, got {result}"

    def test_only_selected_joints(self, env):
        """仅对 asset_cfg 指定的关节子集计算偏差。"""
        from src.tasks.velocity.mdp.dwaq_rewards import joint_deviation_l1_always

        env.entity_data.joint_pos = torch.ones(4, 29) * 0.1
        env.entity_data.default_joint_pos = torch.zeros(29)

        # 仅选中前 3 个关节
        asset_cfg = _MockJointCfg([0, 1, 2])

        result = joint_deviation_l1_always(env, asset_cfg=asset_cfg)
        expected = torch.full((4,), 0.3)  # 3 * 0.1
        assert torch.allclose(result, expected), f"Expected {expected}, got {result}"


# ======================================================================
# undesired_contacts
# ======================================================================

class _MockContactSensorWithForce:
    """模拟 ContactSensor，暴露 force 数据。"""

    def __init__(self, force: torch.Tensor):
        # force: [B, N, 3] 或 [B, N] — body 接触力
        self.data = type("Data", (), {"force": force})()


class TestUndesiredContacts:
    def test_zero_when_no_contact(self, env):
        """无接触时惩罚为零。"""
        from src.tasks.velocity.mdp.dwaq_rewards import undesired_contacts

        force = torch.zeros(4, 5, 3)  # 4 envs, 5 bodies, no force
        env.add_sensor("undesired_contact", _MockContactSensorWithForce(force))

        result = undesired_contacts(env, sensor_name="undesired_contact", threshold=1.0)
        assert torch.allclose(result, torch.zeros(4))

    def test_penalty_when_force_exceeds_threshold(self, env):
        """接触力超过阈值时触发惩罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import undesired_contacts

        force = torch.zeros(4, 3, 3)
        force[0, 0, 0] = 5.0  # env 0 body 0: 超过 threshold
        force[2, 1, 1] = 3.0  # env 2 body 1: 超过 threshold

        env.add_sensor("undesired_contact", _MockContactSensorWithForce(force))

        result = undesired_contacts(env, sensor_name="undesired_contact", threshold=1.0)
        assert result[0] > 0.0, f"Env 0 should be penalized: {result}"
        assert result[1] == 0.0, f"Env 1 should be clean: {result}"
        assert result[2] > 0.0, f"Env 2 should be penalized: {result}"
        assert result[3] == 0.0, f"Env 3 should be clean: {result}"

    def test_force_below_threshold_ignored(self, env):
        """小于阈值的接触力不计。"""
        from src.tasks.velocity.mdp.dwaq_rewards import undesired_contacts

        force = torch.ones(4, 3, 3) * 0.5  # all below threshold
        env.add_sensor("undesired_contact", _MockContactSensorWithForce(force))

        result = undesired_contacts(env, sensor_name="undesired_contact", threshold=1.0)
        assert torch.allclose(result, torch.zeros(4))
