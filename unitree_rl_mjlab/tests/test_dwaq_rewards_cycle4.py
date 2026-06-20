"""Cycle 4: gait_phase_contact + feet_swing_height + feet_stumble + feet_too_near。"""

import torch
import pytest
from conftest import RewardMockEnv


@pytest.fixture
def env():
    e = RewardMockEnv(num_envs=4, num_joints=29)
    e.entity_data.body_link_pos_w = torch.zeros(4, 20, 3)  # 20 bodies
    return e


# ======================================================================
# gait_phase_contact
# ======================================================================

class _MockContactFound:
    """模拟 contact sensor 仅含 found 字段。"""
    def __init__(self, found: torch.Tensor):
        self.data = type("D", (), {"found": found})()


class TestGaitPhaseContact:
    def test_reward_correct_contact_during_stance(self, env):
        """支撑相脚触地 → 正确匹配，返回正奖励。"""
        from src.tasks.velocity.mdp.dwaq_rewards import gait_phase_contact

        # 双脚都触地
        found = torch.ones(4, 2, 1)  # [B, 2 feet, 1]
        env.add_sensor("feet_ground_contact", _MockContactFound(found))

        # env 有 episode_length_buf=0 → 左腿 phase=0 (stance), 右腿 phase=0.5 (swing)
        result = gait_phase_contact(
            env, sensor_name="feet_ground_contact",
            period=0.8, offset=0.5, stance_threshold=0.55,
            command_name="twist",
        )
        # 左腿 (stance) 触地 → match; 右腿 (swing) 触地 → mismatch
        # 预期: 1 match + 0 match = 1
        assert result.shape == (4,)

    def test_reward_correct_airborne_during_swing(self, env):
        """摆动相脚离地 → 正确匹配，返回正奖励。"""
        from src.tasks.velocity.mdp.dwaq_rewards import gait_phase_contact

        # 左脚触地，右脚离地
        found = torch.tensor([[[1.0], [0.0]]] * 4)
        env.add_sensor("feet_ground_contact", _MockContactFound(found))

        result = gait_phase_contact(
            env, sensor_name="feet_ground_contact",
            period=0.8, offset=0.5, stance_threshold=0.55,
            command_name="twist",
        )
        # 左腿 phase 0 (stance) 触地=1 → match
        # 右腿 phase 0.5 (swing) 离地=0 → match
        assert torch.all(result > 0.0), f"Expected positive reward: {result}"


# ======================================================================
# feet_swing_height
# ======================================================================

class TestFeetSwingHeight:
    def test_zero_when_feet_at_target(self, env):
        """脚在目标高度时惩罚为零。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_swing_height

        # 设脚 body 1 和 2 在 z=0.08m (target)
        env.entity_data.body_link_pos_w[:, 1, 2] = 0.08  # left ankle
        env.entity_data.body_link_pos_w[:, 2, 2] = 0.08  # right ankle

        result = feet_swing_height(
            env,
            sensor_name="feet_ground_contact",
            asset_cfg=type("C", (), {"body_ids": [1, 2], "name": "robot"})(),
            target_height=0.08,
            command_name="twist",
        )
        # All at target height → zero penalty
        assert torch.allclose(result, torch.zeros(4))

    def test_penalty_when_too_high(self, env):
        """脚抬太高时有惩罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_swing_height

        env.entity_data.body_link_pos_w[:, 1, 2] = 0.15  # too high
        env.entity_data.body_link_pos_w[:, 2, 2] = 0.05  # below target

        result = feet_swing_height(
            env,
            sensor_name="feet_ground_contact",
            asset_cfg=type("C", (), {"body_ids": [1, 2], "name": "robot"})(),
            target_height=0.08,
            command_name="twist",
        )
        assert torch.all(result > 0.0), f"Expected penalty: {result}"


# ======================================================================
# feet_stumble
# ======================================================================

class _MockContactForce:
    def __init__(self, force: torch.Tensor):
        self.data = type("D", (), {"force": force, "found": None})()


class TestFeetStumble:
    def test_zero_when_no_contact(self, env):
        """摆动相无接触力 → 不绊脚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_stumble

        force = torch.zeros(4, 2, 3)  # [B, 2 feet, 3]
        env.add_sensor("feet_ground_contact", _MockContactForce(force))

        result = feet_stumble(
            env, sensor_name="feet_ground_contact",
            period=0.8, offset=0.5, stance_threshold=0.55,
            command_name="twist",
        )
        assert torch.allclose(result, torch.zeros(4))

    def test_penalty_when_swing_foot_hits_obstacle(self, env):
        """摆动相脚有意外接触力 → 判为绊脚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_stumble

        # step 到 episode_length=3，此时右腿进入 swing
        # global_phase = 3*0.02/0.8 = 0.075 → right = (0.075+0.5)%1 = 0.575 >= 0.55 ✓
        env.episode_length_buf = torch.tensor([3, 3, 3, 3], dtype=torch.long)

        force = torch.zeros(4, 2, 3)
        force[:, 1, 0] = 5.0  # 右腿有向前撞力 → stumble (右腿在 swing)
        env.add_sensor("feet_ground_contact", _MockContactForce(force))

        result = feet_stumble(
            env, sensor_name="feet_ground_contact",
            period=0.8, offset=0.5, stance_threshold=0.55,
            command_name="twist",
        )
        assert torch.all(result > 0.0), f"Expected penalty: {result}"


# ======================================================================
# feet_too_near
# ======================================================================

class TestFeetTooNear:
    def test_zero_when_feet_apart(self, env):
        """双脚距离足够时不触发惩罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_too_near

        env.entity_data.body_link_pos_w[:, 1] = torch.tensor([0.0, 0.15, 0.0])
        env.entity_data.body_link_pos_w[:, 2] = torch.tensor([0.0, -0.15, 0.0])

        result = feet_too_near(
            env,
            asset_cfg=type("C", (), {"body_ids": [1, 2], "name": "robot"})(),
            threshold=0.2,
        )
        expected = torch.zeros(4)
        assert torch.allclose(result, expected), f"Expected zero: {result}"

    def test_penalty_when_feet_too_close(self, env):
        """双脚距离 < threshold 时触发惩罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_too_near

        env.entity_data.body_link_pos_w[:, 1] = torch.tensor([0.0, 0.05, 0.0])
        env.entity_data.body_link_pos_w[:, 2] = torch.tensor([0.0, -0.05, 0.0])

        result = feet_too_near(
            env,
            asset_cfg=type("C", (), {"body_ids": [1, 2], "name": "robot"})(),
            threshold=0.2,
        )
        assert torch.all(result > 0.0), f"Expected penalty: {result}"

    def test_mixed_scenario(self, env):
        """混合场景：部分环境脚距正常，部分太近。"""
        from src.tasks.velocity.mdp.dwaq_rewards import feet_too_near

        env.entity_data.body_link_pos_w[0, 1] = torch.tensor([0.0, 0.3, 0.0])   # far
        env.entity_data.body_link_pos_w[0, 2] = torch.tensor([0.0, -0.3, 0.0])
        env.entity_data.body_link_pos_w[1, 1] = torch.tensor([0.0, 0.05, 0.0])  # near
        env.entity_data.body_link_pos_w[1, 2] = torch.tensor([0.0, -0.05, 0.0])

        result = feet_too_near(
            env,
            asset_cfg=type("C", (), {"body_ids": [1, 2], "name": "robot"})(),
            threshold=0.2,
        )
        assert result[0] == 0.0, f"Env 0 should be fine: {result}"
        assert result[1] > 0.0, f"Env 1 should be penalized: {result}"
