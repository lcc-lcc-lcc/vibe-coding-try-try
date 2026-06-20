"""Cycle 1: alive + idle_when_commanded 的行为测试。"""

import torch
import pytest
from conftest import RewardMockEnv


@pytest.fixture
def env():
    return RewardMockEnv(num_envs=4, num_joints=29)


# ======================================================================
# alive
# ======================================================================

class TestAlive:
    def test_returns_ones(self, env):
        """存活奖励对所有环境返回 1.0。"""
        from src.tasks.velocity.mdp.dwaq_rewards import alive

        result = alive(env)
        assert result.shape == (4,)
        assert torch.allclose(result, torch.ones(4)), f"Expected ones, got {result}"

    def test_scales_with_num_envs(self):
        """输出维度跟随环境数。"""
        from src.tasks.velocity.mdp.dwaq_rewards import alive

        env2 = RewardMockEnv(num_envs=8)
        result = alive(env2)
        assert result.shape == (8,)


# ======================================================================
# idle_when_commanded
# ======================================================================

class TestIdleWhenCommanded:
    def test_penalty_when_commanded_but_stationary(self, env):
        """命令速度 > threshold 但实际速度 < threshold → 惩罚位 = 1。"""
        from src.tasks.velocity.mdp.dwaq_rewards import idle_when_commanded

        # 命令要求移动 (norm > 0.2)
        env.command = torch.tensor([[0.3, 0.0, 0.0]] * 4)
        # 但实际静止 (norm < 0.1)
        env.entity_data.root_link_lin_vel_b = torch.tensor([[0.0, 0.0, 0.0]] * 4)

        result = idle_when_commanded(env, cmd_threshold=0.2, vel_threshold=0.1)
        assert torch.allclose(result, torch.ones(4)), (
            f"Should be penalized: {result}"
        )

    def test_no_penalty_when_moving(self, env):
        """命令要求移动，机器人也确实在动 → 不触发惩罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import idle_when_commanded

        env.command = torch.tensor([[0.5, 0.0, 0.0]] * 4)
        env.entity_data.root_link_lin_vel_b = torch.tensor([[0.5, 0.0, 0.0]] * 4)

        result = idle_when_commanded(env, cmd_threshold=0.2, vel_threshold=0.1)
        assert torch.allclose(result, torch.zeros(4)), (
            f"Should NOT be penalized: {result}"
        )

    def test_no_penalty_when_standing_command(self, env):
        """命令本身就要求站立 (norm < threshold)，不罚偷懒。"""
        from src.tasks.velocity.mdp.dwaq_rewards import idle_when_commanded

        env.command = torch.tensor([[0.0, 0.0, 0.0]] * 4)
        env.entity_data.root_link_lin_vel_b = torch.tensor([[0.0, 0.0, 0.0]] * 4)

        result = idle_when_commanded(env, cmd_threshold=0.2, vel_threshold=0.1)
        assert torch.allclose(result, torch.zeros(4)), (
            f"Standing should not trigger: {result}"
        )

    def test_mixed_envs(self, env):
        """混合场景：部分环境该罚，部分不罚。"""
        from src.tasks.velocity.mdp.dwaq_rewards import idle_when_commanded

        env.command = torch.tensor([
            [0.5, 0.0, 0.0],   # env 0: 命令走 → ...
            [0.5, 0.0, 0.0],   # env 1: 命令走 → ...
            [0.0, 0.0, 0.0],   # env 2: 命令停
            [0.5, 0.0, 0.0],   # env 3: 命令走 → ...
        ])
        env.entity_data.root_link_lin_vel_b = torch.tensor([
            [0.5, 0.0, 0.0],   # env 0: 在走 → 不罚
            [0.0, 0.0, 0.0],   # env 1: 偷懒 → 罚
            [0.0, 0.0, 0.0],   # env 2: 命令停 → 不罚
            [0.05, 0.0, 0.0],  # env 3: 够慢 → 罚
        ])

        result = idle_when_commanded(env, cmd_threshold=0.2, vel_threshold=0.1)
        expected = torch.tensor([0.0, 1.0, 0.0, 1.0])
        assert torch.allclose(result, expected), f"Expected {expected}, got {result}"
