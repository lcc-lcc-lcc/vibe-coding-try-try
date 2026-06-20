"""验证 DWAQ config 中所有 reward terms 正确接入。"""

import pytest


@pytest.fixture(scope="module")
def cfg():
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg()


# Isaac Sim DWAQ 需要的 23 个 reward terms
EXPECTED_REWARDS = {
    # 复用已有（13 个）
    "track_linear_velocity",
    "track_angular_velocity",
    "body_orientation_l2",
    "body_ang_vel",
    "angular_momentum",
    "is_terminated",
    "joint_acc_l2",
    "joint_pos_limits",
    "action_rate_l2",
    "feet_slip",
    "soft_landing",
    # 新建 DWAQ 专属（10 个）
    "alive",
    "idle_penalty",
    "fly",
    "energy",
    "gait_phase_contact",
    "feet_swing_height",
    "feet_stumble",
    "feet_too_near",
    "joint_deviation_hip",
    "joint_deviation_ankle",
    "joint_deviation_arms",
    "joint_deviation_legs",
    "undesired_contacts",
    "self_collisions",
}


class TestRewardWiring:
    def test_has_all_dwaq_rewards(self, cfg):
        """所有 23 个 DWAQ reward terms 在配置中存在。"""
        actual = set(cfg.rewards.keys())
        missing = EXPECTED_REWARDS - actual
        assert not missing, f"Missing reward terms: {missing}"

    def test_key_rewards_have_correct_weights(self, cfg):
        """验证关键 reward 的权重对齐 PRD。"""
        assert cfg.rewards["alive"].weight == 0.15
        assert cfg.rewards["idle_penalty"].weight == -2.0
        assert cfg.rewards["fly"].weight == -1.0
        assert cfg.rewards["energy"].weight == -1e-3
        assert cfg.rewards["track_linear_velocity"].weight == 2.0
        assert cfg.rewards["track_angular_velocity"].weight == 2.0
        assert cfg.rewards["body_orientation_l2"].weight == -2.0
        assert cfg.rewards["is_terminated"].weight == -200.0
        assert cfg.rewards["feet_stumble"].weight == -2.0
        assert cfg.rewards["feet_too_near"].weight == -2.0
        assert cfg.rewards["action_rate_l2"].weight == -0.01
        assert cfg.rewards["joint_pos_limits"].weight == -2.0

    def test_joint_deviation_weights(self, cfg):
        """四组关节偏差权重各异。"""
        assert cfg.rewards["joint_deviation_hip"].weight == -0.3
        assert cfg.rewards["joint_deviation_ankle"].weight == -0.2
        assert cfg.rewards["joint_deviation_arms"].weight == -0.2
        assert cfg.rewards["joint_deviation_legs"].weight == -0.02

    def test_reward_count_at_least_expected(self, cfg):
        """Reward 数量 ≥ 25。"""
        assert len(cfg.rewards) >= 25, f"Expected ≥ 25 rewards, got {len(cfg.rewards)}"
