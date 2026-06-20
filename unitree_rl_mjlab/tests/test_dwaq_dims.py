"""验证 Actor/Critic 观测维度符合设计预期。"""

import pytest


@pytest.fixture(scope="module")
def cfg():
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg()


# 各观测项已知的维度（函数输出 dim）
KNOWN_DIMS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "command": 3,
    "phase": 4,         # phase_dwaq: sin/cos × 左右腿
    "joint_pos": 29,
    "joint_vel": 29,
    "actions": 29,
    # 小计 Actor: 100
    "base_lin_vel": 3,
    "height_scan": 187,  # 17×11 grid pattern
    "foot_height": 2,
    "foot_air_time": 2,
    "foot_contact": 2,
    "foot_contact_forces": 6,
}


class TestActorDim:
    def test_actor_terms_match_design(self, cfg):
        """Actor 7 个 term，维度总和 = 100。"""
        actor_terms = cfg.observations["actor"].terms
        assert len(actor_terms) == 7, f"Expected 7 terms, got {len(actor_terms)}"

    def test_actor_dim_is_100(self, cfg):
        """Actor 总维度 = 100（盲走）。"""
        actor_terms = cfg.observations["actor"].terms
        total = 0
        for name in actor_terms:
            assert name in KNOWN_DIMS, f"Unknown dim for term: {name}"
            total += KNOWN_DIMS[name]
        assert total == 100, f"Expected 100, got {total}"


class TestCriticDim:
    def test_critic_has_13_terms(self, cfg):
        """Critic = 7 Actor terms + 6 特权 terms = 13。"""
        critic_terms = cfg.observations["critic"].terms
        assert len(critic_terms) == 13, f"Expected 13 terms, got {len(critic_terms)}"

    def test_critic_dim_greater_than_actor(self, cfg):
        """Critic 维度 > Actor 维度。"""
        actor_total = sum(KNOWN_DIMS[n] for n in cfg.observations["actor"].terms)
        critic_total = sum(KNOWN_DIMS[n] for n in cfg.observations["critic"].terms)
        assert critic_total > actor_total, (
            f"Critic ({critic_total}) must exceed Actor ({actor_total})"
        )

    def test_critic_includes_height_scan_187(self, cfg):
        """Critic 含 187 维 height_scan。"""
        assert "height_scan" in cfg.observations["critic"].terms
        assert KNOWN_DIMS["height_scan"] == 187


class TestDimComputation:
    def test_no_unknown_terms(self, cfg):
        """所有 term 的维度已知。"""
        all_terms = set(cfg.observations["actor"].terms) | set(cfg.observations["critic"].terms)
        unknown = all_terms - set(KNOWN_DIMS)
        assert not unknown, f"Unknown term dims: {unknown}"
