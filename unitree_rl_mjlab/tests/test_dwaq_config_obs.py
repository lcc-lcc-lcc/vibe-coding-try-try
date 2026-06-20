"""测试 DWAQ 环境配置的观测结构。

验证 Actor 盲走 + Critic 特权观测的正确性。
"""

import torch
import pytest


@pytest.fixture(scope="module")
def cfg():
    """所有测试共享同一个配置实例，减少构建开销。"""
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg()


# ======================================================================
# Actor 观测（盲走）
# ======================================================================

class TestActorObservations:
    """Actor 应仅含本体感觉，不接触地形信息。"""

    def test_actor_contains_proprioceptive_terms(self, cfg):
        """Actor 包含全部 7 个本体感觉 term。"""
        actor_terms = cfg.observations["actor"].terms
        required = {
            "base_ang_vel",
            "projected_gravity",
            "command",
            "phase",
            "joint_pos",
            "joint_vel",
            "actions",
        }
        actual = set(actor_terms.keys())
        missing = required - actual
        assert not missing, f"Actor missing terms: {missing}"

    def test_actor_excludes_height_scan(self, cfg):
        """Actor 不能看到地形高度——这是盲走的核心约束。"""
        actor_terms = cfg.observations["actor"].terms
        assert "height_scan" not in actor_terms, (
            "Actor should NOT have height_scan — it must walk blind"
        )

    def test_actor_excludes_base_lin_vel(self, cfg):
        """Actor 不能看到真实线速度——部署时没有这个传感器。"""
        actor_terms = cfg.observations["actor"].terms
        assert "base_lin_vel" not in actor_terms, (
            "Actor should NOT have base_lin_vel — not available at deploy time"
        )

    def test_actor_phase_uses_period_0_8(self, cfg):
        """步态周期应为 0.8s，对齐 Isaac Sim DWAQ。"""
        phase_term = cfg.observations["actor"].terms["phase"]
        assert phase_term.params["period"] == 0.8, (
            f"Expected period=0.8, got {phase_term.params['period']}"
        )


# ======================================================================
# Critic 观测（特权）
# ======================================================================

class TestCriticObservations:
    """Critic 应在 Actor 基础上获得特权地形和运动学信息。"""

    def test_critic_contains_all_actor_terms(self, cfg):
        """Critic 包含 Actor 的全部 term。"""
        actor_terms = set(cfg.observations["actor"].terms.keys())
        critic_terms = set(cfg.observations["critic"].terms.keys())
        missing = actor_terms - critic_terms
        assert not missing, f"Critic missing Actor terms: {missing}"

    def test_critic_has_height_scan(self, cfg):
        """Critic 必须看到地形高度——这是价值估计的核心特权信息。"""
        critic_terms = cfg.observations["critic"].terms
        assert "height_scan" in critic_terms, "Critic must have height_scan"

    def test_critic_has_base_lin_vel(self, cfg):
        """Critic 看到真实速度，用于速度监督。"""
        critic_terms = cfg.observations["critic"].terms
        assert "base_lin_vel" in critic_terms, "Critic must have base_lin_vel"

    def test_critic_has_foot_privileged_terms(self, cfg):
        """Critic 看到足端特权信息（位置/触地状态/力）。"""
        critic_terms = cfg.observations["critic"].terms
        required = {
            "foot_height",
            "foot_air_time",
            "foot_contact",
            "foot_contact_forces",
        }
        missing = required - set(critic_terms.keys())
        assert not missing, f"Critic missing foot terms: {missing}"
