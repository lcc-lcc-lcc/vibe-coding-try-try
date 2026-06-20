"""验证 DWAQ config 域随机化参数与 mjlab 现有保持一致。"""

import pytest


@pytest.fixture(scope="module")
def cfg():
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg()


class TestDomainRandomization:
    def test_foot_friction_range(self, cfg):
        """摩擦力范围 [0.3, 1.6]。"""
        friction_cfg = cfg.events["foot_friction"]
        ranges = friction_cfg.params["ranges"]
        assert ranges == (0.3, 1.6), f"Expected (0.3, 1.6), got {ranges}"

    def test_foot_friction_shared_random(self, cfg):
        """同一只脚的碰撞体共享摩擦值。"""
        friction_cfg = cfg.events["foot_friction"]
        assert friction_cfg.params["shared_random"] is True

    def test_base_com_range(self, cfg):
        """质心偏移 ±0.05m。"""
        com_cfg = cfg.events["base_com"]
        ranges = com_cfg.params["ranges"]
        assert ranges[0] == (-0.05, 0.05)
        assert ranges[1] == (-0.05, 0.05)
        assert ranges[2] == (-0.05, 0.05)

    def test_encoder_bias_range(self, cfg):
        """编码器偏置 ±0.015rad。"""
        bias_cfg = cfg.events["encoder_bias"]
        assert bias_cfg.params["bias_range"] == (-0.015, 0.015)

    def test_push_robot_interval(self, cfg):
        """推搡间隔 5-6s。"""
        push_cfg = cfg.events["push_robot"]
        assert push_cfg.interval_range_s == (5.0, 6.0)

    def test_push_robot_velocity_range(self, cfg):
        """推搡速度范围。"""
        push_cfg = cfg.events["push_robot"]
        vr = push_cfg.params["velocity_range"]
        assert "x" in vr and "y" in vr and "z" in vr
        assert vr["x"] == (-0.5, 0.5)
        assert vr["y"] == (-0.5, 0.5)

    def test_all_events_have_mode(self, cfg):
        """每个 event 都指定了触发模式。"""
        for name, event in cfg.events.items():
            assert event.mode in ("reset", "interval", "startup"), (
                f"Event '{name}' has invalid mode: {event.mode}"
            )


class TestSimParams:
    def test_timestep_is_5ms(self, cfg):
        """仿真步长 0.005s (200Hz)。"""
        assert cfg.sim.mujoco.timestep == 0.005

    def test_decimation_is_4(self, cfg):
        """4 步仿真 = 1 步 env (50Hz)。"""
        assert cfg.decimation == 4

    def test_episode_length_is_20s(self, cfg):
        assert cfg.episode_length_s == 20.0
