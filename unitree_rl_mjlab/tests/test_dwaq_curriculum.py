"""验证 DWAQ config 中 curriculum 配置正确。"""

import pytest


@pytest.fixture(scope="module")
def cfg():
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg()


class TestTerrainCurriculum:
    def test_terrain_levels_exists(self, cfg):
        """terrain_levels 课程存在。"""
        assert "terrain_levels" in cfg.curriculum

    def test_terrain_levels_uses_twist_command(self, cfg):
        """terrain_levels 使用 twist 指令判断前进距离。"""
        term = cfg.curriculum["terrain_levels"]
        assert term.params["command_name"] == "twist"


class TestCommandCurriculum:
    def test_command_vel_exists(self, cfg):
        """command_vel 课程存在。"""
        assert "command_vel" in cfg.curriculum

    def test_command_vel_has_two_stages(self, cfg):
        """速度课程有两个阶段：限速期 → 全速期。"""
        term = cfg.curriculum["command_vel"]
        stages = term.params["velocity_stages"]
        assert len(stages) == 2, f"Expected 2 stages, got {len(stages)}"

    def test_stage_0_limits_velocity(self, cfg):
        """第一阶段（step 0）限速。"""
        stages = cfg.curriculum["command_vel"].params["velocity_stages"]
        s0 = stages[0]
        assert s0["step"] == 0
        assert s0["lin_vel_x"] == (-0.5, 1.0)
        assert s0["lin_vel_y"] == (-0.5, 0.5)
        assert s0["ang_vel_z"] == (-1.0, 1.0)

    def test_stage_1_full_velocity(self, cfg):
        """第二阶段（step 120000）放开到全速。"""
        stages = cfg.curriculum["command_vel"].params["velocity_stages"]
        s1 = stages[1]
        assert s1["step"] == 5000 * 24  # 120000
        assert s1["lin_vel_x"] == (-1.0, 2.0)
        assert s1["lin_vel_y"] == (-1.0, 1.0)


class TestPlayModeCurriculum:
    def test_play_mode_has_no_curriculum(self):
        """Play 模式不应有任何课程。"""
        from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
        cfg_play = unitree_g1_dwaq_env_cfg(play=True)
        assert cfg_play.curriculum == {}
