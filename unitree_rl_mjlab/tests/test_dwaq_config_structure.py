"""测试 DWAQ 环境配置的结构完整性。"""

import pytest


@pytest.fixture(scope="module")
def cfg():
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg()


@pytest.fixture(scope="module")
def cfg_play():
    from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
    return unitree_g1_dwaq_env_cfg(play=True)


class TestTopLevelFields:
    """验证配置顶层字段齐全，无 None 值。"""

    REQUIRED_FIELDS = [
        "scene",
        "observations",
        "actions",
        "commands",
        "events",
        "rewards",
        "terminations",
        "curriculum",
    ]

    def test_all_required_fields_present(self, cfg):
        for field in self.REQUIRED_FIELDS:
            assert hasattr(cfg, field), f"Missing top-level field: {field}"
            assert getattr(cfg, field) is not None, f"Field {field} is None"


class TestTerrainAndSensors:
    """验证地形和传感器配置。"""

    def test_terrain_is_generator(self, cfg):
        """使用程序生成地形（非 plane），带课程。"""
        assert cfg.scene.terrain is not None
        assert cfg.scene.terrain.terrain_type == "generator"
        assert cfg.scene.terrain.terrain_generator is not None

    def test_terrain_scan_sensor_bound_to_pelvis(self, cfg):
        """地形扫描传感器绑定在 pelvis 上。"""
        scan = None
        for s in cfg.scene.sensors:
            if s.name == "terrain_scan":
                scan = s
                break
        assert scan is not None, "terrain_scan sensor missing"
        assert scan.frame.name == "pelvis", (
            f"Expected frame=pelvis, got {scan.frame.name}"
        )

    def test_contact_sensors_present(self, cfg):
        """验证 feet_ground_contact 和 self_collision 传感器存在。"""
        names = {s.name for s in cfg.scene.sensors}
        assert "feet_ground_contact" in names
        assert "self_collision" in names


class TestG1Robot:
    """验证 G1 机器人相关配置。"""

    def test_robot_entity_present(self, cfg):
        assert "robot" in cfg.scene.entities

    def test_action_scale_matches_g1(self, cfg):
        from src.assets.robots import G1_ACTION_SCALE
        action = cfg.actions["joint_pos"]
        assert action.scale == G1_ACTION_SCALE


class TestPlayMode:
    """验证 play 模式的覆盖。"""

    def test_play_episode_length_infinite(self, cfg_play):
        assert cfg_play.episode_length_s == int(1e9)

    def test_play_disables_observation_corruption(self, cfg_play):
        assert cfg_play.observations["actor"].enable_corruption is False

    def test_play_removes_push_robot(self, cfg_play):
        assert "push_robot" not in cfg_play.events
