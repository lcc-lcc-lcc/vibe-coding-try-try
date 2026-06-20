"""Unitree G1 DWAQ 盲走环境配置。

完全自包含，不依赖 ``make_velocity_env_cfg()``。
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from src.assets.robots import (
    G1_ACTION_SCALE,
    get_g1_robot_cfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import dwaq_rewards as dwaq
from src.tasks.velocity.mdp.dwaq_observations import phase_dwaq


def unitree_g1_dwaq_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """创建 Unitree G1 DWAQ 盲走环境配置。

    Actor 仅接收本体感觉（100 维），Critic 接收特权观测（含高度扫描）。
    """

    # ------------------------------------------------------------------
    # 传感器
    # ------------------------------------------------------------------

    terrain_scan = RayCastSensorCfg(
        name="terrain_scan",
        frame=ObjRef(type="body", name="pelvis", entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
        max_distance=5.0,
        exclude_parent_body=True,
        debug_vis=True,
        viz=RayCastSensorCfg.VizCfg(show_normals=True),
    )

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    # Actor —— 盲走，无 height_scan / base_lin_vel
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
        "phase": ObservationTermCfg(
            func=phase_dwaq,
            params={"period": 0.8, "offset": 0.5, "command_name": "twist"},
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    # Critic —— Actor 全部 + 特权信息
    critic_terms = {
        **actor_terms,
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        ),
        "height_scan": ObservationTermCfg(
            func=envs_mdp.height_scan,
            params={"sensor_name": "terrain_scan"},
            scale=1 / terrain_scan.max_distance,
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height,
            params={"asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))},
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces,
            params={"sensor_name": "feet_ground_contact"},
        ),
    }

    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=True,
            history_length=1,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
        ),
    }

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------

    actions: dict[str, ActionTermCfg] = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=G1_ACTION_SCALE,
            use_default_offset=True,
        )
    }

    # ------------------------------------------------------------------
    # 指令
    # ------------------------------------------------------------------

    commands: dict[str, CommandTermCfg] = {
        "twist": UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(3.0, 8.0),
            rel_standing_envs=0.05,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 2.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-1.0, 1.0),
                heading=(-math.pi, math.pi),
            ),
        )
    }

    # ------------------------------------------------------------------
    # 事件（域随机化，保持 mjlab 现有范围）
    # ------------------------------------------------------------------

    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (0.0, 0.0),
                    "yaw": (-3.14, 3.14),
                },
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.0, 0.0),
                "velocity_range": (-0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "push_robot": EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 6.0),
            params={
                "velocity_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (-0.4, 0.4),
                    "roll": (-0.52, 0.52),
                    "pitch": (-0.52, 0.52),
                    "yaw": (-0.78, 0.78),
                },
            },
        ),
        "foot_friction": EventTermCfg(
            mode="startup",
            func=envs_mdp.dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=()),
                "operation": "abs",
                "ranges": (0.3, 1.6),
                "shared_random": True,
            },
        ),
        "encoder_bias": EventTermCfg(
            mode="startup",
            func=envs_mdp.dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.015, 0.015),
            },
        ),
        "base_com": EventTermCfg(
            mode="startup",
            func=envs_mdp.dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=()),
                "operation": "add",
                "ranges": {
                    0: (-0.05, 0.05),
                    1: (-0.05, 0.05),
                    2: (-0.05, 0.05),
                },
            },
        ),
    }

    # ------------------------------------------------------------------
    # 终止条件
    # ------------------------------------------------------------------

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"limit_angle": math.radians(70.0)},
        ),
    }

    # ------------------------------------------------------------------
    # 组装
    # ------------------------------------------------------------------

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(
                terrain_type="generator",
                terrain_generator=replace(ROUGH_TERRAINS_CFG),
                max_init_terrain_level=5,
            ),
            sensors=(terrain_scan,),
            num_envs=1,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards={
            # ――― 速度跟踪 ―――
            "track_linear_velocity": RewardTermCfg(
                func=mdp.track_linear_velocity,
                weight=2.0,
                params={"command_name": "twist", "std": 0.5},
            ),
            "track_angular_velocity": RewardTermCfg(
                func=mdp.track_angular_velocity,
                weight=2.0,
                params={"command_name": "twist", "std": 0.5},
            ),
            # ――― 机身姿态 ―――
            "body_orientation_l2": RewardTermCfg(
                func=mdp.body_orientation_l2,
                weight=-2.0,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",))},
            ),
            "body_ang_vel": RewardTermCfg(
                func=mdp.body_angular_velocity_penalty,
                weight=-0.05,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",))},
            ),
            "angular_momentum": RewardTermCfg(
                func=mdp.angular_momentum_penalty,
                weight=-0.025,
                params={"sensor_name": "robot/root_angmom"},
            ),
            # ――― 惩罚项 ―――
            "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
            "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
            "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-2.0),
            "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
            # ――― 足端行为 ―――
            "feet_slip": RewardTermCfg(
                func=mdp.feet_slip,
                weight=-0.25,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.1,
                    "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
                },
            ),
            "soft_landing": RewardTermCfg(
                func=mdp.soft_landing,
                weight=-1e-3,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.1,
                },
            ),
            # ――― DWAQ 存活 + 反偷懒 ―――
            "alive": RewardTermCfg(func=dwaq.alive, weight=0.15, params={}),
            "idle_penalty": RewardTermCfg(
                func=dwaq.idle_when_commanded,
                weight=-2.0,
                params={"cmd_threshold": 0.2, "vel_threshold": 0.1},
            ),
            # ――― DWAQ 防作弊 ―――
            "fly": RewardTermCfg(
                func=dwaq.fly,
                weight=-1.0,
                params={"sensor_name": "feet_ground_contact", "threshold": 1.0},
            ),
            "energy": RewardTermCfg(func=dwaq.energy, weight=-1e-3, params={}),
            # ――― DWAQ 步态质量 ―――
            "gait_phase_contact": RewardTermCfg(
                func=dwaq.gait_phase_contact,
                weight=0.2,
                params={
                    "sensor_name": "feet_ground_contact",
                    "period": 0.8,
                    "offset": 0.5,
                    "stance_threshold": 0.55,
                },
            ),
            "feet_swing_height": RewardTermCfg(
                func=dwaq.feet_swing_height,
                weight=-0.2,
                params={
                    "sensor_name": "feet_ground_contact",
                    "asset_cfg": SceneEntityCfg("robot", body_names=()),
                    "target_height": 0.08,
                },
            ),
            "feet_stumble": RewardTermCfg(
                func=dwaq.feet_stumble,
                weight=-2.0,
                params={
                    "sensor_name": "feet_ground_contact",
                    "period": 0.8,
                    "offset": 0.5,
                    "stance_threshold": 0.55,
                },
            ),
            "feet_too_near": RewardTermCfg(
                func=dwaq.feet_too_near,
                weight=-2.0,
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=()),
                    "threshold": 0.2,
                },
            ),
            # ――― DWAQ 关节姿态（四组，权重各异） ―――
            "joint_deviation_hip": RewardTermCfg(
                func=dwaq.joint_deviation_l1_always,
                weight=-0.3,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_yaw.*|.*_hip_roll.*")},
            ),
            "joint_deviation_ankle": RewardTermCfg(
                func=dwaq.joint_deviation_l1_always,
                weight=-0.2,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_ankle.*")},
            ),
            "joint_deviation_arms": RewardTermCfg(
                func=dwaq.joint_deviation_l1_always,
                weight=-0.2,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*waist.*|.*_shoulder_roll.*|.*_shoulder_yaw.*|.*_shoulder_pitch.*|.*_elbow.*|.*_wrist.*")},
            ),
            "joint_deviation_legs": RewardTermCfg(
                func=dwaq.joint_deviation_l1_always,
                weight=-0.02,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_pitch.*|.*_knee.*")},
            ),
            # ――― DWAQ 接触质量 ―――
            "undesired_contacts": RewardTermCfg(
                func=dwaq.undesired_contacts,
                weight=-1.0,
                params={"sensor_name": "feet_ground_contact", "threshold": 1.0},
            ),
            "self_collisions": RewardTermCfg(
                func=mdp.self_collision_cost,
                weight=-1.0,
                params={"sensor_name": "self_collision", "force_threshold": 10.0},
            ),
        },
        terminations=terminations,
        curriculum={
            "terrain_levels": CurriculumTermCfg(
                func=mdp.terrain_levels_vel,
                params={"command_name": "twist"},
            ),
            "command_vel": CurriculumTermCfg(
                func=mdp.commands_vel,
                params={
                    "command_name": "twist",
                    "velocity_stages": [
                        {"step": 0, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
                        {"step": 5000 * 24, "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0)},
                    ],
                },
            ),
        },
        metrics={},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="torso_link",
            distance=3.0,
            elevation=-5.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=48,
            njmax=1500,
            contact_sensor_maxmatch=500,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=10,
                ls_iterations=20,
                ccd_iterations=2000,
            ),
        ),
        decimation=4,
        episode_length_s=20.0,
    )

    # ------------------------------------------------------------------
    # 后处理（G1 专属覆盖）
    # ------------------------------------------------------------------

    cfg.scene.entities = {"robot": get_g1_robot_cfg()}

    # terrain_scan 绑定 pelvis
    for sensor in cfg.scene.sensors or ():
        if sensor.name == "terrain_scan":
            assert isinstance(sensor, RayCastSensorCfg)
            sensor.frame.name = "pelvis"

    # 脚地接触传感器
    geom_names = tuple(
        f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
    )
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        feet_ground_cfg,
        self_collision_cfg,
    )

    # 域随机化参数补齐（geom_names / body_names 只在机器人已设置后才知道）
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

    # 地形课程
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = True

    # 动作缩放
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = G1_ACTION_SCALE

    # 补齐 reward 里需要 ankle body 名字的占位符
    ankle_bodies = ("left_ankle_roll_link", "right_ankle_roll_link")
    cfg.rewards["feet_swing_height"].params["asset_cfg"].body_names = ankle_bodies
    cfg.rewards["feet_too_near"].params["asset_cfg"].body_names = ankle_bodies

    # 可视化
    cfg.viewer.body_name = "torso_link"
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.viz.z_offset = 1.15

    # Play 模式覆盖
    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
        cfg.events["randomize_terrain"] = EventTermCfg(
            func=envs_mdp.randomize_terrain,
            mode="reset",
            params={},
        )
        if cfg.scene.terrain is not None:
            if cfg.scene.terrain.terrain_generator is not None:
                cfg.scene.terrain.terrain_generator.curriculum = False
                cfg.scene.terrain.terrain_generator.num_cols = 5
                cfg.scene.terrain.terrain_generator.num_rows = 5
                cfg.scene.terrain.terrain_generator.border_width = 10.0
        twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

    return cfg


def unitree_g1_dwaq_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """创建 Unitree G1 DWAQ 平地速度任务配置（调试用）。"""
    cfg = unitree_g1_dwaq_env_cfg(play=play)

    # 平地接触简单，降低上限
    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = None

    # 切换为无限平面
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # 移除地形扫描传感器及 Critic 观测（Actor 已盲走无 height_scan）
    cfg.scene.sensors = tuple(
        s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
    )
    cfg.observations["critic"].terms.pop("height_scan", None)

    # 平地不需要地形课程
    cfg.curriculum.pop("terrain_levels", None)

    if play:
        twist_cmd = cfg.commands["twist"]
        assert isinstance(twist_cmd, UniformVelocityCommandCfg)
        twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

    return cfg
