# 版权所有 (c) 2022-2026，Isaac Lab 项目开发者 (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md)。
# 保留所有权利。
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse

from isaaclab.app import AppLauncher

# 添加 argparse 参数
parser = argparse.ArgumentParser(
    description="此脚本演示如何向 Isaac Lab 环境中添加自定义机器人。"
)
parser.add_argument("--num_envs", type=int, default=1, help="要生成的环境数量。")
# 追加 AppLauncher 命令行参数
AppLauncher.add_app_launcher_args(parser)
# 解析参数
args_cli = parser.parse_args()

# 启动 Omniverse 应用
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

# 这是 Isaac Lab 中机器人的最小配置。只有两个必需参数：spawn和actuators。
LCC_ROBOT_CONFIG = ArticulationCfg(
    articulation_root_prim_path="/pelvis",
    # 这是 Isaac Lab 中机器人的最小配置。只有两个必需参数：spawn和actuators。
    # 隐式执行器必须同时指定刚度和阻尼，但值为None将使用 USD 资产中定义的默认值。
    # spawn=sim_utils.UsdFileCfg(usd_path="/home/lcc/IsaacLab/unitree_rl_lab/unitree_model/Go2/usd/go2.usd"),
    

    spawn=sim_utils.UsdFileCfg(
        # usd_path="/home/user/IsaacLab_project/TienKung-Lab/legged_lab/assets/x200/rk100/rk100_23dof_rev_1_0.usd",
        # usd_path="/home/user/IsaacLab_project/G1DWAQ_Lab/x200/rk100/rk100_23dof_rev_1_0_xml.usd",
        usd_path="/home/lcc/IsaacLab/G1DWAQ_Lab/TienKung-Lab/legged_lab/assets/unitree/g1/g1.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # enabled_self_collisions=False,  # 如果想开自碰撞，改成 True
            enabled_self_collisions=True,  # 如果想开自碰撞，改成 True
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 2),

        joint_pos={
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_elbow_joint": 0.87,
            "left_shoulder_roll_joint": 0.18,
            "left_shoulder_pitch_joint": 0.35,
            "right_shoulder_roll_joint": -0.18,
            "right_shoulder_pitch_joint": 0.35,
        },

        # joint_pos={
        #     ".*": 0.1,
        # },
        joint_vel={".*": 0.0},
    ),

    # 隐式执行器必须同时指定刚度和阻尼，但值为None将使用 USD 资产中定义的默认值。
    # actuators={"wheel_acts2323": ImplicitActuatorCfg(joint_names_expr=[".*"], damping=None, stiffness=None)},

    actuators={
        "base_legs": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=250.0,
            damping=2.0,
        )
    }
)

class NewRobotsSceneCfg(InteractiveSceneCfg):
    """设计场景。"""

    # 地面平面
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # 灯光
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # 机器人
    LccRobot = LCC_ROBOT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/LccRobot")

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0

    lcc_robot = scene["LccRobot"]

    """打印 articulation 的关节和刚体信息。"""
    print(f"\n==========  lcc_robot 信息 ==========")
    print(f"关节数量: {lcc_robot.num_joints}")
    for index, joint_name in enumerate(lcc_robot.joint_names):
        print(f"joint[{index:02d}]: {joint_name}")

    print(f"\n刚体数量: {lcc_robot.num_bodies}")
    for index, body_name in enumerate(lcc_robot.body_names):
        print(f"body[{index:02d}]: {body_name}")

    print("\n关节限位:")
    joint_pos_limits = lcc_robot.data.joint_pos_limits[0].cpu()
    joint_vel_limits = lcc_robot.data.joint_vel_limits[0].cpu()
    joint_effort_limits = lcc_robot.data.joint_effort_limits[0].cpu()
    for index, joint_name in enumerate(lcc_robot.joint_names):
        pos_lower = joint_pos_limits[index, 0].item()
        pos_upper = joint_pos_limits[index, 1].item()
        vel_limit = joint_vel_limits[index].item()
        effort_limit = joint_effort_limits[index].item()
        print(
            f"limit[{index:02d}] {joint_name}: "
            f"pos=[{pos_lower:.3f}, {pos_upper:.3f}], "
            f"vel=±{vel_limit:.3f}, effort=±{effort_limit:.3f}"
        )

    for actuator_name, actuator in lcc_robot.actuators.items():
        print(f"\n执行器: {actuator_name}")
        for i, joint_name in enumerate(actuator.joint_names):
            print(
                f"{joint_name}: "
                f"stiffness={actuator.stiffness[0, i].item():.3f}, "
                f"damping={actuator.damping[0, i].item():.3f}"
            )

    print("================================\n")



    # 把 init_state.joint_pos 真正写入仿真，并把 PD 目标也设成这个姿态
    default_joint_pos = lcc_robot.data.default_joint_pos.clone()
    default_joint_vel = lcc_robot.data.default_joint_vel.clone()

    lcc_robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    lcc_robot.set_joint_position_target(default_joint_pos)

    scene.write_data_to_sim()
    sim.forward()

    while simulation_app.is_running():

        root_lcc_robot_state = lcc_robot.data.default_root_state.clone()
        root_lcc_robot_state[:, :3] += scene.env_origins
        lcc_robot.write_root_pose_to_sim(root_lcc_robot_state[:, :7])
        lcc_robot.write_root_velocity_to_sim(root_lcc_robot_state[:, 7:])

        lcc_robot.set_joint_position_target(default_joint_pos)

        # # Go2 的 12 个关节位置目标，顺序必须和上面打印的 joint_names 一致。
        # # 使用正弦波让关节目标在 [-1.57, 1.57] 范围内往复变化，同时不超过关节自身限位。
        # wave = float(np.sin(2 * np.pi * 0.25 * sim_time))
        # action_list = []
        # for joint_index in range(lcc_robot.num_joints):
        #     lower = max(joint_pos_limits[joint_index, 0].item(), -1.57)
        #     upper = min(joint_pos_limits[joint_index, 1].item(), 1.57)
        #     # 这句是在把 wave 的值映射到关节允许范围 [lower, upper] 里。
        #     # target = center + amplitude * wave
        #     # 举个例子，如果某个关节允许范围是：lower = -1.57，upper = 1.57
        #     # target = 0 + 1.57 * wave
        #     action_list.append(0.5 * (lower + upper) + 0.5 * (upper - lower) * wave)

        # action = torch.tensor([action_list])
        # lcc_robot.set_joint_position_target(action)

        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        count += 1
        scene.update(sim_dt)

def main():
    """主函数。"""
    # 初始化仿真上下文
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([3.5, 0.0, 3.2], [0.0, 0.0, 0.5])
    # 设计场景
    scene_cfg = NewRobotsSceneCfg(args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    # 启动仿真器
    sim.reset()
    # 现在准备完成！
    print("[信息]: 设置完成...")
    # 运行仿真器
    run_simulator(sim, scene)

if __name__ == "__main__":
    main()
    simulation_app.close()
