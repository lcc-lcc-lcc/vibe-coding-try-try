# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

"""
G1 DWAQ 环境：使用变分自编码器的盲走训练

这个环境为 G1 机器人实现 DWAQ（Deep Variational Autoencoder for Walking）训练。
接口遵循 Isaac Lab 风格：step() 返回 (obs, rewards, dones, extras)，
DWAQ 专用数据通过 get_observations() 和 extras 字典传递。

DWAQ 关键组件：
1. 历史观测 buffer：保存 dwaq_obs_history_length 帧，供 VAE encoder 使用
2. 上一帧 critic 观测：用于速度估计监督
3. Isaac Lab 兼容接口：step() 返回 4 个值，DWAQ 数据放在 extras 中

接口：
- step(actions) -> (obs, rewards, dones, extras)
  - extras["observations"]["critic"] = 特权观测
  - extras["observations"]["obs_hist"] = VAE encoder 使用的历史观测
  - extras["observations"]["prev_critic_obs"] = velocity loss 使用的上一帧 critic 观测
- get_observations() -> (obs, extras)
- get_privileged_observations() -> (critic_obs, prev_critic_obs)

参考：DreamWaQ (https://github.com/Kingspider652/DreamWaQ-blind)
"""

from __future__ import annotations

import isaaclab.sim as sim_utils  # 仿真配置工具
import isaacsim.core.utils.torch as torch_utils  # type: ignore  # Isaac/torch 随机种子工具
import numpy as np  # 标量和长度计算
import torch  # 张量计算主库

from isaaclab.assets.articulation import Articulation  # 机器人关节模型
from isaaclab.utils import math as math_utils  # 四元数/坐标变换工具
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg  # 速度命令采样器
from isaaclab.managers import EventManager, RewardManager  # 随机化事件和奖励管理器
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg  # 刚体/关节/传感器名称解析
from isaaclab.scene import InteractiveScene  # Isaac Lab 场景容器
from isaaclab.sensors import ContactSensor, RayCaster  # 接触传感器和高度扫描器
from isaaclab.sensors.camera import TiledCamera  # 深度相机传感器
from isaaclab.sim import PhysxCfg, SimulationContext  # PhysX 和仿真上下文
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer  # 观测历史和动作延迟 buffer


from legged_lab.envs.g1.g1_dwaq_config import G1DwaqEnvCfg  # 本环境对应的配置类

from legged_lab.envs.g1.g1_config import G1FlatEnvCfg, G1RoughEnvCfg  # 兼容旧配置引用
from legged_lab.utils.env_utils.scene import SceneCfg  # 根据 env_cfg 构建 Isaac 场景
from rsl_rl.env import VecEnv  # RSL-RL runner 需要的环境接口


class G1DwaqEnv(VecEnv):  # register("g1_dwaq", ...) 中使用的环境类
    """
    使用 β-VAE 进行盲走训练的 G1 DWAQ 环境。
    
    这个环境遵循 Isaac Lab 约定：
    - step() 返回 (obs, rewards, dones, extras)
    - DWAQ 专用数据（obs_hist、prev_critic_obs）通过 extras 传递
    
    VAE encoder 使用历史观测推断隐藏环境状态（摩擦、地形等），
    用于 rough 地形上的盲走。
    """

    def __init__(
        self,
        cfg: G1DwaqEnvCfg,
        headless: bool,
    ):
        self.cfg: G1DwaqEnvCfg

        self.cfg = cfg  # 保存 g1_dwaq 环境配置
        self.headless = headless  # 是否无界面运行
        self.device = self.cfg.device  # cuda/cpu 设备
        self.physics_dt = self.cfg.sim.dt  # 0.005
        self.step_dt = self.cfg.sim.decimation * self.cfg.sim.dt  # 0.02，RL 控制步长
        self.dt = self.step_dt  # runner 兼容字段
        self.num_envs = self.cfg.scene.num_envs  # 并行环境数量
        self.seed(cfg.scene.seed)  # 设置随机种子
        
        # DWAQ 专用：VAE encoder 使用的历史观测长度
        self.dwaq_obs_history_length = getattr(self.cfg.robot, "dwaq_obs_history_length", 5)  # VAE encoder 历史帧数

        # 初始化仿真上下文
        sim_cfg = sim_utils.SimulationCfg(
            device=cfg.device,
            dt=cfg.sim.dt,
            render_interval=cfg.sim.decimation,
            physx=PhysxCfg(gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
        )
        self.sim = SimulationContext(sim_cfg)  # 创建 Isaac 仿真上下文

        # 构建场景
        scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)  # 场景配置
        self.scene = InteractiveScene(scene_cfg)  # 创建地形、机器人、传感器
        self.sim.reset()  # 初始化仿真

        # 获取机器人和传感器
        self.robot: Articulation = self.scene["robot"]  # G1 机器人
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]  # 接触传感器

        if self.cfg.scene.height_scanner.enable_height_scan: #True
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]  # 地形高度扫描

        # 如果启用 LiDAR，则实例化 LiDAR
        if hasattr(self.cfg.scene, "lidar") and self.cfg.scene.lidar.enable_lidar:
            self.lidar: RayCaster = self.scene.sensors["lidar"]  # 可选 LiDAR

        # 如果启用深度相机，则实例化深度相机
        if self.cfg.scene.depth_camera.enable_depth_camera: #   False
            self.depth_camera: TiledCamera = self.scene.sensors["depth_camera"]  # 可选深度相机

        # # 如果启用 RGB 相机，则实例化 RGB 相机
        # if hasattr(self.cfg.scene, "rgb_camera") and self.cfg.scene.rgb_camera.enable_rgb_camera:
        #     self.rgb_camera: RgbCamera = self.scene.sensors["rgb_camera"]
        # else:
        #     self.rgb_camera = None

        # 速度命令生成器
        command_cfg = UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=self.cfg.commands.resampling_time_range,
            rel_standing_envs=self.cfg.commands.rel_standing_envs,
            rel_heading_envs=self.cfg.commands.rel_heading_envs,
            heading_command=self.cfg.commands.heading_command,
            heading_control_stiffness=self.cfg.commands.heading_control_stiffness,
            debug_vis=self.cfg.commands.debug_vis,
            ranges=self.cfg.commands.ranges,
        )
        self.command_generator = UniformVelocityCommand(cfg=command_cfg, env=self)  # 采样 vx/vy/yaw 命令
        self.reward_manager = RewardManager(self.cfg.reward, self)  # 根据 G1DwaqRewardCfg 计算奖励

        self.init_buffers()  # 初始化动作/观测/特权信息 buffer
        # 调试：保存初始相机帧
        # 从开始保存的帧数（每个 env）。设为 0 可关闭。
        self.debug_save_num = getattr(self.cfg, "debug_save_num", 10)  # 调试相机保存帧数
        self._debug_saved_frames = 0  # 已保存帧计数
        # 调试帧保存目录，相对 workspace
        self._debug_output_dir = getattr(self.cfg, "debug_output_dir", "outputs/debug_camera_frames")  # 调试输出目录
        env_ids = torch.arange(self.num_envs, device=self.device)  # 所有环境 id
        self.event_manager = EventManager(self.cfg.domain_rand.events, self)  # 域随机化事件管理器
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")  # startup 随机化只在初始化时执行
        self.reset(env_ids)  # 首次 reset，写入初始状态

    def init_buffers(self):
        """初始化环境内部 buffer。"""
        self.extras = {}  # step/reset 返回给训练器的附加信息

        self.max_episode_length_s = self.cfg.scene.max_episode_length_s  # 单个回合最大秒数  20s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)  # 最大 RL 步数  1000
        self.num_actions = self.robot.data.default_joint_pos.shape[1]  # 动作维度=关节数  g1 29
        self.clip_actions = self.cfg.normalization.clip_actions  # 动作裁剪范围  100
        self.clip_obs = self.cfg.normalization.clip_observations  # 观测裁剪范围 100

        self.action_scale = self.cfg.robot.action_scale  # 动作缩放到关节目标位置 0.25
        self.action_buffer = DelayBuffer(
            self.cfg.domain_rand.action_delay.params["max_delay"], self.num_envs, device=self.device
        )  # 动作延迟缓冲区
        self.action_buffer.compute(  # 5 length
            torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        )
        if self.cfg.domain_rand.action_delay.enable:
            time_lags = torch.randint(
                low=self.cfg.domain_rand.action_delay.params["min_delay"],
                high=self.cfg.domain_rand.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))  # 每个 env 独立延迟

        self.robot_cfg = SceneEntityCfg(name="robot")  # 机器人实体索引
        self.robot_cfg.resolve(self.scene)
        self.termination_contact_cfg = SceneEntityCfg(
            name="contact_sensor", body_names=self.cfg.robot.terminate_contacts_body_names
        )  # 终止接触部位
        self.termination_contact_cfg.resolve(self.scene)
        self.feet_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.cfg.robot.feet_body_names)  # 足端接触部位
        self.feet_cfg.resolve(self.scene)

        # 初始化足端状态 buffer，用于特权信息
        num_feet = len(self.feet_cfg.body_ids)  # 当前通常是左右两只脚
        self.feet_pos_in_body = torch.zeros(self.num_envs, num_feet, 3, device=self.device)  # 机体系足端位置
        self.feet_vel_in_body = torch.zeros(self.num_envs, num_feet, 3, device=self.device)  # 机体系足端速度

        self.obs_scales = self.cfg.normalization.obs_scales  # 各观测量缩放系数
        self.add_noise = self.cfg.noise.add_noise  # 是否给策略观测加噪

        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)  # 每个 env 已走步数
        self.sim_step_counter = 0  # 物理仿真步计数
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)  # 超时终止标记
        
        # 初始化两足步行的步态相位缓冲区
        # phase：归一化步态相位 [0, 1)
        # phase_left/phase_right：左右腿相位，二者相差 gait_phase.offset
        self.phase = torch.zeros(self.num_envs, device=self.device)  # 全局步态相位
        self.phase_left = torch.zeros(self.num_envs, device=self.device)  # 左腿相位
        self.phase_right = torch.zeros(self.num_envs, device=self.device)  # 右腿相位
        self.leg_phase = torch.zeros(self.num_envs, 2, device=self.device)  # [左腿, 右腿] 相位
        
        # 初始化自适应摆动高度缓冲区，用于根据地形调整足端离地高度
        # forward_obstacle_height: 每只脚前方的最大障碍高度 (num_envs, 2) [左脚, 右脚]
        # terrain_height_at_feet: 每只脚下方的地形高度 (num_envs, 2)
        self.forward_obstacle_height = torch.zeros(self.num_envs, 2, device=self.device)  # 每只脚前方障碍高度
        self.terrain_height_at_feet = torch.zeros(self.num_envs, 2, device=self.device)  # 每只脚参考地形高度

        self.init_obs_buffer()  # 初始化策略/价值网络/DWAQ 历史观测

    def compute_current_observations(self):
        """计算当前时刻策略和价值网络的单帧观测。"""
        robot = self.robot  # 简写，后面大量读取机器人状态
        net_contact_forces = self.contact_sensor.data.net_forces_w_history  # 接触力历史

        ang_vel = robot.data.root_ang_vel_b  # 机体坐标系角速度
        projected_gravity = robot.data.projected_gravity_b  # 机体坐标系重力方向
        command = self.command_generator.command  # 速度命令 [vx, vy, yaw]
        joint_pos = robot.data.joint_pos - robot.data.default_joint_pos  # 关节位置相对默认值
        joint_vel = robot.data.joint_vel - robot.data.default_joint_vel  # 关节速度相对默认值
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]  # 上一次实际动作

        # 构建策略观测，可选加入步态相位信息
        obs_components = [
            ang_vel * self.obs_scales.ang_vel,  # 3
            projected_gravity * self.obs_scales.projected_gravity, # 3
            command * self.obs_scales.commands, # 3
            joint_pos * self.obs_scales.joint_pos, # 29
            joint_vel * self.obs_scales.joint_vel, # 29
            action * self.obs_scales.actions, # 29
        ]
        
        # 如果启用步态相位，则加入相位信息（参照 TienKung 的做法）
        # 输入：leg_phase [num_envs, 2] - 左右腿的相位值 [0, 1)
        # 输出：sin 和 cos 的融合表示，便于网络学习周期性信息
        if self.cfg.robot.gait_phase.enable:
            obs_components.append(torch.sin(2 * torch.pi * self.leg_phase))  # 左右腿相位 sin   size=2
            obs_components.append(torch.cos(2 * torch.pi * self.leg_phase))  # 左右腿相位 cos   size=2
        
        current_actor_obs = torch.cat(obs_components, dim=-1)  # 100  策略单帧观测

        root_lin_vel = robot.data.root_lin_vel_b  # 价值网络可见的机体系线速度
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5  # 足端是否接触
        
        # 构建带特权信息的价值网络观测，与 g1_rgb_env 保持一致: 100 + 3 + 2
        critic_obs_list = [current_actor_obs, root_lin_vel * self.obs_scales.lin_vel, feet_contact]  # 价值网络基础特权观测
        
        # 计算特权观测中的足端信息
        priv_cfg = self.cfg.scene.privileged_info  # 价值网络额外特权信息开关
        if priv_cfg.enable_feet_info or priv_cfg.enable_feet_contact_force: #True
            self._compute_feet_state()
        
        # 加入机体系足端位置和速度（12 维）
        if priv_cfg.enable_feet_info: #True
            critic_obs_list.append(self.feet_pos_in_body.reshape(self.num_envs, -1) * self.obs_scales.feet_pos)  # size 6
            critic_obs_list.append(self.feet_vel_in_body.reshape(self.num_envs, -1) * self.obs_scales.feet_vel)  # size 6
        
        # 加入三维足端接触力（两只脚共 6 维）
        if priv_cfg.enable_feet_contact_force: #True
            feet_force = net_contact_forces[:, -1, self.feet_cfg.body_ids, :]  # 当前足端接触力 size = 6
            critic_obs_list.append(feet_force.reshape(self.num_envs, -1) * self.obs_scales.contact_force)
        
        # 加入基座高度（1 维）
        if priv_cfg.enable_root_height:  #True
            root_height = robot.data.root_pos_w[:, 2:3]  # 基座世界系高度
            critic_obs_list.append(root_height)
        
        current_critic_obs = torch.cat(critic_obs_list, dim=-1)  # 价值网络单帧观测 # 124


        # current_actor_obs  100
        #  ang_vel 3 + projected_gravity 3 + command 3 +
        #  joint_pos 29 + joint_vel 29 + action_last29 +
        #  sin(leg_phase) 2 +  cos(leg_phase)2 = 100

        # current_critic_obs 124
        # current_actor_obs 100 + root_lin_vel 3 +
        # feet_contact 2 + feet_pos_in_body 6 + feet_vel_in_body 6 +
        # feet_force 6 + root_height 1 = 124

        return current_actor_obs, current_critic_obs

    def _compute_feet_state(self):
        """计算足端在机体系下的位置和速度。"""
        robot = self.robot
        
        # 获取足端刚体 id
        feet_body_ids = self.feet_cfg.body_ids
        
        # 获取足端在世界系下的位置和速度
        feet_pos_w = robot.data.body_pos_w[:, feet_body_ids, :]  # (num_envs, num_feet, 3)
        feet_vel_w = robot.data.body_lin_vel_w[:, feet_body_ids, :]  # (num_envs, num_feet, 3)
        
        # 获取基座状态
        root_pos_w = robot.data.root_pos_w  # (num_envs, 3)
        root_vel_w = robot.data.root_lin_vel_w  # (num_envs, 3)
        root_quat_w = robot.data.root_quat_w  # 基座世界系四元数，格式 (w, x, y, z)
        
        # 平移到基座原点
        feet_pos_translated = feet_pos_w - root_pos_w.unsqueeze(1)  # (num_envs, num_feet, 3)
        feet_vel_translated = feet_vel_w - root_vel_w.unsqueeze(1)  # (num_envs, num_feet, 3)
        
        # 使用 Isaac Lab 的 quat_apply_inverse 旋转到机体系
        num_feet = feet_pos_translated.shape[1]  # 足端数量
        for i in range(num_feet):
            self.feet_pos_in_body[:, i, :] = math_utils.quat_apply_inverse(root_quat_w, feet_pos_translated[:, i, :])
            self.feet_vel_in_body[:, i, :] = math_utils.quat_apply_inverse(root_quat_w, feet_vel_translated[:, i, :])

    def _get_current_critic_obs_with_height_scan(self):
        """
        获取当前 critic 观测，可带 height_scan。
        注意：这里不更新任何 buffer，专门用于保存 prev_critic_obs。
        """
        _, current_critic_obs = self.compute_current_observations()
        
        # 如果启用 height_scan，则加入高度扫描；价值网络总是能看到 height_scan
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                - self.height_scanner.data.ray_hits_w[..., 2]
                - self.cfg.normalization.height_scan_offset
            ) * self.obs_scales.height_scan
            current_critic_obs = torch.cat([current_critic_obs, height_scan], dim=-1)  # height_scan 只作为价值网络特权信息
        
        return torch.clip(current_critic_obs, -self.clip_obs, self.clip_obs)

    def compute_observations(self):
        """计算带历史缓冲区的完整策略/价值网络观测。"""
        current_actor_obs, current_critic_obs = self.compute_current_observations()  # 先取当前单帧
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)  # 写入策略历史
        self.critic_obs_buffer.append(current_critic_obs)  # 写入价值网络历史
        
        # DWAQ：同时写入 VAE encoder 的历史观测缓冲区
        # 使用不含 height_scan 的原始观测，保证 encoder 输入一致
        self.dwaq_obs_history_buffer.append(current_actor_obs)  # 写入 DWAQ encoder 历史

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)  # 展平策略历史
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)  # 展平价值网络历史

        # 高度扫描观测
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                - self.height_scanner.data.ray_hits_w[..., 2]
                - self.cfg.normalization.height_scan_offset
            ) * self.obs_scales.height_scan
            # 价值网络总是接收 height_scan，作为特权信息
            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)  # 价值网络总是看到地形
            # 只有 critic_only=False 时，策略才接收 height_scan（对称 AC）
            if not self.cfg.scene.height_scanner.critic_only:
                if self.add_noise:
                    height_scan = height_scan + (2 * torch.rand_like(height_scan) - 1) * self.height_scan_noise_vec
                actor_obs = torch.cat([actor_obs, height_scan], dim=-1)  # 对称 AC 时策略也看地形
        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)  # 裁剪策略观测
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)  # 裁剪价值网络观测

        return actor_obs, critic_obs        # 100, 311

    def reset(self, env_ids):
        """重置指定 env。"""
        if len(env_ids) == 0:
            return

        self.extras["log"] = dict()  # 清空本轮 reset 的日志
        if self.cfg.scene.terrain_generator is not None:
            if self.cfg.scene.terrain_generator.curriculum:
                terrain_levels = self.update_terrain_levels(env_ids)  # 更新地形课程难度
                self.extras["log"].update(terrain_levels)

        self.scene.reset(env_ids)  # 重置场景中的 robot/sensor 状态
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset",
                env_ids=env_ids,
                dt=self.step_dt,
                global_env_step_count=self.sim_step_counter // self.cfg.sim.decimation,
            )  # reset 阶段域随机化

        reward_extras = self.reward_manager.reset(env_ids)  # 结算回合统计
        self.extras["log"].update(reward_extras)
        self.extras["time_outs"] = self.time_out_buf  # 标记哪些 env 是超时结束

        self.command_generator.reset(env_ids)  # 重采样速度命令
        self.actor_obs_buffer.reset(env_ids)  # 清策略历史
        self.critic_obs_buffer.reset(env_ids)  # 清价值网络历史
        self.dwaq_obs_history_buffer.reset(env_ids)  # 清 DWAQ encoder 历史
        self.action_buffer.reset(env_ids)  # 清动作延迟
        self.episode_length_buf[env_ids] = 0  # 回合步数归零
        
        # 对 reset 的 env 重置步态相位；仅在步态相位启用时执行
        if self.cfg.robot.gait_phase.enable:
            self.phase[env_ids] = 0.0  # 全局相位归零
            self.phase_left[env_ids] = 0.0  # 左腿从 0 开始
            self.phase_right[env_ids] = self.cfg.robot.gait_phase.offset  # 右腿带相位差
            self.leg_phase[env_ids, 0] = 0.0  # 写入左腿相位
            self.leg_phase[env_ids, 1] = self.cfg.robot.gait_phase.offset  # 写入右腿相位
        
        # DWAQ：重置这些 env 的上一帧价值网络观测
        # 用 0 填充，避免使用 reset 前的旧数据
        self.prev_critic_obs[env_ids] = 0.0  # 避免重置后沿用旧特权观测

        self.scene.write_data_to_sim()  # 把 reset 后状态写入仿真
        self.sim.forward()  # 前向刷新传感器/物理状态

    def step(self, actions: torch.Tensor):
        """
        执行一个环境步。

        返回：
            obs：actor 观测 [num_envs, num_obs]
            rewards：奖励值 [num_envs]
            dones：终止标记 [num_envs]
            extras：附加信息字典，包含：
                - observations.critic：价值网络特权观测
                - observations.obs_hist：DWAQ VAE encoder 的历史观测
                - observations.prev_critic_obs：速度损失使用的上一帧价值网络观测
                - time_outs：超时标记
                - log：回合统计

        这里遵循 Isaac Lab 约定：step() 返回 4 个值。
        DWAQ 专用数据通过 extras 字典传递。

        DWAQ 时序（与原版 DreamWaQ 对齐）：
        1. step 开始时：把当前 critic_obs 保存为 prev_critic_obs，不更新缓冲区
        2. 执行动作
        3. step 结束时：计算新观测，并更新缓冲区
        4. 返回：新 obs + step 开始时保存的 prev_critic_obs
        """
        # 在物理推进前保存上一帧价值网络观测，用于速度估计损失
        # 使用 _get_current_critic_obs_with_height_scan，避免重复写入缓冲区
        self.prev_critic_obs = self._get_current_critic_obs_with_height_scan().clone()  # 动作前价值网络观测
        
        delayed_actions = self.action_buffer.compute(actions)  # 应用动作延迟

        clipped_actions = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)  # 裁剪动作
        processed_actions = clipped_actions * self.action_scale + self.robot.data.default_joint_pos  # 转为关节目标位置

        for _ in range(self.cfg.sim.decimation):
            self.sim_step_counter += 1  # 物理步计数
            self.robot.set_joint_position_target(processed_actions)  # 下发关节目标
            self.scene.write_data_to_sim()  # 写入仿真
            self.sim.step(render=False)  # 推进一个物理步
            self.scene.update(dt=self.physics_dt)  # 刷新 scene 数据

        if not self.headless:
            self.sim.render()  # 有界面时渲染

        self.episode_length_buf += 1  # RL 步数加一
        
        # 更新两足步态奖励使用的步态相位
        self._update_gait_phase()
        
        # 更新自适应摆动高度奖励使用的前方障碍高度
        self._compute_forward_obstacle_height()

        self.command_generator.compute(self.step_dt)  # 更新速度命令
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)  # 周期性随机化事件

        self.reset_buf, self.time_out_buf = self.check_reset()  # 判断终止/超时
        reward_buf = self.reward_manager.compute(self.step_dt)  # 计算奖励
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()  # 需要 reset 的 env
        self.reset(env_ids)  # 对终止 env 立即 reset

        actor_obs, critic_obs = self.compute_observations()  # 动作后新观测
        
        # DWAQ：取 VAE encoder 的历史观测
        obs_hist = self.dwaq_obs_history_buffer.buffer.reshape(self.num_envs, -1)  # VAE encoder 输入
        
        # 按 Isaac Lab 约定打包 extras
        self.extras["observations"] = {
            "critic": critic_obs,  # 价值网络输入
            "obs_hist": obs_hist,  # DWAQ VAE encoder 输入
            "prev_critic_obs": self.prev_critic_obs,  # DWAQ 速度估计监督
        }
        self.extras["time_outs"] = self.time_out_buf  # 训练器用于区分超时

        # Isaac Lab 风格：返回 4 个值
        return actor_obs, reward_buf, self.reset_buf, self.extras

    def _update_gait_phase(self):
        """更新两足步行的步态相位。
        
        根据 episode 时间计算归一化步态相位 [0, 1)。
        左右腿存在相位差，默认 0.5 表示交替步态。
        
        gait_phase_contact 奖励会使用该步态相位，
        鼓励每条腿在合适的时机支撑/摆动。
        
        参考：DreamWaQ _post_physics_step_callback()
        """
        gait_cfg = self.cfg.robot.gait_phase  # 步态相位配置
        if not gait_cfg.enable:
            return
            
        period = gait_cfg.period  # 步态周期秒数
        offset = gait_cfg.offset  # 左右腿相位差
        
        # 根据 episode 时间计算归一化相位
        # t = episode_length * step_dt，phase = (t % period) / period
        t = self.episode_length_buf.float() * self.step_dt  # 当前回合时间
        self.phase = (t % period) / period  # 归一化到 [0, 1)
        
        # 左腿使用基准相位，右腿错开相位
        self.phase_left = self.phase  # 左腿使用基准相位
        self.phase_right = (self.phase + offset) % 1.0  # 右腿错开相位
        
        # 堆成统一张量，供部分奖励函数使用
        self.leg_phase[:, 0] = self.phase_left  # [env, 0] 左腿
        self.leg_phase[:, 1] = self.phase_right  # [env, 1] 右腿

    def _compute_forward_obstacle_height(self):
        """计算每只脚前方的障碍高度（用于自适应抬腿奖励）。
        
        基于 height_scanner 数据，为每只脚计算其运动方向前方的最大地形高度差。
        结果存储在 self.forward_obstacle_height (num_envs, 2) 和
        self.terrain_height_at_feet (num_envs, 2) 中。
        
        Height Scanner 配置：
        - resolution: 0.1m (10cm 采样间隔)
        - size: (1.6, 1.0) → 前后 ±0.8m, 左右 ±0.5m
        - 总采样点: 17 × 11 = 187 个点
        
        算法:
        1. 获取速度命令方向（机体系 -> 世界系）
        2. 对每只脚，筛选其前方 0.1-0.4m 范围内的采样点
        3. 计算前方障碍相对于**支撑腿地形**的高度差（避免摆动腿跨越边缘时突变）
        4. 取最大值作为前方障碍高度
        
        关键设计:
        - terrain_height_at_feet 使用接触地面的脚（支撑腿）的地形高度
        - 摆动腿使用支撑腿的地形作为参考，避免跨越台阶边缘时的突变
        - 如果两只脚都在空中，使用机器人根部高度估计
        """
        if not self.cfg.scene.height_scanner.enable_height_scan:
            # 如果没有 height_scanner，使用默认值 0
            self.forward_obstacle_height.zero_()
            self.terrain_height_at_feet.zero_()
            return
        
        # 获取 height_scanner 数据
        # ray_hits_w: (num_envs, num_points, 3) - 射线击中点的世界坐标
        ray_hits = self.height_scanner.data.ray_hits_w
        terrain_z_map = ray_hits[:, :, 2]  # (num_envs, num_points)
        
        # 获取机器人状态
        robot_pos = self.robot.data.root_pos_w  # (num_envs, 3)
        robot_quat = self.robot.data.root_quat_w  # (num_envs, 4)
        
        # 获取脚的位置
        feet_body_ids = self.feet_cfg.body_ids
        feet_pos = self.robot.data.body_pos_w[:, feet_body_ids, :]  # (num_envs, 2, 3)
        
        # 获取接触状态来判断哪只脚是支撑腿
        net_contact_forces = self.contact_sensor.data.net_forces_w[:, self.feet_cfg.body_ids, :]
        is_contact = torch.norm(net_contact_forces, dim=-1) > 1.0  # (num_envs, 2)
        
        # 获取速度命令方向（机体系）
        cmd_vel = self.command_generator.command[:, :2]  # (num_envs, 2) [vx, vy]
        cmd_norm = cmd_vel.norm(dim=-1, keepdim=True).clamp(min=0.1)
        move_dir_b = cmd_vel / cmd_norm  # 归一化运动方向（机体系）
        
        # 将运动方向转换到世界系
        move_dir_b_3d = torch.cat([move_dir_b, torch.zeros_like(move_dir_b[:, :1])], dim=-1)
        move_dir_w_3d = math_utils.quat_apply(robot_quat, move_dir_b_3d)
        move_dir_w = move_dir_w_3d[:, :2]  # (num_envs, 2) - xy 平面上的运动方向
        
        # ========== 第一步：计算每只脚正下方的地形高度 ==========
        terrain_under_feet = torch.zeros((self.num_envs, 2), device=self.device)
        for i in range(2):
            foot_pos_xy = feet_pos[:, i, :2]  # (num_envs, 2)
            rel_pos = ray_hits[:, :, :2] - foot_pos_xy.unsqueeze(1)
            distance = rel_pos.norm(dim=-1)  # (num_envs, num_points)
            
            # 脚正下方 10cm 范围内的最低地形点
            near_foot_mask = distance < 0.10
            terrain_near_foot = torch.where(
                near_foot_mask,
                terrain_z_map,
                torch.full_like(terrain_z_map, float('inf'))
            )
            min_terrain = terrain_near_foot.min(dim=-1)[0]  # (num_envs,)
            
            # 兜底：如果没有有效点，使用脚的 z 位置 - 5cm
            min_terrain = torch.where(
                torch.isinf(min_terrain),
                feet_pos[:, i, 2] - 0.05,
                min_terrain
            )
            terrain_under_feet[:, i] = min_terrain
        
        # ========== 第二步：确定参考地形高度（优先使用支撑腿） ==========
        # 逻辑：
        # - 如果只有一只脚接触地面（支撑腿），两只脚都用支撑腿的地形
        # - 如果两只脚都接触地面，各用自己的地形
        # - 如果两只脚都在空中（跳跃），使用根部高度估计
        
        left_contact = is_contact[:, 0]   # (num_envs,)
        right_contact = is_contact[:, 1]  # (num_envs,)
        
        # 默认使用根部高度 - 0.78m 作为估计地形
        root_terrain_estimate = (robot_pos[:, 2] - 0.78).clamp(min=0.0)
        
        # 左脚的参考地形
        ref_terrain_left = torch.where(
            left_contact,
            terrain_under_feet[:, 0],  # 左脚自己接触，用自己的
            torch.where(
                right_contact,
                terrain_under_feet[:, 1],  # 左脚摆动，用右脚（支撑腿）的
                root_terrain_estimate      # 都在空中，用估计值
            )
        )
        
        # 右脚的参考地形
        ref_terrain_right = torch.where(
            right_contact,
            terrain_under_feet[:, 1],  # 右脚自己接触，用自己的
            torch.where(
                left_contact,
                terrain_under_feet[:, 0],  # 右脚摆动，用左脚（支撑腿）的
                root_terrain_estimate      # 都在空中，用估计值
            )
        )
        
        self.terrain_height_at_feet[:, 0] = ref_terrain_left
        self.terrain_height_at_feet[:, 1] = ref_terrain_right
        
        # ========== 第三步：计算前方障碍高度 ==========
        for i in range(2):  # i=0: 左脚, i=1: 右脚
            foot_pos_xy = feet_pos[:, i, :2]  # (num_envs, 2)
            ref_terrain = self.terrain_height_at_feet[:, i]  # (num_envs,)
            
            # 计算采样点相对于脚的位置
            rel_pos = ray_hits[:, :, :2] - foot_pos_xy.unsqueeze(1)  # (num_envs, num_points, 2)
            
            # 筛选条件:
            # 1. 在运动方向前方 (点积 > 0.05m，避免正下方的点)
            # 2. 距离在 0.1-0.4m 范围内（一步之内的障碍）
            forward_dot = (rel_pos * move_dir_w.unsqueeze(1)).sum(dim=-1)  # (num_envs, num_points)
            distance = rel_pos.norm(dim=-1)  # (num_envs, num_points)
            
            mask = (forward_dot > 0.05) & (distance > 0.1) & (distance < 0.4)
            
            # 计算前方地形相对于参考地形的高度差
            # 关键改动：使用支撑腿的地形高度作为参考，而不是摆动腿正下方的地形
            height_diff = terrain_z_map - ref_terrain.unsqueeze(-1)  # (num_envs, num_points)
            
            # 只考虑前方区域的点，取最大高度差
            height_diff_masked = torch.where(
                mask, 
                height_diff, 
                torch.full_like(height_diff, -float('inf'))
            )
            max_height = height_diff_masked.max(dim=-1)[0]  # (num_envs,)
            
            # 处理没有有效点的情况，设为 0
            max_height = torch.where(
                torch.isinf(max_height),
                torch.zeros_like(max_height),
                max_height
            )
            self.forward_obstacle_height[:, i] = max_height.clamp(min=0.0, max=0.5)

    def check_reset(self):
        """检查所有 env 是否需要终止/reset。"""
        net_contact_forces = self.contact_sensor.data.net_forces_w_history  # 接触力历史

        reset_buf = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[:, :, self.termination_contact_cfg.body_ids],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > 1.0,
            dim=1,
        )  # 终止部位接触力超过阈值则 reset
        time_out_buf = self.episode_length_buf >= self.max_episode_length  # episode 超时
        reset_buf |= time_out_buf  # 接触终止或超时都需要 reset
        return reset_buf, time_out_buf

    def init_obs_buffer(self):
        """初始化 DWAQ 需要的观测缓冲区和噪声向量。"""
        if self.add_noise: #True
            actor_obs, _ = self.compute_current_observations()  # 用当前观测确定噪声维度
            noise_vec = torch.zeros_like(actor_obs[0])  # 策略每个观测维度的噪声尺度
            noise_scales = self.cfg.noise.noise_scales  # 配置中的噪声系数
            noise_vec[:3] = noise_scales.ang_vel * self.obs_scales.ang_vel  # 角速度噪声
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity  # 重力方向噪声
            noise_vec[6:9] = 0  # 命令不加噪声
            noise_vec[9 : 9 + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos  # 关节位置噪声
            noise_vec[9 + self.num_actions : 9 + self.num_actions * 2] = (
                noise_scales.joint_vel * self.obs_scales.joint_vel
            )  # 关节速度噪声
            noise_vec[9 + self.num_actions * 2 : 9 + self.num_actions * 3] = 0.0  # 动作不加噪声
            self.noise_scale_vec = noise_vec  # 保存策略噪声向量

            if self.cfg.scene.height_scanner.enable_height_scan: #True
                height_scan = (  # size = env x 187
                    self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                    - self.height_scanner.data.ray_hits_w[..., 2]
                    - self.cfg.normalization.height_scan_offset
                )  # 高度扫描原始值
                height_scan_noise_vec = torch.zeros_like(height_scan[0])  # height_scan 噪声尺度
                height_scan_noise_vec[:] = noise_scales.height_scan * self.obs_scales.height_scan  # 地形高度噪声
                self.height_scan_noise_vec = height_scan_noise_vec  # 保存 height_scan 噪声

        # 标准观测缓冲区，用于策略/价值网络历史观测
        self.actor_obs_buffer = CircularBuffer(  # actor_obs_history_length = 1
            max_len=self.cfg.robot.actor_obs_history_length, batch_size=self.num_envs, device=self.device
        )  # 策略历史观测缓冲区
        self.critic_obs_buffer = CircularBuffer( # critic_obs_history_length = 1
            max_len=self.cfg.robot.critic_obs_history_length, batch_size=self.num_envs, device=self.device
        )  # 价值网络历史观测缓冲区
        
        # DWAQ 专用：VAE encoder 的历史观测缓冲区
        # 保存 dwaq_obs_history_length 帧原始策略观测
        self.dwaq_obs_history_buffer = CircularBuffer( # dwaq_obs_history_length = 5
            max_len=self.dwaq_obs_history_length, batch_size=self.num_envs, device=self.device
        )  # DWAQ VAE encoder 历史观测缓冲区
        
        # DWAQ 专用：速度估计损失使用的上一帧价值网络观测
        # 初始为 0，之后每个 step 在物理推进前更新
        actor_obs, critic_obs = self.compute_current_observations()  # 取一次观测来确定维度
        self._num_obs = actor_obs.shape[-1]  # 策略单帧观测维度
        self._num_privileged_obs = critic_obs.shape[-1]  # 价值网络单帧特权观测维度
        
        # 计算完整特权观测维度，包含 height_scan
        height_scan_dim = 0  # 价值网络额外 height_scan 维度
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan_dim = self.height_scanner.data.ray_hits_w.shape[1]  # 每个 ray hit 一个高度值
        full_privileged_obs_dim = self._num_privileged_obs + height_scan_dim  # 完整价值网络输入维度
        
        # 按完整特权观测维度初始化 prev_critic_obs，包含 height_scan
        # storage 会按 num_privileged_obs 属性初始化，所以这里维度必须一致
        self.prev_critic_obs = torch.zeros(self.num_envs, full_privileged_obs_dim, device=self.device)  # 上一时刻价值网络观测

    def update_terrain_levels(self, env_ids):
        """根据机器人前进距离更新地形课程难度。"""
        distance = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2], dim=1)  # 离出生点距离
        move_up = distance > self.scene.terrain.cfg.terrain_generator.size[0] / 2  # 走得够远则升难度
        move_down = (
            distance < torch.norm(self.command_generator.command[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        )  # 进展不足则降难度
        move_down *= ~move_up  # 升级优先，避免同一轮同时升降
        self.scene.terrain.update_env_origins(env_ids, move_up, move_down)  # 更新 env 出生地形块
        extras = {}
        extras["Curriculum/terrain_levels"] = torch.mean(self.scene.terrain.terrain_levels.float())  # 记录平均难度
        return extras

    def get_observations(self):
        """
        获取 DWAQ 训练初始化观测。
        
        返回：
            obs：actor 观测 [num_envs, num_obs]
            obs_hist：DWAQ VAE encoder 历史观测 [num_envs, num_obs * dwaq_obs_history_length]
            
        注意：训练开始时会调用它来获取初始观测。
        它会更新一次缓冲区，用于初始化历史观测。
        训练器调用形式：actions = alg.act(obs, critic_obs, prev_critic_obs, obs_hist)
        DWAQ 主链路：这里提供 obs/obs_hist，get_privileged_observations() 提供 critic_obs/prev_critic_obs。
        """
        actor_obs, critic_obs = self.compute_observations()  # 初始化时推进一次观测 buffer

        # 在self.dwaq_obs_history_buffer.append(current_actor_obs)  这里，buff写入了 100维的current_actor_obs
        obs_hist = self.dwaq_obs_history_buffer.buffer.reshape(self.num_envs, -1)  # 展平 VAE 历史观测
        
        self.extras["observations"] = {
            "critic": critic_obs,  # 价值网络输入
            "obs_hist": obs_hist,  # DWAQ encoder 输入
            "prev_critic_obs": self.prev_critic_obs,  # 上一时刻 critic 观测；当前算法存储它，但 velocity target 使用 critic_obs
        }
        return actor_obs, obs_hist
    
    def get_privileged_observations(self):
        """
        获取 DWAQ critic 和速度估计损失需要的特权观测。
        
        返回：
            critic_obs：特权观测 [num_envs, num_privileged_obs]
            prev_critic_obs：速度估计使用的上一帧价值网络观测 [num_envs, num_privileged_obs]
            
        注意：这个方法不会更新缓冲区。它返回当前价值网络观测和 prev_critic_obs。
        prev_critic_obs 包含上一时刻的速度信息；当前 dwaq_ppo.py 中 velocity target 已改用当前 critic_obs。
        """
        # 不更新缓冲区，直接获取价值网络观测
        critic_obs = self._get_current_critic_obs_with_height_scan()  # 不写缓冲区，只读当前价值网络观测
        return critic_obs, self.prev_critic_obs
    
    # ==================== DWAQ 必需属性 ====================
    
    @property
    def num_obs(self) -> int:
        """策略观测维度，盲走时不含 height_scan。"""
        return self._num_obs
    
    @property
    def num_privileged_obs(self) -> int:
        """价值网络特权观测维度，包含速度和 height_scan。"""
        # 如果启用 height_scan，则额外加上该维度
        height_scan_dim = 0  # 默认无 height_scan
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan_dim = self.height_scanner.data.ray_hits_w.shape[1]  # height_scan ray 数
        return self._num_privileged_obs + height_scan_dim
    
    @property
    def num_obs_hist(self) -> int:
        """DWAQ VAE encoder 使用的历史帧数。"""
        return self.dwaq_obs_history_length

    @staticmethod
    def seed(seed: int = -1) -> int:
        """设置随机种子，便于复现实验。"""
        try:
            import omni.replicator.core as rep  # type: ignore

            rep.set_global_seed(seed)  # 设置 Omniverse 侧随机种子
        except ModuleNotFoundError:
            pass
        return torch_utils.set_seed(seed)  # 设置 Isaac/torch 随机种子
