# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

"""
G1 DWAQ 环境配置

DWAQ（Deep Variational Autoencoder for Walking）使用 β-VAE 从历史观测中学习隐变量，
用于无视觉地形输入的盲走训练。这个配置文件负责设置 G1 机器人的 DWAQ 训练参数。

DWAQ 关键部分：
1. dwaq_obs_history_length：VAE encoder 输入的历史观测帧数
2. 盲走：actor 不接收 height_scan（critic_only=True）
3. 速度监督：critic 提供速度信息来训练 encoder

结构：
- Actor：obs + latent_code -> actions
- Encoder（VAE）：obs_history -> latent_code + velocity_estimate
- Decoder：latent_code -> reconstructed_obs
- Critic：privileged_obs -> value
"""

from isaaclab.managers import RewardTermCfg as RewTerm  # 单个奖励项配置
from isaaclab.managers import SceneEntityCfg  # 通过名字匹配机器人/刚体/关节/传感器
from isaaclab.managers import EventTermCfg as EventTerm  # 重置/启动等随机化事件配置
from isaaclab.utils import configclass  # Isaac Lab 配置类装饰器
from isaaclab.envs.mdp import events as isaaclab_events  # Isaac Lab 内置随机化事件

from legged_lab.assets.unitree import G1_CFG  # Unitree G1 机器人资产配置
from legged_lab.envs.base.base_env_config import (
    BaseAgentCfg,  # 训练器/算法/网络的基础配置
    BaseEnvCfg,  # 环境/场景/仿真的基础配置
    RewardCfg,  # 奖励项基础配置
)
import legged_lab.mdp as mdp  # 奖励函数和终止函数实现
from legged_lab.terrains import ROUGH_TERRAINS_CFG, DWAQ_HARD_TERRAINS_CFG  # 地形生成配置


@configclass
class G1DwaqRewardCfg(RewardCfg):  # g1_dwaq 的奖励项集合
    """G1 DWAQ 盲走奖励配置。
    
    使用与 g1_rgb 完全相同的奖励配置，确保训练稳定性。
    DWAQ 的差异仅在于 VAE encoder 和 blind walking（无 height_scan）。
    """
    # ==================== 速度追踪奖励 (增强权重，解决偷懒站立问题) ====================
    # 问题: 原来权重1.0导致机器人学会"站立不动"的偷懒策略
    # 解决: 增加速度追踪权重，让"移动"比"站着"更有价值
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"std": 0.5})  # 跟踪 xy 线速度命令
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"std": 0.5})  # 跟踪 z 轴角速度命令
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)  # 惩罚身体上下窜动
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)  # 惩罚横滚/俯仰方向角速度
    energy = RewTerm(func=mdp.energy, weight=-1e-3)  # 惩罚能耗
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)  # 惩罚关节加速度
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)  # 惩罚动作变化过快
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,                             
        
        #    .*ankle.*：表示名字中包含 ankle；
        # (?!.*ankle.*)：负向前瞻，表示“后面不能匹配到包含 ankle 的内容”最后的 .*：匹配整个 body 名字
        #  把包含 ankle 的 body 排除掉
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names="(?!.*ankle.*).*"), "threshold": 1.0},
    )  # 非脚部接触地面会被惩罚
    fly = RewTerm(
        func=mdp.fly,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 1.0},
    )  # 双脚长时间离地会被惩罚
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, 
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*")}, 
        weight=-2.0
    )  # 惩罚躯干姿态偏离
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)  # 惩罚整体倾斜
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)  # 摔倒/终止惩罚
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.15,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 0.4},
    )  # 鼓励合理的摆动时间
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll.*"),
        },
    )  # 惩罚脚底打滑
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-3e-3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "threshold": 500,
            "max_reward": 400,
        },
    )  # 惩罚过大的足端接触力
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.2},
    )  # 惩罚双脚距离过近
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*ankle_roll.*"])},
    )  # 惩罚脚撞到障碍/绊脚
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)  # 惩罚关节接近限位
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1_always,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw.*", ".*_hip_roll.*"])},
    )  # 惩罚髋关节偏航/横滚偏离默认姿态
    joint_deviation_ankle = RewTerm(
        func=mdp.joint_deviation_l1_always,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle.*"])},
    )  # 惩罚踝关节偏离默认姿态
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1_always,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", 
                joint_names=[".*waist.*", ".*_shoulder_roll.*", ".*_shoulder_yaw.*", 
                           ".*_shoulder_pitch.*", ".*_elbow.*", ".*_wrist.*"]
            )
        },
    )  # 惩罚上肢和腰部偏离默认姿态
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1_always,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_pitch.*", ".*_knee.*"])},
    )  # 轻微约束腿部主驱动关节
    
    # ==================== DWAQ 核心奖励（来自 DreamWaQ） ====================
    # 存活奖励：使用与 HumanoidDreamWaq 一致的权重
    # HumanoidDreamWaq 使用 alive = 0.15，较小的值避免偷懒站立
    alive = RewTerm(func=mdp.alive, weight=0.15)  # 存活奖励，权重较小避免站立偷懒
    
    # ==================== 偷懒惩罚 (DWAQ 专用) ====================
    # 核心问题: 机器人学会"收到移动命令但站着不动"的偷懒策略
    # 解决方案: 直接惩罚"被命令移动但实际静止"的行为
    # - cmd_threshold=0.2：命令速度 > 0.2 m/s 时视为"需要移动"
    # - vel_threshold=0.1：实际速度 < 0.1 m/s 时视为"静止"
    # - weight=-2.0：每步惩罚 -2.0，与 termination_penalty=-200 形成对比
    #   (站着20秒 = 1000步 × 2.0 = -2000，远比摔倒惩罚高)
    idle_penalty = RewTerm(
        func=mdp.idle_when_commanded,
        weight=-2.0,
        params={"cmd_threshold": 0.2, "vel_threshold": 0.1},
    )  # 有移动命令但实际静止时惩罚
    
    # 两足步态相位匹配：学习正确的两足步态
    # 奖励机器人在正确的相位进行触地/摆动
    # - 支撑相 (phase < 0.55): 脚应该接触地面
    # - 摆动相 (phase >= 0.55): 脚应该在空中
    # 注意：body_names 顺序必须是 [左脚, 右脚]，与 leg_phase 顺序一致
    gait_phase_contact = RewTerm(
        func=mdp.gait_phase_contact,
        weight=0.2,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["left_ankle_roll.*", "right_ankle_roll.*"]), "stance_threshold": 0.55},
    )  # 奖励左右脚按步态相位触地/摆动
    
    # 摆动脚高度控制
    # feet_swing_height = RewTerm(
    #     func=mdp.feet_swing_height,
    #     weight=-0.2,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
    #         "target_height": 0.08,
    #     },
    # )

    # 摆动脚高度控制
    feet_swing_height = RewTerm(
        func=mdp.feet_swing_height,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "target_height": 0.08,
        },
    )  # 控制摆动脚高度，减少拖脚和过高抬腿
    
    # # base 高度保持：维持合适的重心高度
    # base_height = RewTerm(
    #     func=mdp.base_height,
    #     weight=-1.0,
    #     params={"target_height": 0.78},
    # )
    
    # # 脚接触地面时惩罚足端速度，防止打滑
    # contact_no_vel = RewTerm(
    #     func=mdp.contact_no_vel,
    #     weight=-0.4,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
    #     },
    # )
    



@configclass
class G1DwaqEnvCfg(BaseEnvCfg):  # g1_dwaq 的环境配置
    """
    使用 VAE 进行盲走训练的 G1 DWAQ 环境配置。
    
    这个配置启用 DWAQ 训练：
    - Actor：使用当前观测 + encoder 输出的隐变量
    - Encoder：从历史观测中提取隐藏状态
    - Decoder：重建观测，用于 VAE 损失
    - Critic：使用特权信息估计价值
    
    encoder 会从历史观测中学习预测速度和其它隐藏状态，让机器人能在 rough 地形上盲走。
    """
    
    # 使用 DWAQ 专用奖励配置
    reward = G1DwaqRewardCfg()  # 绑定上面的 g1_dwaq 奖励配置

    def __post_init__(self):
        super().__post_init__()  # 先加载 BaseEnvCfg 默认配置
        
        # 机器人配置
        self.scene.height_scanner.prim_body_name = "torso_link"  # 高度扫描器跟随躯干
        self.scene.robot = G1_CFG  # 使用 Unitree G1 机器人
        self.scene.terrain_type = "generator"  # 使用程序生成地形
        # 高难度地形：20cm 窄台阶（继续训练用）
        # 如需切换回普通难度，改为 ROUGH_TERRAINS_CFG
        # self.scene.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene.terrain_generator = ROUGH_TERRAINS_CFG  # 当前使用普通粗糙地形
        self.robot.terminate_contacts_body_names = [".*torso.*"]  # 躯干触地判定终止
        # 明确指定脚的顺序: [左脚, 右脚]，与 leg_phase 顺序一致
        # 这对于 gait_phase_contact 奖励函数正确匹配相位至关重要
        self.robot.feet_body_names = ["left_ankle_roll.*", "right_ankle_roll.*"]  # 左右脚顺序要和 leg_phase 对齐
        self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso.*"]  # 只随机化躯干质量
        
        # 高度扫描器：非对称 AC，策略盲走，价值网络拥有地形信息
        self.scene.height_scanner.enable_height_scan = True  # 开启地形高度扫描
        self.scene.height_scanner.critic_only = True  # 只给 critic，actor 保持盲走
        
        # 价值网络特权信息
        self.scene.privileged_info.enable_feet_info = True  # 足端位置 + 足端速度（12 维）
        self.scene.privileged_info.enable_feet_contact_force = True  # 接触力（6 维）
        self.scene.privileged_info.enable_root_height = True  # base 高度（1 维）
        
        # DWAQ 专用：VAE encoder 的历史观测
        # encoder 使用这些历史帧推断隐藏环境状态
        # 原版 DreamWaQ 使用 5 帧，不是 10 帧
        self.robot.dwaq_obs_history_length = 5  # DWAQ encoder 使用 5 帧历史观测
        
        # 标准 AC 历史长度；时间信息由 encoder 处理，所以这里可以是 1
        self.robot.actor_obs_history_length = 1  # 策略当前观测长度
        self.robot.critic_obs_history_length = 1  # 价值网络当前特权观测长度
        
        # 步态相位配置
        # 注意: 2026-01-15_11-21-04 模型是无步态版本 (96维观测)
        # 继续训练该模型时必须保持 enable=False，否则维度不匹配
        self.robot.gait_phase.enable = True  # 开启步态相位输入/奖励
        self.robot.gait_phase.period = 0.8  # 一个步态周期 0.8s
        self.robot.gait_phase.offset = 0.5  # 左右腿相差半个周期
        
        # ========== 域随机化配置 (方案B: 标准) ==========
        
        # 1. 动作延迟: 模拟通信/计算延迟 (0-3步 = 0-60ms @ 50Hz)
        # self.domain_rand.action_delay.enable = True
        # self.domain_rand.action_delay.params = {"max_delay": 3, "min_delay": 0}
        
        # # 2. 更宽的摩擦力范围: 模拟不同地面材质 (瓷砖/木地板/地毯等)
        # self.domain_rand.events.physics_material.params["static_friction_range"] = (0.2, 1.25)
        # self.domain_rand.events.physics_material.params["dynamic_friction_range"] = (0.15, 1.0)
        
        # # 3. 质心偏移随机化: 模拟负载偏移 (±3cm)
        # self.domain_rand.events.randomize_com = EventTerm(
        #     func=isaaclab_events.randomize_rigid_body_com,
        #     mode="startup",
        #     params={
        #         "asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*"),
        #         "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        #     },
        # )
        
        # 4. 执行器增益随机化: 模拟电机差异 (±20%)
        self.domain_rand.events.randomize_actuator_gains = EventTerm(
            func=isaaclab_events.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.8, 1.2),  # ±20% Kp
                "damping_distribution_params": (0.8, 1.2),    # ±20% Kd
                "operation": "scale",
                "distribution": "uniform",
            },
        )  # startup 时随机化所有关节 PD 增益
        
        # ========== 方案C 域随机化 (待后续开启) ==========
        # 关节阻尼/摩擦随机化 - 暂时禁用
        # 外力扰动 - 暂时禁用


@configclass  
class G1DwaqAgentCfg(BaseAgentCfg):  # g1_dwaq 的训练器/策略/算法配置
    """
    G1 DWAQ 智能体配置。
    
    使用 DWAQOnPolicyRunner 和 ActorCritic_DWAQ 策略。
    策略包含：
    - VAE encoder：从历史观测中提取隐状态
    - Actor 网络：使用观测 + 隐变量
    - Critic 网络：使用特权观测
    - Decoder：重建观测，用于 VAE 损失
    
    训练时在标准 PPO 损失上额外加入自编码器损失：
    - 速度估计损失：预测速度和真实速度之间的 MSE
    - 重建损失：decoded observation 和真实 observation 之间的 MSE
    - KL 散度：β-VAE 对隐空间的正则项
    
    DWAQ 结构参数：
    - cenet_out_dim：encoder 输出维度 = velocity_dim(3) + latent_dim(16) = 19
    - encoder 预测 3 维速度和 16 维隐变量表示
    - 隐变量会和观测拼接后作为 actor 输入
    """
    experiment_name: str = "g1_dwaq"  # 日志目录 logs/g1_dwaq
    wandb_project: str = "g1_dwaq"  # wandb 项目名
    runner_class_name: str = "DWAQOnPolicyRunner"  # train.py 会用这个名字创建训练器

    def __post_init__(self):
        super().__post_init__()  # 先加载 BaseAgentCfg 默认训练参数
        
        # 使用带 VAE encoder 的 ActorCritic_DWAQ 策略
        self.policy.class_name = "ActorCritic_DWAQ"  # 使用带 VAE encoder 的 actor-critic 策略
        self.policy.init_noise_std = 1.0  # 增强早期探索（原版 DreamWaQ 默认值）
        self.policy.actor_hidden_dims = [512, 256, 128]  # 策略 MLP 宽度
        self.policy.critic_hidden_dims = [512, 256, 128]  # 价值网络 MLP 宽度
        
        # DWAQ encoder 输出维度：velocity(3) + latent(16) = 19
        # 这是 DWAQ 结构里的关键参数
        self.policy.cenet_out_dim = 19  # encoder 输出 3 维速度估计 + 16 维隐变量
        
        # 使用 DWAQPPO 算法：PPO + 自编码器损失
        self.algorithm.class_name = "DWAQPPO"  # PPO + VAE 重建/速度估计损失
        # 对齐原版 DreamWaQ 的熵系数，默认值是 0.005
        self.algorithm.entropy_coef = 0.01  # 熵奖励，鼓励探索
