# CONTEXT — G1 双足机器人强化学习训练

## 实体

| Term | 定义 |
|------|------|
| **G1** | Unitree G1 人形机器人，29 自由度（双腿 12 + 双臂 14 + 腰部 3） |
| **Actor** | 策略网络，接收观测输出动作。部署时使用 |
| **Critic** | 价值网络，训练时估计状态价值。接收特权信息，部署时丢弃 |
| **Privileged observation** | 仅在训练时对 Critic 可见的信息（地形高度、真实速度、接触力），Actor 不可见。缩小 sim2real gap |

## 环境

| Term | 定义 |
|------|------|
| **mjlab** | 基于 MuJoCo MJLabs API 的强化学习训练框架，本项目的主训练平台 |
| **Isaac Sim** | NVIDIA Isaac Lab，基于 PhysX 的高保真仿真器。DWAQ 最初在此实现 |
| **ManagerBasedRlEnvCfg** | mjlab 的环境配置根结构，聚合 scene / observations / actions / rewards / events / terminations / curriculum |

## 任务

| Term | 定义 |
|------|------|
| **Velocity task** | 速度跟踪任务：策略接收 vx/vy/yaw 指令，控制机器人按指令移动 |
| **Blind walking**（盲走） | 策略不使用外部地形传感器（激光雷达、深度图、高度扫描），仅靠本体感觉（IMU + 关节编码器）在崎岖地形行走 |
| **Terrain scanning**（地形扫描） | 通过射线投射获取机身周围地形高度，187 维。盲走时 Actor 不接收此项 |

## 算法

| Term | 定义 |
|------|------|
| **DWAQ** | Deep Variational Autoencoder for Walking。使用 β-VAE 编码器从本体感觉历史推断隐环境状态，实现盲走 |
| **DWAQ Encoder** | β-VAE 编码器，输入 5 帧本体感觉历史（500 维），输出速度估计（3 维）+ latent code（16 维） |
| **Asymmetric Actor-Critic** | Actor 接收有限观测（盲走），Critic 接收特权观测（含地形信息）。训练时 Critic 辅助 Actor，部署时只保留 Actor |
| **Standard PPO** | 标准 PPO 算法，Phase 1 使用。无 VAE 损失 |
| **DWAQPPO** | PPO + VAE 重建损失 + 速度估计 MSE + KL 散度。Phase 2 使用 |

## 地形

| Term | 定义 |
|------|------|
| **ROUGH_TERRAINS_CFG** | 10×20 地形网格，含 7 种地形类型（平地、台阶、斜坡、随机粗糙、正弦波等） |
| **Terrain curriculum** | 地形课程：表现好的环境逐步分配到更难的地形等级 |
| **Plane terrain** | 无限大平面，无高低起伏。用于 flat 配置 |

## Phase（步态相位）

| Term | 定义 |
|------|------|
| **Gait phase** | 步态周期内的相位 [0, 1)，用 sin/cos 编码送入网络，作为行走节拍器 |
| **Phase offset** | 左右腿相位差。0.5 = 交替步态（一腿支撑一腿摆动） |

## Domain Randomization

| Term | 定义 |
|------|------|
| **Domain randomization** | 在训练中随机化物理参数（摩擦力、质心、编码器偏置、推搡），增强策略鲁棒性，缩小 sim2real gap |
| **Foot friction** | 脚底与地面之间的摩擦系数随机化 |
| **Base COM** | 机身质心位置随机偏移，模拟负载变化 |
| **Encoder bias** | 关节编码器偏置随机化，模拟传感器误差 |
