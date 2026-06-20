# Unitree G1 崎岖地形训练：观测、网络、奖励对比

`unitree_rl_mjlab` (Mujoco) vs `G1DWAQ_Lab/TienKung-Lab` (Isaac Lab)。

---

## 1. 观测维度与组成

### 1.1 Mujoco 侧 (unitree_rl_mjlab)

Actor 和 Critic **共享**大部分观测，Critic 多 15 维特权信息。两方都有 height_scan（**对称 AC**）。

```
actor_obs (285)
├─ base_ang_vel           3    机体角速度
├─ projected_gravity      3    重力在机体系分量
├─ command                3    速度指令 [vx, vy, yaw_rate]
├─ phase                  2    步态相位 (sin, cos)
├─ joint_pos             29    关节位置 (相对默认值)
├─ joint_vel             29    关节速度
├─ last_action           29    上一帧动作
└─ height_scan          187    地形高度 (17×11 grid, 0.1m res)
                              ↑ Actor 可读

critic_obs (300) = actor_obs(285) + 15 特权
├─ [actor_obs 全部 285 维]
├─ base_lin_vel           3    机体线速度               ★特权
├─ foot_height            2    左右脚离地高度             ★特权
├─ foot_air_time          2    左右脚滞空时间             ★特权
├─ foot_contact           2    左右脚触地标记             ★特权
└─ foot_contact_forces    6    左右脚 3D 接触力(3+3)     ★特权
```

**AC 对称性**：Actor 能看到 height_scan，critic 仅多了 15 维足端/速度特权信息。

---

### 1.2 Isaac Lab DWAQ 侧 (G1DWAQ_Lab)

**非对称 AC**：Actor 盲走，Critic 拥有大量特权信息。Actor 额外通过 VAE encoder 从历史观测推断隐状态。

```
actor_obs (100)
├─ ang_vel                3    机体角速度
├─ projected_gravity      3    重力在机体系分量
├─ command                3    速度指令 [vx, vy, yaw_rate]
├─ joint_pos             29    关节位置 (相对默认值)
├─ joint_vel             29    关节速度
├─ last_action           29    上一帧动作
├─ sin(leg_phase)         2    左右腿相位正弦
└─ cos(leg_phase)         2    左右腿相位余弦
                              ↑ 不含 height_scan（盲走）

privileged_obs (124) = actor_obs(100) + 24 特权
├─ actor_obs            100    全部策略观测
├─ root_lin_vel           3    机体线速度               ★特权
├─ feet_contact           2    左右脚触地标记            ★特权
├─ feet_pos_in_body       6    机体系左右脚位置(3+3)     ★特权
├─ feet_vel_in_body       6    机体系左右脚速度(3+3)     ★特权
├─ feet_contact_force     6    左右脚 3D 接触力(3+3)    ★特权
└─ root_height            1    基座世界系高度            ★特权

critic_obs (311) = privileged_obs(124) + height_scan(187)
├─ privileged_obs       124
└─ height_scan          187    187 点地形高度            ★Critic 独有
                              ↑ Actor 永远不可见
```

**AC 非对称性总结**：

| 信息 | Actor | Critic |
|------|:-----:|:------:|
| 关节状态 (29+29) | ✓ | ✓ |
| 重力/角速度 (3+3) | ✓ | ✓ |
| 速度命令 (3) | ✓ | ✓ |
| 历史动作 (29) | ✓ | ✓ |
| 步态相位 (4) | ✓ | ✓ |
| **线速度 (3)** | ✗ (VAE 推断) | ✓ |
| **足端位置 (6)** | ✗ | ✓ |
| **足端速度 (6)** | ✗ | ✓ |
| **接触力 (6)** | ✗ | ✓ |
| **足端触地 (2)** | ✗ | ✓ |
| **基座高度 (1)** | ✗ | ✓ |
| **height_scan (187)** | ✗ | ✓ |

### 1.3 观测对比总表

| 维度 | Mujoco | DWAQ |
|------|--------|------|
| Actor 输入维数 | **285** (98+187) | **119** (100+19 code) |
| Critic 输入维数 | **300** (285+15) | **311** (124+187) |
| Actor 可见 height_scan | ✓ | ✗ |
| Critic 可见 height_scan | ✓ | ✓ |
| 特权信息维数 | 15 | 24 (+187 scan) |
| AC 架构 | 对称 | 非对称 |
| 步态表示 | phase(sin,cos) 2维 | leg_phase(sin,cos)×2 4维 |
| 观测历史 | 默认 >1 帧 (CircularBuffer) | Actor 1帧 + Encoder 5帧 |
| 观测归一化 | EmpiricalNormalization | 无 (Identity) |
| 速度信息来源 | Actor 直接读历史 | Encoder 从 5 帧推断 velocity(3) |

---

## 2. 网络结构

### 2.1 Mujoco 侧：两个独立 MLP

```
Actor (MLPModel)                       Critic (MLPModel)
─────────────────────                  ─────────────────────
Input: 285                              Input: 300
  │                                       │
  ▼                                       ▼
EmpiricalNormalization                  EmpiricalNormalization
  │                                       │
  ▼                                       ▼
Linear(285→512)+ELU                     Linear(300→512)+ELU
Linear(512→256)+ELU                     Linear(512→256)+ELU
Linear(256→128)+ELU                     Linear(256→128)+ELU
  │                                       │
  ▼                                       ▼
Linear(128→29)                          Linear(128→1)
  │                                       │
  ▼                                       ▼
Gaussian(mean, std)                     V(s) 确定性值
  │
  ▼
action ~ N(mean, std²)
std: 可学习参数, scalar, init=1.0
```

**参数数估算**：
- Actor：285×512 + 512×256 + 256×128 + 128×29 ≈ **313K**
- Critic：300×512 + 512×256 + 256×128 + 128×1 ≈ **317K**
- 总计：~**630K**

### 2.2 Isaac Lab DWAQ 侧：ActorCritic_DWAQ（四子网络）

```
┌──── Encoder (VAE) ────┐
│ Input: 500 (5帧×100)   │
│ Linear(500→128)+ELU    │
│ Linear(128→64)+ELU     │
│         │              │
│    ┌────┴────┐         │
│    ▼         ▼         │
│ vel分支    latent分支   │
│ mean(3)    mean(16)    │
│ logvar(3)  logvar(16)  │
│    │         │         │
│    ▼         ▼         │
│ code_vel(3)  code_lat(16)
│    └────┬────┘         │
│         ▼              │
│   code(19)             │
└─────────┬──────────────┘
          │
     ┌────┴────────────┐
     ▼                 ▼
┌─ Actor ──────┐  ┌─ Decoder ───┐
│ In: 119      │  │ In: 19      │
│   obs(100)   │  │             │
│  +code(19)   │  │ 64+ELU      │
│              │  │ 128+ELU     │
│ 512+ELU      │  │             │
│ 256+ELU      │  │ Out: 100    │
│ 128+ELU      │  │ (重建obs)    │
│              │  └─────────────┘
│ Out: 29      │
│ std: scalar  │
└──────────────┘

┌─ Critic ─────────────┐
│ In: 311              │
│ 512+ELU              │
│ 256+ELU              │
│ 128+ELU              │
│                      │
│ Out: 1 (V(s))        │
└──────────────────────┘
```

**参数数估算**：
- Encoder：500×128 + 128×64 + (64×3+64×3)×2 ≈ **73K**
- Actor：119×512 + 512×256 + 256×128 + 128×29 ≈ **228K**
- Critic：311×512 + 512×256 + 256×128 + 128×1 ≈ **323K**
- Decoder：19×64 + 64×128 + 128×100 ≈ **22K**
- 总计：~**646K**

### 2.3 网络对比总表

| 维度 | Mujoco | DWAQ |
|------|--------|------|
| 网络结构 | 2 个独立 MLPModel | 1 个 ActorCritic_DWAQ (4子网络) |
| Actor 隐层 | [512, 256, 128] | [512, 256, 128] |
| Critic 隐层 | [512, 256, 128] | [512, 256, 128] |
| Encoder 隐层 | — | [128, 64] |
| Decoder 隐层 | — | [64, 128] |
| Actor 输入 | 285 | 119 |
| Critic 输入 | 300 | 311 |
| Encoder 输入 | — | 500 |
| 输出分布 | Gaussian(scalar std) | Gaussian(scalar std) |
| 激活函数 | ELU | ELU |
| 总参数量 | ~630K | ~646K |
| 观测归一化 | ✓ EmpiricalNormalization | ✗ Identity |

---

## 3. 奖励函数

### 3.1 Mujoco 侧：16 项奖励

```
训练用 (全部启用):
────────────────────────────────────────────────────────────
  奖励项                    权重        说明
────────────────────────────────────────────────────────────
  track_linear_velocity     1.0        追踪线速度命令 (xy)
  track_angular_velocity    1.0        追踪角速度命令 (z)
  body_orientation_l2      -1.0        躯干倾斜惩罚
  pose                      1.0        关节姿态跟随 (可变 std)
  body_ang_vel             -0.05       躯体角速度惩罚
  angular_momentum         -0.025      角动量惩罚
  is_terminated          -200.0        摔倒终止惩罚
  joint_acc_l2           -2.5e-7       关节加速度平滑
  joint_pos_limits       -10.0         关节限位惩罚
  action_rate_l2          -0.05        动作变化率平滑
  foot_gait                0.5         步态相位接触奖励
  foot_clearance          -1.0         摆动脚离地高度
  foot_slip               -0.25        脚底打滑惩罚
  soft_landing            -1e-3        软着陆奖励
  stand_still             -1.0         静止时保持姿态
────────────────────────────────────────────────────────────
```

**姿态跟随 `pose` 的细节**（Mujoco 独有设计）：
- 三组 std，按速度切换：
  - `std_standing`：全部关节 0.05（静止时严格保持默认姿态）
  - `std_walking`：hip_pitch/knee=0.5, hip_roll/yaw=0.15, ankle_pitch=0.15, ankle_roll=0.1, waist=0.15, arms=0.1-0.15, wrist=0.1
  - `std_running`：walking 的 ~1.5-2x（允许更大运动范围）
- 切换阈值：速度 < 0.1m/s → standing, < 1.5m/s → walking, ≥ 1.5m/s → running

### 3.2 Isaac Lab DWAQ 侧：21 项奖励

```
训练用 (全部启用):
────────────────────────────────────────────────────────────
  奖励项                       权重        说明
────────────────────────────────────────────────────────────
  track_lin_vel_xy_exp         2.0        追踪 xy 线速度 (指数, std=0.5)
  track_ang_vel_z_exp          2.0        追踪 z 角速度 (指数, std=0.5)
  lin_vel_z_l2                -1.0        惩罚身体上下窜动
  ang_vel_xy_l2               -0.05       惩罚横滚/俯仰方向角速度
  body_orientation_l2         -2.0        躯干姿态偏离惩罚
  flat_orientation_l2         -1.0        整体倾斜惩罚
  termination_penalty        -200.0        摔倒/终止惩罚
  energy                     -1e-3        能耗惩罚
  dof_acc_l2               -2.5e-7        关节加速度平滑
  action_rate_l2             -0.01        动作变化率平滑
  undesired_contacts          -1.0        非脚部接触地面惩罚
  fly                         -1.0        双脚离地惩罚
  feet_air_time               0.15        合理摆动时间奖励 (阈值0.4)
  feet_slide                 -0.25        脚底打滑惩罚
  feet_force                -3e-3         过大足端接触力惩罚 (>500N)
  feet_too_near              -2.0         双脚距离过近 (<0.2m)
  feet_stumble               -2.0         脚撞到障碍/绊脚惩罚
  dof_pos_limits             -2.0         关节接近限位惩罚
  joint_deviation_hip        -0.3         髋关节偏航/横滚偏离
  joint_deviation_ankle      -0.2         踝关节偏离
  joint_deviation_arms       -0.2         上肢和腰部偏离
  joint_deviation_legs       -0.02        腿部主驱轻微约束

DWAQ 专属:
────────────────────────────────────────────────────────────
  alive                       0.15        存活奖励 (小权重, 避免偷懒站立)
  idle_penalty               -2.0         有移动命令但静止 → 惩罚
  gait_phase_contact          0.2         左右脚按相位触地/摆动
  feet_swing_height          -0.2         控制摆动脚高度 (target=0.08m)
────────────────────────────────────────────────────────────
```

### 3.3 奖励函数核心差异

| 维度 | Mujoco (16项) | DWAQ (21项) |
|------|:------------:|:-----------:|
| **速度追踪** | 线性项, w=1.0 | 指数项, w=**2.0** (防偷懒) |
| **姿态控制** | pose 单一项 (三档 std 型) | 5 个独立关节偏差项 |
| **偷懒对策** | stand_still(-1.0) | idle_penalty(-2.0) + alive(0.15) |
| **步态控制** | foot_gait(0.5) | gait_phase_contact(0.2) + feet_swing_height(-0.2) |
| **足端精细控制** | foot_clearance + foot_slip + soft_landing | feet_air_time + feet_slide + feet_force + feet_too_near + feet_stumble |
| **角动量** | angular_momentum(-0.025) | 无 |
| **上肢约束** | 无独立项 | joint_deviation_arms(-0.2) 专门约束 |
| **终止惩罚** | -200.0 | -200.0 |
| **能耗** | 无 | energy(-1e-3) |

**关键设计取舍**：

- **Mujoco** 用一个 `pose` 奖励（三档 std）优雅地处理多速度下的姿态控制；**DWAQ** 拆成 5 个独立关节偏差项，允许更精细的逐关节权重调节
- **DWAQ** 的速度追踪权重是 Mujoco 的 **2 倍**，因为盲走缺乏地形信息、更容易陷入"站立不动"的偷懒策略
- **DWAQ** 独有的 `idle_penalty` 直接惩罚"有命令但不动"，配合 `alive` 的小权重，形成"动起来→赚奖励，不动→扣分"的激励机制
- **Mujoco** 多了 `soft_landing` 和 `angular_momentum`，前者缓冲着地冲击，后者抑制不必要的身体旋转
- **DWAQ** 的足端惩罚项数远多于 Mujoco（5 vs 1），反映盲走对足端控制的更高要求
