"""Unitree G1 机器人的常量与配置。"""

from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import (
  ElectricActuator,
  reflected_inertia_from_two_stage_planetary,
)
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

# MJCF 资源相关。

G1_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
)
assert G1_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  # 从 xmls 同级的 assets 目录收集网格等二进制资源
  assets: dict[str, bytes] = {}
  update_assets(assets, G1_XML.parent / "assets", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  # 读取 MuJoCo 模型，并替换其中的 assets 引用
  spec = mujoco.MjSpec.from_file(str(G1_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


# 执行器配置。

# 电机参数，来自 Unitree 官方资料。
ROTOR_INERTIAS_5020 = (
  0.139e-4,
  0.017e-4,
  0.169e-4,
)
GEARS_5020 = (
  1,
  1 + (46 / 18),
  1 + (56 / 16),
) 
#先用电机转子惯量 ROTOR_INERTIAS_* 和齿轮比 GEARS_* 算出 ARMATURE_*
ARMATURE_5020 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_5020, GEARS_5020
)

ROTOR_INERTIAS_7520_14 = (
  0.489e-4,
  0.098e-4,
  0.533e-4,
)
GEARS_7520_14 = (
  1,
  4.5,
  1 + (48 / 22),
)
ARMATURE_7520_14 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_14, GEARS_7520_14
)

ROTOR_INERTIAS_7520_22 = (
  0.489e-4,
  0.109e-4,
  0.738e-4,
)
GEARS_7520_22 = (
  1,
  4.5,
  5,
)
ARMATURE_7520_22 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_22, GEARS_7520_22
)

ROTOR_INERTIAS_4010 = (
  0.068e-4,
  0.0,
  0.0,
)
GEARS_4010 = (
  1,
  5,
  5,
)
ARMATURE_4010 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_4010, GEARS_4010
)

ACTUATOR_5020 = ElectricActuator(
  reflected_inertia=ARMATURE_5020,
  velocity_limit=37.0,
  effort_limit=25.0,
)
ACTUATOR_7520_14 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_14,
  velocity_limit=32.0,
  effort_limit=88.0,
)
ACTUATOR_7520_22 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_22,
  velocity_limit=20.0,
  effort_limit=139.0,
)
ACTUATOR_4010 = ElectricActuator(
  reflected_inertia=ARMATURE_4010,
  velocity_limit=22.0,
  effort_limit=5.0,
)


# 一个标准二阶系统来理解。在关节附近，位置控制常被近似成：J * q¨ + D * q˙ + K * (q - q_ref) = 0
# J：等效转动惯量，这里用 ARMATURE_*

# 二阶系统的两个经典参数是： 自然频率 和 阻尼比
#  角频率 wn = wn = 2πf
NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz  自然频率 wn：  wn = sqrt(K / J)
DAMPING_RATIO = 2.0     #阻尼比 zeta：  zeta = D / (2 * sqrt(K * J))

#   wn = sqrt(K / J) ->  K = J * wn^2
STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2
# zeta = D / (2 * sqrt(K * J)) ->  D = 2 * zeta * J * wn
DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ



G1_ACTUATOR_5020 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_elbow_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_wrist_roll_joint",
  ),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=ACTUATOR_5020.effort_limit,
  armature=ACTUATOR_5020.reflected_inertia,
)
G1_ACTUATOR_7520_14 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
)
G1_ACTUATOR_7520_22 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_roll_joint", ".*_knee_joint"),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_22.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
)
G1_ACTUATOR_4010 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
  stiffness=STIFFNESS_4010,
  damping=DAMPING_4010,
  effort_limit=ACTUATOR_4010.effort_limit,
  armature=ACTUATOR_4010.reflected_inertia,
)

# 腰部俯仰/横滚和踝关节采用四连杆机构，每个关节等效由两个 5020 执行器驱动。
# 由于并联连杆的存在，腰和踝的等效 armature 会随构型变化。
# 这里缺少精确连杆几何，因此采用名义上的 1:1 传动比近似。
# 在这一近似下，关节的等效 armature 取两个执行器 armature 之和。
G1_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)
G1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)

# 关键帧（初始姿态）
# HOME_KEYFRAME = 默认站姿，当前实际在用
HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.8),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.35,
    ".*_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
  },
  joint_vel={".*": 0.0},
)
# KNEES_BENT_KEYFRAME = 屈膝预备姿态，当前只是预留，暂时没接入训练链路
KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.78),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)

# 碰撞配置

# 开启所有碰撞，包括自碰撞。
# 自碰撞使用 condim=1，脚部碰撞使用 condim=3。
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),#也就是只对机器人模型里专门用于碰撞的 geom 生效，不管视觉 mesh
    
  # 脚底 left_foot1_collision ... right_foot7_collision 设为 3，其他碰撞体设为 1
  # condim=3：脚底和地面接触时更完整，能处理法向接触加切向摩擦，适合“站立/走路”
  # condim=1：其他部位只做更简化的接触，主要防止穿模或自碰撞过深
  # 脚底碰撞要认真算，因为它负责支撑和摩擦
  # 身体其他部位碰撞只做简化处理，够用就行
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

# 除脚部之外禁用所有碰撞。
# 脚部使用 condim=3，其他碰撞体全部关闭。
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot[1-7]_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

# 汇总机器人配置

G1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_g1_robot_cfg() -> EntityCfg:
  """返回一个新的 G1 机器人配置实例。

  每次都新建 `EntityCfg`，避免多个环境或配置对象共享同一实例后，
  发生原地修改而互相污染。
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=G1_ARTICULATION,
  )


# 定义一个空字典，key 是关节名，value 是该关节的动作缩放系数
G1_ACTION_SCALE: dict[str, float] = {}
# 遍历 G1 机器人所有的执行器（电机/关节）
for a in G1_ARTICULATION.actuators:
  # 确保这个执行器是“位置控制执行器”配置
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit  # 电机最大输出能力
  s = a.stiffness  # 位置控制刚度
  names = a.target_names_expr  # 这个执行器负责的关节名模式（可能多个）
  # 动作缩放依赖 effort_limit，因此这里要求其不能为空。
  assert e is not None
  # 按经验式 0.25 * effort / stiffness 计算动作幅度。
  # 这样不同关节会根据各自电机能力得到不同的目标位置缩放。
  for n in names:
    #所以如果电机最大只能出 e 这么大力矩，那么最大还能“线性顶住”的误差大概就是：
    # q_err = q_target - q_now -> e = s * q_err_max  ->  q_err_max = e / s
    # 这就是 q_err_max ≈ e / s 的来源,直观理解：
    #  如果 s 很大，控制器很硬,一点点角度误差就会产生很大,力矩那么允许的安全误差就很小
    # 如果 e 很大，电机更有劲,那么能承受更大的角度误差
    # e / s 决定“在打满力矩之前，大概能容忍多大目标偏差”  -> e/s 反映角度偏差容忍度
    # 0.25 * e / s -> 因为:
    # 1.工程上不会把动作范围直接顶到极限，而是只取 1/4，当作“比较安全、比较稳”的动作幅度。
    # 2.动作太大时，策略一点点输出波动就会导致很大力矩变化，训练更难稳定。
    G1_ACTION_SCALE[n] = 0.25 * e / s


    # 总结就是： e/s 是关节位置理论上能人忍受的最大偏差；
    #          0.25 *     就是只取其的1/4,避免力矩太大、波动太大、让RL更容易学

if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_g1_robot_cfg())

  viewer.launch(robot.spec.compile())
