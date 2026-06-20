from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_rough_env_cfg,
)
from .rl_cfg import unitree_g1_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Unitree-G1",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-G1",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# DWAQ 盲走训练（Actor 纯本体感觉 + DWAQ reward 体系）
try:
  from src.tasks.velocity.config.g1.g1_dwaq_env_cfg import (
    unitree_g1_dwaq_env_cfg,
    unitree_g1_dwaq_flat_env_cfg,
  )
  register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-Unitree-G1-DWAQ",
    env_cfg=unitree_g1_dwaq_env_cfg(),
    play_env_cfg=unitree_g1_dwaq_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
  register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Unitree-G1-DWAQ",
    env_cfg=unitree_g1_dwaq_flat_env_cfg(),
    play_env_cfg=unitree_g1_dwaq_flat_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
except ImportError:
  pass  # src 不在导入路径上时不注册
