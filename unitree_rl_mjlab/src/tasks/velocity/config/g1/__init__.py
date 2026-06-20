"""注册 Unitree G1 的速度任务。"""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_rough_env_cfg,
)
from .g1_dwaq_env_cfg import unitree_g1_dwaq_env_cfg
from .rl_cfg import unitree_g1_ppo_runner_cfg

# 导入本模块时立即注册 G1 崎岖地形速度任务。
register_mjlab_task(
  task_id="Unitree-G1-Rough",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# 命令 `python scripts/train.py Unitree-G1-Flat ...` 会命中这里注册的 task_id。
register_mjlab_task(
  task_id="Unitree-G1-Flat",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# DWAQ 盲走训练：Actor 纯本体感觉，Critic 特权高度扫描，DWAQ reward 体系。
register_mjlab_task(
  task_id="Unitree-G1-DWAQ",
  env_cfg=unitree_g1_dwaq_env_cfg(),
  play_env_cfg=unitree_g1_dwaq_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
