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

from typing import TYPE_CHECKING, Tuple

from rsl_rl.env import VecEnv

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnvConfig
    from legged_lab.envs.base.base_env_config import BaseAgentConfig


class TaskRegistry:
    def __init__(self):
        # task_classes 保存任务名到环境类的映射，例如：
        # "g1_dwaq" -> G1DwaqEnv
        self.task_classes = {}

        # env_cfgs 保存任务名到环境配置对象的映射，例如：
        # "g1_dwaq" -> G1DwaqEnvCfg()
        self.env_cfgs = {}

        # train_cfgs 保存任务名到训练/智能体配置对象的映射，例如：
        # "g1_dwaq" -> G1DwaqAgentCfg()
        self.train_cfgs = {}

    def register(self, name: str, task_class: VecEnv, env_cfg: "BaseEnvConfig", train_cfg: "BaseAgentConfig"):
        # 注册一个任务。train.py 里的 --task 参数必须和这里的 name 完全一致。
        # 注册后，训练入口才能根据任务名找到环境类、环境配置和训练配置。
        self.task_classes[name] = task_class
        self.env_cfgs[name] = env_cfg
        self.train_cfgs[name] = train_cfg

    def get_task_class(self, name: str) -> VecEnv:
        # 根据任务名取出环境类；train.py 会随后调用 env_class(env_cfg, headless) 创建环境实例。
        return self.task_classes[name]

    def get_cfgs(self, name) -> Tuple["BaseEnvConfig", "BaseAgentConfig"]:
        # 根据任务名取出配置对象。
        # 返回值顺序是 env_cfg, train_cfg，对应 train.py 里的 env_cfg, agent_cfg。
        train_cfg = self.train_cfgs[name]
        env_cfg = self.env_cfgs[name]
        return env_cfg, train_cfg


# 全局任务注册表。
# legged_lab.envs.__init__ 被导入时，会把所有支持的任务注册到这个对象里。
task_registry = TaskRegistry()
