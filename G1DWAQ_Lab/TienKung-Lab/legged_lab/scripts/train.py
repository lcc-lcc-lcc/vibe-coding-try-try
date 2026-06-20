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

import argparse

# Isaac Lab 的 AppLauncher 负责启动 Omniverse / Isaac Sim 应用。
# 注意：很多 Isaac Lab 相关模块需要在仿真应用启动后再导入，
# 所以下面会先解析命令行参数、创建 AppLauncher，然后再导入 torch/env 等训练模块。
from isaaclab.app import AppLauncher

from legged_lab.utils import task_registry
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner, DWAQOnPolicyRunner

# 本地导入
import legged_lab.utils.cli_args as cli_args  # isort: skip

# 创建命令行参数解析器。
# VS Code launch.json 里的参数会在这里被解析，例如：
# --task=g1_dwaq --max_iterations=10000 --num_envs=64
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")

# 这里是本训练脚本自己关心的参数。
# --task 决定要训练哪个任务，它会映射到 envs/__init__.py 里注册的环境类和配置类。
parser.add_argument("--task", type=str, default=None, help="Name of the task.")

# --num_envs 会覆盖环境配置里的并行环境数量。
# 调试时通常设小一点，例如 64；正式训练通常会设大，例如 4096。
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")

# --seed 控制环境和训练的随机种子，便于复现实验。
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")

# 注入 RSL-RL 训练相关参数，例如：
# --max_iterations、--resume、--load_run、--checkpoint、--device 等。
# 这些参数最后会合并进 agent_cfg。
cli_args.add_rsl_rl_args(parser)

# 注入 Isaac Lab / AppLauncher 相关参数，例如：
# --headless、--device、--enable_cameras、分布式训练参数等。
AppLauncher.add_app_launcher_args(parser)

# parse_known_args 会把当前脚本认识的参数放进 args_cli；
# 其它未消费的参数保留在 hydra_args，方便和 Isaac Lab/Hydra 风格参数兼容。
args_cli, hydra_args = parser.parse_known_args()

# 如果任务名里带 sensor/rgb/depth，自动打开相机渲染。
# 普通 g1_dwaq 不需要相机，所以默认不会开启，能减少显存和渲染开销。
if args_cli.task and ("sensor" in args_cli.task or "rgb" in args_cli.task or "depth" in args_cli.task):
    args_cli.enable_cameras = True

# 启动 Omniverse / Isaac Sim 应用。
# 这是训练链路里非常早的关键点：后面创建环境时会依赖这个 simulation_app。
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 从这里开始再导入训练、环境、IO 等模块。
# 这样可以避免某些 Isaac/Omniverse 模块在 AppLauncher 初始化前被过早加载。
import os
from datetime import datetime

import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils.cli_args import update_rsl_rl_cfg

# 允许 NVIDIA TensorFloat-32 加速矩阵乘法和 cuDNN。
# 对强化学习训练通常能提升速度；精度要求特别严格时才需要考虑关闭。
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# benchmark=False + deterministic=False 是偏训练性能的默认组合。
# 如果你需要强复现性，可以重点检查这里、seed、以及环境随机化配置。
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def train():
    # 训练器是实际执行 PPO/DWAQ 训练循环的对象。
    # g1_dwaq 的 agent_cfg.runner_class_name 是 "DWAQOnPolicyRunner"。
    runner: OnPolicyRunner | AmpOnPolicyRunner | DWAQOnPolicyRunner

    # 1. 根据 --task 选择任务。
    # 以 launch.json 当前参数为例，这里 env_class_name == "g1_dwaq"。
    env_class_name = args_cli.task

    # 2. 从全局 task_registry 里取出环境配置和智能体训练配置。
    # g1_dwaq 对应的注册位置在 legged_lab/envs/__init__.py。
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)

    # 3. 取出环境类本身。
    # g1_dwaq 对应的是 G1DwaqEnv，后面会用 env_class(env_cfg, headless) 实例化。
    env_class = task_registry.get_task_class(env_class_name)

    # 如果命令行传了 --num_envs，就覆盖配置文件里的默认并行环境数量。
    # 这一步在调试时很有用，可以把大规模训练临时降到 64 或更少。
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    # 把命令行里的 RSL-RL 参数写回 agent_cfg。
    # 例如 --max_iterations=10000 会覆盖 agent_cfg.max_iterations。
    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)

    # 环境随机种子跟随训练配置。
    # 注意：如果命令行传了 --seed，通常已经在 update_rsl_rl_cfg 里合并到 agent_cfg。
    env_cfg.scene.seed = agent_cfg.seed

    # 分布式训练场景：每个进程绑定自己的 GPU，并错开 seed，避免所有进程采样完全相同。
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # 为不同进程设置不同 seed，避免采样完全一致
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.scene.seed = seed
        agent_cfg.seed = seed

    # 4. 创建 Isaac Lab 环境。
    # 这是建议你打断点重点看的位置之一：
    # - 会进入 G1DwaqEnv / BaseEnv 初始化
    # - 会创建 scene、robot、terrain、command、reward、observation 等训练组件
    # - args_cli.headless 决定是否显示图形界面
    env = env_class(env_cfg, args_cli.headless)

    # 5. 准备日志目录。
    # g1_dwaq 的 experiment_name 来自 G1DwaqAgentCfg，默认是 "g1_dwaq"。
    # 最终路径通常类似：
    # TienKung-Lab/logs/g1_dwaq/2026-05-09_12-34-56
    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    # 每次训练用当前时间创建一个新的运行目录。
    # 如果 agent_cfg.run_name 不为空，会追加到目录名末尾，方便区分实验。
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    

    # 6. 根据配置里的 runner_class_name 创建训练器。
    # eval 能工作是因为上面已经 import 了 OnPolicyRunner/AmpOnPolicyRunner/DWAQOnPolicyRunner。
    # 对 g1_dwaq 来说，这里会得到 DWAQOnPolicyRunner。
    runner_class = eval(agent_cfg.runner_class_name)

    # 训练器内部会持有环境、算法、网络、归一化器、日志器等训练状态。
    # 如果想继续跟训练循环，下一步可以进入 runner.learn(...)。
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    # 如果 agent_cfg.resume=True，就从历史检查点恢复训练。
    # 恢复路径由 logs/<experiment_name>/<load_run>/<load_checkpoint> 组合并匹配得到。
    if agent_cfg.resume:
        # 获取历史检查点路径
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # 加载已训练模型
        runner.load(resume_path)

    # 把本次实验真正使用的环境配置和训练配置落盘。
    # 这两个 yaml 是复现实验和排查参数覆盖问题时最重要的记录。
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # 7. 开始训练主循环。
    # num_learning_iterations 控制训练迭代次数；
    # init_at_random_ep_len=True 会让初始 episode 长度随机化，避免所有环境同一时间 reset。
    # 对 g1_dwaq 来说，会进入 DWAQOnPolicyRunner.learn()：
    # env.get_observations() -> alg.act() -> env.step() -> storage -> alg.update()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    # 入口顺序：
    # 1. train() 完成环境构建、训练器构建、检查点恢复和训练
    # 2. 训练结束后关闭 simulation_app，释放 Isaac Sim/Omniverse 资源
    train()
    simulation_app.close()
