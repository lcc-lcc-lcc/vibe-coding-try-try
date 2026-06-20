"""Unitree G1 速度任务的强化学习配置。"""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def unitree_g1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """创建 Unitree G1 速度任务的 PPO runner 配置。"""
  # 这里定义的是“怎么训练”：
  # - actor / critic 网络结构
  # - PPO 超参数
  # - 日志目录名、保存周期、最大迭代数等
  # 真正启动训练仍由 `scripts/train.py` 完成。
  return RslRlOnPolicyRunnerCfg(
    # actor 输出动作分布参数，这里采用 3 层 MLP + 高斯策略。
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128), # 对于平地任务，最终输出 mlp_output_dim = 29，输入是 mlp_input_dim = 98
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    # critic 评估状态价值，结构与 actor 类似，但不需要动作分布配置。
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    # PPO 核心超参数。
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    # experiment_name 决定日志根目录，例如 logs/rsl_rl/g1_velocity
    experiment_name="g1_velocity",
    # 每 100 次迭代保存一次模型；每个环境每轮先采样 24 步。
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
  )
