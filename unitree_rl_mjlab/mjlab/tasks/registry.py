"""Task registry system for managing environment registration and creation."""

from copy import deepcopy
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlBaseRunnerCfg


@dataclass
class _TaskCfg:
  env_cfg: ManagerBasedRlEnvCfg
  play_env_cfg: ManagerBasedRlEnvCfg
  rl_cfg: RslRlBaseRunnerCfg
  runner_cls: type | None


# Private module-level registry: task_id -> task config.
_REGISTRY: dict[str, _TaskCfg] = {}


def register_mjlab_task(
  task_id: str,
  env_cfg: ManagerBasedRlEnvCfg,
  play_env_cfg: ManagerBasedRlEnvCfg,
  rl_cfg: RslRlBaseRunnerCfg,
  runner_cls: type | None = None,
) -> None:
  """Register an environment task.

  Args:
    task_id: Unique task identifier (e.g., "Mjlab-Velocity-Rough-Unitree-Go1").
    env_cfg: Environment configuration used for training.
    play_env_cfg: Environment configuration in "play" mode.
    rl_cfg: RL runner configuration.
    runner_cls: Optional custom runner class. If None, uses OnPolicyRunner.
  """
  # 各任务包在导入时会调用这个函数，把自己的：
  # - 训练环境配置 env_cfg
  # - play 环境配置 play_env_cfg
  # - RL 配置 rl_cfg
  # - 可选专用 runner_cls
  # 注册到全局表里，供 `scripts/train.py` 后续按 task_id 查找。
  if task_id in _REGISTRY:
    raise ValueError(f"Task '{task_id}' is already registered")
  _REGISTRY[task_id] = _TaskCfg(env_cfg, play_env_cfg, rl_cfg, runner_cls)


def list_tasks() -> list[str]:
  """List all registered task IDs."""
  # `scripts/train.py` 第一次解析命令行时，会先调用这里拿到所有 task_id，
  # 然后用第一个位置参数（例如 `Unitree-G1-Flat`）在这里面做选择。
  return sorted(_REGISTRY.keys())


def load_env_cfg(task_name: str, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Load environment configuration for a task.

  Returns a deep copy to prevent mutation of the registered config.
  """
  # 返回深拷贝而不是原对象，避免命令行覆盖配置时把“注册表里的模板”
  # 直接改坏，影响后续别的实验或别的 task 查询。
  return deepcopy(
    _REGISTRY[task_name].env_cfg if not play else _REGISTRY[task_name].play_env_cfg
  )


def load_rl_cfg(task_name: str) -> RslRlBaseRunnerCfg:
  """Load RL configuration for a task.

  Returns a deep copy to prevent mutation of the registered config.
  """
  return deepcopy(_REGISTRY[task_name].rl_cfg)


def load_runner_cls(task_name: str) -> type | None:
  """Load the runner class for a task.

  If None, the default OnPolicyRunner will be used.
  """
  # 例如 `Unitree-G1-Flat` 会在这里取到 `VelocityOnPolicyRunner`。
  # 如果某个任务没有注册专用 runner，这里就返回 None，
  # `scripts/train.py` 会回退到通用的 `MjlabOnPolicyRunner`。
  return _REGISTRY[task_name].runner_cls
