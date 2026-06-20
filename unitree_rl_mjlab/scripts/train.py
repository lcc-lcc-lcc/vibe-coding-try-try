"""使用 RSL-RL 训练强化学习策略的脚本。"""

import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import tyro


def _prefer_workspace_packages() -> Path:
  # 当通过 `python scripts/train.py ...` 启动时，Python 默认先把
  # `scripts/` 放进 sys.path[0]，仓库根目录不一定排在最前面。
  #
  # 这里显式把仓库根目录插到 sys.path 最前面，确保：
  # 1. `import mjlab` 优先导入当前仓库里的 `./mjlab`
  # 2. `import rsl_rl` 优先导入当前仓库里的 `./rsl_rl`
  # 3. 和 VS Code 里配置的 `PYTHONPATH=${workspaceFolder}:...` 保持一致
  repo_root = Path(__file__).resolve().parents[1]
  repo_root_str = str(repo_root)
  if sys.path[0] != repo_root_str:
    sys.path.insert(0, repo_root_str)
  return repo_root


REPO_ROOT = _prefer_workspace_packages()

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder


@dataclass(frozen=True)
class TrainConfig:
  # TrainConfig 对应命令行里除 task_id 之外的全部参数。
  # 例如：
  #   python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096
  # 其中 `Unitree-G1-Flat` 先决定默认 env/agent 配置，
  # 后面的 `--env.scene.num-envs=4096` 再覆盖默认值。
  #
  # 训练所需的核心配置：
  # - env: 环境（包含场景、传感器、奖励、终止条件等）
  # - agent: 算法与网络结构配置
  # 其余为可选开关，如视频录制、GPU 选择等
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  motion_file: str | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    # 根据任务 ID（如 Unitree-G1-Flat）从任务注册表读取：
    # 1. 环境配置 env_cfg
    # 2. 强化学习算法配置 rl_cfg
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  # `run_train` 是真正进入训练核心逻辑的函数：
  # 1. 确定当前进程使用的设备和随机种子
  # 2. 构建 mjlab 环境
  # 3. 用 RslRlVecEnvWrapper 适配成 rsl_rl 认识的 VecEnv
  # 4. 创建 runner 并进入 learn() 主循环
  # 1) 处理 CPU / 单卡 / 多卡训练，确定当前进程使用的设备、随机种子和 rank。
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # 让 MuJoCo 的 EGL 渲染设备与当前 CUDA 设备保持一致，
    # 避免多卡训练时渲染上下文绑错 GPU。
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # 多进程训练时对随机种子做偏移，避免所有进程采到完全相同的数据。
    seed = cfg.agent.seed + local_rank

  # 配置 PyTorch 后端，例如 cudnn / matmul / TF32 等运行选项。
  configure_torch_backends()

  # 把本进程最终确定的 seed 写回 env / agent 配置，保证日志和实际运行一致。
  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  # 通过是否存在 motion 命令来判断当前是否为 tracking 任务。
  # `Unitree-G1-Flat` 属于 velocity 任务，因此这条命令不会进入该分支；
  # 这里只是兼容同一训练脚本也能训练 tracking 任务。
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    if not cfg.motion_file:
      raise ValueError("For tracking tasks, --motion-file must be set ...")
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    if not motion_path.exists():
      raise FileNotFoundError(f"Motion file not found: {motion_path}")
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = str(motion_path)
    print(f"[INFO] Using motion file: {motion_cmd.motion_file}")

    # 如果 motion_file 已经通过其他 CLI 参数写入，这里再做一次存在性确认。
    # 例如：--env.commands.motion.motion-file=...
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")

  # 按需启用 NaN 防护；当仿真出现数值异常时，mjlab 会额外记录诊断信息。
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  # 先创建 mjlab 的原生环境对象。
  # 这一步会进一步构建 Scene / Simulation / 各类 manager。
  env = ManagerBasedRlEnv(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  # 从具体这次运行的目录回到实验根目录。
  # 例如：
  #   log_dir      = logs/rsl_rl/g1_velocity/2026-04-13_12-00-00
  #   log_root_path= logs/rsl_rl/g1_velocity
  # 断点续训时会在实验根目录下查找历史 run。
  log_root_path = log_dir.parent

  resume_path: Path | None = None
  if cfg.agent.resume:
      # 如果开启 resume，则从本地日志目录定位要恢复的 checkpoint。
      resume_path = get_checkpoint_path(
        log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
      )

  # 只允许 rank 0 录视频，避免多进程同时写同一个输出目录。
  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  # 将 mjlab 环境封装成 rsl_rl 期望的向量环境接口。
  # 从这里开始，后续 runner 会把它当作标准 VecEnv 来调用。
  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  # dataclass 转成普通 dict，便于 runner 保存配置、初始化网络和日志序列化。
  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  # 2) 根据任务加载专用 runner。
  # 对 `Unitree-G1-Flat`，这里会命中 `VelocityOnPolicyRunner`；
  # 如果某个任务没注册专用 runner，则退回通用 `MjlabOnPolicyRunner`。
  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  runner_kwargs = {}
  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  # 将当前脚本所在仓库的 git 信息写入日志，方便后续追溯训练版本。
  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))

  # 只由 rank 0 写出配置文件，避免多进程竞争写盘。
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  # 正式进入 PPO 训练循环。
  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


def launch_training(task_id: str, args: TrainConfig | None = None):
  # `launch_training` 负责训练入口的“外层调度”：
  # 1. 生成本次实验日志目录
  # 2. 根据 `--gpu-ids` 和环境变量决定是 CPU / 单卡 / 多卡
  # 3. 单卡直接调用 `run_train`，多卡则通过 torchrunx 拉起多个进程
  # 预先确定本次训练的日志目录。
  # 目录格式：
  #   logs/rsl_rl/<experiment_name>/<时间戳>[_run_name]
  # 例如 G1 平地速度任务通常是：
  #   logs/rsl_rl/g1_velocity/2026-04-13_13-11-30
  args = args or TrainConfig.from_task(task_id)

  # 多卡时会启动多个 worker，因此日志目录必须先在主进程里统一确定好。
  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  # 根据外部环境变量和 `--gpu-ids` 共同决定实际使用哪些 GPU。
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # 统一设置训练过程中依赖的环境变量。
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  # 训练时默认使用 EGL 做无头渲染。
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU 或单卡场景：直接在当前进程运行训练。
    run_train(task_id, args, log_dir)
  else:
    # 多卡场景：使用 torchrunx 启动多个训练进程。
    import torchrunx

    # torchrunx 会重定向 stdout，因此这里先初始化 logging。
    logging.basicConfig(level=logging.INFO)

    # 配置 torchrunx 日志目录，优先级如下：
    # 1. 已存在的环境变量 TORCHRUNX_LOG_DIR
    # 2. 用户传入的 --torchrunx-log-dir
    # 3. 默认使用 {log_dir}/torchrunx
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # 用户显式通过命令行指定，空字符串也视为有效值（表示禁用）。
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # 默认把多卡启动日志放到本次训练目录下。
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      # 分布式进程组初始化交给 rsl_rl 内部处理。
      backend=None,
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


def main():
  # 入口：
  # 0) 这里文件一加载就已经执行过 `_prefer_workspace_packages()`，
  #    所以当前仓库里的 `mjlab/`、`rsl_rl/` 已经优先于 site-packages。
  # 1) 先导入任务模块，注册全部 task
  # 2) 第一个 CLI 参数选择任务（如 Unitree-G1-Flat）
  # 3) 解析其余参数为 TrainConfig，并带入默认值
  import mjlab.tasks  # noqa: F401
  import src.tasks

  # 第一次解析只取出 task_id，保留剩余参数。
  # 例如命令：
  #   python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096
  # 这里会先得到：
  #   chosen_task   = "Unitree-G1-Flat"
  #   remaining_args= ["--env.scene.num-envs=4096"]
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # 第二次解析再用 chosen_task 对应的默认配置做基底，
  # 把剩余 CLI 参数覆盖进去，生成最终 TrainConfig。
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
