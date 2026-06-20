"""DWAQ 专属观测函数。

目前只包含 `phase_dwaq`——4 维步态相位编码，左右腿各 sin/cos。
"""

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def phase_dwaq(
    env: ManagerBasedRlEnv,
    period: float,
    offset: float,
    command_name: str,
) -> torch.Tensor:
    """返回 4 维步态相位 [sin_left, cos_left, sin_right, cos_right]。

    - 左腿使用全局进度 (episode_length_buf * step_dt)。
    - 右腿在此基础上加 offset（例如 0.5 表示左右反相）。
    - 站立环境（command norm < 0.1）输出全零。
    """
    global_phase = (env.episode_length_buf * env.step_dt) % period / period  # [B]
    left_phase = global_phase
    right_phase = (global_phase + offset) % 1.0

    phase = torch.zeros(env.num_envs, 4, device=env.device)
    phase[:, 0] = torch.sin(left_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(left_phase * torch.pi * 2.0)
    phase[:, 2] = torch.sin(right_phase * torch.pi * 2.0)
    phase[:, 3] = torch.cos(right_phase * torch.pi * 2.0)

    command = env.command_manager.get_command(command_name)
    stand_mask = torch.linalg.norm(command, dim=1) < 0.1
    phase = torch.where(stand_mask.unsqueeze(1), torch.zeros_like(phase), phase)
    return phase
