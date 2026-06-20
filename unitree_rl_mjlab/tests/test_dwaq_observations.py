"""测试 DWAQ 观测函数的可观测行为。"""

import torch
import pytest


# ---------------------------------------------------------------------------
# Minimal mock for ManagerBasedRlEnv — 仅暴露 phase_dwaq 需要的属性
# ---------------------------------------------------------------------------

class _MockCommandManager:
    """返回速度指令的 mock。"""
    def __init__(self, command: torch.Tensor):
        self._command = command

    def get_command(self, name: str) -> torch.Tensor:
        return self._command


class _MockEnv:
    """暴露 ManagerBasedRlEnv 中 phase_dwaq 需要的接口子集。"""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        step_dt: float,
        episode_length_buf: torch.Tensor | None = None,
        command: torch.Tensor | None = None,
    ):
        self.num_envs = num_envs
        self.device = device
        self.step_dt = step_dt
        self.episode_length_buf = (
            episode_length_buf
            if episode_length_buf is not None
            else torch.zeros(num_envs, dtype=torch.long, device=device)
        )
        self.command_manager = _MockCommandManager(
            command
            if command is not None
            else torch.ones(num_envs, 3, device=device)  # 默认"有速度指令"
        )


# ======================================================================
# Tests
# ======================================================================


class TestPhaseDwaq:
    """phase_dwaq 的行为测试。"""

    @pytest.fixture
    def env(self):
        return _MockEnv(
            num_envs=4,
            device=torch.device("cpu"),
            step_dt=0.02,  # 50 Hz
        )

    def test_returns_4d_tensor(self, env):
        """返回 shape [B, 4]，sin/cos 分别在左右腿。"""
        from src.tasks.velocity.mdp.dwaq_observations import phase_dwaq

        out = phase_dwaq(env, period=0.8, offset=0.5, command_name="twist")
        assert out.shape == (4, 4), f"Expected (4, 4), got {out.shape}"

    def test_values_in_cosine_range(self, env):
        """所有输出值在 [-1, 1] 范围内。"""
        from src.tasks.velocity.mdp.dwaq_observations import phase_dwaq

        out = phase_dwaq(env, period=0.8, offset=0.5, command_name="twist")
        assert torch.all(out >= -1.0), f"Values below -1: {out.min()}"
        assert torch.all(out <= 1.0), f"Values above 1: {out.max()}"

    def test_right_leg_offset_half_period(self, env):
        """右腿相位 = 左腿相位 + offset，验证 offset=0.5 时左右反相。"""
        from src.tasks.velocity.mdp.dwaq_observations import phase_dwaq

        out = phase_dwaq(env, period=0.8, offset=0.5, command_name="twist")

        sin_left, cos_left = out[:, 0], out[:, 1]
        sin_right, cos_right = out[:, 2], out[:, 3]

        # offset=0.5 时，左右腿 sin/cos 应接近相反
        assert torch.allclose(sin_left, -sin_right, atol=1e-5), (
            f"sin_left should ≈ -sin_right: {sin_left} vs {sin_right}"
        )
        assert torch.allclose(cos_left, -cos_right, atol=1e-5), (
            f"cos_left should ≈ -cos_right: {cos_left} vs {cos_right}"
        )

    def test_standing_envs_get_zero_phase(self, env):
        """站立环境（命令 norm < 0.1）应输出全零相位。"""
        from src.tasks.velocity.mdp.dwaq_observations import phase_dwaq

        # 将前两个环境设为站立
        cmd = torch.ones(4, 3, device=env.device)
        cmd[0:2] = 0.0  # zero command → stand
        env.command_manager = _MockCommandManager(cmd)

        out = phase_dwaq(env, period=0.8, offset=0.5, command_name="twist")
        assert torch.all(out[0:2] == 0.0), f"Standing envs should be zero: {out[0:2]}"
        # 非站立环境保持不变且非零
        assert not torch.all(out[2:4] == 0.0), "Walking envs should be non-zero"

    def test_phase_advances_with_episode_length(self):
        """episode_length_buf 不同，相位不同，证明随时间推进。"""
        from src.tasks.velocity.mdp.dwaq_observations import phase_dwaq

        env1 = _MockEnv(num_envs=1, device=torch.device("cpu"), step_dt=0.02)
        env2 = _MockEnv(num_envs=1, device=torch.device("cpu"), step_dt=0.02)

        env1.episode_length_buf = torch.tensor([0], dtype=torch.long)
        env2.episode_length_buf = torch.tensor([10], dtype=torch.long)  # 10 steps later

        out1 = phase_dwaq(env1, period=0.8, offset=0.5, command_name="twist")
        out2 = phase_dwaq(env2, period=0.8, offset=0.5, command_name="twist")

        assert not torch.allclose(out1, out2), (
            f"Phase should differ at step 0 vs step 10: {out1} vs {out2}"
        )
