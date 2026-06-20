"""速度任务专用 runner。"""

import os

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  """速度任务专用 runner。

  相比通用 runner，额外在保存 checkpoint 时导出一份带元数据的 ONNX 策略。
  """
  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    """保存训练状态，并同步导出部署用 ONNX。"""
    # 保存 checkpoint 时，同时导出 ONNX 并附带元数据（便于部署/回放）
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    # 给导出的 ONNX 补充环境和运行信息，便于部署侧读取。
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
