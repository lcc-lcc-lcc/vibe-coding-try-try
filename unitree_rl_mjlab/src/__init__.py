"""项目内 `src` 包的公共入口。"""

from pathlib import Path


# `SRC_PATH` 指向当前 `src` 目录，常用于拼接机器人模型、动作文件等资源路径。
SRC_PATH: Path = Path(__file__).parent
