"""腿式机器人速度跟踪任务包。

这个包在 `python scripts/train.py Unitree-G1-Flat ...` 链路里的职责主要有两类：
- `config/`：定义各机器人各任务的 env/rl 配置，并在导入时注册 task_id。
- `mdp/`：定义奖励、观测、终止、课程、命令生成等“环境原子项”。
"""
