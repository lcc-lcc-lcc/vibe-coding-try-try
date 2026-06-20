"""导入本仓库任务包时，递归加载各任务子包并完成任务注册。"""

from mjlab.utils.lab_api.tasks.importer import import_packages

# 这些子包不作为任务入口自动导入：
# - `utils` 只是辅助代码
# - `.mdp` 通常只放奖励/观测等原子函数，不直接注册任务
_BLACKLIST_PKGS = ["utils", ".mdp"]

# 导入 `src.tasks` 时，自动扫描并导入允许的子包。
# 各机器人任务会在各自 `__init__.py` 里调用 `register_mjlab_task(...)`
# 完成 task_id -> 配置/runner 的注册。
import_packages(__name__, _BLACKLIST_PKGS)
