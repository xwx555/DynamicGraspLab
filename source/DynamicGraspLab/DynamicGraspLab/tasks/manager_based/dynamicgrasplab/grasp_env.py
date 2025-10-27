from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from isaaclab.envs import ManagerBasedRLEnv

if TYPE_CHECKING:
    from .grasp_base_env_cfg import GraspBaseEnvCfg


class GraspEnv(ManagerBasedRLEnv):
    cfg: GraspBaseEnvCfg

    def __init__(self, cfg: GraspBaseEnvCfg, **kwargs):
        super().__init__(cfg=cfg, **kwargs)
        self.object_moving_mode = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )  # 每个环境的物体移动模式

        # 与演示相关的参数
        self.global_total_attempts = 0  # 全局总尝试次数
        self.global_total_successes = 0  # 全局总成功次数

        # 与课程学习相关的参数
        self.curriculum_history_window_size = 200  # 成功率计算的窗口大小
        self.curriculum_env_success_history_buffer = torch.zeros(
            self.num_envs, self.curriculum_history_window_size, device=self.device
        )  # 平均成功率窗口
        self.curriculum_env_fill_counts = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )  # 有效的计数，防止前面的无效成功计算
        self.curriculum_success_rate_threshold = 0.85  # 成功率阈值
        self.curriculum_attempts_threshold = 76800  # 每个级别的尝试次数阈值
        self.curriculum_stage_completed_episodes_count = (
            0  # 当前课程阶段所有环境总共完成的回合数
        )
        self.curriculum_level = 0  # 当前课程级别

        print(f"[GraspEnv] Custom GraspEnv class initialized.")
