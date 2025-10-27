from __future__ import annotations
from isaaclab.managers import SceneEntityCfg, RecorderTermCfg
from isaaclab.managers.recorder_manager import RecorderTerm
from collections.abc import Sequence
import torch
from typing import TYPE_CHECKING
from isaaclab.assets import Articulation
from isaaclab.sensors import FrameTransformer

if TYPE_CHECKING:
    from ..grasp_env import GraspEnv


class CurriculumProgressRecorder(RecorderTerm):

    def __init__(
        self,
        cfg: RecorderTermCfg,
        env: GraspEnv,
    ):
        super().__init__(cfg, env)
        self.env: GraspEnv = env

    def record_pre_reset(
        self, env_ids: Sequence[int] | None
    ) -> tuple[str | None, torch.Tensor | dict | None]:
        success_statuses = self.env.termination_manager.get_term("success")[env_ids]

        if env_ids is None:
            return None, None
        else:
            num_just_completed_envs = len(env_ids)

        env_ids_tensor = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        if self.env.curriculum_history_window_size > 0:
            histories_to_update = self.env.curriculum_env_success_history_buffer[
                env_ids_tensor
            ]
            rolled_histories = torch.roll(histories_to_update, shifts=-1, dims=1)
            rolled_histories[:, -1] = success_statuses
            self.env.curriculum_env_success_history_buffer[env_ids_tensor] = (
                rolled_histories
            )
            selected_counts = self.env.curriculum_env_fill_counts[env_ids_tensor]
            incremented_selected_counts = selected_counts + 1
            max_val_tensor = torch.full_like(
                selected_counts, self.env.curriculum_history_window_size
            )
            clamped_selected_counts = torch.min(
                incremented_selected_counts, max_val_tensor
            )

            self.env.curriculum_env_fill_counts[env_ids_tensor] = (
                clamped_selected_counts
            )

        self.env.curriculum_stage_completed_episodes_count += num_just_completed_envs
        return None, None


class GraspSuccessRecorder(RecorderTerm):

    def __init__(
        self,
        cfg: RecorderTermCfg,
        env: GraspEnv,
    ):
        super().__init__(cfg, env)
        self.env: GraspEnv = env
        self._initial_reset_logged = False

    def record_pre_reset(
        self, env_ids: Sequence[int] | None
    ) -> tuple[str | None, torch.Tensor | dict | None]:
        success_statuses = self.env.termination_manager.get_term("success")[env_ids]

        if env_ids is None:
            return None, None
        num_just_completed_envs = len(env_ids)

        if (
            not self._initial_reset_logged
            and num_just_completed_envs == self.env.num_envs
        ):
            print(
                f"[RECODERS] Skipping recording for initial reset of {num_just_completed_envs} environments."
            )
            self._initial_reset_logged = True
            return None, None

        num_successes_this_batch = success_statuses.float().sum()
        self.env.global_total_attempts += num_just_completed_envs
        self.env.global_total_successes += int(num_successes_this_batch.item())
        if self.env.global_total_attempts > 0:
            success_rate = (
                self.env.global_total_successes / self.env.global_total_attempts
            )
            print(
                f"[RECODERS] Total attempts: {self.env.global_total_attempts}\t Total success rate: "
                f"{success_rate:.2f}"
            )
        else:
            print(
                f"[RECODERS] Total attempts: {self.env.global_total_attempts}\t (Waiting for first valid attempts)"
            )
        return None, None


class GraspDataRecorder(RecorderTerm):
    def __init__(
        self,
        cfg: RecorderTermCfg,
        env: GraspEnv,
    ):
        super().__init__(cfg, env)
        self.env: GraspEnv = env
        self._initial_reset_logged = False
        self.robot_cfg = SceneEntityCfg(name="robot")
        self.ee_frame_cfg = SceneEntityCfg(name="ee_frame")
        self.completed_env_nums = 0
        self.success_env_nums = 0

    def record_pre_reset(
        self,
        env_ids: Sequence[int] | None,
    ) -> tuple[str | None, torch.Tensor | dict | None]:
        if env_ids is None:
            env_ids = slice(None)  # type: ignore

        if not env_ids:
            return None, None

        num_just_completed_envs_in_batch = len(env_ids)
        if (
            not self._initial_reset_logged
            and num_just_completed_envs_in_batch == self.env.num_envs
        ):
            print(
                f"[RECODERS] Skipping recording for initial reset of {num_just_completed_envs_in_batch} environments."
            )
            self._initial_reset_logged = True
            return None, None

        if hasattr(self._env, "termination_manager"):
            if "success" in self.env.termination_manager.active_terms:
                all_success_terms = self.env.termination_manager.get_term("success")
                success_values_for_terminated_envs = all_success_terms[env_ids]

        episode_lengths = self.env.episode_length_buf[env_ids]

        data_to_log = {
            "is_success": success_values_for_terminated_envs.clone()
            .float()
            .unsqueeze(-1),
            "episode_lengths": episode_lengths.clone().unsqueeze(-1),
        }

        self.completed_env_nums += num_just_completed_envs_in_batch
        self.success_env_nums += success_values_for_terminated_envs.sum().item()
        print(
            f"[RECODERS] average success rate: {self.success_env_nums / self.completed_env_nums:.2f} "
        )

        return "episode_summary", data_to_log

    def record_post_step(self) -> tuple[str | None, torch.Tensor | dict | None]:
        """记录关节角度、速度、加速度和末端位置。"""

        robot: Articulation = self.env.scene[self.robot_cfg.name]
        ee_frame: FrameTransformer = self.env.scene[self.ee_frame_cfg.name]

        # --- 获取所有环境的数据 ---
        joint_pos = robot.data.joint_pos[:, :6].clone()  # 前6个关节
        joint_vel = robot.data.joint_vel[:, :6].clone()
        joint_acc = robot.data.joint_acc[:, :6].clone()

        ee_pos_b = ee_frame.data.target_pos_source[:, 0, :].clone()
        ee_quat_b = ee_frame.data.target_quat_source[:, 0, :].clone()

        data_to_log = {
            "joint_positions": joint_pos,
            "joint_velocities": joint_vel,
            "joint_accelerations": joint_acc,
            "ee_position_base": ee_pos_b,
            "ee_orientation_base": ee_quat_b,
        }

        return "robot_state", data_to_log
