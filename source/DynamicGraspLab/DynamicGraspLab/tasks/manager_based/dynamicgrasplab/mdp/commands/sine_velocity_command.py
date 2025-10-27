from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log
import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import SineVelocityCommandCfg


class SineVelocityCommand(CommandTerm):
    r"""生成正弦曲线轨迹速度指令的命令生成器。

    对于每个环境，该生成器在 resampling 时会随机采样：
      - x 方向的恒定速度 (baseline_x)
      - y 方向的正弦运动参数：基准值 baseline_y、幅值 amplitude、波长 wavelength,
        其中 y 方向速度指令为： baseline_y + amplitude * sin(phase)。

    这样物体运动时， y 轴做正弦变化， x 轴以恒定速度运动，整体轨迹呈现正弦曲线。
    """

    cfg: SineVelocityCommandCfg

    def __init__(self, cfg: SineVelocityCommandCfg, env):
        super().__init__(cfg, env)
        # 获取物体对象（asset）
        self.robot = env.scene[cfg.asset_name]
        # 存储命令的缓冲区，形状 (num_envs, 3)：vx, vy, ωz
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)

        # 存储正弦运动参数，每个环境独立采样
        self.baseline_x = torch.zeros(self.num_envs, device=self.device)
        self.baseline_y = torch.zeros(self.num_envs, device=self.device)
        self.amplitude = torch.zeros(self.num_envs, device=self.device)
        self.wavelength = torch.ones(self.num_envs, device=self.device)  # 避免除 0
        self.phase = torch.zeros(self.num_envs, device=self.device)

        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "SineVelocityCommand (swapped axes):\n"
        msg += f"\tCommand dimension: {tuple(self.vel_command_b.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += (
            f"\tSine parameters: sine_params.lin_vel_y range {self.cfg.sine_params.lin_vel_y}, "
            f"amplitude range {self.cfg.sine_params.amplitude}, "
            f"wavelength range {self.cfg.sine_params.wavelength}, "
            f"prob_straight {self.cfg.sine_params.prob_straight}\n"
            f"\tConstant x velocity range: {self.cfg.lin_vel_x}"
        )
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self):
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        self.metrics["error_vel_xy"] += (
            torch.linalg.norm(
                self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2],
                dim=-1,
            )
            / max_command_step
        )

    def _resample_command(self, env_ids: Sequence[int]):
        # 对于指定的 env_ids，随机采样各参数
        num = len(env_ids)
        r = torch.rand(num, device=self.device)
        # x 方向恒定速度，从 cfg.lin_vel_x 范围采样
        self.baseline_x[env_ids] = (
            r * (self.cfg.lin_vel_x[1] - self.cfg.lin_vel_x[0]) + self.cfg.lin_vel_x[0]
        )
        # y 方向正弦运动的基准值，从 sine_params.lin_vel_y 范围采样
        self.baseline_y[env_ids] = (
            r * (self.cfg.sine_params.lin_vel_y[1] - self.cfg.sine_params.lin_vel_y[0])
            + self.cfg.sine_params.lin_vel_y[0]
        )
        amplitude_range = (
            self.cfg.sine_params.amplitude
            if torch.rand(1, device=self.device) > self.cfg.sine_params.prob_straight
            else (0, 0)
        )
        self.amplitude[env_ids] = (
            r * (amplitude_range[1] - amplitude_range[0]) + amplitude_range[0]
        )
        self.wavelength[env_ids] = (
            r
            * (self.cfg.sine_params.wavelength[1] - self.cfg.sine_params.wavelength[0])
            + self.cfg.sine_params.wavelength[0]
        )
        # 重置这些环境的相位
        self.phase[env_ids] = 0.0

    def _update_command(self):
        # dt 在 compute() 中保存，用于更新相位
        dt = self._last_dt
        # 计算每个环境的频率 f = 2π / wavelength
        freq = 2 * math.pi / self.wavelength
        # 累加相位
        self.phase += dt * freq
        # 计算速度指令：
        self.vel_command_b[:, 0] = self.baseline_x
        self.vel_command_b[:, 1] = self.baseline_y + self.amplitude * torch.sin(
            self.phase
        )
        self.vel_command_b[:, 2] = 0.0  # 角速度保持 0

    def compute(self, dt: float):
        self._last_dt = dt
        super().compute(dt)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer = VisualizationMarkers(
                    self.cfg.goal_vel_visualizer_cfg
                )
                self.current_vel_visualizer = VisualizationMarkers(
                    self.cfg.current_vel_visualizer_cfg
                )
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(
            self.command[:, :2]
        )
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(
            self.robot.data.root_lin_vel_b[:, :2]
        )
        self.goal_vel_visualizer.visualize(
            base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale
        )
        self.current_vel_visualizer.visualize(
            base_pos_w, vel_arrow_quat, vel_arrow_scale
        )

    def _resolve_xy_velocity_to_arrow(
        self, xy_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(
            xy_velocity.shape[0], 1
        )
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)
        return arrow_scale, arrow_quat
