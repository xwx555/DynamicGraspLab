from dataclasses import MISSING

from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass
from .sine_velocity_command import SineVelocityCommand


@configclass
class SineVelocityCommandCfg(CommandTermCfg):
    """用于正弦速度命令生成器的配置，该生成器会在 y 轴上产生正弦波运动，并在 x 轴上产生恒定速度。"""

    class_type: type = SineVelocityCommand

    asset_name: str = MISSING
    """生成速度所作用的资产名称。"""

    lin_vel_x: tuple[float, float] = MISSING
    """x 方向的恒定速度范围。"""

    @configclass
    class SineParams:
        """正弦参数配置类。"""

        lin_vel_y: tuple[float, float] = MISSING
        """ y 速度采样范围。"""

        amplitude: tuple[float, float] = MISSING
        """"幅值范围。"""

        wavelength: tuple[float, float] = MISSING
        """波长范围。"""

        prob_straight: float = 0.0
        """在正弦波和直线运动之间的概率分布。0.0 表示完全是正弦波，而1.0 表示完全是直线运动。"""

    sine_params: SineParams = MISSING
    """正弦参数配置。"""

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/sine_velocity_goal"
    )
    current_vel_visualizer_cfg: VisualizationMarkersCfg = (
        BLUE_ARROW_X_MARKER_CFG.replace(
            prim_path="/Visuals/Command/sine_velocity_current"
        )
    )
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
