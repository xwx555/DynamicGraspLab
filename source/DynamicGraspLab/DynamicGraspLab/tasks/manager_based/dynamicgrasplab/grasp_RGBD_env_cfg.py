from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from .grasp_base_env_cfg import (
    GraspBaseEnvCfg,
    ObservationsCfg as BaseObservationsCfg,
    PlayRecordersCfg,
)
from isaaclab.utils.noise.noise_cfg import GaussianNoiseCfg
from . import mdp


@configclass
class RGBDPolicyCfg(BaseObservationsCfg.PolicyCfg):
    """
    添加RGB和深度信息。
    """

    # rbg图(图像高度,图像宽度,3)
    rgb_image = ObsTerm(
        func=mdp.image,
        params={
            "sensor_cfg": SceneEntityCfg("tiled_camera"),
            "data_type": "rgb",
            "normalize": True,
        },
        noise=GaussianNoiseCfg(mean=0.0, std=0.04),
    )

    # 深度图(图像高度,图像宽度,1)
    depth_image = ObsTerm(
        func=mdp.image,
        params={
            "sensor_cfg": SceneEntityCfg("tiled_camera"),
            "data_type": "depth",
            "normalize": True,
        },
        noise=GaussianNoiseCfg(mean=0.0, std=0.003),
    )

    def __post_init__(self):
        super().__post_init__()


@configclass
class GraspRGBDObservationsCfg(BaseObservationsCfg):
    """
    继承自基础观测配置，但将其中的 'policy' 组替。
    """

    policy: RGBDPolicyCfg = RGBDPolicyCfg()


@configclass
class GraspRGBDEnvCfg(GraspBaseEnvCfg):
    """
    包含RGBD观测的抓取环境配置。
    """

    observations: GraspRGBDObservationsCfg = GraspRGBDObservationsCfg()

    def __post_init__(self):
        super().__post_init__()


@configclass
class GraspRGBDEnvCfg_PLAY(GraspRGBDEnvCfg):
    """
    包含RGBD观测的抓取环境演示配置。
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
        self.curriculum = None  # type: ignore
        self.recorders = PlayRecordersCfg()
