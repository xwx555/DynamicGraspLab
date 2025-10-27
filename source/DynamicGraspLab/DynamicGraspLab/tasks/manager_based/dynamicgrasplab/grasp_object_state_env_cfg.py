from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from .grasp_base_env_cfg import (
    GraspBaseEnvCfg,
    ObservationsCfg as BaseObservationsCfg,
    PlayRecordersCfg,
)
from . import mdp


@configclass
class ObjectStatePolicyCfg(BaseObservationsCfg.PolicyCfg):
    """
    继承自基础策略观测组，并添加物体状态信息。
    """

    # 物体的中心点位置
    object_pos = ObsTerm(
        func=mdp.object_pos,
        params={"object_cfg": SceneEntityCfg("object")},
    )

    def __post_init__(self):
        super().__post_init__()


@configclass
class GraspObjectStateObservationsCfg(BaseObservationsCfg):
    """
    继承自基础观测配置，但将其中的 'policy' 组替。
    """

    policy: ObjectStatePolicyCfg = ObjectStatePolicyCfg()


@configclass
class GraspObjectStateEnvCfg(GraspBaseEnvCfg):
    """
    包含物体三维位置观测的抓取环境配置。
    """

    observations: GraspObjectStateObservationsCfg = GraspObjectStateObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024

        # 禁止和视觉相关的配置
        self.scene.tiled_camera = None  # type: ignore
        self.scene.cam_frame = None  # type: ignore
        self.events.reset_light_intensity = None  # type: ignore
        self.events.reset_table_texture = None  # type: ignore
        self.events.reset_object_color = None  # type: ignore


@configclass
class GraspObjectStateEnvCfg_PLAY(GraspObjectStateEnvCfg):
    """
    包含物体三维位置观测的抓取环境演示配置。
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
        self.curriculum = None  # type: ignore
        self.recorders = PlayRecordersCfg()
