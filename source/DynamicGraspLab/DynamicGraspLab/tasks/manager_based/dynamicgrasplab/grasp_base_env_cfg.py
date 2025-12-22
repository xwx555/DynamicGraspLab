from dataclasses import MISSING

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    SceneEntityCfg,
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    TerminationTermCfg as DoneTerm,
    CurriculumTermCfg as CurrTerm,
    RecorderTermCfg as RecorTerm,
    RecorderManagerBaseCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sensors.camera.tiled_camera_cfg import TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import (
    FrameTransformerCfg,
    OffsetCfg,
)
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise.noise_cfg import GaussianNoiseCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    DifferentialInverseKinematicsActionCfg,
)
from isaaclab.markers.config import FRAME_MARKER_CFG

from . import mdp

import os

# 当前文件在 tasks/manager_based/dynamicgrasplab/
current_dir = os.path.dirname(os.path.abspath(__file__))

# 回退 3 层找到 DynamicGraspLab 根目录
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
ASSETS_DIR = os.path.join(PKG_ROOT, "assets")

# 导入下载工具
try:
    from ....utils.assets_manager import check_and_download_assets
except ImportError:
    # 如果相对导入失败，尝试修改 path
    import sys

    sys.path.append(PKG_ROOT)
    from utils.assets_manager import check_and_download_assets

# 下载链接
ASSETS_URL = (
    "https://github.com/xwx555/DynamicGraspLab/releases/download/v1.0.0/assets.zip"
)

# 执行检查
check_and_download_assets(target_dir=ASSETS_DIR, download_url=ASSETS_URL)

##
# 全局参数
##

# 频率相关
EPISODE_LENGTH_S = 4.0  # 回合长度s
SIM_FREQUENCY_Hz = 90  # 物理仿真频率Hz
ACTION_FREQUENCY_Hz = 30  # 动作频率Hz
CAM_FREQUENCY_Hz = 30  # 相机更新频率Hz

# 物体生成范围相关
# 物体在中心位置附近的生成范围
CENTER_POSE_RANGE = (
    {
        "x": (-0.24, -0.05),
        "y": (0.51, 0.61),
    },
)

# 物体在左边或右边生成的矩形范围
LEFT_RIGHT_RECT_RANGE = (
    {
        "x": (-0.465, 0.175),
        "y": (0.545, 0.575),
    },
)


# 末端坐标系的可视化标记
marker_cfg = FRAME_MARKER_CFG.copy()  # type: ignore
marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
marker_cfg.prim_path = "/Visuals/FrameTransformer"


##
# 场景定义
##
@configclass
class GraspSceneCfg(InteractiveSceneCfg):

    # 机器人
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSETS_DIR}/robot/Collected_ur5_ag95/ur5_ag95_ins_v3.usd",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                # disable_gravity=False,
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0, 0, 0),
            rot=(1, 0, 0, 0),
            # joint_pos={
            #     "shoulder_pan_joint": 0.0,
            #     "shoulder_lift_joint": -1.57,
            #     "elbow_joint": 0.0,
            #     "wrist_1_joint": -1.57,
            #     "wrist_2_joint": 0.0,
            #     "wrist_3_joint": 0.0,
            # },  # 示教器零位
            joint_pos={
                "shoulder_pan_joint": 1.567,
                "shoulder_lift_joint": -1.477,
                "elbow_joint": 0.898,
                "wrist_1_joint": -0.992,
                "wrist_2_joint": -1.566,
                "wrist_3_joint": -0.004,
            },  # 末端垂直于桌面1
        ),
        actuators={
            "robot_shouler_joints": ImplicitActuatorCfg(
                joint_names_expr=[
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                ],
                stiffness={
                    "shoulder_pan_joint": 500,
                    "shoulder_lift_joint": 500,
                    "elbow_joint": 500,
                },
                damping={
                    "shoulder_pan_joint": 80,
                    "shoulder_lift_joint": 100,
                    "elbow_joint": 80,
                },
                velocity_limit_sim=2.88,
                effort_limit_sim=150.0,
            ),
            "robot_wrist_joints": ImplicitActuatorCfg(
                joint_names_expr=[
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                ],
                stiffness={
                    "wrist_1_joint": 200,
                    "wrist_2_joint": 200,
                    "wrist_3_joint": 200,
                },
                damping={
                    "wrist_1_joint": 55,
                    "wrist_2_joint": 60,
                    "wrist_3_joint": 55,
                },
                velocity_limit_sim=2.88,
                effort_limit_sim=28.0,
            ),
            "gripper_joints": ImplicitActuatorCfg(
                joint_names_expr=[
                    "gripper_finger1_inner_knuckle_joint",
                    "gripper_finger1_finger_tip_joint",
                    "gripper_finger1_joint",
                    "gripper_finger1_finger_joint",
                    "gripper_finger2_inner_knuckle_joint",
                    "gripper_finger2_finger_tip_joint",
                    "gripper_finger2_joint",
                    "gripper_finger2_finger_joint",
                ],
                stiffness=None,
                damping=None,
            ),
        },
    )

    # 机器人末端
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur5/base_link",
        # debug_vis=True,
        visualizer_cfg=marker_cfg,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/ur5/wrist_3_link",
                name="end_effector",
                offset=OffsetCfg(
                    pos=(0.0, 0.0, 0.1866),
                ),
            ),
        ],
    )

    # 夹爪手指1
    contact_sensor_finger_1 = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur5/dh_robotics_ag95/gripper_finger1_finger_tip_link",
        update_period=0.0,
        # debug_vis=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object/tennis_ball"],
    )

    # 夹爪手指2
    contact_sensor_finger_2 = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur5/dh_robotics_ag95/gripper_finger2_finger_tip_link",
        update_period=0.0,
        # debug_vis=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object/tennis_ball"],
    )

    # 末端相机
    tiled_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur5/realsense/realsense/cam",
        update_period=1 / CAM_FREQUENCY_Hz,
        height=240,
        width=320,
        # height=1080,
        # width=1920,
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=[
                617.7935 / 2,
                0.0,
                326.6838 / 2,
                0.0,
                617.8885 / 2,
                240.0364 / 2,
                0.0,
                0.0,
                1.0,
            ],
            height=240,
            width=320,
            clipping_range=(0.01, 10.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0325, 0.0, 0.0),
            rot=(0.0, 0.0, 1.0, 0.0),
            convention="opengl",
        ),
    )

    # 相机坐标系
    cam_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ur5/base_link",
        # debug_vis=True,
        visualizer_cfg=marker_cfg,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/ur5/realsense/realsense",
                name="cam_frame",
                offset=OffsetCfg(
                    pos=(0.0325, 0.0, 0.0),
                    rot=(0.0, 0.0, 1.0, 0.0),
                ),
            ),
        ],
    )

    # 待夹取物体
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(-0.145, 0.56, 0.258),  # 视角中心
            # pos=(0.6, 0.58, 0.258),  # 不处于视角内，用于测试
            rot=(1.0, 0.0, 0.0, 0.0),  # 原始姿态
        ),
        spawn=UsdFileCfg(
            usd_path=f"{ASSETS_DIR}/object/Collected_tennis/tennis_v2.usd",
            scale=(1.468, 1.468, 1.468),  # 直径约0.0633m
            rigid_props=RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=False,
                disable_gravity=False,
                linear_damping=0.2,
                angular_damping=0.5,
                enable_gyroscopic_forces=True,
                retain_accelerations=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_depenetration_velocity=5.0,
            ),
        ),
    )

    # 桌子
    work_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkTable",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSETS_DIR}/table/Collected_woodentable/woodentable.usd",
            scale=(1.0, 0.921, 1.0),
        ),
        # 桌子边缘离机械臂基座20cm
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.55, -0.53155), rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )

    # 地平面
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.517)),
        # 白色地面
        spawn=GroundPlaneCfg(
            color=(255, 255, 255),
        ),
    )

    # 灯光
    light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/light",
        spawn=sim_utils.DiskLightCfg(intensity=12000),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 3.0),
        ),
    )


##
# MDP定义
##


@configclass
class CommandsCfg:
    """定义命令"""

    # 目标位姿命令
    target_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="base_link",
        resampling_time_range=(1e6, 1e6),
        # debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            # 固定位置
            pos_x=(0.0, 0.0),
            pos_y=(0.0, 0.0),
            pos_z=(0.31, 0.31),
            # 固定姿态
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )

    # 往左边的正弦速度命令
    sine_vel_to_left = mdp.SineVelocityCommandCfg(
        resampling_time_range=(1e6, 1e6),  # 每次回合重置时会自动重采样
        debug_vis=False,
        asset_name="object",
        lin_vel_x=(-0.4, -0.15),
        sine_params=mdp.SineVelocityCommandCfg.SineParams(
            lin_vel_y=(-0.03, 0.03),
            amplitude=(-0.3, 0.3),
            wavelength=(0.3, 0.6),
            prob_straight=0.5,
        ),
    )

    # 往右边的正弦速度命令
    sine_vel_to_right = mdp.SineVelocityCommandCfg(
        resampling_time_range=(1e6, 1e6),  # 每次回合重置时会自动重采样
        debug_vis=False,
        asset_name="object",
        lin_vel_x=(0.15, 0.4),
        sine_params=mdp.SineVelocityCommandCfg.SineParams(
            lin_vel_y=(-0.03, 0.03),
            amplitude=(-0.3, 0.3),
            wavelength=(0.3, 0.6),
            prob_straight=0.5,
        ),
    )


@configclass
class ActionsCfg:
    """定义动作"""

    # 机器人末端坐标系基于基座标的的x y z相对位移和rx ry rz 旋转(6)
    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=[
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        # debug_vis=True,
        body_name="wrist_3_link",
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=True, ik_method="dls"
        ),
        scale=(0.03,) * 6,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.1866)
        ),
    )

    # 用夹爪关节速度来控制夹爪张合的二进制动作(1)
    # 动作值大于等于0张开，小于0闭合
    gripper_action = mdp.BinaryJointVelocityActionCfg(
        asset_name="robot",
        joint_names=[
            "gripper_finger1_joint",
        ],
        # 速度为USD模型的默认最大值，可以通过速度限制来改变张合的快慢
        open_command_expr={
            "gripper_finger1_joint": -2.0,
        },
        close_command_expr={
            "gripper_finger1_joint": 2.0,
        },
    )


@configclass
class ObservationsCfg:
    """定义观测"""

    @configclass
    class PolicyCfg(ObsGroup):
        """policy观测组"""

        # 机器人本体的关节位置(6)
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        "shoulder_pan_joint",
                        "shoulder_lift_joint",
                        "elbow_joint",
                        "wrist_1_joint",
                        "wrist_2_joint",
                        "wrist_3_joint",
                    ],
                )
            },
            noise=GaussianNoiseCfg(mean=0.0, std=0.007),
        )

        # 机器人本体的关节速度(6)
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        "shoulder_pan_joint",
                        "shoulder_lift_joint",
                        "elbow_joint",
                        "wrist_1_joint",
                        "wrist_2_joint",
                        "wrist_3_joint",
                    ],
                )
            },
            noise=GaussianNoiseCfg(mean=0.0, std=0.1),
        )

        # 机器人末端位置(3)
        ee_pos = ObsTerm(func=mdp.ee_pos, noise=GaussianNoiseCfg(mean=0.0, std=0.0025))

        # 是否夹到物体的布尔变量(1)
        if_grasped = ObsTerm(func=mdp.if_grasped)

        # 上个时间步的动作(维度与动作维度相同：7)
        last_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            # 启用噪声损坏
            self.enable_corruption = True
            # 不连接观测项，以字典形式存在
            self.concatenate_terms = False

    # policy观测组实例
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """定义事件"""

    # ---环境启动时的事件---
    # 设置机器人关节限制
    set_robot_joint_pos_limits = EventTerm(
        func=mdp.set_robot_joint_pos_limits,
        mode="startup",
        params={
            "lower_limits": [
                float(x) for x in np.radians([30, -120, 0, -90, -100, -15])
            ],
            "upper_limits": [
                float(x) for x in np.radians([130, -50, 115, -50, -80, 15])
            ],
        },
    )

    # ---环境重置时的事件---
    # 重置场景中所有的物理属性为初始状态
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    # 重置机器人关节初始位置
    reset_robot_joint_pos = EventTerm(
        func=mdp.randomize_joint_pos_by_gaussian_offset,
        mode="reset",
        params={
            "mean": 0.0,
            "std": 0.005,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                ],
            ),
        },
    )

    # 重置夹爪的初始张合程度
    reset_gripper_joint_pos = EventTerm(
        func=mdp.randomize_joint_pos_by_uniform,
        mode="reset",
        params={
            "joint_pos_limits": [(0.0, 0.645)],
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "gripper_finger1_joint",
                ],
            ),
        },
    )

    # 重置夹爪的关节速度限制
    reset_gripper_joint_vel_limits = EventTerm(
        func=mdp.randomize_gripper_vel_limits,
        mode="reset",
        params={
            "joint_vel_limits_range": [(0.1, 0.5)],
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["gripper_finger1_joint"],
            ),
        },
    )

    # 重置灯光强度
    reset_light_intensity = EventTerm(
        func=mdp.randomize_scene_lighting_intensity,
        mode="reset",
        params={"intensity_range": (5000, 15000)},
    )

    # 重置桌面纹理
    reset_table_texture = EventTerm(
        func=mdp.randomize_table_texture,
        mode="reset",
    )

    # 重置物体颜色
    reset_object_color = EventTerm(
        func=mdp.randomize_object_color,
        mode="reset",
        params={
            # 默认是(0.78, 0.77, 0.14)
            "colors": {"r": (0.7, 1.0), "g": (0.7, 1.0), "b": (0.0, 0.20)},
        },
    )

    # 重置物体位置
    reset_object_position_multi_region = EventTerm(
        func=mdp.reset_object_pose_left_right_or_center,
        mode="reset",
        params={
            "left_right_rect_range": LEFT_RIGHT_RECT_RANGE[0],  # 用于左右放置的范围
            "center_pose_range": CENTER_POSE_RANGE[0],  # 用于中心放置的范围
            "random_orientations": True,  # 随机初始姿态
            # "random_orientations": False,  # 默认初始姿态
            "mode": "random",  # 随机选择放置位置
            # "mode": "center",
            # "mode": "both_sides",
            "object_cfg": SceneEntityCfg("object", body_names="tennis_ball"),
        },
    )

    # ---环境运行时的事件---
    # 间隔设置物体速度
    set_object_vel = EventTerm(
        func=mdp.set_object_vel,
        mode="interval",
        interval_range_s=(1 / ACTION_FREQUENCY_Hz, 1 / ACTION_FREQUENCY_Hz),
        params={
            "sine_vel_to_left_command_name": "sine_vel_to_left",
            "sine_vel_to_right_command_name": "sine_vel_to_right",
            "minimal_height": 0.28,  # 物体高于该高度就不会被给予速度
        },
    )

    # # --用于调试的事件--
    # 间隔输出信息
    # show_info_interval = EventTerm(
    #     func=mdp.show_info_for_debug, mode="interval", interval_range_s=(0.01, 0.01)
    # )

    # show_info_interval = EventTerm(
    #     func=mdp.show_info_for_debug, mode="interval", interval_range_s=(4.0, 4.0)
    # )

    # 重置时输出信息
    # show_info_reset = EventTerm(func=mdp.show_info_for_debug, mode="reset")


@configclass
class RewardsCfg:
    """定义奖励"""

    reaching_object = RewTerm(
        func=mdp.object_ee_distance, params={"std": 0.1}, weight=1
    )

    grasping_object = RewTerm(
        func=mdp.grasping_object,
        weight=2,
    )

    lifting_object = RewTerm(
        func=mdp.lifting_object,
        weight=4,
    )

    lifting_success = RewTerm(func=mdp.lifting_object_to_target_height, weight=500)

    joint_pos_penalty = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-0.01,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                ],
            )
        },
    )

    action_rate_penalty = RewTerm(func=mdp.action_rate_l2, weight=-0.3)

    joint_acc_penalty = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-0.03,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                ],
            )
        },
    )


@configclass
class TerminationsCfg:
    """定义终止条件"""

    # 时间结束终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # 物体超出范围终止
    object_out_of_range = DoneTerm(
        func=mdp.object_out_of_range,
        params={
            "range": {"x": (-0.5, 0.21), "y": (0.3, 0.8), "z": (0.23, 0.6)},
        },
    )

    # 物体被提升到目标位置终止
    success = DoneTerm(func=mdp.lifting_object_to_target_height)


@configclass
class CurriculumCfg:
    """课程学习"""

    # 1. 这个Term专门负责检查和更新课程等级
    update_level = CurrTerm(
        func=mdp.check_and_update_curriculum_level, params={"max_level": 4}
    )

    # 2. 根据课程等级修改向左的速度范围
    modify_vel_range_left = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "commands.sine_vel_to_left.lin_vel_x",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {
                "all_levels_params": [
                    (0.0, 0.0),
                    (-0.2, -0.15),
                    (-0.3, -0.15),
                    (-0.4, -0.15),
                ]
            },
        },
    )

    # 3. 根据课程等级修改向右的速度范围
    modify_vel_range_right = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "commands.sine_vel_to_right.lin_vel_x",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {
                "all_levels_params": [
                    (0.0, 0.0),
                    (0.15, 0.2),
                    (0.15, 0.3),
                    (0.15, 0.4),
                ]
            },
        },
    )

    # 4. 根据课程等级修改直线运动的概率
    modify_prob_straight_left = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "commands.sine_vel_to_left.sine_params.prob_straight",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {"all_levels_params": [0.0, 1.0, 0.8, 0.5]},
        },
    )
    modify_prob_straight_right = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "commands.sine_vel_to_right.sine_params.prob_straight",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {"all_levels_params": [0.0, 1.0, 0.8, 0.5]},
        },
    )

    # 5. 根据课程等级修改物体的移动模式
    modify_moving_mode = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "events.reset_object_position_multi_region.params.mode",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {
                "all_levels_params": ["center", "random", "random", "random"]
            },
        },
    )

    # 6. 根据课程等级修改动作速率惩罚权重
    modify_action_rate_penalty = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "rewards.action_rate_penalty.weight",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {"all_levels_params": [-0.01, -0.03, -0.1, -0.3]},
        },
    )

    # 7. 根据课程等级修改关节加速度惩罚权重
    modify_joint_acc_penalty = CurrTerm(
        func=mdp.modify_term_cfg,  # type: ignore
        params={
            "address": "rewards.joint_acc_penalty.weight",
            "modify_fn": mdp.update_param_by_level,
            "modify_params": {"all_levels_params": [-0.001, -0.003, -0.01, -0.03]},
        },
    )


@configclass
class CurriculumRecordersCfg(RecorderManagerBaseCfg):
    """定义课程学习环境的记录"""

    curriculum_progress = RecorTerm(mdp.CurriculumProgressRecorder)


@configclass
class PlayRecordersCfg(RecorderManagerBaseCfg):
    """定义演示环境的记录"""

    grasp_success_rate = RecorTerm(mdp.GraspSuccessRecorder)


##
# 环境配置
##


@configclass
class GraspBaseEnvCfg(ManagerBasedRLEnvCfg):
    """抓取环境的配置"""

    # 场景
    scene: GraspSceneCfg = GraspSceneCfg(num_envs=256, env_spacing=5.0)
    # MDP
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    recorders: RecorderManagerBaseCfg = CurriculumRecordersCfg()

    def __post_init__(self):
        """Post initialization."""

        # 场景视角
        self.viewer.eye = (-7.5, 7.5, 7.5)
        # 回合长度(秒)
        self.episode_length_s = EPISODE_LENGTH_S
        # 仿真频率
        self.sim.dt = 1 / SIM_FREQUENCY_Hz
        # 策略动作更新一次间隔的仿真步
        self.decimation = int(SIM_FREQUENCY_Hz / ACTION_FREQUENCY_Hz)
        # 渲染更新一次间隔的仿真步
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625
        # 新增
        # self.sim.physx.gpu_max_rigid_patch_count = 262144 * 2
