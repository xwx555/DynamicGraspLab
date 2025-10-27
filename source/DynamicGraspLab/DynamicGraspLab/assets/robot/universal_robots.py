import os
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

current_dir = os.path.dirname(__file__)
usd_path = os.path.join(current_dir, "ur5_ag95_d435.usd")

vel_limit_shoulder = 2.88
effort_limit_shoulder = 150.0

vel_limit_wrist = 2.88
effort_limit_wrist = 28.0

UR5_AG95_D435_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_path,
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
            # stiffness=None,
            # damping=None,
            velocity_limit_sim=vel_limit_shoulder,
            effort_limit_sim=effort_limit_shoulder,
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
            # stiffness=None,
            # damping=None,
            velocity_limit_sim=vel_limit_wrist,
            effort_limit_sim=effort_limit_wrist,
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
