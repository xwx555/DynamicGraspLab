"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Tutorial on using the differential IK controller with relative mode."
)
# --- 默认机器人改为你的 ---
parser.add_argument(
    "--robot", type=str, default="ur5_ag95", help="Name of the robot."
)  # MODIFIED
parser.add_argument(
    "--num_envs", type=int, default=1, help="Number of environments to spawn."
)  # MODIFIED for easier observation
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import torch
import math  # For pi

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    subtract_frame_transforms,
    quat_apply,  # Already used, confirmed available
    euler_xyz_from_quat,  # MODIFIED: Replacement for quat_to_euler_angles
    quat_from_euler_xyz,  # MODIFIED: Replacement for euler_angles_to_quat
)
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG  # isort:skip

##
# Pre-defined configs
##
# --- 导入你的机器人配置 ---
from isaaclab_assets.robots.my_robot import (
    UR5_AG95_CFG,
)  # MODIFIED: Assuming this is the correct path


@configclass
class TableTopSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, -0.05)
        ),  # Adjusted for UR5 if needed
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    # articulation
    if args_cli.robot == "ur5_ag95":  # MODIFIED
        robot = UR5_AG95_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # robot = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    else:
        raise ValueError(f"Robot {args_cli.robot} is not supported.")


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """Runs the simulation loop."""
    robot = scene["robot"]

    # --- MODIFIED: Create controller with relative mode ---
    diff_ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=True,  # MODIFIED
        # ik_method="dls",
        ik_method="pinv",
        # ik_params={"lambda_val": 0.05} # Optional: tune DLS damping if needed
    )
    diff_ik_controller = DifferentialIKController(
        diff_ik_cfg, num_envs=scene.num_envs, device=sim.device
    )

    # --- MODIFIED: Define RELATIVE commands for testing ---
    # action_dim will be 6 for pose + relative_mode=True
    # (dx, dy, dz, drx, dry, drz)
    # Test 1: Move along X-axis (0.02m per step for 50 steps = 1m total if it were absolute)
    # Scale these down because they are applied at each sim step!
    # Let's aim for a small perceivable motion per "command application" (not per sim step yet)
    delta_step_size = 0.002  # Small delta for position
    delta_angle_size = math.radians(1.0)  # Small delta for rotation (0.5 degrees)

    # Test Case 1: Move along X-axis
    # relative_command_sequence = [
    #     torch.tensor(
    #         [[delta_step_size, 0.0, 0.0, 0.0, 0.0, 0.0]], device=sim.device
    #     ),  # Move +X
    # ]

    # Test Case 2: Move along Z-axis
    # relative_command_sequence = [
    #     torch.tensor(
    #         [[0.0, 0.0, delta_step_size, 0.0, 0.0, 0.0]], device=sim.device
    #     ),  # Move +Z
    # ]

    # Test Case 3: Move along Y-axis
    # relative_command_sequence = [
    #     torch.tensor(
    #         [[0.0, delta_step_size, 0.0, 0.0, 0.0, 0.0]], device=sim.device
    #     ),  # Move +Y
    # ]

    # Test Case 4: Rotate around Z-axis
    # relative_command_sequence = [
    #     torch.tensor(
    #         [[0.0, 0.0, 0.0, 0.0, 0.0, delta_angle_size]], device=sim.device
    #     ),  # Rotate +Z
    # ]
    # Test Case 4: Rotate around X-axis
    relative_command_sequence = [
        torch.tensor(
            [[0.0, 0.0, 0.0, delta_angle_size, 0.0, 0.0]], device=sim.device
        ),  # Rotate +X
    ]
    # Test Case 4: Rotate around Y-axis
    # relative_command_sequence = [
    #     torch.tensor(
    #         [[0.0, 0.0, 0.0, 0.0, 0.0, delta_angle_size]], device=sim.device
    #     ),  # Rotate +Z
    # ]

    current_command_idx = 0
    # This will be the persistent relative command we apply
    persistent_relative_command = relative_command_sequence[current_command_idx].repeat(
        scene.num_envs, 1
    )

    # --- MODIFIED: Robot-specific parameters for UR5 ---
    # You need to find the correct joint names and ee_link name for your UR5_AG95_CFG
    # Example for UR5 (check your URDF/USD for exact names):
    robot_entity_cfg = SceneEntityCfg(
        "robot",
        joint_names=[  # List all 6 arm joint names
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        body_names=["wrist_3_link"],  # Or whatever your EE link is named
    )
    robot_entity_cfg.resolve(scene)

    if robot.is_fixed_base:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
    else:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0]

    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    # We'll apply the command for a certain duration before changing robot's orientation
    command_application_steps = (
        100  # Apply the same relative command for these many sim steps
    )
    orientation_change_interval = (
        250  # After these many steps, reset and change orientation
    )
    count = 0
    loop_count_for_command = 0

    # Initial joint positions for a more controlled start if needed
    # Example: Pointing somewhat forward
    # initial_joint_angles_deg = torch.tensor([[0.0, -90.0, 90.0, -90.0, -90.0, 0.0]], device=sim.device)
    # default_joint_pos = torch.deg2rad(initial_joint_angles_deg)

    # Simulation loop
    while simulation_app.is_running():
        # Reset periodically to test from different orientations
        if count % orientation_change_interval == 0:
            loop_count_for_command = 0
            # Reset joint state to default or a specific pose
            joint_pos = robot.data.default_joint_pos.clone()

            joint_vel = robot.data.default_joint_vel.clone()
            robot.write_joint_state_to_sim(joint_pos, joint_vel)
            robot.reset()  # This also resets controller internal states if they have such a hook

            # For relative mode, the "command" to set is the delta.
            # The controller needs the current EE pose to apply this delta.
            # We don't need to call diff_ik_controller.reset() explicitly here unless it has state related to absolute targets
            # For relative mode, the 'command' is the delta, which is persistent.
            # The set_command for relative mode will use the current ee_pos, ee_quat passed to it.
            print(
                f"\n----- Resetting robot. Test Cycle: {count // orientation_change_interval} -----"
            )

        # Obtain current EE pose in base frame
        jacobian = robot.root_physx_view.get_jacobians()[
            :, ee_jacobi_idx, :, robot_entity_cfg.joint_ids
        ]
        ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = robot.data.root_state_w[:, 0:7]
        current_joint_pos_subset = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]

        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],
            ee_pose_w[:, 3:7],
        )

        # Print current EE pose and its local X-axis direction in world for observation
        if loop_count_for_command % 50 == 0:
            # --- MODIFIED: Using correct math functions for printing ---
            # No need to convert to euler and back to quat just for printing if ee_quat_b is already good.
            # If you specifically want euler angles for printing:

            print(f"SimStep: {count}, CmdLoop: {loop_count_for_command}")
            ee_euler_x_rad, ee_euler_y_rad, ee_euler_z_rad = euler_xyz_from_quat(
                ee_quat_b
            )
            print(
                f"  EE Euler (base, XYZ rad): {ee_euler_x_rad.cpu().numpy()}, {ee_euler_y_rad.cpu().numpy()}, {ee_euler_z_rad.cpu().numpy()}"
            )
            print(f"  EE Pos (base): {ee_pos_b[0].cpu().numpy()}")
            print(f"  EE Quat (base): {ee_quat_b[0].cpu().numpy()}")  # (w,x,y,z)
            print(
                f"  Applying Relative Command: {persistent_relative_command[0].cpu().numpy()}"
            )

        diff_ik_controller.set_command(persistent_relative_command, ee_pos_b, ee_quat_b)
        joint_pos_des = diff_ik_controller.compute(
            ee_pos_b, ee_quat_b, jacobian, current_joint_pos_subset
        )

        robot.set_joint_position_target(
            joint_pos_des, joint_ids=robot_entity_cfg.joint_ids
        )
        scene.write_data_to_sim()
        sim.step()
        count += 1
        loop_count_for_command += 1
        scene.update(sim_dt)


def main():
    """Main function."""
    sim_cfg = sim_utils.SimulationCfg(
        dt=0.01, device=args_cli.device
    )  # Using a common dt
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([1.5, 1.5, 1.5], [0.0, 0.0, 0.5])  # Adjusted camera for UR5
    scene_cfg = TableTopSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    print("[INFO]: Setup complete...")
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
