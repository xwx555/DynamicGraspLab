# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This script demonstrates observing the step response of robot joints
to evaluate PD controller (stiffness/damping) settings using the
interactive scene interface. It plots the response for multiple joints.
"""

import argparse
from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Tutorial on observing robot joint step response for multiple joints."
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help="Number of environments to spawn (recommend 1 for plotting).",
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch
import numpy as np
import matplotlib.pyplot as plt

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.assets.articulation.articulation import Articulation

# Pre-defined configs (ensure these paths are correct for your setup)
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

# !! 重要: 确保这里的 UR5_AG95_CFG 包含了你修改后的 Kp/Kd 值 !!
# 这些值通常在 ArticulationCfg -> actuator_groups -> [group_name] -> control_cfg
# 或者直接在 ArticulationCfg -> joint_controller -> gains 下设置 (取决于你的配置方式)
# 如果 Kp/Kd 是在 USD 文件中定义的驱动器属性, 确保加载的是修改后的 USD
from isaaclab_assets.robots.my_robot import (
    UR5_AG95_CFG,
)  # isort: skip  <-- 替换成你实际的机器人配置文件

# ... (other necessary imports) ...
from isaaclab.assets import (
    ArticulationCfg,
    AssetBaseCfg,
)
from isaaclab.sim.spawners.from_files.from_files_cfg import (
    GroundPlaneCfg,
)


"""Rest everything follows."""


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the robot scene."""

    # !! 确保这里的 UR5_AG95_CFG 使用了你修改后的 Kp/Kd !!
    robot = UR5_AG95_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(0.9, 0.9, 0.9)),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.738, 0.478, 0.135, 0.453)),
    )


import warnings  # Import warnings module


def get_joint_pd_gains(
    robot: Articulation, joint_indices: list[int]
) -> tuple[list, list]:
    """
    Retrieves Kp (stiffness) and Kd (damping) for specific joints by looking up
    their names in the stiffness/damping dictionaries within the corresponding
    actuator group's configuration (cfg).

    Args:
        robot: The robot articulation instance.
        joint_indices: A list of integer indices for the joints to query.

    Returns:
        A tuple containing two lists:
        - stiffnesses: List of Kp values (or "N/A") for each joint index.
        - dampings: List of Kd values (or "N/A") for each joint index.
    """
    stiffnesses = []
    dampings = []
    default_kp = "N/A"
    default_kd = "N/A"

    # Get all joint names corresponding to the indices ONCE
    all_robot_joint_names = robot.joint_names
    target_joint_names = [all_robot_joint_names[i] for i in joint_indices]

    print("-" * 30)  # Separator for clarity
    print("Attempting to retrieve configured PD gains:")

    # Prepare a mapping from joint name to its gains for quick lookup
    joint_gains_map = {}

    if not hasattr(robot, "actuators"):
        warnings.warn(
            "Robot object does not have an 'actuators' attribute. Cannot retrieve gains."
        )
        return [default_kp] * len(joint_indices), [default_kd] * len(joint_indices)

    # Iterate through each actuator group defined for the robot
    for group_name, actuator_group in robot.actuators.items():
        # Check if the actuator group has a configuration object ('cfg')
        if not hasattr(actuator_group, "cfg"):
            # warnings.warn(f"Actuator group '{group_name}' has no 'cfg' attribute.")
            continue  # Skip this group if no config

        group_cfg = actuator_group.cfg

        # Check if the config has 'stiffness' and 'damping' attributes
        has_stiffness = hasattr(group_cfg, "stiffness")
        has_damping = hasattr(group_cfg, "damping")

        if not (has_stiffness and has_damping):
            # warnings.warn(f"Actuator group '{group_name}' config missing 'stiffness' or 'damping'.")
            continue  # Skip if missing necessary attributes

        stiffness_dict = group_cfg.stiffness
        damping_dict = group_cfg.damping

        # Check if they are dictionaries (as expected from your config)
        if not isinstance(stiffness_dict, dict) or not isinstance(damping_dict, dict):
            # warnings.warn(f"Stiffness/Damping in group '{group_name}' are not dictionaries. Found types: {type(stiffness_dict)}, {type(damping_dict)}")
            continue  # Skip if not dictionaries

        # Find which joints this group controls.
        # We need the actual joint names controlled by this group.
        # This might be stored in different ways, common ones are checked below.
        controlled_joint_names = []
        if hasattr(group_cfg, "joint_names_expr"):
            # joint_names_expr needs to be resolved. Often the actuator instance
            # stores the resolved names after initialization.
            if hasattr(actuator_group, "joint_names"):  # Check if resolved names exist
                controlled_joint_names = actuator_group.joint_names
            # else:
            # Fallback: try to naively use the expr if it's a simple list (less robust)
            # if isinstance(group_cfg.joint_names_expr, list):
            #     controlled_joint_names = group_cfg.joint_names_expr
        elif hasattr(
            actuator_group, "joint_names"
        ):  # Check directly on actuator instance
            controlled_joint_names = actuator_group.joint_names

        if not controlled_joint_names:
            warnings.warn(
                f"Could not determine controlled joints for group '{group_name}'. Skipping."
            )
            continue

        # Store the gains for the joints controlled by this group
        for joint_name in controlled_joint_names:
            # Check if the joint name exists in *both* stiffness and damping dicts
            kp = stiffness_dict.get(joint_name, default_kp)
            kd = damping_dict.get(joint_name, default_kd)

            if kp != default_kp and kd != default_kd:
                # Store the found gains only if BOTH were found for this joint in this group
                if joint_name in joint_gains_map:
                    warnings.warn(
                        f"Joint '{joint_name}' found in multiple actuator groups ('{joint_gains_map[joint_name]['group']}' and '{group_name}'). Using gains from the latter."
                    )
                joint_gains_map[joint_name] = {"kp": kp, "kd": kd, "group": group_name}
                # else:
                # Optionally warn if a joint is in the group but missing gains
                # if joint_name in target_joint_names: # Only warn if it's a joint we care about
                #    warnings.warn(f"Joint '{joint_name}' in group '{group_name}' but missing Kp ({kp}) or Kd ({kd}) in config dictionaries.")
                pass

    # Now, populate the output lists based on the requested joint names
    for i, joint_name in enumerate(target_joint_names):
        joint_idx = joint_indices[i]
        if joint_name in joint_gains_map:
            kp = joint_gains_map[joint_name]["kp"]
            kd = joint_gains_map[joint_name]["kd"]
            group = joint_gains_map[joint_name]["group"]
            stiffnesses.append(kp)
            dampings.append(kd)
            print(
                f"  - Joint '{joint_name}' (Idx {joint_idx}): Found Kp={kp}, Kd={kd} (from group '{group}')"
            )
        else:
            stiffnesses.append(default_kp)
            dampings.append(default_kd)
            print(
                f"  - Joint '{joint_name}' (Idx {joint_idx}): Gains NOT FOUND in any group's config dictionaries."
            )

    print("-" * 30)  # Separator

    return stiffnesses, dampings


def run_simulation_step_response(
    sim: sim_utils.SimulationContext, scene: InteractiveScene
):
    """Runs the simulation loop to observe step response for multiple joints."""
    robot: Articulation = scene["robot"]

    # -- Configuration for Step Response Test --
    # Select arm joint indices (make sure names match your robot USD/Config)
    arm_joint_names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]
    try:
        # Get indices for the environment 0
        arm_joint_indices_env0, _ = robot.find_joints(arm_joint_names)
        # Convert to a list for easier indexing later
        arm_joint_indices = arm_joint_indices_env0
        print(f"Using arm joint indices: {arm_joint_indices}")
        print(f"Corresponding joint names: {arm_joint_names}")
    except IndexError as e:
        print(f"Error finding joints: {e}. Available joints: {robot.joint_names}")
        return
    except Exception as e:
        print(f"An error occurred finding joints: {e}")
        print(f"Available joints: {robot.joint_names}")
        return

    num_arm_joints = len(arm_joint_indices)

    # Define initial and target poses (adjust as needed)
    # Ensure the step change is significant enough for all joints you want to observe
    initial_joint_pos = robot.data.default_joint_pos[:, arm_joint_indices].clone()
    target_joint_pos = initial_joint_pos.clone()
    # Example: Change multiple joint angles significantly
    # Make sure the target is within joint limits if possible
    target_joint_pos[:, 0] += 1.0  # Add ~57 degrees to shoulder_pan
    target_joint_pos[:, 1] -= 0.8  # Subtract ~45 degrees from shoulder_lift
    target_joint_pos[:, 2] += 0.5  # Add ~28 degrees to elbow
    target_joint_pos[:, 3] += 0.3
    target_joint_pos[:, 4] -= 0.4
    target_joint_pos[:, 5] += 0.6
    print(f"Initial Pose (arm joints): {initial_joint_pos.cpu().numpy()}")
    print(f"Target Pose (arm joints):  {target_joint_pos.cpu().numpy()}")

    # Simulation parameters
    sim_dt = sim.get_physics_dt()
    step_change_time = 1.0  # Time (in seconds) when the target pose changes
    simulation_duration = (
        step_change_time + 4.0
    )  # Total simulation time (e.g., 4s after step)
    print(f"Simulation dt: {sim_dt:.6f} s")
    print(f"Step change will occur at: {step_change_time:.2f} s")
    print(f"Simulation will run for: {simulation_duration:.2f} s")

    # Data recording setup
    recorded_data = {
        "time": [],
        "target_pos": [],
        "actual_pos": [],
        "actual_vel": [],
        "actual_acc": [],
    }

    # Get stiffness and damping for titles (Call the helper function)
    # Note: This function needs careful adaptation to your specific robot config!
    kps, kds = get_joint_pd_gains(robot, arm_joint_indices)

    # Simulation loop
    sim_time = 0.0
    # Ensure current_target has the correct shape (num_envs, num_joints)
    current_target = initial_joint_pos.clone().to(robot.device)

    while simulation_app.is_running():
        if sim_time >= simulation_duration:
            print(f"Simulation ended at {sim_time:.2f} s.")
            break

        if sim_time >= step_change_time and torch.all(
            current_target == initial_joint_pos  # Check against initial pose
        ):
            print(f"Applying step change to target pose at {sim_time:.3f} s...")
            current_target = target_joint_pos.clone().to(
                robot.device
            )  # Ensure it's on the correct device

        # Set the target for the arm joints using the correct indices
        # Need arm_joint_indices as a tensor on the correct device for indexing
        robot.set_joint_position_target(
            current_target,
            joint_ids=torch.tensor(arm_joint_indices, device=robot.device),
        )

        # Perform one simulation step
        robot.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

        # Record data (only for env 0 if num_envs > 1)
        recorded_data["time"].append(sim_time)
        recorded_data["target_pos"].append(
            current_target[0].cpu().numpy()
        )  # Record target for env 0
        recorded_data["actual_pos"].append(
            robot.data.joint_pos[0, arm_joint_indices].cpu().numpy()
        )
        recorded_data["actual_vel"].append(
            robot.data.joint_vel[0, arm_joint_indices].cpu().numpy()
        )
        recorded_data["actual_acc"].append(
            robot.data.joint_acc[0, arm_joint_indices].cpu().numpy()
        )

        sim_time += sim_dt

    # --- Simulation loop finished ---

    # --- Plotting ---
    if not recorded_data["time"]:
        print("No data recorded, skipping plotting.")
        return

    print("Plotting results for all specified arm joints...")
    time_arr = np.array(recorded_data["time"])
    target_pos_arr = np.array(recorded_data["target_pos"])
    actual_pos_arr = np.array(recorded_data["actual_pos"])
    actual_vel_arr = np.array(recorded_data["actual_vel"])
    actual_acc_arr = np.array(recorded_data["actual_acc"])

    # Create plots for each joint
    num_plots = num_arm_joints
    # Arrange plots in a grid: num_joints rows, 3 columns (Pos, Vel, Acc)
    fig, axs = plt.subplots(
        num_plots, 3, figsize=(15, 3 * num_plots), sharex=True
    )  # Width, Height
    fig.suptitle(
        "Joint Step Responses", fontsize=16, y=0.99
    )  # Adjust y to prevent overlap

    for i in range(num_arm_joints):
        joint_name = arm_joint_names[i]
        # Use retrieved Kp/Kd for this specific joint index `i` from the lists
        kp_val = kps[i]
        kd_val = kds[i]
        plot_title_prefix = f"{joint_name}\n(Kp={kp_val}, Kd={kd_val})"

        # Ensure axs is treated as a 2D array even if num_plots is 1
        current_axs_row = axs if num_plots == 1 else axs[i]

        # Plot Position
        ax_pos = current_axs_row[0]
        ax_pos.plot(time_arr, actual_pos_arr[:, i], label="Actual")
        ax_pos.plot(
            time_arr,
            target_pos_arr[:, i],
            label="Target",
            linestyle="--",
            color="red",
        )
        ax_pos.set_title(f"{plot_title_prefix} - Position")
        ax_pos.set_ylabel("Position (rad)")
        ax_pos.legend()
        ax_pos.grid(True)

        # Plot Velocity
        ax_vel = current_axs_row[1]
        ax_vel.plot(time_arr, actual_vel_arr[:, i], label="Actual")
        # Plot velocity limits if available and meaningful
        joint_idx_in_robot = arm_joint_indices[i]  # Actual index in robot.data
        if hasattr(robot.data, "joint_vel_limits"):
            vel_limit = robot.data.joint_vel_limits[0, joint_idx_in_robot].item()
            ax_vel.axhline(
                vel_limit,
                color="orange",
                linestyle="--",
                label=f"Limit ({vel_limit:.2f})",
            )
            ax_vel.axhline(-vel_limit, color="orange", linestyle="--")
        ax_vel.set_title(f"{plot_title_prefix} - Velocity")
        ax_vel.set_ylabel("Velocity (rad/s)")
        ax_vel.legend()
        ax_vel.grid(True)

        # Plot Acceleration
        ax_acc = current_axs_row[2]
        ax_acc.plot(time_arr, actual_acc_arr[:, i], label="Actual")
        ax_acc.set_title(f"{plot_title_prefix} - Acceleration")
        ax_acc.set_ylabel("Acceleration (rad/s^2)")
        ax_acc.legend()
        ax_acc.grid(True)

    # Set common X label only on the bottom row
    bottom_axs_row = axs if num_plots == 1 else axs[-1]
    for ax in bottom_axs_row:
        ax.set_xlabel("Time (s)")

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])  # Adjust layout
    plt.show()


def main():
    """Main function."""
    if args_cli.num_envs > 1:
        print(
            "Warning: Running with num_envs > 1. Plotting will only show data for the first environment (env 0)."
        )

    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, 2.5, 1.8], [0.0, 0.0, 0.6])  # Adjusted view slightly

    # Design scene
    # !! 重要: 确保 UR5_AG95_CFG 使用的是你修改了 Kp/Kd 的配置 !!
    scene_cfg = RobotSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    print("[INFO]: Setup complete...")

    # Run the step response simulation and plotting
    run_simulation_step_response(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
