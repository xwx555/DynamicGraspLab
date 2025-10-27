from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.sensors import ContactSensor


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """根据物体和末端的距离给出稠密奖励"""

    object: RigidObject = env.scene[object_cfg.name]
    object_pos_w = object.data.root_pos_w
    object_pos_b = object_pos_w - env.scene.env_origins
    # print("real object pos:\t", object_pos_b.cpu().numpy())
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_pos_b = ee_frame.data.target_pos_source[:, 0, :]

    object_ee_distance = torch.norm(object_pos_b - ee_pos_b, dim=1)
    # print("object_ee_distance", object_ee_distance)
    object_ee_distance_reward = 1 - torch.tanh(object_ee_distance / std)
    # print("object_ee_distance_reward", object_ee_distance_reward)
    return object_ee_distance_reward


def grasping_object(
    env: ManagerBasedRLEnv,
    contact_sensor_finger_1_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_sensor_finger_1"
    ),
    contact_sensor_finger_2_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_sensor_finger_2"
    ),
    normal_force_threshold: float = 3.0,
) -> torch.Tensor:
    """通过夹爪指尖的力传感器是否大于阈值判断是否夹取到了物体"""
    contact_sensor_finger_1: ContactSensor = env.scene[contact_sensor_finger_1_cfg.name]
    contact_sensor_finger_2: ContactSensor = env.scene[contact_sensor_finger_2_cfg.name]

    # shape (4,)
    if (
        contact_sensor_finger_1.data.force_matrix_w is None
        or contact_sensor_finger_2.data.force_matrix_w is None
    ):
        raise ValueError("force_matrix_w is None for one or both contact sensors.")

    finger_1_normal_force = contact_sensor_finger_1.data.force_matrix_w[:, 0, 0, 0]
    finger_2_normal_force = contact_sensor_finger_2.data.force_matrix_w[:, 0, 0, 0]
    # print("finger_1_normal_force", finger_1_normal_force)
    # print("finger_2_normal_force", finger_2_normal_force)

    # 取对法向力取绝对值再比较力阈值
    grasped = torch.logical_and(
        torch.abs(finger_1_normal_force) > normal_force_threshold,
        torch.abs(finger_2_normal_force) > normal_force_threshold,
    )
    # print("if grasped", grasped)
    return grasped


def lifting_object(
    env: ManagerBasedRLEnv,
    lifting_hardness_coeff: float = 10.0,  # 控制奖励集中度的系数，越大越严格
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    command_name: str = "target_pose",
) -> torch.Tensor:
    """物体被提升到指定高度的稠密奖励"""

    object: RigidObject = env.scene[object_cfg.name]
    object_z_b = object.data.root_pos_w[:, 2]  # 世界坐标系和机器人基坐标系的高度一致
    # print("object_z_b", object_z_b)

    target_pose_b = env.command_manager.get_command(command_name)
    target_z_b = target_pose_b[:, 2]

    # 调用奖励函数grasping_object，获得抓住物体的环境的布尔值，大小为Size([n])
    grasped = grasping_object(env)
    object_target_distance = torch.abs(target_z_b - object_z_b)
    # print("object_target_distance", object_target_distance)

    lifting_object_reward = grasped * torch.exp(
        -lifting_hardness_coeff * object_target_distance
    )
    # print("lifting_object_reward", lifting_object_reward)
    return lifting_object_reward


def penalize_xy_velocity_if_grasped(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """
    如果物体被抓取,则惩罚其在XY平面上的速度。
    这鼓励在提升物体(Z轴运动)时,XY方向保持静止,从而实现垂直提升。
    """
    object_asset: RigidObject = env.scene[object_cfg.name]

    # 获取物体在世界坐标系下的线性速度
    # object_asset.data.root_lin_vel_w 的形状是 (num_envs, 3) -> (vx, vy, vz)
    object_lin_vel_w = object_asset.data.root_lin_vel_w

    # 提取XY平面上的速度分量
    # 对于固定基座的机器人，世界坐标系下的XY速度和机器人基座坐标系下的XY速度范数是相同的。
    # 如果机器人基座会移动或旋转（非初始偏移），则需要更复杂的坐标转换。
    # 这里我们假设基座固定或XY平面速度可以直接使用世界坐标系下的。
    object_xy_vel = object_lin_vel_w[:, 0:2]  # (num_envs, 2)

    # 计算XY平面上的速率（速度的模）
    object_xy_speed = torch.norm(object_xy_vel, dim=1)  # (num_envs,)

    # 判断物体是否被抓取 (使用你已有的函数)
    grasped = grasping_object(env)  # (num_envs,)

    # 只有在物体被抓取的状态下，才施加XY速度惩罚
    # penalty_coeff 是一个正数，表示惩罚的强度
    # 奖励函数返回负值表示惩罚
    penalty = object_xy_speed * grasped.float()

    # print("---" * 20)
    # print("object_xy_speed", object_xy_speed)
    # print("grasped", grasped)
    # print("xy_velocity_penalty", penalty)
    # print("---" * 20)

    return penalty


def lifting_object_to_target_height(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    command_name: str = "target_pose",
) -> torch.Tensor:
    """物体被夹取且抬起到或超过指令高度则返回True"""

    object: RigidObject = env.scene[object_cfg.name]
    object_z_b = object.data.root_pos_w[:, 2]  # 世界坐标系和机器人基坐标系的高度一致

    target_pose_b = env.command_manager.get_command(command_name)
    target_z_b = target_pose_b[:, 2]

    # 调用奖励函数grasping_object，获得抓住物体的环境的布尔值，大小为Size([n])
    grasped = grasping_object(env)
    object_target_distance = target_z_b - object_z_b
    # print("object_target_distance", object_target_distance)

    grasped_and_lifted_to_target = torch.logical_and(
        grasped, object_target_distance <= 0.0
    )
    # print("grasped_and_lifted_to_target", grasped_and_lifted_to_target)
    return grasped_and_lifted_to_target
