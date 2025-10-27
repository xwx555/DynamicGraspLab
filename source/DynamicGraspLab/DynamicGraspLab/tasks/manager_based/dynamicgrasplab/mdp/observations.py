from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_pos(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """机器人基坐标系下的物体位置"""
    object: RigidObject = env.scene[object_cfg.name]
    object_pos_w = object.data.root_pos_w
    object_pos_b = object_pos_w - env.scene.env_origins
    # print("object_pos_b", object_pos_b)
    return object_pos_b


def ee_pos(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """机器人基坐标系下的末端执行器位置"""
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_pos_b = ee_frame.data.target_pos_source[:, 0, :]
    # print("ee_pos_b", ee_pos_b)
    return ee_pos_b


def if_grasped(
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
    # 使第0个维度为并行环境的数量n
    grasped = grasped.unsqueeze(1)
    # print("if grasped", grasped)
    return grasped
