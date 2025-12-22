from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import random
import numpy as np
import os
import omni.usd
import cv2
import zipfile
import urllib.request
from pathlib import Path

from isaaclab.assets.asset_base import AssetBase
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.command_manager import CommandTerm
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms
from isaaclab.assets import Articulation, RigidObject
from isaaclab.sensors import tiled_camera
from isaaclab.sensors import save_images_to_file
from isaaclab.sensors import ContactSensor
import isaaclab.utils.math as math_utils


if TYPE_CHECKING:
    try:
        # 尝试相对导入
        from ..grasp_env import GraspEnv  # 使用 ..
    except ImportError:
        # 如果相对导入失败，尝试绝对路径
        try:
            from isaaclab_tasks.manager_based.manipulation.grasp.grasp_env import (
                GraspEnv,
            )
        except ImportError:
            # 最后回退到基础类型
            from isaaclab.envs import ManagerBasedRLEnv as GraspEnv

def check_and_download_textures():
    """检查纹理是否存在，若不存在则从 GitHub Release 下载并解压"""
    assets_root = Path(os.path.expanduser("~/DynamicGraspLab/source/DynamicGraspLab/DynamicGraspLab/assets/table"))
    texture_dir = assets_root / "table_texture"
    zip_url = "https://github.com/xwx555/DynamicGraspLab/releases/download/v1.0.0/table_texture.zip"

    if not texture_dir.exists():
        print(f"[DynamicGraspLab] Local texture directory not found: {texture_dir}")
        print(f"[DynamicGraspLab] Downloading resources from {zip_url}... Please wait.")
        
        # 确保父目录存在
        assets_root.mkdir(parents=True, exist_ok=True)
        zip_save_path = assets_root / "table_texture.zip"

        try:
            # 下载文件
            urllib.request.urlretrieve(zip_url, zip_save_path)
            
            # 解压文件
            print("[DynamicGraspLab] Download complete, extracting...")
            with zipfile.ZipFile(zip_save_path, 'r') as zip_ref:
                zip_ref.extractall(assets_root)
            print("[DynamicGraspLab] Texture resources are ready.")
            
        except Exception as e:
            print(f"[Error] Failed to download or extract textures: {e}")

            raise e
        finally:
            # 清理压缩包
            if zip_save_path.exists():
                os.remove(zip_save_path)
    
    return str(texture_dir)

TEXTURE_BASE_PATH = check_and_download_textures()

AVAILABLE_TEXTURE_SETS = [
    {
        "name": "laminate_floor",
        "diffuse": f"{TEXTURE_BASE_PATH}/laminate_floor/laminate_floor_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/laminate_floor/laminate_floor_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/laminate_floor/laminate_floor_nor_gl_4k.exr",
        "ao": None,
    },
    {
        "name": "laminate_floor_03",
        "diffuse": f"{TEXTURE_BASE_PATH}/laminate_floor_03/laminate_floor_03_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/laminate_floor_03/laminate_floor_03_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/laminate_floor_03/laminate_floor_03_nor_gl_4k.exr",
        "ao": None,
    },
    {
        "name": "oak_veneer_01",
        "diffuse": f"{TEXTURE_BASE_PATH}/oak_veneer_01/oak_veneer_01_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/oak_veneer_01/oak_veneer_01_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/oak_veneer_01/oak_veneer_01_nor_gl_4k.exr",
        "ao": f"{TEXTURE_BASE_PATH}/oak_veneer_01/oak_veneer_01_ao_4k.jpg",
    },
    {
        "name": "plywood",
        "diffuse": f"{TEXTURE_BASE_PATH}/plywood/plywood_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/plywood/plywood_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/plywood/plywood_nor_gl_4k.exr",
        "ao": None,
    },
    {
        "name": "wood_floor",
        "diffuse": f"{TEXTURE_BASE_PATH}/wood_floor/wood_floor_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/wood_floor/wood_floor_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/wood_floor/wood_floor_nor_gl_4k.exr",
        "ao": None,
    },
    {
        "name": "kitchen_wood",
        "diffuse": f"{TEXTURE_BASE_PATH}/kitchen_wood/kitchen_wood_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/kitchen_wood/kitchen_wood_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/kitchen_wood/kitchen_wood_nor_gl_4k.exr",
        "ao": None,
    },
    {
        "name": "rectangular_parquet",
        "diffuse": f"{TEXTURE_BASE_PATH}/rectangular_parquet/rectangular_parquet_diff_4k.jpg",
        "roughness": f"{TEXTURE_BASE_PATH}/rectangular_parquet/rectangular_parquet_rough_4k.exr",
        "normal": f"{TEXTURE_BASE_PATH}/rectangular_parquet/rectangular_parquet_nor_gl_4k.exr",
        "ao": f"{TEXTURE_BASE_PATH}/rectangular_parquet/rectangular_parquet_ao_4k.jpg",
    },
]

TEXTURE_PRIM_NAMES_MAP = {
    "diffuse": "inputs:diffuse_texture",
    "roughness": "inputs:reflectionroughness_texture",
    "normal": "inputs:normalmap_texture",
    "ao": "inputs:ao_texture",
}


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def set_robot_joint_pos_limits(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    lower_limits: list,
    upper_limits: list,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """设置机器人关节位置限制"""
    robot: Articulation = env.scene[robot_cfg.name]

    lower_limits_tensor = torch.tensor(lower_limits, device=env.device)
    upper_limits_tensor = torch.tensor(upper_limits, device=env.device)
    robot_joint_limits = torch.stack(
        [lower_limits_tensor, upper_limits_tensor], dim=-1
    ).unsqueeze(0)
    robot_joint_limits = robot_joint_limits.repeat(env.num_envs, 1, 1)
    all_joint_limits = robot.data.soft_joint_pos_limits.clone()
    all_joint_limits[:, :6, :] = robot_joint_limits
    robot.write_joint_position_limit_to_sim(all_joint_limits)


def reset_object_pose_left_right_or_center(
    env: GraspEnv,
    env_ids: torch.Tensor,
    left_right_rect_range: dict[str, tuple[float, float]],
    center_pose_range: dict[str, tuple[float, float]],
    random_orientations: bool = True,
    mode: str = "center",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """
    在给定的范围的左、右或中心随机选择物体的初始位置。
    如果选择中心，物体初始速度为0。
    如果选择左或右，物体初始速度也为0，后续由 set_object_vel 根据位置判断是否施加速度。
    """

    valid_modes = {"center", "left", "right", "both_sides", "random"}
    if mode not in valid_modes:
        raise ValueError(
            f"Invalid mode '{mode}'. Expected one of: {', '.join(valid_modes)}"
        )

    object_asset: RigidObject = env.scene[object_cfg.name]
    num_envs_to_reset = len(env_ids)

    # 获取物体默认的根状态，主要用于获取默认的z高度和朝向
    default_root_state = object_asset.data.default_root_state[env_ids].clone()
    if random_orientations:
        # 随机初始姿态
        initial_orientations = math_utils.random_orientation(
            len(env_ids), device=object_asset.device
        )
    else:
        # 默认初始姿态
        initial_orientations = default_root_state[:, 3:7]
    # 初始速度统一设置为0 (x,y,z, wx,wy,wz)
    initial_velocities = torch.zeros(num_envs_to_reset, 6, device=object_asset.device)

    # 根据不同的模式执行操作,0=左侧, 1=右侧, 2=中心
    if mode == "center":
        placement_type = torch.full(
            (num_envs_to_reset,), 2, dtype=torch.long, device=object_asset.device
        )  # 全为中心的情况
    elif mode == "left":
        placement_type = torch.full(
            (num_envs_to_reset,), 0, dtype=torch.long, device=object_asset.device
        )  # 全为左侧的情况
    elif mode == "right":
        placement_type = torch.full(
            (num_envs_to_reset,), 1, dtype=torch.long, device=object_asset.device
        )  # 全为右侧的情况
    elif mode == "both_sides":
        placement_type = torch.randint(
            0, 2, (num_envs_to_reset,), device=object_asset.device
        )  # 只有左或右的情况
    elif mode == "random":
        placement_type = torch.randint(
            0, 3, (num_envs_to_reset,), device=object_asset.device
        )  # 均等概率

    env.object_moving_mode[env_ids] = placement_type

    # 初始化一个用于存储采样位置的张量 (相对于环境原点)
    sampled_positions_relative = torch.zeros(
        num_envs_to_reset, 3, device=object_asset.device
    )

    # --- 情况 1: 放置在左侧 (placement_type == 0) ---
    mask_left = placement_type == 0
    num_left = torch.sum(mask_left).item()
    if num_left > 0:
        # X坐标固定在 left_right_rect_range 的左边界
        sampled_positions_relative[mask_left, 0] = left_right_rect_range["x"][0]
        # Y坐标在 left_right_rect_range["y"] 内随机
        sampled_positions_relative[mask_left, 1] = math_utils.sample_uniform(
            lower=left_right_rect_range["y"][0],
            upper=left_right_rect_range["y"][1],
            size=(num_left,),
            device=object_asset.device,
        )
        # Z坐标使用默认的Z值 (通常是物体底部接触桌面的高度)
        sampled_positions_relative[mask_left, 2] = default_root_state[mask_left, 2]

    # --- 情况 2: 放置在右侧 (placement_type == 1) ---
    mask_right = placement_type == 1
    num_right = torch.sum(mask_right).item()
    if num_right > 0:
        # X坐标固定在 left_right_rect_range 的右边界
        sampled_positions_relative[mask_right, 0] = left_right_rect_range["x"][1]
        # Y坐标在 left_right_rect_range["y"] 内随机
        sampled_positions_relative[mask_right, 1] = math_utils.sample_uniform(
            lower=left_right_rect_range["y"][0],
            upper=left_right_rect_range["y"][1],
            size=(num_right,),
            device=object_asset.device,
        )
        # Z坐标使用默认的Z值
        sampled_positions_relative[mask_right, 2] = default_root_state[mask_right, 2]

    # --- 情况 3: 放置在中心 (placement_type == 2) ---
    mask_center = placement_type == 2
    num_center = torch.sum(mask_center).item()
    if num_center > 0:
        # X坐标在 center_pose_range["x"] 内随机
        sampled_positions_relative[mask_center, 0] = math_utils.sample_uniform(
            lower=center_pose_range["x"][0],
            upper=center_pose_range["x"][1],
            size=(num_center,),
            device=object_asset.device,
        )
        # Y坐标在 center_pose_range["y"] 内随机
        sampled_positions_relative[mask_center, 1] = math_utils.sample_uniform(
            lower=center_pose_range["y"][0],
            upper=center_pose_range["y"][1],
            size=(num_center,),
            device=object_asset.device,
        )
        sampled_positions_relative[mask_center, 2] = default_root_state[mask_center, 2]

    # 将相对位置转换为世界坐标
    final_positions_world = env.scene.env_origins[env_ids] + sampled_positions_relative

    # 写入姿态和速度到仿真
    object_asset.write_root_pose_to_sim(
        torch.cat([final_positions_world, initial_orientations], dim=-1),
        env_ids=env_ids,
    )
    object_asset.write_root_velocity_to_sim(initial_velocities, env_ids=env_ids)


def set_object_vel(
    env: GraspEnv,
    env_ids: torch.Tensor,
    sine_vel_to_left_command_name: str,
    sine_vel_to_right_command_name: str,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """根据物体当前的位置和 env.object_moving_mode 设置物体的速度"""
    # 获取object及其位置信息
    object_entity = env.scene[object_cfg.name]
    object_position_w_z = object_entity.data.root_link_pos_w[env_ids, 2]

    # 没有被抓取起来的环境才会被设置速度
    no_lifted_mask = object_position_w_z < minimal_height

    # 获取2种速度命令对象
    # 这些命令通常是 (lin_vel_x, lin_vel_y, lin_vel_z)
    sine_vel_to_left_command = env.command_manager.get_command(
        sine_vel_to_left_command_name
    )[env_ids]
    sine_vel_to_right_command = env.command_manager.get_command(
        sine_vel_to_right_command_name
    )[env_ids]

    # 获取当前env_ids对应的移动模式
    # env.object_moving_mode 是一个针对所有环境的张量，需要根据 env_ids 进行索引
    current_moving_modes = env.object_moving_mode[env_ids]

    # 创建基于模式的掩码
    # 模式0: 物体从左侧生成，给予 sine_vel_to_right_command
    mode_0_mask = current_moving_modes == 0
    # 模式1: 物体从右侧生成，给予 sine_vel_to_left_command
    mode_1_mask = current_moving_modes == 1
    # 模式2: 物体在中间位置生成，给予0的线速度和角速度
    mode_2_mask = current_moving_modes == 2

    # 使用与 object_entity.data.default_root_state 相同的设备
    new_root_vel = torch.zeros_like(
        object_entity.data.default_root_state[env_ids, 7:13]
    )  # 7:10 lin_vel, 10:13 ang_vel

    # 结合 no_lifted_mask 应用速度
    # 模式0：从左到右
    apply_mode_0_mask = mode_0_mask & no_lifted_mask
    if apply_mode_0_mask.any():
        new_root_vel[apply_mode_0_mask, :3] = sine_vel_to_right_command[
            apply_mode_0_mask
        ]
        # 角速度默认为0，因为 new_root_vel 初始化为0

    # 模式1：从右到左
    apply_mode_1_mask = mode_1_mask & no_lifted_mask
    if apply_mode_1_mask.any():
        new_root_vel[apply_mode_1_mask, :3] = sine_vel_to_left_command[
            apply_mode_1_mask
        ]
        # 角速度默认为0

    # 模式2：中间生成，速度为0
    apply_mode_2_mask = mode_2_mask & no_lifted_mask
    if apply_mode_2_mask.any():
        new_root_vel[apply_mode_2_mask, :] = 0.0  # 设置线速度和角速度均为0

    object_entity.write_root_velocity_to_sim(new_root_vel, env_ids)


def randomize_joint_pos_by_gaussian_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    mean: float,
    std: float,
    asset_cfg: SceneEntityCfg,
):
    """根据高斯分布随机化关节位置"""
    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(
            asset_cfg.joint_ids, dtype=torch.int, device=asset.device
        )

    # Add gaussian noise to joint states
    joint_pos = asset.data.default_joint_pos[env_ids[:, None], joint_ids].clone()
    joint_pos += math_utils.sample_gaussian(
        mean, std, joint_pos.shape, joint_pos.device
    )

    # Clamp joint pos to limits
    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids[:, None], joint_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    # Set into the physics simulation
    asset.write_joint_position_to_sim(joint_pos, joint_ids, env_ids)


def randomize_joint_pos_by_uniform(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    joint_pos_limits: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """向量化版本的均匀分布关节位置随机化"""
    # 获取资产对象
    asset: Articulation = env.scene[asset_cfg.name]
    device = asset.device

    # 处理环境ID（若未指定则默认全部环境）
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device)

    # 解析关节索引配置
    if asset_cfg.joint_ids == slice(None):
        joint_indices = slice(None)
        num_joints = asset.num_joints
    else:
        joint_indices = torch.tensor(
            asset_cfg.joint_ids, dtype=torch.int, device=device
        )
        num_joints = len(asset_cfg.joint_ids)

    # 验证输入参数
    if len(joint_pos_limits) != num_joints:
        raise ValueError(
            f"关节范围数量错误：预期 {num_joints}，实际 {len(joint_pos_limits)}"
        )

    # 将上下限转换为张量并进行有效性检查
    lower = torch.tensor(
        [x[0] for x in joint_pos_limits], device=device
    )  # (num_joints,)
    upper = torch.tensor(
        [x[1] for x in joint_pos_limits], device=device
    )  # (num_joints,)

    # 获取环境数量并扩展张量维度
    num_envs = len(env_ids)
    lower_expanded = lower.unsqueeze(0).expand(num_envs, -1)  # (num_envs, num_joints)
    upper_expanded = upper.unsqueeze(0).expand(num_envs, -1)  # (num_envs, num_joints)

    # 批量生成采样值 (向量化操作)
    joint_pos = math_utils.sample_uniform(
        lower=lower_expanded,
        upper=upper_expanded,
        size=(num_envs, num_joints),  # 显式指定形状
        device=device,
    )

    # 将位置写入物理仿真
    asset.write_joint_position_to_sim(joint_pos, joint_indices, env_ids)


def randomize_gripper_vel_limits(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    joint_vel_limits_range: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """向量化版本的均匀分布关节位置随机化"""
    # 获取资产对象
    asset: Articulation = env.scene[asset_cfg.name]
    device = asset.device

    # 处理环境ID（若未指定则默认全部环境）
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device)

    # 解析关节索引配置
    if asset_cfg.joint_ids == slice(None):
        joint_indices = slice(None)
        num_joints = asset.num_joints
    else:
        joint_indices = torch.tensor(
            asset_cfg.joint_ids, dtype=torch.int, device=device
        )
        num_joints = len(asset_cfg.joint_ids)

    # 验证输入参数
    if len(joint_vel_limits_range) != num_joints:
        raise ValueError(
            f"关节范围数量错误：预期 {num_joints}，实际 {len(joint_vel_limits_range)}"
        )

    # 将上下限转换为张量并进行有效性检查
    lower = torch.tensor(
        [x[0] for x in joint_vel_limits_range], device=device
    )  # (num_joints,)
    upper = torch.tensor(
        [x[1] for x in joint_vel_limits_range], device=device
    )  # (num_joints,)

    # 获取环境数量并扩展张量维度
    num_envs = len(env_ids)
    lower_expanded = lower.unsqueeze(0).expand(num_envs, -1)  # (num_envs, num_joints)
    upper_expanded = upper.unsqueeze(0).expand(num_envs, -1)  # (num_envs, num_joints)

    # 批量生成采样值 (向量化操作)
    joint_vel_upper_limits = math_utils.sample_uniform(
        lower=lower_expanded,
        upper=upper_expanded,
        size=(num_envs, num_joints),  # 显式指定形状
        device=device,
    )

    # 将位置写入物理仿真
    asset.write_joint_velocity_limit_to_sim(
        joint_vel_upper_limits, joint_indices, env_ids
    )


def randomize_scene_lighting_intensity(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    intensity_range: tuple[float, float],
):
    """随机化特定环境的灯光强度"""

    stage = omni.usd.get_context().get_stage()
    if not stage:
        print("Error: Could not retrieve USD stage.")
        return

    for env_id in env_ids:
        light_path = f"/World/envs/env_{env_id.item()}/light"
        light_prim = stage.GetPrimAtPath(light_path)

        if not light_prim.IsValid():
            print(f"Warning: Light prim not found or invalid at path: {light_path}")
            continue

        # 随机化灯光强度
        new_intensity = random.uniform(intensity_range[0], intensity_range[1])

        # 获取强度属性
        intensity_attr = light_prim.GetAttribute("inputs:intensity")
        if not intensity_attr:
            print(
                f"Warning: Attribute 'inputs:intensity' not found on prim {light_path}. Check prim type and attribute name."
            )
            continue

        # 设置新的强度值
        try:
            intensity_attr.Set(new_intensity)
        except Exception as e:
            print(f"Error setting intensity for {light_path}: {e}")


def randomize_scene_lighting_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pos_range: dict[str, tuple[float, float]],
):
    """随机化特定环境的灯光位置"""

    stage = omni.usd.get_context().get_stage()
    if not stage:
        print("Error: Could not retrieve USD stage.")
        return

    for env_id in env_ids:
        light_path = f"/World/envs/env_{env_id.item()}/light"
        light_prim = stage.GetPrimAtPath(light_path)

        if not light_prim.IsValid():
            print(f"Warning: Light prim not found or invalid at path: {light_path}")
            continue

        # 随机化灯光位置
        pos = tuple(random.uniform(*pos_range[axis]) for axis in ("x", "y", "z"))

        # 获取位置属性
        pos_attr = light_prim.GetAttribute("xformOp:translate")
        if not pos_attr:
            print(
                f"Warning: Attribute 'xformOp:translate' not found on prim {light_path}. Check prim type and attribute name."
            )
            continue

        # 设置新的位置
        try:
            pos_attr.Set(pos)
        except Exception as e:
            print(f"Error setting pos for {light_path}: {e}")


def randomize_table_texture(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    texture_sets: list[dict] = AVAILABLE_TEXTURE_SETS,
    texture_prim_names: dict[str, str] = TEXTURE_PRIM_NAMES_MAP,
):
    """随机化特定环境中桌子材质使用的纹理贴图"""

    stage = omni.usd.get_context().get_stage()
    if not stage:
        print("Error: Could not retrieve USD stage.")
        return

    for env_id in env_ids:
        # 获取shader的prim路径
        shader_prim_path = (
            f"/World/envs/env_{env_id.item()}/WorkTable/Willow/Looks/Wood/Shader"
        )
        shader_prim = stage.GetPrimAtPath(shader_prim_path)
        if not shader_prim.IsValid():
            print(
                f"Warning: Shader prim not found or invalid at path: {shader_prim_path}"
            )
            continue

        # 随机选择一个纹理集
        chosen_set = random.choice(texture_sets)

        # 遍历需要更新的纹理类型
        for texture_type, prim_name in texture_prim_names.items():
            # 获取新的纹理路径
            new_texture_path = chosen_set.get(texture_type)
            # 更改纹理路径
            attr = shader_prim.GetAttribute(prim_name)
            try:
                if new_texture_path is None:
                    # 如果没有新的纹理路径，则设置为空纹理
                    attr.Set("")
                else:
                    attr.Set(new_texture_path)
            except Exception as e:
                print(f"Error setting texture for {shader_prim_path}: {e}")


def randomize_object_color(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    colors: dict[str, tuple[float, float]],
):
    """随机化特定环境的物体颜色"""

    stage = omni.usd.get_context().get_stage()
    if not stage:
        print("Error: Could not retrieve USD stage.")
        return

    for env_id in env_ids:
        object_shader_path = (
            f"/World/envs/env_{env_id.item()}/Object/Looks/PreviewSurface/Shader"
        )
        shader_prim = stage.GetPrimAtPath(object_shader_path)

        if not shader_prim.IsValid():
            print(
                f"Warning: Shader prim not found or invalid at path: {object_shader_path}"
            )
            continue

        _effective_colors = colors if colors is not None else {}  # 确保字典不是None
        _default_range = (0.0, 1.0)  # 定义默认颜色范围

        # 获取各通道范围，若未提供或无效则使用默认值
        _r_min, _r_max = _effective_colors.get("r", _default_range)
        _g_min, _g_max = _effective_colors.get("g", _default_range)
        _b_min, _b_max = _effective_colors.get("b", _default_range)

        # 生成随机颜色分量
        random_r = random.uniform(_r_min, _r_max)
        random_g = random.uniform(_g_min, _g_max)
        random_b = random.uniform(_b_min, _b_max)

        # 获取强度属性
        intensity_attr = shader_prim.GetAttribute("inputs:diffuseColor")
        if not intensity_attr:
            print(
                f"Warning: Attribute 'inputs:diffuseColor' not found on prim {shader_prim}. Check prim type and attribute name."
            )
            continue

        # 设置新的强度值
        try:
            intensity_attr.Set((random_r, random_g, random_b))
        except Exception as e:
            print(f"Error setting color for {shader_prim}: {e}")


def rgb_preprocess(rgb_img: torch.Tensor) -> torch.Tensor:
    rgb_img = rgb_img / 255.0
    return rgb_img


def rgb_preprocess_nor(rgb_img: torch.Tensor) -> torch.Tensor:
    images = rgb_img.float() / 255.0
    mean_tensor = torch.mean(images, dim=(1, 2), keepdim=True)
    images -= mean_tensor
    return images


def depth_to_colored_map_percentile_contrast(
    raw_depth_data: torch.Tensor,
    lower_percentile: float = 1.0,  # 例如，忽略最近的1%的点
    upper_percentile: float = 99.0,  # 例如，忽略最远的1%的点
) -> torch.Tensor:
    """
    使用百分位数动态确定归一化范围，以增强对比度。
    """
    if (
        raw_depth_data.ndim != 4
        or raw_depth_data.shape[0] != 1
        or raw_depth_data.shape[3] != 1
    ):
        # ... (错误处理同上)
        raise ValueError(
            f"Input shape error: expected [1,H,W,1], got {raw_depth_data.shape}"
        )

    depth = raw_depth_data.clone().squeeze()

    # 1. 获取有效深度值用于计算百分位数
    valid_depths = depth[torch.isfinite(depth) & (depth > 0)]  # 仅考虑有限且大于0的深度

    if valid_depths.numel() == 0:  # 如果没有有效深度点
        # 返回一个全黑或全某种颜色的图像
        print("Warning: No valid depth points found for percentile normalization.")
        depth_np_for_colormap = torch.zeros_like(depth).cpu().numpy()
    else:
        min_d = torch.quantile(valid_depths, lower_percentile / 100.0)
        max_d = torch.quantile(valid_depths, upper_percentile / 100.0)

        if max_d <= min_d:  # 如果计算出的范围无效或太小
            # 回退到全局最小/最大值，或者一个小的默认范围
            min_d = (
                torch.min(valid_depths)
                if valid_depths.numel() > 0
                else torch.tensor(0.0, device=depth.device)
            )
            max_d = (
                torch.max(valid_depths)
                if valid_depths.numel() > 0
                else torch.tensor(1.0, device=depth.device)
            )
            if max_d <= min_d:
                max_d = min_d + 1e-6  # 确保max_d > min_d

        # 2. 截断并归一化
        depth_clamped = torch.clamp(depth, min_d, max_d)
        range_interest = max_d - min_d
        if range_interest <= 1e-6:
            normalized_depth = torch.zeros_like(depth_clamped)
            if max_d > 0:
                normalized_depth[depth_clamped >= max_d - 1e-7] = 0.5
        else:
            normalized_depth = 1.0 - (depth_clamped - min_d) / range_interest

        normalized_depth = torch.clamp(normalized_depth, 0.0, 1.0)
        depth_np_for_colormap = normalized_depth.cpu().numpy()

    # 3. 应用颜色映射
    depth_uint8 = (depth_np_for_colormap * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # 4. 重建张量
    colored_tensor_float = torch.from_numpy(colored_rgb.astype(np.float32) / 255.0)
    # 从 [H, W, 3] 恢复到 [1, H, W, 3]
    result_tensor = colored_tensor_float.unsqueeze(0)

    return result_tensor.to(raw_depth_data.device)


def save_tensor_to_txt(tensor, filename, fmt="%.3f"):
    """
    将 PyTorch Tensor 保存为文本文件。

    Args:
        tensor (torch.Tensor): 要保存的张量 (形状类似 [B, H, W, C])。
        filename (str): 输出文本文件的路径。
        fmt (str): numpy.savetxt 中用于格式化数字的字符串。
    """
    # 确保目录存在
    output_dir = os.path.dirname(filename)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # 1. 检查 tensor 是否在 GPU 上，如果是，移到 CPU
    if tensor.is_cuda:
        tensor = tensor.cpu()

    # 2. 从计算图中分离（如果需要梯度的话）
    tensor = tensor.detach()

    # 3. 转换为 NumPy 数组
    np_array = tensor.numpy()

    # 4. 获取原始形状和通道数
    original_shape = np_array.shape
    if len(original_shape) != 4:
        raise ValueError(
            f"Expected a 4D tensor (B, H, W, C), but got shape {original_shape}"
        )

    num_channels = original_shape[-1]
    num_pixels = np.prod(original_shape[:-1])  # 计算 B * H * W

    # 5. Reshape 为 2D 数组 (N_pixels, N_channels)
    reshaped_array = np_array.reshape(num_pixels, num_channels)

    # 6. 准备文件头信息
    header = (
        f"Original Tensor Shape: {original_shape}\n"
        f"Saved as {reshaped_array.shape[0]} rows (pixels) and {reshaped_array.shape[1]} columns (channels)."
    )

    # 7. 使用 numpy.savetxt 保存
    try:
        np.savetxt(
            filename,
            reshaped_array,
            fmt=fmt,
            delimiter=" ",
            header=header,
            comments="# ",
        )
        print(f"Successfully saved tensor with shape {original_shape} to {filename}")
    except Exception as e:
        print(f"Error saving tensor to {filename}: {e}")


def show_info_for_debug(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    tiled_camera_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    contact_sensor_finger_1_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_sensor_finger_1"
    ),
    contact_sensor_finger_2_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_sensor_finger_2"
    ),
    command_name: str = "target_pose",
):
    """打印调试信息"""
    object: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    tiled_camera: tiled_camera = env.scene[tiled_camera_cfg.name]
    contact_sensor_finger_1: ContactSensor = env.scene[contact_sensor_finger_1_cfg.name]
    contact_sensor_finger_2: ContactSensor = env.scene[contact_sensor_finger_2_cfg.name]
    target_pose_commands: CommandTerm = env.command_manager.get_term(command_name)

    # ---相机相关---
    # 保存相机图片
    output_folder = "./outputs/tensors_txt"
    # print(tiled_camera)
    # # print("intrinsic_matrices", tiled_camera.data.intrinsic_matrices)
    # raw_rgb_data: torch.Tensor = tiled_camera.data.output["rgb"]
    # print("raw_rgb_data shape:", raw_rgb_data.shape)
    # print("raw_rgb_data dtype:", raw_rgb_data.dtype)
    # print("raw_rgb_data", raw_rgb_data.shape)
    # save_tensor_to_txt(raw_rgb_data, os.path.join(output_folder, "rgb_raw.txt"))
    # nor_processed_rgb_data = rgb_preprocess_nor(raw_rgb_data)
    # save_tensor_to_txt(
    #     nor_processed_rgb_data, os.path.join(output_folder, "rgb_processed_nor.txt")
    # )
    # processed_rgb_data = rgb_preprocess(raw_rgb_data)
    # save_tensor_to_txt(
    #     processed_rgb_data, os.path.join(output_folder, "rgb_processed.txt")
    # )
    # save_images_to_file(processed_rgb_data, "./outputs/processed_rgb_image.png")

    # raw_depth_data: torch.Tensor = tiled_camera.data.output["depth"]
    # print("raw_depth_data", raw_depth_data.shape)
    # print("raw_depth_data dtype:", raw_depth_data.dtype)
    # save_tensor_to_txt(raw_depth_data, os.path.join(output_folder, "depth_raw.txt"))
    # processed_depth_data = depth_to_colored_map_percentile_contrast(raw_depth_data)
    # save_images_to_file(processed_depth_data, "./outputs/processed_depth_image.png")

    # ---机器人相关---
    # 机器人关节限制
    # print("soft_joint_pos_limits", torch.rad2deg(robot.data.soft_joint_pos_limits))
    # print("joint_pos_limits", torch.rad2deg(robot.data.joint_pos_limits))

    # 关节角度
    # print("all joint pos", torch.rad2deg(robot.data.joint_pos))
    # print("robot joint pos:", torch.rad2deg(robot.data.joint_pos[:, :6]))
    # print("gripper joint pos:", torch.rad2deg(robot.data.joint_pos[:, 6:]))

    # 关节速度
    # print("joint vel:", robot.data.joint_vel[:, :6])
    # print("joint_vel_limits", robot.data.joint_vel_limits[:, :6])

    # 末端坐标系
    # ee_pos_b = ee_frame.data.target_pos_source[:, 0, :]
    # print("ee_pos_b", ee_pos_b)
    # ee_quat_b = ee_frame.data.target_quat_source[:, 0, :]
    # print("ee_quat_b", ee_quat_b)

    # PD相关
    # stiffness = robot.data.joint_stiffness[:, :6]
    # print("joint stiffness", stiffness)
    # damping = robot.data.joint_damping[:, :6]
    # print("joint damping", damping)
    # vel_limit = robot.data.soft_joint_vel_limits[:, :6]
    # print("joint vel limit", vel_limit)
    # effort_limit = robot.data.joint_effort_limits[:, :6]
    # print("joint effort limit", effort_limit)
    # stiffness = robot.data.joint_stiffness[:, 6:]
    # print("joint stiffness", stiffness)
    # damping = robot.data.joint_damping[:, 6:]
    # print("joint damping", damping)
    # damping = robot.data.joint_damping[:, 7]
    # print("finger1 joint damping", damping)
    # vel_limit = robot.data.joint_vel_limits[:, 7]
    # print("finger1 joint vel limit", vel_limit)
    # effort_limit = robot.data.joint_effort_limits[:, 7]
    # print("finger1 joint effort limit", effort_limit)
    # vel = robot.data.joint_vel[:, 7]
    # print("finger1 joint vel", vel)
    # effort = robot.data.joint_effort_target[:, 7]
    # print("finger1 joint effort", effort)

    # ---物体相关---
    # 物体高度
    # object_hight_w = object.data.root_link_pos_w[:, 2]
    # print("object_hight_w", object_hight_w)

    # 物体xy位置
    # object_pos_w = object.data.root_pos_w
    # object_pos_b = object_pos_w - env.scene.env_origins
    # # print("objeobject_pos_wct_w", object_pos_w)
    # # print("object_xy_b", object_pos_b[:, 0:2])
    # print("object_xyz_b", object_pos_b)

    # 物体速度
    # print("root_vel_w", object.data.root_vel_w)
    # print("root_lin_vel_w", object.data.root_lin_vel_w)
    # print(object.data.root_lin_vel_w)
    # print(object.data.root_lin_vel_b)

    # ---目标位置相关---
    # print(
    #     "object_target_distance", target_pose_commands.metrics["object_target_distance"]
    # )
    # print("if_success", target_pose_commands.metrics["if_success"])
    # print("epoch_count", target_pose_commands.epoch_count)
    # print("success_rate", target_pose_commands.success_rate)

    # 接触传感器相关
    # finger1_force_matrix_w: torch.tensor = contact_sensor_finger_1.data.force_matrix_w
    # print("-------------------------------")
    # print("contact_sensor_finger_1")
    # print("Received force matrix of: ", finger1_force_matrix_w)
    # finger_1_normal_force = contact_sensor_finger_1.data.force_matrix_w[:, 0, 0, 0]
    # print("finger_1_normal_force: ", finger_1_normal_force)
    # print("Received contact force of: ", contact_sensor_finger_1.data.net_forces_w)
    # print("contact_sensor_finger_2")
    # print("Received force matrix of: ", contact_sensor_finger_2.data.force_matrix_w)
    # print("Received contact force of: ", contact_sensor_finger_2.data.net_forces_w)

    # gripper_action_term: ActionTerm = env.action_manager.get_term("gripper_action")
    # print("in debug", gripper_action_term.cfg)
