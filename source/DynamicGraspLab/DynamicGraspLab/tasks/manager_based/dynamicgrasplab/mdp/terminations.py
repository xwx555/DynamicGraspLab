from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_out_of_range(
    env: ManagerBasedRLEnv,
    range: dict[str, tuple[float, float]],
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体在超出给定范围内则结束回合"""
    object: RigidObject = env.scene[object_cfg.name]
    object_pos_w = object.data.root_pos_w
    object_pos_b = object_pos_w - env.scene.env_origins

    pos_range_list = [range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    pos_ranges = torch.tensor(pos_range_list, device=object.device)
    lower_bounds = pos_ranges[:, 0]
    upper_bounds = pos_ranges[:, 1]
    out_of_lower = torch.any(object_pos_b < lower_bounds, dim=-1)
    out_of_upper = torch.any(object_pos_b > upper_bounds, dim=-1)
    # print("Terminations: object_pos_b", object_pos_b)
    return out_of_lower | out_of_upper
