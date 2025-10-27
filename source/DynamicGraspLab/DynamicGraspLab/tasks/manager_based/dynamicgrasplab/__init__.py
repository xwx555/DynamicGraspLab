import gymnasium as gym
from . import agents

##
# Register Gym environments.
##

gym.register(
    id="DynamicGraspLab-Grasp-UR5-Object-State-v0",
    entry_point=f"{__name__}.grasp_env:GraspEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_object_state_env_cfg:GraspObjectStateEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_object_state_ppo_cfg.yaml",
    },
    disable_env_checker=True,
)

gym.register(
    id="DynamicGraspLab-Grasp-UR5-Object-State-Play-v0",
    entry_point=f"{__name__}.grasp_env:GraspEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_object_state_env_cfg:GraspObjectStateEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_object_state_ppo_cfg.yaml",
    },
    disable_env_checker=True,
)

gym.register(
    id="DynamicGraspLab-Grasp-UR5-RGBD-v0",
    entry_point=f"{__name__}.grasp_env:GraspEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_RGBD_env_cfg:GraspRGBDEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_RGBD_ppo_cfg.yaml",
    },
    disable_env_checker=True,
)

gym.register(
    id="DynamicGraspLab-Grasp-UR5-RGBD-Play-v0",
    entry_point=f"{__name__}.grasp_env:GraspEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_RGBD_env_cfg:GraspRGBDEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_RGBD_ppo_cfg.yaml",
    },
    disable_env_checker=True,
)
