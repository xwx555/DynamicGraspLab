import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="Play a checkpoint of an RL agent from skrl."
)
# --- Existing Arguments ---
parser.add_argument(
    "--video", action="store_true", default=False, help="Record videos during training."
)
parser.add_argument(
    "--video_length",
    type=int,
    default=200,
    help="Length of the recorded video (in steps).",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--checkpoint", type=str, default=None, help="Path to model checkpoint."
)
parser.add_argument(
    "--seed", type=int, default=None, help="Seed used for the environment"
)
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument(
    "--real-time",
    action="store_true",
    default=False,
    help="Run in real-time, if possible.",
)

parser.add_argument(
    "--num_episodes",
    type=int,
    default=10,
    help="Number of episodes to play before automatically closing. Default is 10.",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import random
import time
import torch

import skrl
from packaging import version


# check for minimum supported skrl version
SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.skrl import SkrlVecEnvWrapper

from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import DynamicGraspLab.tasks  # noqa: F401

# config shortcuts
algorithm = args_cli.algorithm.lower()
agent_cfg_entry_point = (
    "skrl_cfg_entry_point"
    if algorithm in ["ppo"]
    else f"skrl_{algorithm}_cfg_entry_point"
)


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    experiment_cfg: dict,
):
    """Play with skrl agent."""
    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = (
        args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    )
    env_cfg.sim.device = (
        args_cli.device if args_cli.device is not None else env_cfg.sim.device
    )

    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    experiment_cfg["seed"] = (
        args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    )
    env_cfg.seed = experiment_cfg["seed"]

    task_name = args_cli.task.split(":")[-1]

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join(
        "logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"]
    )
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # get checkpoint path
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", task_name)
        if not resume_path:
            print(
                "[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task."
            )
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path,
            run_dir=f".*_{algorithm}_{args_cli.ml_framework}",
            other_dirs=["checkpoints"],
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # create isaac environment
    env = gym.make(
        args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None
    )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step
            == 0,  # Record from the beginning of an episode segment
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        # Note: Recording might span across multiple episodes if video_length is long
        # Or capture only the start if an episode finishes quickly.
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

    # --- Find the base GraspEnv instance ---
    possible_base_env = env
    while hasattr(possible_base_env, "env"):
        possible_base_env = possible_base_env.env
    base_env = env.unwrapped
    print(f"[DEBUG] Found base environment of type: {type(base_env)}")

    # configure and instantiate the skrl runner
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    runner.agent.set_running_mode("eval")
    print("[INFO] Agent loaded and set to evaluation mode.")

    # --- Initialize logging CONDITIONALLY ---
    obs, _ = env.reset()
    timestep = 0
    episodes_played = 0  # <-- 初始化回合计数器
    print(
        f"[INFO] Starting simulation loop... Will play {args_cli.num_episodes} episodes."
    )

    # simulate environment
    try:
        while simulation_app.is_running():
            start_time = time.time()

            # run everything in inference mode
            with torch.inference_mode():
                # agent stepping
                outputs = runner.agent.act(
                    obs, timestep=0, timesteps=0
                )  # timestep/s unused in eval
                # - multi-agent (deterministic) actions
                if hasattr(env.unwrapped, "possible_agents"):
                    actions = {
                        a: outputs[-1][a].get("mean_actions", outputs[0][a])
                        for a in env.unwrapped.possible_agents
                    }
                # - single-agent (deterministic) actions
                else:
                    actions = outputs[-1].get("mean_actions", outputs[0])
                # env stepping (triggers internal env callbacks)
                # The environment wrapper automatically resets environments that are terminated or truncated
                obs, _, terminated, truncated, _ = env.step(actions)
                # print("actions:", actions)
                # --- 回合结束检查 ---
                if isinstance(terminated, torch.Tensor):
                    # 先合并终止和截断状态（某一项为True即视为done）
                    done_mask = torch.logical_or(terminated, truncated)
                    num_done = done_mask.sum().item()  # 计算有多少个环境完成
                    if num_done > 0:
                        episodes_played += num_done
                        print(
                            f"[INFO] {num_done} environment episodes finished, total {episodes_played}/{args_cli.num_episodes} episodes."
                        )
                elif isinstance(terminated, (bool, int)):
                    # 非向量化环境
                    if terminated or truncated:
                        episodes_played += 1
                        print(
                            f"[INFO] Episode {episodes_played}/{args_cli.num_episodes} completed."
                        )

            # --- 退出条件检查 ---
            # 1. 检查是否达到目标回合数
            if episodes_played >= args_cli.num_episodes:
                print(
                    f"[INFO] Target number of episodes ({args_cli.num_episodes}) reached. Stopping..."
                )
                break  # 退出 while 循环

            # 2. 检查是否达到视频录制长度 (如果启用了视频录制)
            if args_cli.video:
                timestep += 1  # 只在录制视频时增加步数计数器
                if timestep >= args_cli.video_length:
                    print(
                        f"[INFO] Video length ({args_cli.video_length}) reached. Stopping..."
                    )
                    break  # 退出 while 循环

            # time delay for real-time evaluation
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)

    finally:
        print("[INFO] Simulation loop ended or interrupted.")
        print("[INFO] Closing environment...")
        env.close()
        print("[INFO] Environment closed.")


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
