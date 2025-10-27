from __future__ import annotations

import torch
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from isaaclab.envs.mdp.curriculums import modify_term_cfg


if TYPE_CHECKING:
    from ..grasp_env import GraspEnv


def check_and_update_curriculum_level(
    env: GraspEnv, env_ids: Sequence[int], max_level: int
):
    """
    检查是否满足升级条件，如果满足则提升课程等级。
    这是新课程学习流程的核心逻辑控制器。
    """
    # 动态打印当前指标
    print_dynamic_metrics(env)

    if env.curriculum_level >= max_level:
        # 已经是最高等级，无需再检查
        return

    # 获取当前阶段的成功率
    stage_success_rate = get_curriculum_stage_success_rate(env)

    # 检查是否满足升级条件
    if (
        stage_success_rate.float() >= env.curriculum_success_rate_threshold
        and env.curriculum_stage_completed_episodes_count
        >= env.curriculum_attempts_threshold
    ):
        # 满足条件，重置统计数据并提升等级
        env.curriculum_env_success_history_buffer.zero_()
        env.curriculum_env_fill_counts.zero_()
        env.curriculum_stage_completed_episodes_count = 0
        env.curriculum_level += 1
        # 打印等级提升信息
        sys.stdout.write(
            f"\n--- Level Up! New curriculum level: {env.curriculum_level} ---\n"
        )
        sys.stdout.flush()


def update_param_by_level(
    env: GraspEnv, env_ids: Sequence[int], old_value: Any, all_levels_params: list
) -> Any:
    """
    一个通用的 modify_fn ,根据当前课程等级从列表中选择新参数值。

    Args:
        env: 环境实例。
        env_ids: 环境ID序列。
        old_value: 参数当前的值。
        all_levels_params: 一个列表，包含了每个课程等级对应的参数值。

    Returns:
        如果等级有效，则返回新的参数值；否则返回 NO_CHANGE 标记。
    """
    # 1. 获取当前课程等级
    current_level = env.curriculum_level

    # 2. 检查等级是否有效
    if 0 <= current_level < len(all_levels_params):
        # 3. 使用等级作为索引，从列表中“查表”获取新值
        new_value = all_levels_params[current_level]

        # 4. (优化) 检查新值是否与旧值相同
        if new_value == old_value:
            return modify_term_cfg.NO_CHANGE

        # 5. 返回需要更新的新值
        return new_value
    else:
        # 如果等级无效，不进行任何修改
        return modify_term_cfg.NO_CHANGE


def get_curriculum_stage_success_rate(env: GraspEnv) -> torch.Tensor:
    if env.curriculum_history_window_size == 0:
        return torch.tensor(0.0, device=env.device)

    counts = env.curriculum_env_fill_counts
    if torch.all(counts == 0):
        return torch.tensor(0.0, device=env.device)

    col_indices = torch.arange(
        env.curriculum_history_window_size, device=env.device
    ).unsqueeze(0)
    start_valid_col_for_mask = (env.curriculum_history_window_size - counts).unsqueeze(
        1
    )
    valid_data_mask = col_indices >= start_valid_col_for_mask

    masked_buffer_values = (
        env.curriculum_env_success_history_buffer * valid_data_mask.float()
    )
    sum_of_successes_per_env = masked_buffer_values.sum(dim=1)

    env_sliding_window_rates = torch.zeros(env.num_envs, device=env.device)
    non_zero_counts_mask = counts > 0

    if torch.any(non_zero_counts_mask):
        relevant_sums = sum_of_successes_per_env[non_zero_counts_mask]
        relevant_counts = counts[non_zero_counts_mask].float()
        env_sliding_window_rates[non_zero_counts_mask] = relevant_sums / relevant_counts

    return env_sliding_window_rates.mean()


def print_dynamic_metrics(env):
    """
    动态打印指定的RL训练指标到终端的单行。
    """
    try:
        stage_success_rate = get_curriculum_stage_success_rate(env)
        completed_episodes = getattr(
            env, "curriculum_stage_completed_episodes_count", 0
        )
        current_level = getattr(env, "curriculum_level", 0)
        success_threshold = getattr(env, "curriculum_success_rate_threshold", 0.0)
        attempts_threshold = getattr(env, "curriculum_attempts_threshold", 0)
        common_step = getattr(env, "common_step_counter", 0)

        if isinstance(stage_success_rate, torch.Tensor):
            stage_success_rate_val = stage_success_rate.item()
        else:
            stage_success_rate_val = stage_success_rate

        metrics_str = (
            f"Step: {common_step:<7} | "
            f"Lvl: {current_level:<2} | "
            f"Eps Done: {completed_episodes:<5} | "
            f"Stage SR: {stage_success_rate_val:.3f} | "
            f"Lvl SR Thresh: {success_threshold:.2f} | "
            f"Lvl Att Thresh: {attempts_threshold:<5}"
        )

        terminal_width = 100
        padding_spaces = " " * max(0, terminal_width - len(metrics_str) - 1)

        sys.stdout.write(f"\r{metrics_str}{padding_spaces}")
        sys.stdout.flush()

    except AttributeError as e:
        if not hasattr(print_dynamic_metrics, "_error_printed"):
            print(f"\nError accessing env attribute for metrics: {e}", file=sys.stderr)
            print_dynamic_metrics._error_printed = True
    except Exception as e:
        if not hasattr(print_dynamic_metrics, "_error_printed"):
            print(f"\nError during metrics printing: {e}", file=sys.stderr)
            print_dynamic_metrics._error_printed = True
