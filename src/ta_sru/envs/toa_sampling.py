"""共享 TOA 的安全插值和按回合起点归一化的奖励。"""

from __future__ import annotations

import torch


def sample_toa(
    maps: torch.Tensor, map_ids: torch.Tensor, points: torch.Tensor, extent: float
) -> tuple[torch.Tensor, torch.Tensor]:
    size = maps.shape[-1]
    grid = (points + extent) * ((size - 1) / (2 * extent))
    valid = (
        torch.isfinite(grid).all(dim=-1)
        & (grid >= 0).all(dim=-1)
        & (grid <= size - 1).all(dim=-1)
    )
    grid = torch.nan_to_num(grid).clamp(0, size - 1)
    low = grid.floor().long()
    high = (low + 1).clamp(max=size - 1)
    weight = grid - low
    values = torch.zeros_like(grid[..., 0])
    flat = maps.reshape(-1)
    offsets = map_ids[:, None] * size * size
    for xi, yi, w in (
        (low[..., 0], low[..., 1], (1 - weight[..., 0]) * (1 - weight[..., 1])),
        (high[..., 0], low[..., 1], weight[..., 0] * (1 - weight[..., 1])),
        (low[..., 0], high[..., 1], (1 - weight[..., 0]) * weight[..., 1]),
        (high[..., 0], high[..., 1], weight[..., 0] * weight[..., 1]),
    ):
        sample = flat[offsets + yi * size + xi]
        finite = torch.isfinite(sample)
        valid &= finite | (w == 0)
        values += torch.where(finite, sample, 0) * w
    return torch.where(valid, values, torch.inf), valid


def normalized_progress(
    previous: torch.Tensor, current: torch.Tensor, start: torch.Tensor
) -> torch.Tensor:
    valid = (
        torch.isfinite(previous)
        & torch.isfinite(current)
        & torch.isfinite(start)
        & (start > 1e-6)
    )
    denominator = torch.where(valid, start, 1)
    delta = torch.where(valid, previous, 0) - torch.where(valid, current, 0)
    return delta / denominator


CRITIC_STATE_SIZE = 8


def compute_critic_privileged_state(
    *,
    toa_maps: torch.Tensor,
    toa_map_ids: torch.Tensor,
    clearance_maps: torch.Tensor,
    map_ids: torch.Tensor,
    local_position: torch.Tensor,
    yaw: torch.Tensor,
    relative_goal_xy: torch.Tensor,
    episode_start_toa: torch.Tensor,
    toa_normalization_max: float,
    arena_half_extent: float,
    toa_safe_distance: float,
    toa_slow_speed: float,
    toa_spacing: float,
) -> torch.Tensor:
    """构造 Critic 专用 8 维特权标量向量（全部有限、量纲归一化到 O(1)）。

    各维依次为：
    0. 剩余起点归一化 TOA（``T_cur / T_start``，截断到 ``[0, 2]``）
    1. 全局归一化 TOA（``T_cur / toa_normalization_max``，截断到 ``[0, 1]``）
    2. 机体系下 TOA 最优下降方向 x 分量（单位向量，范围 ``[-1, 1]``）
    3. 机体系下 TOA 最优下降方向 y 分量（单位向量，范围 ``[-1, 1]``）
    4. 归一化障碍物净空（``clearance / toa_safe_distance``，截断到 ``[-1, 1]``）
    5. 未截断机体系目标相对 x / 场地边长（截断到 ``[-2, 2]``）
    6. 未截断机体系目标相对 y / 场地边长（截断到 ``[-2, 2]``）
    7. 到目标水平距离 / 场地边长（截断到 ``[0, 2]``）
    """

    current_toa, current_valid = sample_toa(
        toa_maps, toa_map_ids, local_position.unsqueeze(1), arena_half_extent
    )
    current_toa = current_toa.squeeze(1)
    current_valid = current_valid.squeeze(1)

    start_denom = episode_start_toa.clamp_min(1.0e-6)
    toa_remaining_ratio = torch.where(
        current_valid,
        (current_toa / start_denom).clamp(0.0, 2.0),
        torch.full_like(current_toa, 2.0),
    )

    max_denom = max(float(toa_normalization_max), 1.0e-6)
    toa_global_norm = torch.where(
        current_valid,
        (current_toa / max_denom).clamp(0.0, 1.0),
        torch.ones_like(current_toa),
    )

    # 在机体系前后左右四个偏移点采样 TOA，直接得到机体系下的最优下降方向。
    step = max(float(toa_spacing), 0.15)
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    body_forward = torch.stack((cos_yaw, sin_yaw), dim=-1) * step
    body_left = torch.stack((-sin_yaw, cos_yaw), dim=-1) * step
    probe_points = torch.stack(
        (
            local_position + body_forward,
            local_position - body_forward,
            local_position + body_left,
            local_position - body_left,
        ),
        dim=1,
    )
    probe_values, probe_valid = sample_toa(
        toa_maps, toa_map_ids, probe_points, arena_half_extent
    )
    # 撞墙/越界侧替换为高于当前点的罚值，使梯度自然指向远离墙体且 TOA 下降的方向。
    penalty = step / max(float(toa_slow_speed), 1.0e-3)
    fallback = (
        torch.where(
            current_valid,
            current_toa,
            torch.full_like(current_toa, max_denom),
        )
        + penalty
    ).unsqueeze(1)
    safe_probes = torch.where(probe_valid, probe_values, fallback)
    descent_x = safe_probes[:, 1] - safe_probes[:, 0]
    descent_y = safe_probes[:, 3] - safe_probes[:, 2]
    descent_norm = torch.hypot(descent_x, descent_y)
    valid_grad = probe_valid.any(dim=-1) & (descent_norm > 1.0e-6)
    safe_norm = descent_norm.clamp_min(1.0e-6)
    toa_grad_x = torch.where(valid_grad, descent_x / safe_norm, torch.zeros_like(descent_x))
    toa_grad_y = torch.where(valid_grad, descent_y / safe_norm, torch.zeros_like(descent_y))

    clearance_val, clearance_valid = sample_toa(
        clearance_maps, map_ids, local_position.unsqueeze(1), arena_half_extent
    )
    clearance_val = clearance_val.squeeze(1)
    clearance_valid = clearance_valid.squeeze(1)
    safe_dist = max(float(toa_safe_distance), 1.0e-6)
    clearance_norm = torch.where(
        clearance_valid,
        (clearance_val / safe_dist).clamp(-1.0, 1.0),
        -torch.ones_like(clearance_val),
    )

    arena_span = max(2.0 * float(arena_half_extent), 1.0e-6)
    goal_xy_norm = (relative_goal_xy / arena_span).clamp(-2.0, 2.0)
    goal_dist_norm = (
        torch.linalg.vector_norm(relative_goal_xy, dim=-1) / arena_span
    ).clamp(0.0, 2.0)

    state = torch.stack(
        (
            toa_remaining_ratio,
            toa_global_norm,
            toa_grad_x,
            toa_grad_y,
            clearance_norm,
            goal_xy_norm[:, 0],
            goal_xy_norm[:, 1],
            goal_dist_norm,
        ),
        dim=-1,
    )
    return torch.nan_to_num(state, nan=0.0, posinf=2.0, neginf=-2.0).to(torch.float32)
