"""深度观测预处理：相机读数整理成深度编码器的输入。

当前网络沿用**米制深度**输入语义（最初来自预训练 VAE 编码器的约定），不做 [-1, 1]
归一化：量程外与非有限的读数统一置 0（0 表示"无效"），其余保留米数，与部署推理路径一致。

三个步骤的先后顺序不能调换：非有限值必须在池化**之前**替换掉，否则一次 NaN
就会沿着最小池化污染掉整个池化块。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# 相机分辨率相对网络输入的倍数，同时也是下采样池化的核大小。
DEPTH_DOWNSAMPLE = 4

# Intel RealSense D455 风格深度退化预设（保持量程不变，在下采样后的米制深度图上施加）：
# - 距离平方高斯噪声 sigma(z) = 0.01 + 0.005 * z^2（4 m 处约 ±9 cm，6 m 处约 ±19 cm）
# - 障碍轮廓深度跳变处 35% 概率双目失锁置 0
# - 约 8% 随机像素与 3×3 块状空洞置 0
# - 左侧 3 列双目视差盲区置 0（48×64 下占 4.7%）
D455_DEPTH_NOISE_PRESET: dict[str, float | int] = {
    "depth_noise_std_base": 0.01,
    "depth_noise_std_quad": 0.005,
    "depth_edge_dropout_prob": 0.35,
    "depth_edge_threshold": 0.6,
    "depth_patch_dropout_prob": 0.08,
    "depth_left_blind_cols": 3,
}


def sanitize_depth(
    depth: torch.Tensor, *, invalid_distance: float
) -> torch.Tensor:
    """把非有限读数替换成必然越界的常数。

    ``invalid_distance`` 取得比量程上限大，替换后的像素会在下一步被当作无效值
    置 0；放在池化之前做是因为最小池化遇到 NaN 会把整个块变成 NaN。
    """

    return torch.nan_to_num(
        depth, nan=invalid_distance, posinf=invalid_distance, neginf=0.0
    )


def downsample_depth(
    depth: torch.Tensor, factor: int = DEPTH_DOWNSAMPLE
) -> torch.Tensor:
    """按 ``factor × factor`` 取块内最小深度。

    ``-max_pool2d(-x)`` 即最小池化：块内取最近表面，对细杆、墙沿这类会在一部分
    像素上穿透的障碍是保守取样。
    """

    return -F.max_pool2d(-depth, kernel_size=factor, stride=factor)


def mask_invalid_depth(
    depth: torch.Tensor, *, min_distance: float, max_distance: float
) -> torch.Tensor:
    """把量程外的读数置 0，其余保留米数。

    相机的截断距离就是 ``max_distance``，无返回的射线恰好等于该值，因此这里用
    ``>=`` 而不是 ``>``。
    """

    return torch.where(
        (depth >= max_distance) | (depth < min_distance),
        torch.zeros_like(depth),
        depth,
    )


def apply_depth_noise(
    depth: torch.Tensor,
    *,
    min_distance: float,
    max_distance: float,
    std_base: float = 0.0,
    std_quad: float = 0.0,
    edge_dropout_prob: float = 0.0,
    edge_threshold: float = 0.6,
    patch_dropout_prob: float = 0.0,
    left_blind_cols: int = 0,
) -> torch.Tensor:
    """在下采样后的米制深度图上施加 RealSense 风格噪声、边缘空洞、块状空洞与左盲区。

    所有退化参数均为 0 时直接原样返回，保持无噪训练零开销且数值位完全一致。
    """

    if (
        std_base == 0.0
        and std_quad == 0.0
        and edge_dropout_prob == 0.0
        and patch_dropout_prob == 0.0
        and left_blind_cols == 0
    ):
        return depth

    valid = depth > 0.0
    edge_mask: torch.Tensor | None = None
    if edge_dropout_prob > 0.0:
        padded = F.pad(depth, (1, 1, 1, 1), mode="replicate")
        diff_up = (depth - padded[..., :-2, 1:-1]).abs()
        diff_down = (depth - padded[..., 2:, 1:-1]).abs()
        diff_left = (depth - padded[..., 1:-1, :-2]).abs()
        diff_right = (depth - padded[..., 1:-1, 2:]).abs()
        max_diff = torch.maximum(
            torch.maximum(diff_up, diff_down),
            torch.maximum(diff_left, diff_right),
        )
        edge_mask = valid & (max_diff > edge_threshold)

    out = depth
    if std_base > 0.0 or std_quad > 0.0:
        sigma = std_base + std_quad * (out * out)
        noisy = out + torch.randn_like(out) * sigma
        out = torch.where(valid, noisy, torch.zeros_like(out))
        out = mask_invalid_depth(
            out, min_distance=min_distance, max_distance=max_distance
        )

    drop_mask: torch.Tensor | None = None
    if edge_mask is not None:
        drop_mask = edge_mask & (torch.rand_like(out) < edge_dropout_prob)

    if patch_dropout_prob >= 1.0:
        out = torch.zeros_like(out)
    elif patch_dropout_prob > 0.0:
        half_rate = 0.5 * patch_dropout_prob
        single_drop = torch.rand_like(out) < half_rate
        seed_prob = 1.0 - (1.0 - half_rate) ** (1.0 / 9.0)
        patch_seeds = (torch.rand_like(out) < seed_prob).to(out.dtype)
        patch_drop = (
            F.max_pool2d(patch_seeds, kernel_size=3, stride=1, padding=1) > 0.5
        )
        random_drop = single_drop | patch_drop
        drop_mask = random_drop if drop_mask is None else (drop_mask | random_drop)

    if drop_mask is not None:
        out = torch.where(drop_mask, torch.zeros_like(out), out)

    if left_blind_cols > 0:
        cols = min(left_blind_cols, out.shape[-1])
        if out is depth:
            out = out.clone()
        out[..., :cols] = 0.0

    return out
