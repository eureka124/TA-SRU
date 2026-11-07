"""用 rlPx4Controller 的 PX4 串级替换本地 Lee 控制器。

``ParallelWrenchControl`` 内部是 PX4 的位置/速度 → 姿态 → 角速率串级，
输出（归一化总推力, 归一化力矩）。这里把输出换算成 Isaac 需要的
牛顿和牛·米：推力系数 = 4 × 单桨最大推力，力矩系数由 quad-X 几何给出。
"""

from __future__ import annotations

import numpy as np
import torch

from ta_sru.models.hummingbird import HummingbirdParameters


class Px4WrenchController(torch.nn.Module):
    """接口与 LeePositionController 一致：返回 (N, 4) 的 [推力, τx, τy, τz]。"""

    def __init__(
        self,
        parameters: HummingbirdParameters,
        num_envs: int,
        device: torch.device | str,
        thrust_scale: float = 24.0192,
        torque_scale: float = 2.0408,
        hover_thrust: float = 0.29234,
    ) -> None:
        super().__init__()
        from rlPx4Controller import pyParallelControl

        self.num_envs = num_envs
        self.device = torch.device(device)
        self._controller = pyParallelControl.ParallelWrenchControl(num_envs)
        self._controller.set_hover_thrust(hover_thrust)
        self.thrust_scale = float(thrust_scale)
        self.torque_scale = float(torque_scale)
        self._dt = 1.0 / 128.0

    def set_dt(self, dt: float) -> None:
        self._dt = float(dt)

    def forward(
        self,
        root_state: torch.Tensor,
        position_setpoints: torch.Tensor,
        velocity_setpoints: torch.Tensor,
        acceleration_setpoints: torch.Tensor,
        yaw_setpoints: torch.Tensor,
    ) -> torch.Tensor:
        pos = root_state[:, 0:3].detach().cpu().numpy().astype(np.float64)
        quat = root_state[:, 3:7].detach().cpu().numpy().astype(np.float64)
        vel = root_state[:, 7:10].detach().cpu().numpy().astype(np.float64)
        ang = root_state[:, 10:13].detach().cpu().numpy().astype(np.float64)
        self._controller.set_status(pos, quat, vel, ang, self._dt)
        wrench = np.asarray(
            self._controller.update(
                position_setpoints.detach().cpu().numpy().astype(np.float64),
                velocity_setpoints.detach().cpu().numpy().astype(np.float64),
                acceleration_setpoints.detach().cpu().numpy().astype(np.float64),
                yaw_setpoints.detach().cpu().numpy().reshape(-1, 1).astype(np.float64),
            )
        )
        out = torch.from_numpy(wrench).to(self.device, dtype=torch.float32)
        out[:, 0] *= self.thrust_scale
        out[:, 1:] *= self.torque_scale
        return out.contiguous()
