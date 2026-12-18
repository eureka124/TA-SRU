"""按环境、按回合保存原始深度、视频及同步 HTML 回放。"""

from __future__ import annotations

import html
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import imageio_ffmpeg
import numpy as np
import torch

from ta_sru.envs.primitives import Box, Disc
from ta_sru.models.hummingbird import rotate_inverse, yaw_from_quaternion

if TYPE_CHECKING:
    from ta_sru.envs.navigation import NavigationEnv


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def depth_to_gray(depth: np.ndarray, max_distance: float) -> np.ndarray:
    """只对视频副本作固定量程映射，原始米制深度保留 NaN/Inf。"""

    finite = np.nan_to_num(depth, nan=max_distance, posinf=max_distance, neginf=0.0)
    return np.rint(np.clip(finite / max_distance, 0, 1) * 255).astype(np.uint8)


def depth_obs_to_gray(depth_obs: np.ndarray, max_distance: float) -> np.ndarray:
    """将策略输入的米制深度图（0 表示无效/超量程/D455 空洞与盲区）映射为灰度视频帧。"""

    finite = np.nan_to_num(depth_obs, nan=0.0, posinf=0.0, neginf=0.0)
    return np.rint(np.clip(finite / max_distance, 0, 1) * 255).astype(np.uint8)


@dataclass
class _Episode:
    metadata: dict
    depth: list[np.ndarray] = field(default_factory=list)
    depth_obs: list[np.ndarray] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)


class PlayDebugRecorder:
    def __init__(
        self,
        output_dir: str | Path,
        dt: float,
        *,
        max_episodes_per_map: int | None = None,
        episodes_per_map: int | None = None,
    ) -> None:
        if dt <= 0:
            raise ValueError("回放时间步长必须为正数")
        if max_episodes_per_map is not None and max_episodes_per_map <= 0:
            raise ValueError("每张地图的保存上限必须为正数")
        self.max_episodes_per_map = max_episodes_per_map
        if episodes_per_map is not None and (
            episodes_per_map <= 0 or max_episodes_per_map is None
        ):
            raise ValueError("中间回合录制需要正数评估目标及保存上限")
        self.selection_range: tuple[int, int] | None = None
        if episodes_per_map is not None:
            count = min(max_episodes_per_map, episodes_per_map)
            # 提前选取第 50 回合附近；评估不足 100 回合时仍取中间区间。
            window = min(episodes_per_map, 100)
            first = max(1, (window - count) // 2 + 1)
            self.selection_range = (first, first + count - 1)
        self.map_starts: dict[str, int] = {}
        self.running_envs: set[int] = set()
        self.map_counts: dict[str, int] = {}
        self.dt = dt
        self.output_dir = Path(output_dir) / datetime.now(
            timezone.utc
        ).astimezone().strftime("play_%Y%m%d_%H%M%S_%f")
        self.output_dir.mkdir(parents=True)
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        self.episodes: dict[int, _Episode] = {}
        self.episode_counts: dict[int, int] = {}
        self.entries: list[dict] = []
        self.requested_actions: np.ndarray | None = None
        self._write_index()

    @staticmethod
    def _scene(env: NavigationEnv, env_id: int) -> dict:
        """使用本回合的实际障碍物姿态，并去掉并行环境的平移量。"""

        origin = _numpy(env.map_origins[env_id, :2])
        map_id = int(env.map_ids[env_id].item())
        maze = env.map_definitions[map_id]
        solids = maze.solids()
        rectangles = [
            {"xy": [solid.x, solid.y], "size": [solid.size_x, solid.size_y], "yaw": solid.yaw}
            for solid in solids
            if isinstance(solid, Box)
        ]
        cylinders = [
            {"xy": [solid.x, solid.y], "radius": solid.radius}
            for solid in solids
            if isinstance(solid, Disc)
        ]
        return {
            "env_id": env_id,
            "maze": env.map_names[int(env.map_ids[env_id].item())],
            "extent": env.task.arena_half_extent,
            "depth_max": env.task.depth_max_distance,
            "goal": (_numpy(env.goal_positions[env_id, :2]) - origin).tolist(),
            "start": (_numpy(env.robot.data.root_pos_w[env_id, :2]) - origin).tolist(),
            "rectangles": rectangles,
            "cylinders": cylinders,
            "map_hash": maze.content_hash,
            "goal_id": int(env.goal_ids[env_id].item()),
            "episode_start_toa": float(env.episode_start_toa[env_id].item()),
        }

    def begin_step(self, env: NavigationEnv, actions: torch.Tensor) -> None:
        self.requested_actions = _numpy(actions)
        for env_id in range(env.num_envs):
            if not bool(env.evaluation_active[env_id]):
                continue
            maze = env.map_names[int(env.map_ids[env_id].item())]
            map_episode = None
            if self.selection_range is not None:
                # 在回合开始时决定是否录制，避免完成快慢影响入选概率。
                if env_id in self.running_envs:
                    continue
                self.running_envs.add(env_id)
                map_episode = self.map_starts.get(maze, 0) + 1
                self.map_starts[maze] = map_episode
                episode_id = self.episode_counts.get(env_id, 0)
                self.episode_counts[env_id] = episode_id + 1
                first, last = self.selection_range
                if not first <= map_episode <= last:
                    continue
            if self._map_full(maze):
                self.episodes.pop(env_id, None)
                continue
            if env_id not in self.episodes:
                if self.selection_range is None:
                    episode_id = self.episode_counts.get(env_id, 0)
                metadata = self._scene(env, env_id)
                metadata.update(episode_id=episode_id, dt=self.dt)
                if map_episode is not None:
                    metadata["map_start_episode"] = map_episode
                self.episodes[env_id] = _Episode(metadata)

    def capture(self, env: NavigationEnv, done: torch.Tensor) -> None:
        """每个策略步结束、自动重置之前，统一采样相机和机体状态。"""

        done_host = _numpy(done)
        self.running_envs.difference_update(np.flatnonzero(done_host).tolist())
        if not self.episodes:
            return
        depth = _numpy(env.camera.data.output["distance_to_image_plane"])
        if depth.ndim == 4:
            depth = depth[..., 0]
        depth_obs: np.ndarray | None = None
        if hasattr(env, "_depth_observation"):
            obs_tensor = env._depth_observation()
            depth_obs = _numpy(obs_tensor)
            if depth_obs.ndim == 4:
                depth_obs = depth_obs[:, 0]
        quaternion = env.robot.data.root_quat_w
        velocity = rotate_inverse(quaternion, env.robot.data.root_lin_vel_w)
        angular = rotate_inverse(quaternion, env.robot.data.root_ang_vel_w)
        actual = _numpy(torch.cat((velocity[:, :2], angular[:, 2:3]), dim=-1))
        position = _numpy(env.robot.data.root_pos_w[:, :2] - env.map_origins[:, :2])
        yaw = _numpy(yaw_from_quaternion(quaternion))
        applied = _numpy(env.actions)
        outcomes = {
            key: _numpy(env.extras[key])
            for key in ("success", "collided", "outside", "time_out")
        }
        for env_id, episode in list(self.episodes.items()):
            if self._map_full(episode.metadata["maze"]):
                del self.episodes[env_id]
                continue
            episode.depth.append(depth[env_id].copy())
            if depth_obs is not None:
                episode.depth_obs.append(depth_obs[env_id].copy())
            episode.samples.append(
                {
                    "t": len(episode.depth) * self.dt,
                    "action": self.requested_actions[env_id].tolist(),
                    "applied": applied[env_id].tolist(),
                    "actual": actual[env_id].tolist(),
                    "xy": position[env_id].tolist(),
                    "yaw": float(yaw[env_id]),
                }
            )
            if done_host[env_id]:
                if self.max_episodes_per_map is not None:
                    # 回放独立于评估脚本，使用相同的碰撞优先顺序。
                    if outcomes["collided"][env_id] or outcomes["outside"][env_id]:
                        reason = "collision"
                    elif outcomes["success"][env_id]:
                        reason = "success"
                    elif outcomes["time_out"][env_id]:
                        reason = "timeout"
                    else:
                        raise ValueError("已结束的回放回合缺少终止原因")
                else:
                    reason = next(
                        key for key, values in outcomes.items() if values[env_id]
                    )
                self._finish(env_id, reason)

    def _map_full(self, maze: str) -> bool:
        return (
            self.max_episodes_per_map is not None
            and self.map_counts.get(maze, 0) >= self.max_episodes_per_map
        )

    def _encode_gray_video(
        self, gray_frames: np.ndarray, output_path: Path, fps: Fraction
    ) -> None:
        result = subprocess.run(
            [
                self.ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "gray",
                "-video_size",
                f"{gray_frames.shape[2]}x{gray_frames.shape[1]}",
                "-framerate",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-crf",
                "12",
                "-profile:v",
                "high",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            input=gray_frames.tobytes(),
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"深度视频编码失败（{output_path.name}）："
                f"{result.stderr.decode(errors='replace')}"
            )

    def _finish(self, env_id: int, reason: str) -> None:
        episode = self.episodes[env_id]
        if not episode.samples:
            del self.episodes[env_id]
            return
        metadata = episode.metadata
        name = f"env_{env_id:03d}_episode_{metadata['episode_id']:05d}"
        directory = self.output_dir / name
        directory.mkdir(exist_ok=True)
        depth = np.stack(episode.depth)
        depth_obs = np.stack(episode.depth_obs) if episode.depth_obs else None
        # NPZ 同时保留相机原始分辨率米制深度（depth_m）及策略实际输入的退化深度（depth_obs_m）。
        npz_payload = {
            "depth_m": depth,
            "time_s": np.asarray([s["t"] for s in episode.samples]),
            "action": np.asarray([s["action"] for s in episode.samples]),
            "applied_action": np.asarray([s["applied"] for s in episode.samples]),
            "state_body": np.asarray([s["actual"] for s in episode.samples]),
            "position_xy": np.asarray([s["xy"] for s in episode.samples]),
            "yaw_rad": np.asarray([s["yaw"] for s in episode.samples]),
        }
        if depth_obs is not None:
            npz_payload["depth_obs_m"] = depth_obs
        np.savez_compressed(directory / "depth_raw.npz", **npz_payload)
        metadata.update(
            outcome=reason, frame_count=len(depth), depth_shape=list(depth.shape[1:])
        )
        if depth_obs is not None:
            metadata["depth_obs_shape"] = list(depth_obs.shape[1:])
        data = {**metadata, "samples": episode.samples}
        serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
        (directory / "telemetry.json").write_text(serialized, encoding="utf-8")
        fps = Fraction(1 / self.dt).limit_denominator(1_000_000)
        self._encode_gray_video(
            depth_to_gray(depth, metadata["depth_max"]),
            directory / "depth.mp4",
            fps,
        )
        if depth_obs is not None:
            self._encode_gray_video(
                depth_obs_to_gray(depth_obs, metadata["depth_max"]),
                directory / "depth_obs.mp4",
                fps,
            )
        template = Path(__file__).with_name("playback.html").read_text(encoding="utf-8")
        (directory / "index.html").write_text(
            template.replace("__PLAYBACK_DATA__", serialized.replace("<", "\\u003c")),
            encoding="utf-8",
        )
        self.entries.append(
            {
                "path": name,
                "env_id": env_id,
                "episode_id": metadata["episode_id"],
                "outcome": reason,
                "frames": len(depth),
                "maze": metadata["maze"],
                "map_start_episode": metadata.get("map_start_episode"),
            }
        )
        if self.selection_range is None:
            self.episode_counts[env_id] = metadata["episode_id"] + 1
        maze = metadata["maze"]
        self.map_counts[maze] = self.map_counts.get(maze, 0) + 1
        del self.episodes[env_id]
        self._write_index()
        print(f"[DEBUG] 已保存 {name}（{reason}，{len(depth)} 帧）", flush=True)

    def _write_index(self) -> None:
        rows = "\n".join(
            f'<li><a href="{entry["path"]}/index.html">环境 {entry["env_id"]} / 回合 {entry["episode_id"]}</a>'
            + (
                f" — {entry['maze']} / 开始序号 {entry['map_start_episode']}"
                if entry["map_start_episode"] is not None
                else ""
            )
            + f" — {html.escape(entry['outcome'])}，{entry['frames']} 帧</li>"
            for entry in self.entries
        )
        content = (
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            "<title>导航调试回放</title><h1>导航调试回放</h1>"
            "<p>每个回合结束后更新此列表；刷新页面查看新回放。</p>"
            f"<ul>{rows}</ul></html>"
        )
        temporary = self.output_dir / "index.html.tmp"
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(self.output_dir / "index.html")

    def close(self) -> None:
        """限额评估只保存完整回合；原有无限额回放仍保存中断回合。"""

        if self.max_episodes_per_map is not None:
            self.episodes.clear()
            return
        errors = []
        for env_id in list(self.episodes):
            try:
                self._finish(env_id, "interrupted")
            except Exception as error:  # noqa: BLE001
                errors.append(str(error))
        if errors:
            raise RuntimeError("；".join(errors))
