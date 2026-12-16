"""DFS 几何、可达采样、缓存和奖励语义的独立 CPU 验证。"""

import math
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from ta_sru.config import EnvConfig
from ta_sru.envs.maze import (
    SCENE_VERSION,
    MazeDefinition,
    build_map_pools,
    generate_maze,
    pool_mesh,
    pool_origins,
)
from ta_sru.envs.toa import (
    ToaBank,
    build_toa_bank,
    build_toa_map,
    components,
    obstacle_clearance,
)
from ta_sru.envs.toa_sampling import (
    compute_critic_privileged_state,
    normalized_progress,
    sample_toa,
)
from ta_sru.evaluation import (
    EvaluationStats,
    MapQuotaScheduler,
    configure_evaluation,
    require_scene_checkpoint,
)
from ta_sru.scene_config import training_env_config, validate_resume_config


class DfsTests(unittest.TestCase):
    def config(self, **kwargs):
        values = {
            "train_map_count": 2,
            "eval_map_count": 2,
            "goals_per_map": 2,
            "maze_size": 7,
            "toa_resolution": 0.2,
            "toa_cache_dir": None,
        }
        values.update(kwargs)
        return EnvConfig(**values)

    def test_dfs_tree_boundaries_and_reproducible_pools(self):
        config = self.config(maze_wall_removal_probability=0)
        pools = build_map_pools(config)
        again = build_map_pools(replace(config, num_envs=99))
        hashes = []
        for split, maps in pools.items():
            for maze, other in zip(maps, again[split]):
                np.testing.assert_array_equal(maze.occupied, other.occupied)
                self.assertTrue(maze.occupied[[0, -1], :].all())
                self.assertTrue(maze.occupied[:, [0, -1]].all())
                self.assertEqual(set(components(~maze.occupied)[~maze.occupied]), {0})
                nodes = ((config.maze_size - 1) // 2) ** 2
                self.assertEqual((~maze.occupied).sum(), nodes * 2 - 1)
                hashes.append(maze.content_hash)
        self.assertEqual(len(set(hashes)), len(hashes))
        changed = build_map_pools(replace(config, seed=config.seed + 1))
        self.assertNotEqual(
            hashes,
            [maze.content_hash for maps in changed.values() for maze in maps],
        )
        opened = generate_maze(replace(config, maze_wall_removal_probability=1), 99)
        self.assertGreater((~opened.occupied).sum(), nodes * 2 - 1)

    def test_legacy_seed_config_for_training_and_evaluation(self):
        config = self.config(toa_normalization_max=100.0)
        saved = {**asdict(config), "maze_seed": config.seed}
        restored = training_env_config(saved, {})
        self.assertNotIn("maze_seed", asdict(restored))
        validate_resume_config(saved, restored)
        evaluated = configure_evaluation(saved)
        self.assertNotIn("maze_seed", evaluated)
        self.assertEqual(evaluated["seed"], config.seed)
        # 旧配置保持原样，避免读取 checkpoint 时修改调用方的记录。
        self.assertEqual(saved["maze_seed"], config.seed)
        saved["maze_seed"] += 1
        with self.assertRaisesRegex(ValueError, "maze_seed"):
            training_env_config(saved, {})
        with self.assertRaisesRegex(ValueError, "maze_seed"):
            validate_resume_config(saved, config)
        with self.assertRaisesRegex(ValueError, "maze_seed"):
            configure_evaluation(saved)

    def test_wall_rectangles_and_mesh_preserve_occupancy(self):
        config = self.config()
        maze = generate_maze(config, 42)
        reconstructed = np.zeros_like(maze.occupied)
        for row in range(config.maze_size):
            for col in range(config.maze_size):
                x = -maze.extent + (col + 0.5) * maze.cell_size
                y = -maze.extent + (row + 0.5) * maze.cell_size
                reconstructed[row, col] = any(
                    abs(x - cx) < sx / 2 and abs(y - cy) < sy / 2
                    for cx, cy, sx, sy in maze.rectangles()
                )
        np.testing.assert_array_equal(reconstructed, maze.occupied)
        vertices, faces = pool_mesh([maze], pool_origins(1, maze.extent, 22))
        self.assertEqual(len(vertices), 8 * (len(maze.rectangles()) + 1))
        self.assertTrue((faces >= 0).all() and (faces < len(vertices)).all())
        self.assertEqual(float(vertices[:, 2].max()), config.arena_height)

    def test_point_zero_reachable_sampling_and_cache_repair(self):
        with TemporaryDirectory() as folder:
            config = self.config(toa_cache_dir=folder)
            bank = build_toa_bank(config)
            cached = build_toa_bank(config)
            np.testing.assert_array_equal(bank.values, cached.values)
            for index, values in enumerate(bank.values):
                self.assertEqual(np.count_nonzero(values == 0), 1)
                y, x = np.argwhere(values == 0)[0]
                coords = np.linspace(
                    -config.arena_half_extent,
                    config.arena_half_extent,
                    config.toa_grid_size,
                )
                np.testing.assert_allclose(
                    bank.goals[index], [coords[x], coords[y]], atol=1e-6
                )
                for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    if np.isfinite(values[y + dy, x + dx]):
                        self.assertGreater(values[y + dy, x + dx], 0)
            for episode in range(30):
                mid, gid, start, t0 = bank.sample(config, 0, episode)
                self.assertTrue(np.isfinite(t0) and t0 > 0)
                self.assertGreaterEqual(
                    np.linalg.norm(start - bank.goals[mid * config.goals_per_map + gid])
                    + 1e-5,
                    config.min_start_goal_distance,
                )
                cells = np.floor(
                    (start + config.arena_half_extent) / config.maze_cell_size
                ).astype(int)
                self.assertTrue(np.any((cells == 1) | (cells == config.maze_size - 2)))
                same = bank.sample(replace(config, num_envs=12), 0, episode)
                np.testing.assert_array_equal(start, same[2])
                values, valid = sample_toa(
                    torch.from_numpy(bank.values),
                    torch.tensor([mid * config.goals_per_map + gid]),
                    torch.tensor(start).reshape(1, 1, 2),
                    config.arena_half_extent,
                )
                self.assertTrue(valid.item())
                self.assertAlmostEqual(values.item(), t0, places=4)
            first = next(Path(folder).glob("*.npz"))
            first.write_bytes(b"broken")
            repaired = build_toa_bank(config)
            np.testing.assert_array_equal(bank.values, repaired.values)
            count = len(list(Path(folder).glob("*.npz")))
            build_toa_bank(replace(config, toa_slow_speed=0.3))
            self.assertGreater(len(list(Path(folder).glob("*.npz"))), count)
            evaluated = build_toa_bank(replace(config, map_split="eval"))
            self.assertEqual(bank.manifest, evaluated.manifest)
            for pool_config, pool in (
                (config, bank),
                (replace(config, map_split="eval"), evaluated),
            ):
                for mid, choices in enumerate(pool.starts):
                    xy = np.linspace(
                        -config.arena_half_extent,
                        config.arena_half_extent,
                        config.toa_grid_size,
                    )[choices[:, ::-1]]
                    cells = np.floor(
                        (xy + config.arena_half_extent) / config.maze_cell_size
                    ).astype(int)
                    self.assertTrue(
                        np.any(
                            (cells == 1) | (cells == config.maze_size - 2), axis=1
                        ).all()
                    )
                    for episode in range(30):
                        _, gid, start, t0 = pool.sample(pool_config, 3, episode, mid)
                        self.assertGreaterEqual(
                            np.linalg.norm(
                                start - pool.goals[mid * config.goals_per_map + gid]
                            ),
                            8.0,
                        )
                        self.assertTrue(np.isfinite(t0) and t0 > 0)

    def test_start_is_fixed_while_near_and_unreachable_goals_are_rejected(self):
        # 下方固定坐标按 2 米网格定义，不依赖项目默认地图尺寸。
        config = self.config(goals_per_map=3, maze_cell_size=2.0)
        starts = np.array([[15, 15]], dtype=np.int32)
        values = np.full(
            (3, config.toa_grid_size, config.toa_grid_size), np.inf, dtype=np.float32
        )
        values[0, 15, 15] = 1.0
        values[2, 15, 15] = 12.0
        bank = ToaBank(
            [generate_maze(config, 42)],
            np.array([[-3.0, -4.0], [4.0, 4.0], [4.0, -4.0]], dtype=np.float32),
            values,
            [starts],
            {},
        )
        with patch("ta_sru.envs.toa.np.random.default_rng") as create_rng:
            rng = create_rng.return_value
            rng.integers.return_value = 0
            rng.permutation.return_value = np.array([0, 1, 2])
            mid, gid, start, t0 = bank.sample(config, 0, 0, map_id=0)
            self.assertEqual((mid, gid, t0), (0, 2, 12.0))
            np.testing.assert_array_equal(start, [-4.0, -4.0])
            # 距离恰好 8 m 可接受；近目标和不可达目标不会触发重新采样起点。
            rng.integers.assert_called_once_with(1)

    def test_impossible_outer_start_distance_reports_error(self):
        with self.assertRaisesRegex(ValueError, "最外围.*至少 100 m"):
            build_toa_bank(self.config(min_start_goal_distance=100.0))

    def test_toa_routes_around_wall_and_unwritable_cache_falls_back(self):
        config = self.config(toa_slow_speed=1, maze_cell_size=2.0)
        occupied = np.zeros((7, 7), dtype=bool)
        occupied[[0, -1], :] = True
        occupied[:, [0, -1]] = True
        occupied[1:5, 3] = True
        maze = MazeDefinition("detour", 0, occupied, 2.0, 4.0)
        clearance = obstacle_clearance(config, maze)
        values = build_toa_map(config, clearance, np.array([15, 45]))
        # 起终点直线相距 4 m，墙体使点目标最短到达时间显著增加。
        self.assertGreater(values[15, 25], 15.0)
        with TemporaryDirectory() as folder:
            blocked = Path(folder) / "file"
            blocked.write_text("not a directory")
            with self.assertWarns(UserWarning):
                bank = build_toa_bank(replace(config, toa_cache_dir=str(blocked)))
            self.assertTrue(np.isfinite(bank.values).any())

    def test_sampling_does_not_clamp_outside_or_interpolate_through_wall(self):
        maps = torch.tensor([[[0.0, 1.0, 2.0], [1.0, torch.inf, 3.0], [2.0, 3.0, 4.0]]])
        points = torch.tensor(
            [[[-2.0, 0.0], [0.0, 0.0], [-0.5, -0.5], [-1.0, -1.0], [0.0, -1.0]]]
        )
        values, valid = sample_toa(maps, torch.tensor([0]), points, 1.0)
        self.assertEqual(valid.tolist(), [[False, False, False, True, True]])
        torch.testing.assert_close(values[0, 3:], torch.tensor([0.0, 1.0]))

    def test_normalized_reward_fraction_backtrack_and_invalid(self):
        torch.testing.assert_close(
            normalized_progress(
                torch.tensor([100.0, 10.0]),
                torch.tensor([98.0, 9.8]),
                torch.tensor([100.0, 10.0]),
            ),
            torch.tensor([0.02, 0.02]),
        )
        path = torch.tensor([100.0, 90.0, 95.0, 50.0, 0.0])
        rewards = normalized_progress(path[:-1], path[1:], torch.full((4,), 100.0))
        self.assertAlmostEqual(rewards.sum().item(), 1.0, places=6)
        self.assertLess(rewards[1].item(), 0)
        torch.testing.assert_close(
            normalized_progress(
                torch.tensor([torch.inf, 5.0, 5.0]),
                torch.tensor([4.0, torch.inf, 4.0]),
                torch.tensor([10.0, 10.0, 0.0]),
            ),
            torch.zeros(3),
        )
        # 在成功半径内尚有剩余到达时间，不补发剩余进度。
        self.assertAlmostEqual(
            normalized_progress(
                torch.tensor([2.0]), torch.tensor([1.0]), torch.tensor([10.0])
            ).item(),
            0.1,
        )

    def test_critic_privileged_state_encodes_global_toa_gradient_and_clearance(self):
        # 构造线性 TOA 场 T(x, y) = 20 - x（越往 +x 越靠近目标），净空场为常数 1.0 m。
        xs = torch.linspace(-5.0, 5.0, 21)
        ys = torch.linspace(-5.0, 5.0, 21)
        grid_x, _ = torch.meshgrid(xs, ys, indexing="xy")
        toa_maps = (20.0 - grid_x).unsqueeze(0)
        clearance_maps = torch.full_like(toa_maps, 1.0)
        # 两个环境：env0 朝 +x（yaw=0），env1 朝 +y（yaw=pi/2），因此 +x 方向在 env1 机体系下为 -y。
        state = compute_critic_privileged_state(
            toa_maps=toa_maps,
            toa_map_ids=torch.tensor([0, 0]),
            clearance_maps=clearance_maps,
            map_ids=torch.tensor([0, 0]),
            local_position=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
            yaw=torch.tensor([0.0, math.pi / 2]),
            relative_goal_xy=torch.tensor([[10.0, 0.0], [0.0, -10.0]]),
            episode_start_toa=torch.tensor([40.0, 20.0]),
            toa_normalization_max=100.0,
            arena_half_extent=5.0,
            toa_safe_distance=2.0,
            toa_slow_speed=0.2,
            toa_spacing=0.5,
        )
        self.assertEqual(tuple(state.shape), (2, 8))
        self.assertTrue(torch.isfinite(state).all())
        # T_cur = 20.0：剩余比例 0.5 / 1.0，全局归一化 0.2。
        torch.testing.assert_close(state[:, 0], torch.tensor([0.5, 1.0]))
        torch.testing.assert_close(state[:, 1], torch.tensor([0.2, 0.2]))
        # 机体系最优下降方向：env0 为 (+1, 0)，env1 为 (0, -1)。
        torch.testing.assert_close(
            state[:, 2:4], torch.tensor([[1.0, 0.0], [0.0, -1.0]]), atol=1e-5, rtol=0
        )
        # 净空 1.0 / 2.0 = 0.5；未截断目标归一化到场地边长 10.0 m。
        torch.testing.assert_close(state[:, 4], torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(
            state[:, 5:8], torch.tensor([[1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])
        )

        # 全墙/越界退化情况下仍输出有限值且梯度置零。
        blocked_state = compute_critic_privileged_state(
            toa_maps=torch.full((1, 5, 5), torch.inf),
            toa_map_ids=torch.tensor([0]),
            clearance_maps=torch.full((1, 5, 5), -0.5),
            map_ids=torch.tensor([0]),
            local_position=torch.tensor([[0.0, 0.0]]),
            yaw=torch.tensor([0.0]),
            relative_goal_xy=torch.tensor([[3.0, 4.0]]),
            episode_start_toa=torch.tensor([10.0]),
            toa_normalization_max=50.0,
            arena_half_extent=5.0,
            toa_safe_distance=2.0,
            toa_slow_speed=0.2,
            toa_spacing=0.5,
        )
        self.assertTrue(torch.isfinite(blocked_state).all())
        torch.testing.assert_close(blocked_state[0, :4], torch.tensor([2.0, 1.0, 0.0, 0.0]))
        self.assertAlmostEqual(blocked_state[0, 4].item(), -0.25, places=5)

    def test_resume_ignores_removed_threshold_curriculum_field(self):
        saved = asdict(self.config(collision_force_threshold=12.0))
        saved["minimum_contact_force_threshold"] = 0.1
        saved["contact_penalty_ramp_fraction"] = 0.4
        restored = training_env_config(saved, {})
        self.assertEqual(restored.collision_force_threshold, 0.1)
        self.assertNotIn("minimum_contact_force_threshold", asdict(restored))
        self.assertNotIn("contact_penalty_ramp_fraction", asdict(restored))
        self.assertIn("minimum_contact_force_threshold", saved)
        validate_resume_config(saved, restored)

    def test_resume_ignores_removed_camera_fov_field(self):
        # 旧 checkpoint 的 env 段含已删除的视场角字段，恢复训练必须照常进行。
        saved = asdict(self.config())
        saved["camera_horizontal_fov"] = 1.5707963
        restored = training_env_config(saved, {})
        self.assertNotIn("camera_horizontal_fov", asdict(restored))
        self.assertIn("camera_horizontal_fov", saved)
        validate_resume_config(saved, restored)

    def test_fixed_collision_threshold_requires_finite_positive_force(self):
        for threshold in (0.0, -1.0, float("inf"), float("nan")):
            with (
                self.subTest(threshold=threshold),
                self.assertRaisesRegex(ValueError, "collision_force_threshold"),
            ):
                self.config(collision_force_threshold=threshold).validate()

    def test_single_env_can_finish_all_quotas_and_resume_rejects_changes(self):
        names = [f"eval_{i}" for i in range(16)]
        scheduler = MapQuotaScheduler(16, 3)
        stats = EvaluationStats(3, names)
        for _ in range(48):
            mid = scheduler.assign()
            stats.record(names[mid], {"success": True})
        self.assertTrue(stats.complete)
        self.assertEqual(scheduler.assign(), -1)
        config = self.config(toa_normalization_max=100.0)
        restored = training_env_config(
            asdict(config), {"num_envs": 17, "maze_size": None}
        )
        self.assertEqual(restored.maze_size, config.maze_size)
        validate_resume_config(asdict(config), restored)
        with self.assertRaises(ValueError):
            training_env_config(asdict(config), {"maze_size": 9})
        with self.assertRaises(ValueError):
            require_scene_checkpoint({"config": {}})
        require_scene_checkpoint({"scene_manifest": {"scene_version": SCENE_VERSION}})

    def test_toa_bank_disk_cache_skips_regeneration_and_repairs_corruption(self):
        with TemporaryDirectory() as folder:
            config = self.config(toa_cache_dir=folder)
            first = build_toa_bank(config)
            bank_files = list((Path(folder) / "banks").glob("*.pkl"))
            self.assertEqual(len(bank_files), 1)

            # 同种子且场景参数不变（即使修改 num_envs / 奖励权重），直接命中整池缓存不重新生成地图。
            with patch(
                "ta_sru.envs.toa.build_map_pools",
                side_effect=AssertionError("命中整池缓存时不应重新生成地图"),
            ):
                second = build_toa_bank(
                    replace(config, num_envs=4096, goal_reached_weight=9.0)
                )
            np.testing.assert_array_equal(first.values, second.values)
            np.testing.assert_array_equal(first.goals, second.goals)
            np.testing.assert_array_equal(first.clearances, second.clearances)
            self.assertEqual(first.manifest, second.manifest)
            self.assertEqual(
                [m.content_hash for m in first.maps],
                [m.content_hash for m in second.maps],
            )

            # 整池缓存文件损坏时自动重建并恢复一致结果。
            bank_files[0].write_bytes(b"corrupted-bank-cache")
            repaired = build_toa_bank(config)
            np.testing.assert_array_equal(first.values, repaired.values)
            self.assertEqual(first.manifest, repaired.manifest)


if __name__ == "__main__":
    unittest.main()
