"""RealSense D455 深度退化与纯特权 Critic（tutorial_priv_v3）单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from ta_sru.config import EnvConfig, NetworkConfig, TrainConfig
from ta_sru.debug.playback import PlayDebugRecorder, depth_obs_to_gray
from ta_sru.envs.depth import D455_DEPTH_NOISE_PRESET, apply_depth_noise
from ta_sru.export import export_actor
from ta_sru.models.actor_critic import (
    ACTION_TRANSFORM,
    AsymmetricRecurrentActorCritic,
    PurePrivilegedCriticEncoder,
)


class D455DepthNoiseTests(unittest.TestCase):
    def test_disabled_noise_is_noop(self) -> None:
        depth = torch.full((2, 1, 48, 64), 3.5)
        out = apply_depth_noise(depth, min_distance=0.25, max_distance=10.0)
        self.assertIs(out, depth)

    def test_invalid_pixels_remain_zero_and_range_preserved(self) -> None:
        torch.manual_seed(0)
        depth = torch.full((4, 1, 48, 64), 4.0)
        depth[:, :, :10, :] = 0.0  # 原本无效像素
        out = apply_depth_noise(
            depth,
            min_distance=0.25,
            max_distance=10.0,
            std_base=0.05,
            std_quad=0.01,
            left_blind_cols=3,
        )
        self.assertTrue(torch.all(out[:, :, :10, :] == 0.0))
        self.assertTrue(torch.all(out[:, :, :, :3] == 0.0))
        self.assertTrue(torch.isfinite(out).all())
        valid = out > 0.0
        self.assertTrue(torch.all(out[valid] >= 0.25))
        self.assertTrue(torch.all(out[valid] < 10.0))
        # 有效区域确实被加了噪声（方差非零）
        self.assertGreater(out[:, :, 12:, 5:].std().item(), 0.05)

    def test_edge_dropout_hits_depth_discontinuity_only(self) -> None:
        torch.manual_seed(1)
        depth = torch.full((1, 1, 16, 16), 2.0)
        depth[:, :, :, 8:] = 6.0  # 第 7/8 列之间存在 4 m 深度跳变
        out = apply_depth_noise(
            depth,
            min_distance=0.25,
            max_distance=10.0,
            edge_dropout_prob=1.0,
            edge_threshold=0.6,
        )
        # 边界两列（7 与 8）必然置 0，远离边界列不受影响
        self.assertTrue(torch.all(out[:, :, :, 7:9] == 0.0))
        self.assertTrue(torch.all(out[:, :, :, :7] == 2.0))
        self.assertTrue(torch.all(out[:, :, :, 9:] == 6.0))

    def test_d455_preset_and_config_validation(self) -> None:
        torch.manual_seed(2)
        depth = torch.full((8, 1, 48, 64), 3.0)
        out = apply_depth_noise(
            depth,
            min_distance=0.25,
            max_distance=10.0,
            std_base=float(D455_DEPTH_NOISE_PRESET["depth_noise_std_base"]),
            std_quad=float(D455_DEPTH_NOISE_PRESET["depth_noise_std_quad"]),
            edge_dropout_prob=float(D455_DEPTH_NOISE_PRESET["depth_edge_dropout_prob"]),
            edge_threshold=float(D455_DEPTH_NOISE_PRESET["depth_edge_threshold"]),
            patch_dropout_prob=float(D455_DEPTH_NOISE_PRESET["depth_patch_dropout_prob"]),
            left_blind_cols=int(D455_DEPTH_NOISE_PRESET["depth_left_blind_cols"]),
        )
        self.assertTrue(torch.all(out[:, :, :, :3] == 0.0))
        # 非盲区空洞比例应大致落在 3%~20% 合理区间内
        interior_zero_rate = (out[:, :, :, 3:] == 0.0).float().mean().item()
        self.assertGreater(interior_zero_rate, 0.03)
        self.assertLess(interior_zero_rate, 0.20)

        cfg = EnvConfig(
            toa_crop_size=32,
            toa_crop_spacing=0.25,
            **D455_DEPTH_NOISE_PRESET,
        )
        cfg.validate()
        with self.assertRaises(ValueError):
            EnvConfig(depth_edge_dropout_prob=1.2).validate()
        with self.assertRaises(ValueError):
            EnvConfig(depth_left_blind_cols=64).validate()
        with self.assertRaises(ValueError):
            EnvConfig(toa_crop_size=4).validate()


class PurePrivilegedCriticTests(unittest.TestCase):
    def test_camera_invariance_and_variable_toa_crop_sizes(self) -> None:
        for arch, expect_norm in (
            ("tutorial_priv_v3", False),
            ("tutorial_priv_v4", True),
        ):
            for crop_size in (16, 32):
                net = NetworkConfig(
                    architecture=arch,
                    recurrent_type="none",
                    actor_hidden_sizes=(32, 32),
                    critic_hidden_sizes=(32, 32),
                )
                net.validate()
                model = AsymmetricRecurrentActorCritic(net)
                self.assertIsInstance(model.critic_encoder, PurePrivilegedCriticEncoder)
                self.assertFalse(hasattr(model.critic_encoder, "camera"))
                if expect_norm:
                    self.assertIsInstance(
                        model.critic_encoder.toa.output_norm, torch.nn.LayerNorm
                    )
                else:
                    self.assertIsNone(model.critic_encoder.toa.output_norm)

                obs_clean = {
                    "camera": torch.rand(3, 1, 48, 64),
                    "robot_state": torch.rand(3, 8),
                    "critic_toa": torch.rand(3, 1, crop_size, crop_size) * 2.0 - 1.0,
                    "critic_state": torch.rand(3, 8),
                }
                obs_corrupted = {
                    **obs_clean,
                    "camera": torch.full_like(obs_clean["camera"], float("nan")),
                }
                state = model.initial_state(3)
                starts = torch.zeros(3, dtype=torch.bool)
                v_clean = model.predict_value(obs_clean, state.critic, starts)
                v_corrupted = model.predict_value(obs_corrupted, state.critic, starts)
                self.assertTrue(torch.isfinite(v_clean).all())
                torch.testing.assert_close(v_clean, v_corrupted)

                action, value, log_prob, _ = model.act(obs_clean, state, starts)
                values, seq_lp, entropy = model.evaluate_sequences(
                    {k: v.unsqueeze(0) for k, v in obs_clean.items()},
                    action.unsqueeze(0),
                    state,
                    starts.unsqueeze(0),
                )
                torch.testing.assert_close(seq_lp[0], log_prob)
                (values.sum() + seq_lp.sum() - entropy.sum()).backward()
                self.assertIsNotNone(model.critic_encoder.toa.convolution[0].weight.grad)
                self.assertIsNotNone(model.critic_encoder.critic_state[0].weight.grad)
                self.assertIsNotNone(model.actor_encoder.camera.convolution[0].weight.grad)

    def test_export_actor_supports_tutorial_priv_v3_and_v4(self) -> None:
        for arch in ("tutorial_priv_v3", "tutorial_priv_v4"):
            cfg = TrainConfig(
                algorithm="ppo",
                network=NetworkConfig(
                    architecture=arch,
                    recurrent_type="none",
                    actor_hidden_sizes=(16,),
                    critic_hidden_sizes=(16,),
                ),
            )
            cfg.validate()
            model = AsymmetricRecurrentActorCritic(cfg.network)
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "model.pt"
                out = Path(tmp) / "actor.pt"
                torch.save(
                    {
                        "action_transform": ACTION_TRANSFORM,
                        "config": asdict(cfg),
                        "policy": model.state_dict(),
                    },
                    ckpt,
                )
                export_actor(ckpt, out)
                artifact = torch.load(out, map_location="cpu", weights_only=True)
                self.assertEqual(artifact["network"]["architecture"], arch)
                self.assertTrue(
                    all(
                        k.startswith("actor_") or k.startswith("action_mean.")
                        for k in artifact["actor"]
                    )
                )


class DualDepthPlaybackTests(unittest.TestCase):
    def test_recorder_saves_both_raw_and_degraded_depth(self) -> None:
        from types import SimpleNamespace
        import json
        import numpy as np

        gray = depth_obs_to_gray(np.array([[0.0, 5.0, 10.0, np.nan]], dtype=np.float32), 10.0)
        self.assertEqual(gray.tolist(), [[0, 128, 255, 0]])

        maze = SimpleNamespace(solids=lambda: [], content_hash="deadbeef")
        raw_depth = torch.full((1, 16, 20, 1), 4.0)
        obs_depth = torch.full((1, 1, 4, 6), 3.5)
        obs_depth[:, :, :, :2] = 0.0  # 模拟左侧盲区 / 空洞

        fake_env = SimpleNamespace(
            num_envs=1,
            task=SimpleNamespace(arena_half_extent=25.0, depth_max_distance=10.0),
            map_origins=torch.zeros(1, 3),
            map_ids=torch.zeros(1, dtype=torch.long),
            map_names=["eval_000"],
            map_definitions=[maze],
            goal_positions=torch.tensor([[5.0, 5.0, 1.0]]),
            goal_ids=torch.zeros(1, dtype=torch.long),
            episode_start_toa=torch.tensor([10.0]),
            evaluation_active=torch.tensor([True]),
            camera=SimpleNamespace(data=SimpleNamespace(output={"distance_to_image_plane": raw_depth})),
            robot=SimpleNamespace(
                data=SimpleNamespace(
                    root_pos_w=torch.tensor([[0.0, 0.0, 1.0]]),
                    root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                    root_lin_vel_w=torch.zeros(1, 3),
                    root_ang_vel_w=torch.zeros(1, 3),
                )
            ),
            actions=torch.zeros(1, 3),
            extras={
                "success": torch.tensor([True]),
                "collided": torch.tensor([False]),
                "outside": torch.tensor([False]),
                "time_out": torch.tensor([False]),
            },
            _depth_observation=lambda: obs_depth,
        )
        with tempfile.TemporaryDirectory() as tmp:
            rec = PlayDebugRecorder(tmp, 0.25)
            rec.begin_step(fake_env, torch.zeros(1, 3))
            rec.capture(fake_env, torch.tensor([True]))
            ep_dir = rec.output_dir / "env_000_episode_00000"
            self.assertTrue((ep_dir / "depth.mp4").exists())
            self.assertTrue((ep_dir / "depth_obs.mp4").exists())
            npz = np.load(ep_dir / "depth_raw.npz")
            self.assertEqual(npz["depth_m"].shape, (1, 16, 20))
            self.assertEqual(npz["depth_obs_m"].shape, (1, 4, 6))
            self.assertTrue(np.all(npz["depth_obs_m"][:, :, :2] == 0.0))
            meta = json.loads((ep_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["depth_shape"], [16, 20])
            self.assertEqual(meta["depth_obs_shape"], [4, 6])


if __name__ == "__main__":
    unittest.main()
