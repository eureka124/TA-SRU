from __future__ import annotations

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ta_sru.algorithms import RecurrentPPO
from ta_sru.config import EnvConfig, NetworkConfig, PPOConfig, TrainConfig
from ta_sru.envs.contact import peak_contact_force
from ta_sru.envs.toa import resolve_toa_normalization_max
from ta_sru.export import export_actor
from ta_sru.models import (
    AsymmetricRecurrentActorCritic,
    HummingbirdParameters,
    LeePositionController,
)
from ta_sru.models.actor_critic import require_supported_action_transform
from ta_sru.models.recurrent import build_recurrent


def _observation(num_envs: int) -> dict[str, np.ndarray]:
    return {
        # 使用非零深度，才能检验卷积权重是否收到有效梯度并被 PPO 更新。
        "camera": np.broadcast_to(
            np.linspace(0.25, 10.0, 12 * 16, dtype=np.float32).reshape(1, 1, 12, 16),
            (num_envs, 1, 12, 16),
        ).copy(),
        "robot_state": np.zeros((num_envs, 8), dtype=np.float32),
        "critic_toa": np.zeros((num_envs, 1, 16, 16), dtype=np.float32),
        "critic_state": np.zeros((num_envs, 8), dtype=np.float32),
    }


class FakeVectorEnv:
    """无需 Isaac Sim 的 PPO 接口桩，只用于算法单元测试。"""

    num_envs = 2

    def __init__(self) -> None:
        self.steps = np.zeros(self.num_envs, dtype=np.int32)

    def reset(self):
        self.steps[:] = 0
        return _observation(self.num_envs), [{}, {}]

    def step(self, actions):
        self.steps += 1
        terminal = _observation(self.num_envs)
        truncated = self.steps % 2 == 0
        infos = [{} for _ in range(self.num_envs)]
        for env_id in np.flatnonzero(truncated):
            infos[env_id]["terminal_observation"] = {
                key: value[env_id] for key, value in terminal.items()
            }
            infos[env_id]["success"] = False
            infos[env_id]["collided"] = False
            self.steps[env_id] = 0
        return (
            _observation(self.num_envs),
            np.ones(self.num_envs, dtype=np.float32),
            np.zeros(self.num_envs, dtype=bool),
            truncated,
            infos,
        )


class ModelTests(unittest.TestCase):
    def test_gyroscopic_torque_compensates_rigid_body_coupling(self) -> None:
        parameters = HummingbirdParameters(inertia=(0.007, 0.009, 0.012))
        controller = LeePositionController(
            parameters, angular_rate_gain=(0.0, 0.0, 0.0)
        )
        state = torch.tensor(
            [[0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 2, 3, 4]], dtype=torch.float32
        )
        torque = controller(state)[0, 1:]
        # 按欧拉刚体方程逐分量构造耦合力矩，避免复用控制器的叉乘表达式。
        jx, jy, jz = parameters.inertia
        expected = torch.tensor(
            [(jz - jy) * 3 * 4, (jx - jz) * 4 * 2, (jy - jx) * 2 * 3]
        )
        torch.testing.assert_close(torque, expected)
        torch.testing.assert_close(
            (torque - expected) / controller.inertia, torch.zeros(3)
        )

    def test_hover_wrench(self) -> None:
        parameters = HummingbirdParameters()
        controller = LeePositionController(parameters)
        state = torch.tensor(
            [[0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32
        )
        command = controller(state)
        self.assertAlmostEqual(float(command[0, 0]), parameters.mass * 9.81, places=4)
        torch.testing.assert_close(command[0, 1:], torch.zeros(3), atol=1e-6, rtol=0)

    def test_actor_cannot_see_privileged_toa(self) -> None:
        torch.manual_seed(1)
        model = AsymmetricRecurrentActorCritic(
            NetworkConfig(
                feature_dim=256,
                recurrent_hidden_size=8,
                actor_hidden_sizes=(8,),
                critic_hidden_sizes=(8,),
            )
        )
        observation = {
            "camera": torch.randn(2, 1, 12, 16),
            "robot_state": torch.randn(2, 8),
            "critic_toa": torch.randn(2, 1, 16, 16),
            "critic_state": torch.randn(2, 8),
        }
        changed_toa = dict(observation)
        changed_toa["critic_toa"] = observation["critic_toa"] + 10.0
        changed_state = dict(observation)
        changed_state["critic_state"] = observation["critic_state"] + 10.0
        state = model.initial_state(2)
        starts = torch.zeros(2, dtype=torch.bool)
        # 比较 Actor 的完整前向，比只比较编码器输出更强：深度图不经过 TOA，
        # 而特权观测（critic_toa 与 critic_state）一旦泄漏进 Actor 都会让动作变化。
        for changed in (changed_toa, changed_state):
            torch.testing.assert_close(
                model.act_actor(observation, state, starts)[0],
                model.act_actor(changed, state, starts)[0],
            )
            self.assertFalse(
                torch.allclose(
                    model.critic_encoder(observation),
                    model.critic_encoder(changed),
                )
            )

    def test_legacy_tutorial_cnn_v1_ignores_critic_state(self) -> None:
        torch.manual_seed(2)
        model = AsymmetricRecurrentActorCritic(
            NetworkConfig(
                architecture="tutorial_cnn_v1",
                feature_dim=64,
                recurrent_hidden_size=8,
                actor_hidden_sizes=(8,),
                critic_hidden_sizes=(8,),
            )
        )
        observation = {
            "camera": torch.randn(2, 1, 12, 16),
            "robot_state": torch.randn(2, 8),
            "critic_toa": torch.randn(2, 1, 16, 16),
        }
        with_state = {**observation, "critic_state": torch.randn(2, 8)}
        torch.testing.assert_close(
            model.critic_encoder(observation),
            model.critic_encoder(with_state),
        )

    def test_symmetric_critic_matches_actor_architecture_and_ignores_privileged(
        self,
    ) -> None:
        torch.manual_seed(4)
        config = NetworkConfig(
            architecture="tutorial_cnn_sym_v1",
            recurrent_type="none",
            feature_dim=192,
            actor_hidden_sizes=(512, 512),
            critic_hidden_sizes=(512, 512),
        )
        model = AsymmetricRecurrentActorCritic(config)
        # 编码器与 MLP 结构必须与 Actor 完全一致，但权重各自独立。
        self.assertEqual(type(model.critic_encoder), type(model.actor_encoder))
        self.assertEqual(
            [tuple(p.shape) for p in model.critic_encoder.parameters()],
            [tuple(p.shape) for p in model.actor_encoder.parameters()],
        )
        self.assertEqual(
            [tuple(p.shape) for p in model.critic_mlp.parameters()],
            [tuple(p.shape) for p in model.actor_mlp.parameters()],
        )
        self.assertNotEqual(
            model.actor_encoder.camera.convolution[0].weight.data_ptr(),
            model.critic_encoder.camera.convolution[0].weight.data_ptr(),
        )
        # 即使完全不提供特权观测，或大幅篡改特权观测，Critic 输出都保持一致。
        base_obs = {
            "camera": torch.randn(2, 1, 12, 16),
            "robot_state": torch.randn(2, 8),
        }
        with_priv = {
            **base_obs,
            "critic_toa": torch.randn(2, 1, 16, 16) * 50.0,
            "critic_state": torch.randn(2, 8) * 50.0,
        }
        torch.testing.assert_close(
            model.critic_encoder(base_obs), model.critic_encoder(with_priv)
        )
        with self.assertRaisesRegex(ValueError, "critic_hidden_sizes"):
            NetworkConfig(
                architecture="tutorial_cnn_sym_v1",
                actor_hidden_sizes=(512, 512),
                critic_hidden_sizes=(256, 256),
            ).validate()

    def test_action_log_probability_round_trips(self) -> None:
        torch.manual_seed(3)
        model = AsymmetricRecurrentActorCritic(
            NetworkConfig(
                feature_dim=256,
                recurrent_hidden_size=8,
                actor_hidden_sizes=(8,),
                critic_hidden_sizes=(8,),
            )
        )
        observation = {
            "camera": torch.randn(4, 1, 12, 16),
            "robot_state": torch.randn(4, 8),
            "critic_toa": torch.randn(4, 1, 16, 16),
            "critic_state": torch.randn(4, 8),
        }
        starts = torch.zeros(4, dtype=torch.bool)
        state = model.initial_state(4)
        action, _, log_probability, _ = model.act(observation, state, starts)

        self.assertFalse(torch.allclose(action, torch.zeros_like(action)))

        # 策略输出无界高斯采样，物理边界由环境 clamp 施加，因此缓冲里存的就是采样
        # 值本身。对数概率必须与采样时刻一致，否则 PPO 的概率比会带上一个与动作
        # 相关的系统偏差。
        _, replayed, _ = model.evaluate_sequences(
            {key: value.unsqueeze(0) for key, value in observation.items()},
            action.unsqueeze(0),
            state,
            starts.unsqueeze(0),
        )
        torch.testing.assert_close(replayed[0], log_probability, atol=1e-4, rtol=1e-4)

    def test_checkpoint_action_transform_is_validated(self) -> None:
        # 当前参数化直接放行。
        require_supported_action_transform("clamp")
        # 引入该标识之前的 checkpoint 没有此字段，属于 clamp 版本，可以加载。
        require_supported_action_transform(None)
        # main 分支的 tanh 版本权重含义不同，必须显式拒绝而不是静默加载。
        with self.assertRaisesRegex(ValueError, "tanh"):
            require_supported_action_transform("tanh")
        with self.assertRaisesRegex(ValueError, "不一致"):
            require_supported_action_transform("beta")

    def test_all_recurrent_types_and_episode_reset(self) -> None:
        torch.manual_seed(2)
        sequence = torch.randn(4, 2, 5)
        episode_starts = torch.zeros(4, 2, dtype=torch.bool)
        episode_starts[2, 0] = True
        for recurrent_type in ("sru-lstm", "sru-gru", "sru-lstm-gate", "lstm"):
            with self.subTest(recurrent_type=recurrent_type):
                recurrent = build_recurrent(recurrent_type, 5, 7, 2)
                output, state = recurrent(sequence, episode_starts=episode_starts)
                standalone, _ = recurrent(sequence[2:, 0:1])
                self.assertEqual(output.shape, (4, 2, 7))
                self.assertEqual(state[0].shape, (2, 2, 7))
                self.assertEqual(state[1].shape, (2, 2, 7))
                torch.testing.assert_close(output[2:, 0:1], standalone)
                if recurrent_type == "sru-gru":
                    torch.testing.assert_close(state[1], torch.zeros_like(state[1]))


class TaskTests(unittest.TestCase):
    def test_contact_peak_captures_earlier_substeps_and_excludes_previous_step(self):
        history = torch.zeros(2, 6, 5, 3)
        history[0, 4, 3] = torch.tensor([3.0, 4.0, 0.0])
        history[1, 1, 0, 2] = 0.2
        history[:, 5, :, :] = 100.0
        torch.testing.assert_close(
            peak_contact_force(history, 5), torch.tensor([5.0, 0.2])
        )
        history[0] = 0.0
        torch.testing.assert_close(
            peak_contact_force(history, 5), torch.tensor([0.0, 0.2])
        )
        with self.assertRaises(ValueError):
            peak_contact_force(history, 7)

    def test_toa_scale_excludes_unreachable(self):
        maps = np.array([0.0, 12.0, 48.7, np.nan, np.inf])
        self.assertAlmostEqual(resolve_toa_normalization_max(maps, None), 48.7)
        self.assertEqual(resolve_toa_normalization_max(maps, 255.0), 255.0)
        with self.assertRaises(ValueError):
            resolve_toa_normalization_max(np.array([np.inf]), None)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                resolve_toa_normalization_max(maps, bad)


class AlgorithmTests(unittest.TestCase):
    def test_same_seed_repeats_ppo_training(self) -> None:
        config = TrainConfig(
            env=EnvConfig(num_envs=2, depth_height=12, depth_width=16),
            network=NetworkConfig(
                recurrent_hidden_size=8,
                actor_hidden_sizes=(8,),
                critic_hidden_sizes=(8,),
            ),
            ppo=PPOConfig(
                rollout_steps=4,
                batch_size=4,
                recurrent_sequence_length=2,
                epochs=1,
            ),
            total_timesteps=16,
            device="cpu",
        )

        def train():
            agent = RecurrentPPO(FakeVectorEnv(), config)
            trajectory = []
            for _ in range(2):
                agent.collect_rollout()
                trajectory.append(agent.update())
            weights = {
                key: value.clone() for key, value in agent.policy.state_dict().items()
            }
            return trajectory, weights

        first_metrics, first_weights = train()
        second_metrics, second_weights = train()
        self.assertEqual(first_metrics, second_metrics)
        for key in first_weights:
            self.assertTrue(torch.equal(first_weights[key], second_weights[key]), key)

        # 更换种子必须改变训练结果，避免测试仅覆盖没有随机性的固定路径。
        config.env.seed += 1
        _, different_weights = train()
        self.assertTrue(
            any(
                not torch.equal(first_weights[key], different_weights[key])
                for key in first_weights
            )
        )

    def test_cpu_buffer_and_ppo_update(self) -> None:
        for recurrent_type in ("sru-lstm", "sru-gru", "sru-lstm-gate", "lstm", "none"):
            with self.subTest(recurrent_type=recurrent_type):
                config = TrainConfig(
                    algorithm="ppo" if recurrent_type == "none" else "recurrent_ppo",
                    env=EnvConfig(num_envs=2, depth_height=12, depth_width=16),
                    network=NetworkConfig(
                        feature_dim=256,
                        recurrent_type=recurrent_type,
                        recurrent_hidden_size=8,
                        actor_hidden_sizes=(8,),
                        critic_hidden_sizes=(8,),
                    ),
                    ppo=PPOConfig(
                        rollout_steps=4,
                        batch_size=4,
                        recurrent_sequence_length=2,
                        epochs=1,
                    ),
                    total_timesteps=8,
                    device="cpu",
                )
                agent = RecurrentPPO(FakeVectorEnv(), config)
                self.assertEqual(agent.buffer.storage_device, "cpu")
                self.assertTrue(
                    all(
                        isinstance(value, np.ndarray)
                        for value in agent.buffer.observations.values()
                    )
                )
                agent.collect_rollout()
                self.assertIn("camera", agent.buffer.observations)
                self.assertNotIn("depth_features", agent.buffer.observations)
                before = (
                    agent.policy.critic_encoder.camera.convolution[0]
                    .weight.detach()
                    .clone()
                )
                metrics = agent.update()
                self.assertFalse(
                    torch.equal(
                        before, agent.policy.critic_encoder.camera.convolution[0].weight
                    )
                )
                self.assertIsNotNone(
                    agent.policy.actor_encoder.camera.convolution[0].weight.grad
                )
                self.assertTrue(np.isfinite(metrics["policy_loss"]))
                self.assertTrue(np.isfinite(metrics["value_loss"]))
                self.assertTrue(np.isfinite(metrics["analytic_kl"]))
                self.assertEqual(metrics["optimizer_steps"], 2)

    def test_checkpoint_round_trip_loads_and_rejects_other_parameterization(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            config = TrainConfig(
                env=EnvConfig(num_envs=2, depth_height=12, depth_width=16),
                network=NetworkConfig(
                    feature_dim=256,
                    recurrent_hidden_size=8,
                    actor_hidden_sizes=(8,),
                    critic_hidden_sizes=(8,),
                ),
                ppo=PPOConfig(
                    rollout_steps=4,
                    batch_size=4,
                    recurrent_sequence_length=2,
                    epochs=1,
                ),
                total_timesteps=8,
                device="cpu",
                checkpoint_dir=str(Path(directory) / "checkpoints"),
            )
            path = Path(directory) / "checkpoints" / "model.pt"
            agent = RecurrentPPO(FakeVectorEnv(), config)
            # 可训练 CNN 的权重也必须完整恢复。
            with torch.no_grad():
                agent.policy.actor_encoder.camera.projection.bias.add_(1.0)
            agent.optimizer.param_groups[0]["lr"] = 2e-4
            agent.save(path)
            restored = RecurrentPPO(FakeVectorEnv(), config)
            restored.load(path)
            torch.testing.assert_close(
                restored.policy.actor_encoder.camera.projection.bias,
                agent.policy.actor_encoder.camera.projection.bias,
            )
            self.assertIn("camera", restored.observation)
            self.assertEqual(restored.optimizer.param_groups[0]["lr"], 2e-4)
            artifact_path = export_actor(path, Path(directory) / "actor.pt")
            artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
            self.assertEqual(artifact["version"], 4)
            self.assertTrue(
                any(
                    key.startswith("actor_encoder.camera.") for key in artifact["actor"]
                )
            )

            # 写出的 checkpoint 必须带动作参数化标识，否则新 checkpoint 会被当成
            # 旧版本，在另一个分支上静默加载。
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["action_transform"], "clamp")

            # 未记录调度方式的旧 checkpoint 仍能加载，并启用新的初始学习率。
            saved["config"]["ppo"].pop("schedule")
            torch.save(saved, path)
            restored.load(path)
            self.assertEqual(
                restored.optimizer.param_groups[0]["lr"], config.ppo.learning_rate
            )

            # 把标识改成 main 分支的 tanh 版本，加载必须失败而不是产生错误动作。
            saved["action_transform"] = "tanh"
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "tanh"):
                RecurrentPPO(FakeVectorEnv(), config).load(path)

    def test_training_log_contains_recurrent_type(self) -> None:
        with TemporaryDirectory() as directory:
            config = TrainConfig(
                env=EnvConfig(num_envs=2, depth_height=12, depth_width=16),
                network=NetworkConfig(
                    feature_dim=256,
                    recurrent_type="sru-gru",
                    recurrent_hidden_size=8,
                    actor_hidden_sizes=(8,),
                    critic_hidden_sizes=(8,),
                ),
                ppo=PPOConfig(
                    rollout_steps=4,
                    batch_size=4,
                    recurrent_sequence_length=2,
                    epochs=1,
                ),
                total_timesteps=8,
                device="cpu",
                log_interval=1,
                log_dir=directory,
                checkpoint_dir=str(Path(directory) / "checkpoints"),
            )
            RecurrentPPO(FakeVectorEnv(), config).learn()
            progress = (Path(directory) / "progress.csv").read_text(encoding="utf-8")
            self.assertIn("recurrent_type", progress)
            self.assertIn("sru-gru", progress)
            row = next(csv.DictReader(progress.splitlines()))
            self.assertGreaterEqual(int(row["optimizer_steps"]), 0)
            self.assertGreater(float(row["learning_rate"]), 0)
            accumulator = EventAccumulator(directory)
            accumulator.Reload()
            scalar_tags = set(accumulator.Tags()["scalars"])
            self.assertTrue(
                {
                    "progress/policy_loss",
                    "progress/cpu_buffer_mib",
                    "progress/optimizer_steps",
                    "progress/analytic_kl",
                    "progress/learning_rate",
                    "train/analytic_kl",
                    "rollout/ep_len_mean",
                    "rollout/ep_rew_mean",
                    "time/fps",
                    "Metrics/Collision_Rate",
                    "Metrics/Success_Rate",
                    "Metrics/Timeout_Rate",
                    "train/explained_variance",
                    "train/loss",
                    "train/std",
                }.issubset(scalar_tags)
            )
            self.assertEqual(len(accumulator.Scalars("progress/update")), 1)
            for name in ("optimizer_steps", "learning_rate", "analytic_kl"):
                self.assertAlmostEqual(
                    accumulator.Scalars(f"progress/{name}")[0].value,
                    float(row[name]),
                )
            self.assertAlmostEqual(
                accumulator.Scalars("progress/contact_force_threshold")[0].value,
                config.env.collision_force_threshold,
            )


if __name__ == "__main__":
    unittest.main()
