"""只驻留在 CPU 内存的循环 PPO rollout buffer。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch

from ta_sru.models.actor_critic import RecurrentState


@dataclass
class SequenceBatch:
    observations: dict[str, torch.Tensor]
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_probabilities: torch.Tensor
    old_action_means: torch.Tensor
    old_action_stds: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    episode_starts: torch.Tensor
    mask: torch.Tensor
    recurrent_state: RecurrentState


@dataclass(frozen=True)
class _Sequence:
    env_id: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


class CpuRolloutBuffer:
    """以 NumPy 数组保存采样数据，仅在取 minibatch 时拷贝到训练设备。"""

    storage_device = "cpu"

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        observation_example: dict[str, np.ndarray],
        recurrent_layers: int,
        recurrent_hidden_size: int,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.observations = {
            key: np.empty((rollout_steps, num_envs, *value.shape[1:]), dtype=np.float32)
            for key, value in observation_example.items()
        }
        self.actions = np.empty((rollout_steps, num_envs, 3), dtype=np.float32)
        self.action_means = np.empty_like(self.actions)
        self.action_stds = np.empty_like(self.actions)
        scalar_shape = (rollout_steps, num_envs)
        self.rewards = np.empty(scalar_shape, dtype=np.float32)
        self.episode_starts = np.empty(scalar_shape, dtype=bool)
        self.values = np.empty(scalar_shape, dtype=np.float32)
        self.log_probabilities = np.empty(scalar_shape, dtype=np.float32)
        self.advantages = np.empty(scalar_shape, dtype=np.float32)
        self.returns = np.empty(scalar_shape, dtype=np.float32)
        state_shape = (
            rollout_steps,
            recurrent_layers,
            num_envs,
            recurrent_hidden_size,
        )
        self.actor_hidden = np.empty(state_shape, dtype=np.float32)
        self.actor_cell = np.empty(state_shape, dtype=np.float32)
        self.critic_hidden = np.empty(state_shape, dtype=np.float32)
        self.critic_cell = np.empty(state_shape, dtype=np.float32)
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    @property
    def full(self) -> bool:
        return self.position == self.rollout_steps

    def add(
        self,
        observation: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: np.ndarray,
        log_probability: np.ndarray,
        recurrent_state: RecurrentState,
        action_mean: np.ndarray,
        action_std: np.ndarray,
    ) -> None:
        if self.full:
            raise RuntimeError("rollout buffer 已满")
        index = self.position
        for key, array in observation.items():
            self.observations[key][index] = np.asarray(array, dtype=np.float32)
        self.actions[index] = action
        self.action_means[index] = action_mean
        self.action_stds[index] = action_std
        self.rewards[index] = reward
        self.episode_starts[index] = episode_start
        self.values[index] = value
        self.log_probabilities[index] = log_probability
        if self.actor_hidden.size:
            actor_hidden, actor_cell = recurrent_state.actor
            critic_hidden, critic_cell = recurrent_state.critic
            self.actor_hidden[index] = actor_hidden.detach().cpu().numpy()
            self.actor_cell[index] = actor_cell.detach().cpu().numpy()
            self.critic_hidden[index] = critic_hidden.detach().cpu().numpy()
            self.critic_cell[index] = critic_cell.detach().cpu().numpy()
        self.position += 1

    def compute_returns_and_advantages(
        self, last_values: np.ndarray, last_dones: np.ndarray
    ) -> None:
        if not self.full:
            raise RuntimeError("必须先填满 rollout buffer")
        last_advantage = np.zeros(self.num_envs, dtype=np.float32)
        for step in reversed(range(self.rollout_steps)):
            if step == self.rollout_steps - 1:
                next_non_terminal = 1.0 - last_dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1].astype(
                    np.float32
                )
                next_values = self.values[step + 1]
            delta = (
                self.rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self.values[step]
            )
            last_advantage = (
                delta
                + self.gamma * self.gae_lambda * next_non_terminal * last_advantage
            )
            self.advantages[step] = last_advantage
        self.returns[:] = self.advantages + self.values

    def _sequences(self, maximum_length: int) -> list[_Sequence]:
        sequences: list[_Sequence] = []
        for env_id in range(self.num_envs):
            boundaries = [0]
            boundaries.extend(
                int(index)
                for index in np.flatnonzero(self.episode_starts[1:, env_id]) + 1
            )
            boundaries.append(self.rollout_steps)
            for episode_start, episode_end in pairwise(boundaries):
                for start in range(episode_start, episode_end, maximum_length):
                    sequences.append(
                        _Sequence(
                            env_id, start, min(start + maximum_length, episode_end)
                        )
                    )
        return sequences

    def iterate_batches(
        self,
        batch_size: int,
        sequence_length: int,
        device: torch.device | str,
        rng: np.random.Generator,
    ) -> Iterator[SequenceBatch]:
        """按完整短序列分组、补零，并把当前批次传到训练设备。"""

        if not self.full:
            raise RuntimeError("必须先填满 rollout buffer")
        sequences = self._sequences(sequence_length)
        rng.shuffle(sequences)
        groups: list[list[_Sequence]] = []
        current: list[_Sequence] = []
        current_size = 0
        for sequence in sequences:
            if current and current_size + sequence.length > batch_size:
                groups.append(current)
                current = []
                current_size = 0
            current.append(sequence)
            current_size += sequence.length
        if current:
            groups.append(current)

        for group in groups:
            yield self._make_batch(group, device)

    def _make_batch(
        self, sequences: list[_Sequence], device: torch.device | str
    ) -> SequenceBatch:
        time_size = max(sequence.length for sequence in sequences)
        batch_size = len(sequences)

        def padded(source: np.ndarray) -> np.ndarray:
            output = np.zeros(
                (time_size, batch_size, *source.shape[2:]), dtype=source.dtype
            )
            for sequence_id, sequence in enumerate(sequences):
                output[: sequence.length, sequence_id] = source[
                    sequence.start : sequence.end, sequence.env_id
                ]
            return output

        observations = {
            key: torch.as_tensor(padded(value), device=device)
            for key, value in self.observations.items()
        }
        mask = np.zeros((time_size, batch_size), dtype=bool)
        for sequence_id, sequence in enumerate(sequences):
            mask[: sequence.length, sequence_id] = True

        def initial_state(source: np.ndarray) -> torch.Tensor:
            array = np.stack(
                [source[item.start, :, item.env_id] for item in sequences], axis=1
            )
            return torch.as_tensor(array, device=device)

        state = RecurrentState(
            actor=(initial_state(self.actor_hidden), initial_state(self.actor_cell)),
            critic=(initial_state(self.critic_hidden), initial_state(self.critic_cell)),
        )
        return SequenceBatch(
            observations=observations,
            actions=torch.as_tensor(padded(self.actions), device=device),
            old_values=torch.as_tensor(padded(self.values), device=device),
            old_log_probabilities=torch.as_tensor(
                padded(self.log_probabilities), device=device
            ),
            old_action_means=torch.as_tensor(padded(self.action_means), device=device),
            old_action_stds=torch.as_tensor(padded(self.action_stds), device=device),
            advantages=torch.as_tensor(padded(self.advantages), device=device),
            returns=torch.as_tensor(padded(self.returns), device=device),
            episode_starts=torch.as_tensor(padded(self.episode_starts), device=device),
            mask=torch.as_tensor(mask, device=device),
            recurrent_state=state,
        )

    @contextmanager
    def stage_for_update(self, device: torch.device | str) -> Iterator[None]:
        """更新阶段的可选设备暂存钩子；基类保持零额外显存占用。"""
        yield

    @property
    def memory_bytes(self) -> int:
        arrays = [
            *self.observations.values(),
            self.actions,
            self.action_means,
            self.action_stds,
            self.rewards,
            self.episode_starts,
            self.values,
            self.log_probabilities,
            self.advantages,
            self.returns,
            self.actor_hidden,
            self.actor_cell,
            self.critic_hidden,
            self.critic_cell,
        ]
        return sum(array.nbytes for array in arrays)


class CpuFeedForwardBuffer(CpuRolloutBuffer):
    """普通 PPO 按 transition 随机采样；循环状态数组大小为零。"""

    # GPU 暂存除 buffer 本体外额外预留的显存安全余量（避免挤压前向/反向激活与 PhysX）。
    _GPU_STAGE_HEADROOM_BYTES = 6 * 1024**3

    def __init__(
        self,
        rollout_steps,
        num_envs,
        observation_example,
        recurrent_layers,
        recurrent_hidden_size,
        gamma,
        gae_lambda,
    ):
        super().__init__(
            rollout_steps, num_envs, observation_example, 0, 0, gamma, gae_lambda
        )
        self._staged: dict[str, object] | None = None
        self._staged_device: torch.device | None = None

    def _can_stage_on_cuda(self, device: torch.device) -> bool:
        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        free_bytes, _ = torch.cuda.mem_get_info(device)
        required = max(
            int(self.memory_bytes * 2.0),
            self.memory_bytes + self._GPU_STAGE_HEADROOM_BYTES,
        )
        return free_bytes >= required

    @contextmanager
    def stage_for_update(self, device: torch.device | str) -> Iterator[None]:
        """显存充足时将整轮平铺数据一次性暂存到 GPU，多 epoch 直接在 HBM 切片，低显存自动回退 CPU。"""
        target = torch.device(device)
        staged = False
        if self.full and self._can_stage_on_cuda(target):
            total = self.rollout_steps * self.num_envs
            try:
                self._staged = {
                    "observations": {
                        key: torch.from_numpy(
                            value.reshape(total, *value.shape[2:])
                        ).to(target)
                        for key, value in self.observations.items()
                    },
                    "actions": torch.from_numpy(
                        self.actions.reshape(total, *self.actions.shape[2:])
                    ).to(target),
                    "values": torch.from_numpy(self.values.reshape(total)).to(target),
                    "log_probabilities": torch.from_numpy(
                        self.log_probabilities.reshape(total)
                    ).to(target),
                    "action_means": torch.from_numpy(
                        self.action_means.reshape(total, *self.action_means.shape[2:])
                    ).to(target),
                    "action_stds": torch.from_numpy(
                        self.action_stds.reshape(total, *self.action_stds.shape[2:])
                    ).to(target),
                    "advantages": torch.from_numpy(self.advantages.reshape(total)).to(
                        target
                    ),
                    "returns": torch.from_numpy(self.returns.reshape(total)).to(target),
                    "episode_starts": torch.from_numpy(
                        self.episode_starts.reshape(total)
                    ).to(target),
                }
                self._staged_device = target
                staged = True
            except torch.cuda.OutOfMemoryError:
                self._staged = None
                self._staged_device = None
                torch.cuda.empty_cache()
        try:
            yield
        finally:
            if staged or self._staged is not None:
                self._staged = None
                self._staged_device = None
                if target.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def iterate_batches(self, batch_size, sequence_length, device, rng):
        # 向量化随机切片：避免逐 transition 构造 Python 对象与逐帧拷贝，数学语义与
        # sequence_length=1 的独立洗牌完全等价。
        if not self.full:
            raise RuntimeError("必须先填满 rollout buffer")
        total = self.rollout_steps * self.num_envs
        order = rng.permutation(total)
        target = torch.device(device)

        if self._staged is not None and self._staged_device == target:
            staged = self._staged
            staged_obs: dict[str, torch.Tensor] = staged["observations"]  # type: ignore[assignment]
            staged_actions: torch.Tensor = staged["actions"]  # type: ignore[assignment]
            staged_values: torch.Tensor = staged["values"]  # type: ignore[assignment]
            staged_log_probs: torch.Tensor = staged["log_probabilities"]  # type: ignore[assignment]
            staged_means: torch.Tensor = staged["action_means"]  # type: ignore[assignment]
            staged_stds: torch.Tensor = staged["action_stds"]  # type: ignore[assignment]
            staged_advantages: torch.Tensor = staged["advantages"]  # type: ignore[assignment]
            staged_returns: torch.Tensor = staged["returns"]  # type: ignore[assignment]
            staged_starts: torch.Tensor = staged["episode_starts"]  # type: ignore[assignment]
            order_gpu = torch.from_numpy(order).to(device=target, dtype=torch.long)

            for start in range(0, total, batch_size):
                indices = order_gpu[start : start + batch_size]
                count = int(indices.numel())
                observations = {
                    key: tensor.index_select(0, indices).unsqueeze(0)
                    for key, tensor in staged_obs.items()
                }
                empty = torch.empty((0, count, 0), dtype=torch.float32, device=target)
                state = RecurrentState(actor=(empty, empty), critic=(empty, empty))
                yield SequenceBatch(
                    observations=observations,
                    actions=staged_actions.index_select(0, indices).unsqueeze(0),
                    old_values=staged_values.index_select(0, indices).unsqueeze(0),
                    old_log_probabilities=staged_log_probs.index_select(
                        0, indices
                    ).unsqueeze(0),
                    old_action_means=staged_means.index_select(0, indices).unsqueeze(0),
                    old_action_stds=staged_stds.index_select(0, indices).unsqueeze(0),
                    advantages=staged_advantages.index_select(0, indices).unsqueeze(0),
                    returns=staged_returns.index_select(0, indices).unsqueeze(0),
                    episode_starts=staged_starts.index_select(0, indices).unsqueeze(0),
                    mask=torch.ones((1, count), dtype=torch.bool, device=target),
                    recurrent_state=state,
                )
            return

        flat_obs = {
            key: value.reshape(total, *value.shape[2:])
            for key, value in self.observations.items()
        }
        flat_actions = self.actions.reshape(total, *self.actions.shape[2:])
        flat_values = self.values.reshape(total)
        flat_log_probs = self.log_probabilities.reshape(total)
        flat_means = self.action_means.reshape(total, *self.action_means.shape[2:])
        flat_stds = self.action_stds.reshape(total, *self.action_stds.shape[2:])
        flat_advantages = self.advantages.reshape(total)
        flat_returns = self.returns.reshape(total)
        flat_starts = self.episode_starts.reshape(total)

        for start in range(0, total, batch_size):
            indices = order[start : start + batch_size]
            count = len(indices)
            observations = {
                key: torch.from_numpy(array[indices]).to(target).unsqueeze(0)
                for key, array in flat_obs.items()
            }
            empty = torch.empty((0, count, 0), dtype=torch.float32, device=target)
            state = RecurrentState(actor=(empty, empty), critic=(empty, empty))
            yield SequenceBatch(
                observations=observations,
                actions=torch.from_numpy(flat_actions[indices]).to(target).unsqueeze(0),
                old_values=torch.from_numpy(flat_values[indices])
                .to(target)
                .unsqueeze(0),
                old_log_probabilities=torch.from_numpy(flat_log_probs[indices])
                .to(target)
                .unsqueeze(0),
                old_action_means=torch.from_numpy(flat_means[indices])
                .to(target)
                .unsqueeze(0),
                old_action_stds=torch.from_numpy(flat_stds[indices])
                .to(target)
                .unsqueeze(0),
                advantages=torch.from_numpy(flat_advantages[indices])
                .to(target)
                .unsqueeze(0),
                returns=torch.from_numpy(flat_returns[indices]).to(target).unsqueeze(0),
                episode_starts=torch.from_numpy(flat_starts[indices])
                .to(target)
                .unsqueeze(0),
                mask=torch.ones((1, count), dtype=torch.bool, device=target),
                recurrent_state=state,
            )
