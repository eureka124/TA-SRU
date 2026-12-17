"""非对称循环 Actor–Critic。

数据边界在这个文件中非常明确：Actor 只能访问深度图特征和 ``robot_state``；
Critic 还能访问训练时特权信息 ``critic_toa`` 与 ``critic_state``。这比依靠特征提取器
继承关系隐式区分输入更容易审计。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Normal
from torch.utils.checkpoint import checkpoint

from ta_sru.config import NetworkConfig
from ta_sru.models.recurrent import RecurrentStateTuple, build_recurrent

Observation = Mapping[str, torch.Tensor]

# 动作参数化方式的标识，写入 checkpoint 并在加载时校验。
# 本分支的策略直接输出物理量纲的无界高斯采样，边界由环境的 clamp 施加；main 分支
# 输出的是经 tanh 压缩的归一化动作。两者的 action_mean 权重含义不同，不能互相加载。
ACTION_TRANSFORM = "clamp"


def require_supported_action_transform(value: str | None) -> None:
    """拒绝加载动作参数化方式不一致的 checkpoint，避免静默产生错误动作。"""

    if value == ACTION_TRANSFORM or value is None:
        # 缺少标识的 checkpoint 来自引入该标识之前，属于 clamp 版本，可以加载。
        return
    if value == "tanh":
        raise ValueError(
            "checkpoint 使用 tanh 压缩动作（main 分支）：其 action_mean 输出的是"
            "归一化动作，环境再线性映射到 action_low/action_high。本分支直接输出"
            "物理量纲的动作，两者权重含义不同，不能加载。请改用 main 分支评估，"
            "或在当前分支重新训练。"
        )
    raise ValueError(
        f"checkpoint 的动作参数化为 {value!r}，与当前 {ACTION_TRANSFORM!r} 不一致"
    )


@dataclass
class RecurrentState:
    actor: RecurrentStateTuple
    critic: RecurrentStateTuple

    def detach(self) -> RecurrentState:
        return RecurrentState(
            actor=tuple(tensor.detach() for tensor in self.actor),  # type: ignore[arg-type]
            critic=tuple(tensor.detach() for tensor in self.critic),  # type: ignore[arg-type]
        )


def _mlp(input_size: int, hidden_sizes: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    previous_size = input_size
    for hidden_size in hidden_sizes:
        layers.extend((nn.Linear(previous_size, hidden_size), nn.LeakyReLU()))
        previous_size = hidden_size
    return nn.Sequential(*layers), previous_size


class ImageEncoder(nn.Module):
    """小型 CNN；自适应池化让输入分辨率可调整。"""

    def __init__(
        self,
        channels: tuple[int, ...],
        output_size: int,
        chunk_size: int = 128,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须为正数")
        self.chunk_size = chunk_size
        self.gradient_checkpointing = gradient_checkpointing
        layers: list[nn.Module] = []
        input_channels = 1
        kernels = (2,) + (3,) * (len(channels) - 1)
        for output_channels, kernel_size in zip(channels, kernels):
            layers.extend(
                (
                    nn.Conv2d(input_channels, output_channels, kernel_size=kernel_size),
                    nn.LeakyReLU(),
                )
            )
            input_channels = output_channels
        layers.extend((nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten()))
        self.convolution = nn.Sequential(*layers)
        self.projection = nn.Linear(input_channels * 2 * 3, output_size)

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.projection(self.convolution(image))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        prefix = image.shape[:-3]
        flat_image = image.reshape(-1, *image.shape[-3:]).float()
        chunks = []
        for chunk in flat_image.split(self.chunk_size):
            if (
                self.training
                and torch.is_grad_enabled()
                and self.gradient_checkpointing
            ):
                # 原始观测不需要梯度；非重入模式仍能计算 CNN 参数的梯度。
                # 仅分块仍会保留所有块的激活，因此更新时还必须重算激活。
                encoded = checkpoint(
                    self._encode, chunk, use_reentrant=False, preserve_rng_state=False
                )
            else:
                encoded = self._encode(chunk)
            chunks.append(encoded)
        encoded = torch.cat(chunks, dim=0)
        return encoded.reshape(*prefix, -1)


class ActorEncoder(nn.Module):
    """独立可训练的深度图 CNN 与机体状态投影，结构对齐 tutorial。"""

    def __init__(self, robot_state_size: int, config: NetworkConfig) -> None:
        super().__init__()
        self.camera = ImageEncoder(
            (8, 16, 32),
            config.feature_dim,
            config.cnn_chunk_size,
            config.cnn_gradient_checkpointing,
        )
        self.robot_state = nn.Linear(robot_state_size, config.feature_dim)

    def forward(self, observation: Observation) -> torch.Tensor:
        return self.camera(observation["camera"]) + self.robot_state(
            observation["robot_state"].float()
        )


class CriticEncoder(nn.Module):
    """独立的两层深度图、TOA CNN，以及机体状态与特权标量编码器。"""

    def __init__(
        self,
        robot_state_size: int,
        critic_state_size: int,
        config: NetworkConfig,
    ) -> None:
        super().__init__()
        self.camera = ImageEncoder(
            (8, 16),
            config.feature_dim,
            config.cnn_chunk_size,
            config.cnn_gradient_checkpointing,
        )
        self.robot_state = nn.Linear(robot_state_size, config.feature_dim)
        self.toa = ImageEncoder(
            (8, 16),
            config.feature_dim,
            config.cnn_chunk_size,
            config.cnn_gradient_checkpointing,
        )
        self.use_critic_state = config.architecture == "tutorial_cnn_v2"
        if self.use_critic_state:
            self.critic_state = nn.Sequential(
                nn.Linear(critic_state_size, config.feature_dim),
                nn.LeakyReLU(),
                nn.Linear(config.feature_dim, config.feature_dim),
            )
            self.fusion = nn.Sequential(
                nn.LayerNorm(4 * config.feature_dim),
                nn.Linear(4 * config.feature_dim, config.feature_dim),
                nn.LeakyReLU(),
            )

    def forward(self, observation: Observation) -> torch.Tensor:
        camera_features = self.camera(observation["camera"])
        robot_features = self.robot_state(observation["robot_state"].float())
        toa_features = self.toa(observation["critic_toa"])
        if not self.use_critic_state:
            return camera_features + robot_features + toa_features
        privileged_features = self.critic_state(observation["critic_state"].float())
        return self.fusion(
            torch.cat(
                (camera_features, robot_features, toa_features, privileged_features),
                dim=-1,
            )
        )


class ToaSpatialEncoder(nn.Module):
    """保空间分辨率的局部 TOA CNN：保留 4×4 空间栅格几何而非压扁到 2×3。"""

    def __init__(
        self,
        output_size: int,
        chunk_size: int = 128,
        gradient_checkpointing: bool = True,
        output_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须为正数")
        self.chunk_size = chunk_size
        self.gradient_checkpointing = gradient_checkpointing
        self.convolution = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.projection = nn.Linear(32 * 4 * 4, output_size)
        self.output_norm: nn.Module | None = (
            nn.LayerNorm(output_size) if output_layer_norm else None
        )

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        features = self.projection(self.convolution(image))
        if self.output_norm is not None:
            features = self.output_norm(features)
        return features

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        prefix = image.shape[:-3]
        flat_image = image.reshape(-1, *image.shape[-3:]).float()
        chunks = []
        for chunk in flat_image.split(self.chunk_size):
            if (
                self.training
                and torch.is_grad_enabled()
                and self.gradient_checkpointing
            ):
                encoded = checkpoint(
                    self._encode, chunk, use_reentrant=False, preserve_rng_state=False
                )
            else:
                encoded = self._encode(chunk)
            chunks.append(encoded)
        encoded = torch.cat(chunks, dim=0)
        return encoded.reshape(*prefix, -1)


class PurePrivilegedCriticEncoder(nn.Module):
    """纯特权 Critic 编码器（tutorial_priv_v3 / v4）：移除深度图 CNN，仅编码无噪特权几何与机体状态。"""

    def __init__(
        self,
        robot_state_size: int,
        critic_state_size: int,
        config: NetworkConfig,
    ) -> None:
        super().__init__()
        self.robot_state = nn.Linear(robot_state_size, config.feature_dim)
        self.toa = ToaSpatialEncoder(
            config.feature_dim,
            config.cnn_chunk_size,
            config.cnn_gradient_checkpointing,
            output_layer_norm=(config.architecture == "tutorial_priv_v4"),
        )
        self.critic_state = nn.Sequential(
            nn.Linear(critic_state_size, config.feature_dim),
            nn.LeakyReLU(),
            nn.Linear(config.feature_dim, config.feature_dim),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(3 * config.feature_dim),
            nn.Linear(3 * config.feature_dim, config.feature_dim),
            nn.LeakyReLU(),
        )

    def forward(self, observation: Observation) -> torch.Tensor:
        robot_features = self.robot_state(observation["robot_state"].float())
        toa_features = self.toa(observation["critic_toa"])
        privileged_features = self.critic_state(observation["critic_state"].float())
        return self.fusion(
            torch.cat((robot_features, toa_features, privileged_features), dim=-1)
        )


class AsymmetricRecurrentActorCritic(nn.Module):
    """使用 tutorial 独立可训练 CNN 的非对称 Actor–Critic。

    Actor 与 Critic 各自持有深度图 CNN、状态投影、循环单元和 MLP；
    Critic 另有 TOA CNN 与特权标量分支（tutorial_cnn_v2）。
    """

    action_size = 3
    robot_state_size = 8
    critic_state_size = 8

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.actor_encoder = ActorEncoder(self.robot_state_size, config)
        if config.architecture == "tutorial_cnn_sym_v1":
            # 网络对称 Critic：与 Actor 完全相同的三层深度图 CNN + 状态投影，
            # 不读取 critic_toa / critic_state，权重仍与 Actor 独立。
            self.critic_encoder: nn.Module = ActorEncoder(self.robot_state_size, config)
        elif config.architecture in ("tutorial_priv_v3", "tutorial_priv_v4"):
            # 纯特权 Critic：不读取深度图，仅依赖机体状态 + 保空间分辨率 TOA CNN + 特权标量。
            self.critic_encoder = PurePrivilegedCriticEncoder(
                self.robot_state_size, self.critic_state_size, config
            )
        else:
            self.critic_encoder = CriticEncoder(
                self.robot_state_size, self.critic_state_size, config
            )
        self.actor_recurrent = build_recurrent(
            config.recurrent_type,
            config.feature_dim,
            config.recurrent_hidden_size,
            config.recurrent_layers,
        )
        self.critic_recurrent = build_recurrent(
            config.recurrent_type,
            config.feature_dim,
            config.recurrent_hidden_size,
            config.recurrent_layers,
        )
        latent_size = (
            config.feature_dim
            if config.recurrent_type == "none"
            else config.recurrent_hidden_size
        )
        self.actor_mlp, actor_output_size = _mlp(latent_size, config.actor_hidden_sizes)
        self.critic_mlp, critic_output_size = _mlp(
            latent_size, config.critic_hidden_sizes
        )
        self.action_mean = nn.Linear(actor_output_size, self.action_size)
        self.value_head = nn.Linear(critic_output_size, 1)
        self.log_std = nn.Parameter(
            torch.full((self.action_size,), config.initial_log_std)
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """使用 PPO 常见的正交初始化；循环单元保留自身初始化。"""

        preserved = set()
        preserved.update(id(module) for module in self.actor_recurrent.modules())
        preserved.update(id(module) for module in self.critic_recurrent.modules())
        for module in self.modules():
            if (
                isinstance(module, (nn.Linear, nn.Conv2d))
                and id(module) not in preserved
            ):
                nn.init.orthogonal_(module.weight, gain=2.0**0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.action_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    @property
    def device(self) -> torch.device:
        return self.log_std.device

    def initial_state(self, batch_size: int) -> RecurrentState:
        return RecurrentState(
            actor=self.actor_recurrent.initial_state(batch_size, device=self.device),
            critic=self.critic_recurrent.initial_state(batch_size, device=self.device),
        )

    @staticmethod
    def _with_time_dimension(observation: Observation) -> dict[str, torch.Tensor]:
        return {key: value.unsqueeze(0) for key, value in observation.items()}

    def _distribution(self, latent: torch.Tensor) -> Normal:
        mean = self.action_mean(self.actor_mlp(latent))
        self.action_distribution = Normal(mean, self.log_std.exp().expand_as(mean))
        return self.action_distribution

    @torch.no_grad()
    def act_actor(
        self,
        observation: Observation,
        state: RecurrentState,
        episode_starts: torch.Tensor,
    ) -> tuple[torch.Tensor, RecurrentState]:
        """确定性评估仅计算 Actor，不读取 Critic 的特权观测。"""
        sequence = self._with_time_dimension(observation)
        features = self.actor_encoder(sequence)
        output, actor_state = self.actor_recurrent(
            features,
            state.actor,
            episode_starts.unsqueeze(0),
        )
        action = self.action_mean(self.actor_mlp(output[0]))
        return action, RecurrentState(actor_state, state.critic)

    @torch.no_grad()
    def act(
        self,
        observation: Observation,
        state: RecurrentState,
        episode_starts: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, RecurrentState]:
        """处理一个向量环境时间步。"""

        sequence = self._with_time_dimension(observation)
        starts = episode_starts.unsqueeze(0)
        actor_features = self.actor_encoder(sequence)
        critic_features = self.critic_encoder(sequence)
        actor_output, actor_state = self.actor_recurrent(
            actor_features, state.actor, starts
        )
        critic_output, critic_state = self.critic_recurrent(
            critic_features, state.critic, starts
        )
        distribution = self._distribution(actor_output[0])
        action = distribution.mean if deterministic else distribution.sample()
        log_probability = distribution.log_prob(action).sum(dim=-1)
        value = self.value_head(self.critic_mlp(critic_output[0])).squeeze(-1)
        return action, value, log_probability, RecurrentState(actor_state, critic_state)

    def evaluate_sequences(
        self,
        observation: Observation,
        action: torch.Tensor,
        state: RecurrentState,
        episode_starts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """评估 ``[时间, 序列, ...]`` 形式的训练批次。"""

        actor_features = self.actor_encoder(observation)
        critic_features = self.critic_encoder(observation)
        actor_output, _ = self.actor_recurrent(
            actor_features,
            state.actor,
            episode_starts,
        )
        critic_output, _ = self.critic_recurrent(
            critic_features,
            state.critic,
            episode_starts,
        )
        distribution = self._distribution(actor_output)
        log_probability = distribution.log_prob(action).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.value_head(self.critic_mlp(critic_output)).squeeze(-1)
        return value, log_probability, entropy

    @torch.no_grad()
    def predict_value(
        self,
        observation: Observation,
        critic_state: RecurrentStateTuple,
        episode_starts: torch.Tensor,
    ) -> torch.Tensor:
        sequence = self._with_time_dimension(observation)
        features = self.critic_encoder(sequence)
        output, _ = self.critic_recurrent(
            features,
            critic_state,
            episode_starts.unsqueeze(0),
        )
        return self.value_head(self.critic_mlp(output[0])).squeeze(-1)
