"""项目配置。

全部配置都是普通 dataclass，便于 IDE 跳转、类型检查和命令行覆盖。这里不引入
Hydra 等配置框架，因为 demo 的配置规模不值得增加额外抽象。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, isfinite

RECURRENT_TYPES = ("sru-lstm", "sru-gru", "sru-lstm-gate", "lstm", "none")

# 场景类型："dfs" 生成 DFS 随机迷宫，"obstacles" 生成随机圆柱与 U 形障碍场地。
SCENE_TYPES = ("dfs", "obstacles")


def normalize_recurrent_type(value: str) -> str:
    return {"nn.lstm": "lstm"}.get(value.lower(), value.lower().replace("_", "-"))


@dataclass
class EnvConfig:
    """无人机导航环境配置。"""

    # 并行运行的向量化环境数量，可由命令行 --num-envs 覆盖。
    num_envs: int = 4
    # 地图、回合采样、NumPy 与 PyTorch 共用的随机种子。
    seed: int = 123
    # 是否启用目标、速度、轨迹及 TOA 地图等调试输出。
    debug: bool = False
    # 调试文件的保存目录；为 None 时使用默认的 debug 目录。
    debug_output_dir: str | None = None
    # 单次物理仿真的时间步长，单位为秒（默认 128 Hz）。
    physics_dt: float = 1.0 / 128.0
    # 每次策略决策之间执行的物理仿真步数（默认 32 步，策略频率 4 Hz）。
    control_decimation: int = 32
    # 单个回合允许持续的仿真时长，单位为秒。
    episode_seconds: float = 160.0

    # 地图、目标和回合采样由同一种子派生独立随机流。
    train_map_count: int = 64
    eval_map_count: int = 16
    goals_per_map: int = 8
    maze_size: int = 15
    maze_cell_size: float = 4.0
    maze_wall_removal_probability: float = 0.01
    # 场景类型，决定地图生成器。
    scene_type: str = "dfs"
    # 障碍场地边长，单位为米；DFS 场景忽略该项，场地由 maze_size × maze_cell_size 决定。
    arena_size: float = 30.0
    # 障碍场地的圆柱数量与半径，单位为米。
    cylinder_count: int = 60
    cylinder_radius: float = 0.3
    # 障碍场地的 U 形障碍数量、臂长、臂厚与开口宽度，单位为米。
    # 臂长默认与中间墙体等长（即 u_shape_opening + 2 * u_shape_arm_thickness）。
    u_shape_count: int = 10
    u_shape_arm_length: float = 3.0
    u_shape_arm_thickness: float = 0.3
    u_shape_opening: float = 2.4
    # 可选的 U 形尺寸随机化区间（min, max，米）；为 None 时使用上方固定尺寸，保持 v5 行为不变。
    u_shape_opening_range: tuple[float, float] | None = None
    u_shape_arm_length_range: tuple[float, float] | None = None
    u_shape_arm_thickness_range: tuple[float, float] | None = None
    # 每条臂相对中间墙体法向的随机偏转幅度（度，均匀分布 ±该值）。
    # 取值 0 时臂严格垂直；达到 90 度时臂会折回开口内，因此限制在 [0, 90)。
    u_shape_arm_angle_jitter_deg: float = 20.0
    # 每个 U 形障碍相对地图开口方向的随机旋转幅度（度，均匀分布 ±该值）。
    u_shape_yaw_jitter_deg: float = 20.0
    # 障碍物之间、障碍物与围墙之间的最小表面间距，单位为米。
    obstacle_min_separation: float = 1.2
    arena_height: float = 4.0
    drone_radius: float = 0.4
    safety_margin: float = 0.1
    spawn_margin: float = 0.1
    # 先采样最外围可通行格子中的起点，再排除水平距离不足此值的目标。
    min_start_goal_distance: float = 8.0
    # 评估只切换地图池，沿用训练的 Critic 归一化尺度。
    map_split: str = "train"
    evaluation_episodes_per_map: int = 0
    toa_cache_dir: str | None = ".cache/dfs_toa"

    # 输入网络的下采样深度图高度，单位为像素。tutorial CNN 要求高宽至少为 6，随后自适应池化到 2×3。
    depth_height: int = 48
    # 输入网络的下采样深度图宽度，单位为像素。tutorial CNN 要求高宽至少为 6，随后自适应池化到 2×3。
    depth_width: int = 64
    # 深度观测的有效量程下限，单位为米；更近的读数视为无效并置 0。
    depth_min_distance: float = 0.25
    # 深度观测的上限，单位为米；更远的读数视为无效并置 0。
    depth_max_distance: float = 10.0
    # NaN／无穷等异常读数的替换值，单位为米；必须大于上限才能保证被置 0。
    depth_invalid_distance: float = 50.0
    # RealSense D455 风格深度退化参数（默认全 0，关闭退化；均在下采样后的米制深度图上施加）。
    depth_noise_std_base: float = 0.0
    depth_noise_std_quad: float = 0.0
    depth_edge_dropout_prob: float = 0.0
    depth_edge_threshold: float = 0.6
    depth_patch_dropout_prob: float = 0.0
    depth_left_blind_cols: int = 0
    # 机体坐标系下目标相对位置观测（x, y）的截断上限，单位为米。
    relative_goal_clip: float = 20.0

    # 期望 TOA 栅格间距，实际间距由地图范围推导。
    toa_resolution: float = 0.1
    # Critic 使用的局部 TOA 方形裁剪边长。
    toa_crop_size: int = 16
    # 局部 TOA 裁剪中相邻采样点的间距，单位为米。
    toa_crop_spacing: float = 0.15
    # TOA 速度场中开始对近墙区域降速的安全距离，单位为米。
    toa_safe_distance: float = 2.0
    # TOA 速度场贴近障碍物时采用的最低速度比例。
    toa_slow_speed: float = 0.2
    # None 使用全体静态地图的可通行最大值；评估与恢复沿用训练量程。
    toa_normalization_max: float | None = None

    # 动作三个分量的下界，依次为机体系前向速度（m/s）、侧向速度（m/s）和偏航角速度（rad/s）。
    action_low: tuple[float, float, float] = (0.0, -2.0, -1.0471975511965976)
    # 动作三个分量的上界，依次为机体系前向速度（m/s）、侧向速度（m/s）和偏航角速度（rad/s）。
    action_high: tuple[float, float, float] = (2.0, 2.0, 1.0471975511965976)

    # 低层控制器：lee = 本地 Lee 控制器（当前使用）；px4 = rlPx4Controller 的 PX4 串级（目前不用，仅保留接入）。
    controller_type: str = "lee"
    # 执行器一阶滞后与增益误差（sim-to-sim 域随机化）：
    # 每回合采样 tau ~ U[lag_min, lag_max]、增益 k ~ U[gain_min, gain_max]，
    # 仅对总推力（wrench[:, 0]）施加增益并按 dt/(tau+dt) 一阶跟随，力矩保持即时；默认关闭。
    actuator_lag_min: float = 0.0
    actuator_lag_max: float = 0.0
    actuator_gain_min: float = 1.0
    actuator_gain_max: float = 1.0

    # 奖励系数按每个策略步计算，各项加权后直接加总，不再统一缩放。
    # 朝目标方向速度奖励的权重。
    goal_velocity_weight: float = 0.0
    # 按本回合起点 TOA 归一化后的进度奖励权重。
    toa_progress_weight: float = 5.0
    # 相邻策略步动作变化量（L2 范数）惩罚的权重。
    action_smoothness_weight: float = -0.01
    # 接触力归一化惩罚的权重。
    contact_force_weight: float = -1.0
    # 到达目标时一次性奖励的权重。
    goal_reached_weight: float = 3.0
    # 到达目标是否结束回合（NavRL 等原论文不结束，仅记录成功）
    terminate_on_goal: bool = True
    # 判定无人机到达目标的水平距离阈值，单位为米。
    goal_threshold: float = 0.4
    # 训练全程固定的碰撞判定力阈值，单位为牛顿。
    collision_force_threshold: float = 0.1
    # 计划训练的总 transition 数，由 TrainConfig 同步，保留用于配置兼容。
    total_training_steps: int = 70_000_000

    @property
    def cell_size(self) -> float:
        """场景栅格边长：障碍场地由 arena_size 均分给 maze_size 格，DFS 用配置值。"""

        if self.scene_type == "obstacles":
            return self.arena_size / self.maze_size
        return self.maze_cell_size

    @property
    def arena_half_extent(self) -> float:
        return self.maze_size * self.cell_size / 2

    @property
    def toa_grid_size(self) -> int:
        return ceil(2 * self.arena_half_extent / self.toa_resolution) + 1

    @property
    def toa_spacing(self) -> float:
        return 2 * self.arena_half_extent / (self.toa_grid_size - 1)

    @property
    def policy_dt(self) -> float:
        return self.physics_dt * self.control_decimation

    @property
    def max_episode_steps(self) -> int:
        return round(self.episode_seconds / self.policy_dt)

    def validate(self) -> None:
        if self.num_envs <= 0:
            raise ValueError("num_envs 必须为正数")
        if self.physics_dt <= 0.0 or self.control_decimation <= 0:
            raise ValueError("physics_dt 和 control_decimation 必须为正数")
        for name in (
            "maze_cell_size",
            "arena_size",
            "cylinder_radius",
            "u_shape_arm_length",
            "u_shape_arm_thickness",
            "u_shape_opening",
            "arena_height",
            "drone_radius",
            "toa_resolution",
            "min_start_goal_distance",
            "episode_seconds",
            "toa_crop_spacing",
            "toa_safe_distance",
            "physics_dt",
            "depth_min_distance",
            "depth_max_distance",
            "depth_invalid_distance",
            "relative_goal_clip",
            "goal_threshold",
            "collision_force_threshold",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")
        if not 0.0 < self.depth_min_distance < self.depth_max_distance < self.depth_invalid_distance:
            raise ValueError("深度量程必须满足 0 < depth_min_distance < depth_max_distance < depth_invalid_distance")
        for name in ("depth_noise_std_base", "depth_noise_std_quad"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} 必须为有限非负数")
        if not isfinite(self.depth_edge_threshold) or self.depth_edge_threshold <= 0.0:
            raise ValueError("depth_edge_threshold 必须为有限正数")
        for name in ("depth_edge_dropout_prob", "depth_patch_dropout_prob"):
            value = getattr(self, name)
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须位于 [0, 1]")
        if self.depth_left_blind_cols < 0 or self.depth_left_blind_cols >= self.depth_width:
            raise ValueError("depth_left_blind_cols 必须位于 [0, depth_width)")
        for name in ("safety_margin", "spawn_margin", "obstacle_min_separation"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} 必须为有限非负数")
        if self.scene_type not in SCENE_TYPES:
            raise ValueError(f"场景类型必须是以下值之一：{', '.join(SCENE_TYPES)}")
        if self.u_shape_yaw_jitter_deg < 0.0:
            raise ValueError("u_shape_yaw_jitter_deg 不能为负")
        if not 0.0 <= self.u_shape_arm_angle_jitter_deg < 90.0:
            raise ValueError("u_shape_arm_angle_jitter_deg 必须位于 [0, 90)")
        for range_name in (
            "u_shape_opening_range",
            "u_shape_arm_length_range",
            "u_shape_arm_thickness_range",
        ):
            bounds = getattr(self, range_name)
            if bounds is None:
                continue
            if len(bounds) != 2:
                raise ValueError(f"{range_name} 必须是 (min, max) 二元组")
            low, high = bounds
            if not (isfinite(low) and isfinite(high) and 0.0 < low <= high):
                raise ValueError(f"{range_name} 必须满足 0 < min <= max")
        if self.cylinder_count < 0 or self.u_shape_count < 0:
            raise ValueError("障碍物数量不能为负数")
        if self.maze_size < 5 or self.maze_size % 2 == 0:
            raise ValueError("maze_size 必须为不小于 5 的奇数")
        if min(self.train_map_count, self.eval_map_count, self.goals_per_map) <= 0:
            raise ValueError("地图数和目标数必须为正数")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed 必须位于 [0, 4294967295]")
        if not 0 <= self.maze_wall_removal_probability <= 1:
            raise ValueError("拆墙概率必须位于 [0, 1]")
        if self.cell_size <= 2 * (self.drone_radius + self.safety_margin + self.spawn_margin):
            raise ValueError("场景栅格宽度不足以容纳无人机及出生余量")
        if self.map_split not in ("train", "eval") or self.evaluation_episodes_per_map < 0:
            raise ValueError("地图池或评估配额不合法")
        if self.toa_crop_size < 8:
            raise ValueError("Critic TOA 裁剪边长至少为 8")
        if self.toa_safe_distance <= 0.0 or not 0.0 < self.toa_slow_speed <= 1.0:
            raise ValueError("TOA 安全距离必须为正，慢速比例必须位于 (0, 1]")
        if self.toa_normalization_max is not None and not (0.0 < self.toa_normalization_max < float("inf")):
            raise ValueError("toa_normalization_max 必须为有限正数或 None")
        if self.controller_type not in ("lee", "px4"):
            raise ValueError("controller_type 只能是 lee 或 px4")
        if not 0.0 <= self.actuator_lag_min <= self.actuator_lag_max:
            raise ValueError("actuator_lag 必须满足 0 <= min <= max")
        if not 0.0 < self.actuator_gain_min <= self.actuator_gain_max:
            raise ValueError("actuator_gain 必须满足 0 < min <= max")
        if any(low >= high for low, high in zip(self.action_low, self.action_high)):
            raise ValueError("每个动作下界都必须小于上界")


SUPPORTED_ARCHITECTURES = (
    "tutorial_cnn_v1",
    "tutorial_cnn_v2",
    "tutorial_cnn_sym_v1",
    "tutorial_priv_v3",
    "tutorial_priv_v4",
)


@dataclass
class NetworkConfig:
    """Actor–Critic 网络配置（支持非对称特权 Critic 与结构对称 Critic）。"""

    # 标记当前结构，避免把旧 RegNet checkpoint 当成可训练小 CNN 静默恢复。
    # tutorial_cnn_v1：原非对称 Critic（深度图 + 机体状态 + 16×16 局部 TOA 相加融合）；
    # tutorial_cnn_v2：非对称 Critic 新增 8 维特权标量 critic_state 及拼接融合层；
    # tutorial_cnn_sym_v1：网络对称 Critic，编码器与 MLP 结构与 Actor 完全一致，
    # 不接收任何特权观测（critic_toa / critic_state）；
    # tutorial_priv_v3：纯特权 Critic（移除深度图 CNN，仅读取 robot_state + 保空间分辨率
    # 局部 TOA CNN + critic_state，完全免疫深度噪声并显著加速训练）；
    # tutorial_priv_v4：在 tutorial_priv_v3 基础上为 ToaSpatialEncoder 输出增加 LayerNorm，
    # 并配合默认 [256, 256] Critic MLP 消除训练初期 Value Loss 震荡。
    architecture: str = "tutorial_cnn_v2"
    # 深度图、机体状态与 TOA 分支投影后相加，直接作为循环网络输入。
    feature_dim: int = 192
    # 限制每次卷积处理的图像数量，独立于 PPO minibatch 的样本数。
    cnn_chunk_size: int = 128
    # 更新时重算 CNN 激活，避免大 minibatch 同时保留所有卷积中间结果。
    cnn_gradient_checkpointing: bool = True
    # Actor 与 Critic 使用的循环单元类型。
    recurrent_type: str = "sru-lstm"
    # 每层循环单元的隐藏状态维度。
    recurrent_hidden_size: int = 256
    # 循环网络的堆叠层数。
    recurrent_layers: int = 1
    # Actor 在循环网络之后各全连接隐藏层的宽度。
    actor_hidden_sizes: tuple[int, ...] = (512, 512)
    # Critic 在循环网络之后各全连接隐藏层的宽度。
    critic_hidden_sizes: tuple[int, ...] = (256, 256)
    # 高斯动作分布可训练对数标准差的初始值。
    initial_log_std: float = 0.0

    @classmethod
    def from_checkpoint(cls, values: dict) -> NetworkConfig:
        """仅恢复明确记录受支持网络结构的 checkpoint。"""

        if values.get("architecture") not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                "checkpoint 使用旧网络结构；当前支持 tutorial_cnn_v1 / tutorial_cnn_v2 / "
                "tutorial_cnn_sym_v1 / tutorial_priv_v3 / tutorial_priv_v4"
                "（可训练小 CNN、192 维融合特征和独立 Actor/Critic）。"
                "旧 RegNet 或早期 CNN 权重不能直接恢复、评估或导出，请使用对应版本代码或重新训练。"
            )
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            choices = ", ".join(SUPPORTED_ARCHITECTURES)
            raise ValueError(f"当前网络只支持以下结构：{choices}")
        if (
            self.architecture == "tutorial_cnn_sym_v1"
            and tuple(self.critic_hidden_sizes) != tuple(self.actor_hidden_sizes)
        ):
            raise ValueError(
                "tutorial_cnn_sym_v1 要求 critic_hidden_sizes 与 actor_hidden_sizes 完全一致"
            )
        self.recurrent_type = normalize_recurrent_type(self.recurrent_type)
        if self.recurrent_type not in RECURRENT_TYPES:
            choices = ", ".join(RECURRENT_TYPES)
            raise ValueError(f"recurrent_type 必须是以下值之一：{choices}")
        if self.feature_dim <= 0 or self.recurrent_hidden_size <= 0:
            raise ValueError("feature_dim 和 recurrent_hidden_size 必须为正数")
        if self.cnn_chunk_size <= 0:
            raise ValueError("cnn_chunk_size 必须为正数")
        if self.recurrent_layers <= 0:
            raise ValueError("recurrent_layers 必须为正数")


@dataclass
class PPOConfig:
    """Recurrent PPO 超参数，与旧工程当前训练配置对齐。"""

    # 每个并行环境在一次参数更新前采集的策略步数。
    rollout_steps: int = 128
    # 每次梯度更新使用的有效时间步样本数。
    batch_size: int = 128
    # 循环网络训练时每段序列包含的最大时间步数。
    recurrent_sequence_length: int = 64
    # 对同一批 rollout 数据重复优化的轮数。
    epochs: int = 5
    # 未来回报的折扣因子。
    gamma: float = 0.95
    # 广义优势估计的偏差与方差权衡系数。
    gae_lambda: float = 0.95
    # 与 SRU 参考项目一致的初始学习率及调度方式。
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    # PPO 策略概率比的裁剪范围。
    clip_range: float = 0.2
    # 价值函数更新的裁剪范围；为 None 时不裁剪。
    value_clip_range: float | None = 0.2
    # 策略熵奖励在总损失中的系数。
    entropy_coefficient: float = 0.01
    # 价值函数损失在总损失中的系数。
    value_coefficient: float = 2.0
    # 梯度裁剪允许的最大整体范数。
    max_grad_norm: float = 1.0
    # 是否在每个训练批次内标准化优势值。
    normalize_advantage: bool = True
    # 自适应学习率的目标 KL（参考项目的 desired_kl）；为 None 时不调节。
    # 超过目标两倍时除以 1.5，低于目标一半且大于零时乘以 1.5；不提前停止。
    target_kl: float | None = 0.01

    def validate(self, num_envs: int) -> None:
        if self.schedule not in ("adaptive", "fixed"):
            raise ValueError("schedule 必须是 adaptive 或 fixed")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate 必须为有限正数")
        if self.target_kl is not None and (not isfinite(self.target_kl) or self.target_kl <= 0):
            raise ValueError("target_kl 必须为有限正数或 None")
        if self.rollout_steps <= 0 or self.batch_size <= 0:
            raise ValueError("rollout_steps 和 batch_size 必须为正数")
        if self.recurrent_sequence_length <= 0:
            raise ValueError("recurrent_sequence_length 必须为正数")
        if self.batch_size > self.rollout_steps * num_envs:
            raise ValueError("batch_size 不能大于一次 rollout 的总样本数")


@dataclass
class TrainConfig:
    """训练任务总配置。"""

    # 无人机导航环境及奖励配置。
    env: EnvConfig = field(default_factory=EnvConfig)
    # 非对称循环 Actor–Critic 网络配置。
    network: NetworkConfig = field(default_factory=NetworkConfig)
    # Recurrent PPO 算法超参数配置。
    ppo: PPOConfig = field(default_factory=PPOConfig)
    # 算法名称与保存的网络结构共同校验。
    algorithm: str = "recurrent_ppo"
    # 整个训练任务计划采集的 transition 总数。
    total_timesteps: int = 70_000_000
    # 模型与训练张量所在的计算设备。
    device: str = "cuda"
    # 向终端、CSV 和 TensorBoard 写入指标的更新轮次间隔。
    log_interval: int = 1
    # 定期保存模型 checkpoint 的更新轮次间隔。
    checkpoint_interval: int = 25
    # CSV 和 TensorBoard 日志目录；为 None 时禁用文件日志。
    log_dir: str | None = None
    # 定期 checkpoint 和最佳模型的保存目录。
    checkpoint_dir: str = "checkpoints"

    def validate(self) -> None:
        if self.total_timesteps <= 0:
            raise ValueError("total_timesteps 必须为正数")
        if self.log_interval <= 0 or self.checkpoint_interval <= 0:
            raise ValueError("日志和 checkpoint 间隔必须为正数")
        # 环境配置中的计划步数与训练器保持一致。
        self.env.total_training_steps = self.total_timesteps
        self.env.validate()
        self.network.validate()
        # Actor 连续三次无填充卷积总共缩小五个像素，池化前至少保留一个像素。
        if min(self.env.depth_height, self.env.depth_width) < 6:
            raise ValueError("tutorial CNN 的深度图高宽必须至少为 6")
        if self.algorithm not in ("ppo", "recurrent_ppo"):
            raise ValueError("algorithm 必须是 ppo 或 recurrent_ppo")
        if (self.algorithm == "ppo") != (self.network.recurrent_type == "none"):
            raise ValueError("普通 PPO 必须使用 recurrent_type=none，循环 PPO 必须指定循环单元")
        self.ppo.validate(self.env.num_envs)
