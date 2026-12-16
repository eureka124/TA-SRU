"""场景的配置恢复与兼容性校验。"""

from __future__ import annotations

from dataclasses import asdict

from ta_sru.config import EnvConfig

RUNTIME_FIELDS = {
    "num_envs",
    "debug",
    "debug_output_dir",
    "toa_cache_dir",
    "total_training_steps",
}


def normalize_seed_config(values: dict) -> dict:
    """兼容旧配置中的同值地图种子；不同值无法无损合并，必须显式拒绝。"""
    values = dict(values)
    seed = values.get("seed", EnvConfig().seed)
    maze_seed = values.pop("maze_seed", seed)
    if maze_seed != seed:
        raise ValueError(
            f"旧配置的 seed={seed} 与 maze_seed={maze_seed} 不一致，"
            "无法在统一种子后保持原地图和回合采样；请使用旧版代码加载该 checkpoint，"
            "或使用 --seed 重新训练"
        )
    return values


def training_env_config(saved: dict | None, overrides: dict) -> EnvConfig:
    """缺省 CLI 不覆盖 checkpoint；仅运行参数允许显式改变。"""
    values = normalize_seed_config(saved) if saved is not None else asdict(EnvConfig())
    # 旧 checkpoint 的碰撞课程字段已废弃，恢复时使用固定阈值和完整惩罚。
    values.pop("minimum_contact_force_threshold", None)
    values.pop("contact_penalty_ramp_fraction", None)
    # 旧 checkpoint 记录过相机水平视场角，该字段从未被相机读取，已从配置中删除。
    values.pop("camera_horizontal_fov", None)
    # 历史 checkpoint 训练时目标相对位置观测硬编码截断在 ±5 m，恢复时保持一致。
    if saved is not None:
        values.setdefault("relative_goal_clip", 5.0)
    for key, value in overrides.items():
        if value is None:
            continue
        if saved is not None and key not in RUNTIME_FIELDS and value != values.get(key):
            raise ValueError(f"恢复训练不能更改环境参数 {key}")
        values[key] = value
    # 新训练和恢复训练统一使用固定的 0.1 N 碰撞阈值。
    values["collision_force_threshold"] = 0.1
    config = EnvConfig(**values)
    config.validate()
    return config


def validate_resume_config(saved: dict, current: EnvConfig) -> None:
    saved = normalize_seed_config(saved)
    # 旧训练阈值统一迁移到当前固定阈值，其他参数仍严格校验。
    saved["collision_force_threshold"] = 0.1
    # 历史 checkpoint 缺少 relative_goal_clip 时按旧版硬编码 5.0 m 比对。
    saved.setdefault("relative_goal_clip", 5.0)
    defaults = asdict(EnvConfig())
    for key, value in asdict(current).items():
        if key in RUNTIME_FIELDS:
            continue
        # 旧 checkpoint 缺少的场景参数按默认值补齐后比对：新增字段只要默认值保持
        # 原有行为，旧训练就能继续恢复；真正的布局差异由清单版本核对拦下。
        if saved.get(key, defaults[key]) != value:
            raise ValueError(f"checkpoint 环境参数不兼容：{key}")
