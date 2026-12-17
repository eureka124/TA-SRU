#!/usr/bin/env python3
"""启动 Isaac Sim 并训练非对称 SRU-PPO。"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from training_logging import (
    RUN_DIRECTORY_ENV,
    record_failure,
    run_child,
    supervise,
    write_status,
)

RECURRENT_TYPES = ("sru-lstm", "sru-gru", "sru-lstm-gate", "lstm")
SCENE_TYPES = ("dfs", "obstacles")


def _triple(text: str) -> tuple[float, float, float]:
    """解析逗号分隔的三元组，例如 ``0,-0.5,-1.047``。"""
    parts = [float(item) for item in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("需要 vx,vy,yaw 三个逗号分隔的数值")
    return (parts[0], parts[1], parts[2])


def _range_pair(text: str) -> tuple[float, float]:
    """解析逗号分隔的 (min, max) 区间，例如 ``2.4,10.0``。"""
    parts = [float(item) for item in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("需要 min,max 两个逗号分隔的数值")
    return (parts[0], parts[1])


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="训练 Hummingbird 迷宫导航策略")
    parser.add_argument("--algorithm", choices=("ppo", "recurrent_ppo"), default=None)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--total-timesteps", type=int, default=70_000_000)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument(
        "--recurrent-type",
        type=lambda value: {"nn.lstm": "lstm"}.get(value, value.replace("_", "-")),
        choices=RECURRENT_TYPES,
        default=None,
        help="循环单元；lstm 表示 torch.nn.LSTM",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="统一控制地图、回合采样和网络随机种子"
    )
    parser.add_argument(
        "--network-device", default=None, help="默认与 Isaac 仿真设备相同"
    )
    parser.add_argument("--goal-velocity-weight", type=float, default=None,
                        help="朝目标方向速度奖励的权重（v·cosθ）")
    parser.add_argument("--controller-type", choices=("lee", "px4"), default=None,
                        help="低层控制器：lee 或 rlPx4Controller 的 px4 串级")
    parser.add_argument("--actuator-lag-min", type=float, default=None,
                        help="执行器一阶滞后下限（秒），只对新训练有效")
    parser.add_argument("--actuator-lag-max", type=float, default=None,
                        help="执行器一阶滞后上限（秒）")
    parser.add_argument("--actuator-gain-min", type=float, default=None,
                        help="执行器推力增益下限")
    parser.add_argument("--actuator-gain-max", type=float, default=None,
                        help="执行器推力增益上限")
    parser.add_argument("--log-dir", default="runs", help="训练日志根目录")
    parser.add_argument(
        "--run-name", default=None, help="可选实验名，算法或循环单元名称会自动作为后缀"
    )
    parser.add_argument("--checkpoint-dir", default=None, help="可选 checkpoint 根目录")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=5,
        help="每隔多少次 PPO 更新保存 checkpoint（默认：5）",
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--commit-id",
        default=None,
        help="patch 对应的基准提交；默认从 diff 文件名识别或使用当前 HEAD",
    )
    parser.add_argument(
        "--diff-file",
        "--diff_file",
        dest="diff_file",
        default=None,
        help="相对基准提交生成的 patch；默认自动执行 git diff",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=1,
        help="每隔多少次 PPO 更新写入 CSV 和 TensorBoard（默认：1）",
    )
    for option in (
        "maze-size",
        "train-map-count",
        "eval-map-count",
        "goals-per-map",
    ):
        parser.add_argument(f"--{option}", type=int, default=None)
    for option in (
        "maze-cell-size",
        "maze-wall-removal-probability",
        "toa-resolution",
        "episode-seconds",
        "safety-margin",
        "spawn-margin",
        "min-start-goal-distance",
    ):
        parser.add_argument(f"--{option}", type=float, default=None)
    parser.add_argument(
        "--scene-type",
        choices=SCENE_TYPES,
        default=None,
        help="场景类型：dfs 为 DFS 随机迷宫，obstacles 为随机圆柱与 U 形障碍场地",
    )
    for option in ("cylinder-count", "u-shape-count"):
        parser.add_argument(f"--{option}", type=int, default=None)
    for option in (
        "arena-size",
        "cylinder-radius",
        "u-shape-arm-length",
        "u-shape-arm-thickness",
        "u-shape-opening",
        "obstacle-min-separation",
    ):
        parser.add_argument(f"--{option}", type=float, default=None)
    parser.add_argument(
        "--u-shape-yaw-jitter",
        dest="u_shape_yaw_jitter_deg",
        type=float,
        default=None,
        help="每个 U 形障碍的随机旋转幅度（度，± 均匀分布）；0 表示保持对齐",
    )
    parser.add_argument(
        "--u-shape-arm-angle-jitter",
        dest="u_shape_arm_angle_jitter_deg",
        type=float,
        default=None,
        help="U 形每条臂相对中间墙体的随机偏转幅度（度，± 均匀分布）；0 表示严格垂直",
    )
    parser.add_argument(
        "--u-shape-opening-range",
        type=_range_pair,
        default=None,
        help="U 形开口宽度随机化区间 min,max（米，如 2.4,10.0）；省略时使用固定 --u-shape-opening",
    )
    parser.add_argument(
        "--u-shape-arm-length-range",
        type=_range_pair,
        default=None,
        help="U 形臂长随机化区间 min,max（米，如 1.5,4.5）；省略时使用固定 --u-shape-arm-length",
    )
    parser.add_argument(
        "--u-shape-arm-thickness-range",
        type=_range_pair,
        default=None,
        help="U 形臂厚随机化区间 min,max（米，如 0.2,0.5）；省略时使用固定 --u-shape-arm-thickness",
    )
    parser.add_argument("--toa-cache-dir", default=None)
    parser.add_argument(
        "--toa-progress-weight",
        type=float,
        default=None,
        help="TOA 进度奖励权重；设 0 关闭稠密进度项（消融用），默认沿用配置",
    )
    parser.add_argument(
        "--goal-reached-weight",
        type=float,
        default=None,
        help="到达目标的稀疏奖励权重；默认沿用配置",
    )
    parser.add_argument(
        "--action-smoothness-weight",
        type=float,
        default=None,
        help="动作平滑惩罚权重；默认沿用配置",
    )
    parser.add_argument(
        "--contact-force-weight",
        type=float,
        default=None,
        help="接触力惩罚权重；默认沿用配置",
    )
    parser.add_argument(
        "--toa-normalization-max",
        type=float,
        default=None,
        help="固定 TOA 量程；新训练默认自动计算，恢复时默认沿用 checkpoint",
    )
    parser.add_argument(
        "--action-low",
        type=_triple,
        default=None,
        help="动作下界 vx,vy,yaw（逗号分隔），用于部署限幅训练",
    )
    parser.add_argument(
        "--action-high",
        type=_triple,
        default=None,
        help="动作上界 vx,vy,yaw（逗号分隔），用于部署限幅训练",
    )
    parser.add_argument(
        "--toa-crop-size",
        type=int,
        default=None,
        help="Critic 局部 TOA 栅格边长（默认 16，可增大至 32 扩大视野与分辨率）",
    )
    parser.add_argument(
        "--toa-crop-spacing",
        type=float,
        default=None,
        help="Critic 局部 TOA 相邻采样点间距（米，默认 0.15；如 0.40 对应 16×16 的 6.4m 视野）",
    )
    parser.add_argument(
        "--d455-noise",
        action="store_true",
        help="开启 RealSense D455 风格深度退化预设（保持量程不变，加 z^2 高斯噪声、边缘空洞、块状空洞与左盲区）",
    )
    parser.add_argument("--depth-noise-std-base", type=float, default=None)
    parser.add_argument("--depth-noise-std-quad", type=float, default=None)
    parser.add_argument("--depth-edge-dropout-prob", type=float, default=None)
    parser.add_argument("--depth-edge-threshold", type=float, default=None)
    parser.add_argument("--depth-patch-dropout-prob", type=float, default=None)
    parser.add_argument("--depth-left-blind-cols", type=int, default=None)
    parser.add_argument(
        "--symmetric-critic",
        action="store_true",
        help="使用与 Actor 结构完全相同的对称 Critic（tutorial_cnn_sym_v1，不读取特权 TOA/标量）",
    )
    parser.add_argument(
        "--pure-privileged-critic",
        action="store_true",
        help="使用纯特权 Critic（tutorial_priv_v4：移除深度图 CNN，ToaSpatialEncoder 输出 LayerNorm + [256, 256] Critic MLP）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="显示目标、速度和轨迹标记，并保存地图池的各目标 TOA 图",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def _git_stdout(repository_root: Path, *arguments: str) -> bytes:
    """在项目仓库中执行只读 Git 命令并返回标准输出。"""

    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=True,
            capture_output=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("无法记录代码版本：系统中找不到 git") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode(errors="replace").strip()
        raise RuntimeError(
            f"无法记录代码版本：git {' '.join(arguments)}：{message}"
        ) from error
    return result.stdout


def _capture_source_state(
    repository_root: Path, commit_argument: str | None, diff_argument: str | None
) -> tuple[str, bytes]:
    """确定基准提交，并读取或生成相对该提交的改动。"""

    diff_path = None
    commit_reference = commit_argument
    if diff_argument is not None:
        diff_path = Path(diff_argument).expanduser().resolve()
        if not diff_path.is_file():
            raise FileNotFoundError(f"找不到 diff 文件：{diff_path}")
        if commit_reference is None:
            match = re.fullmatch(r"diff_([0-9a-fA-F]{7,64})\.patch", diff_path.name)
            if match is not None:
                commit_reference = match.group(1)

    commit_reference = commit_reference or "HEAD"
    commit_id = (
        _git_stdout(
            repository_root, "rev-parse", "--verify", f"{commit_reference}^{{commit}}"
        )
        .decode()
        .strip()
    )
    diff_content = (
        diff_path.read_bytes()
        if diff_path is not None
        else _git_stdout(repository_root, "diff", commit_id)
    )
    if diff_path is None:
        # 普通 git diff 不包含新增未跟踪模块；将可见源码一并纳入运行快照。
        untracked = _git_stdout(
            repository_root, "ls-files", "--others", "--exclude-standard", "-z"
        )
        for name in untracked.decode().split("\0"):
            if (
                not name
                or Path(name).parts[0] not in {"src", "scripts", "tests"}
                or Path(name).suffix not in {".py", ".sh", ".md"}
            ):
                continue
            added = subprocess.run(
                ["git", "diff", "--no-index", "--", "/dev/null", name],
                cwd=repository_root,
                capture_output=True,
                check=False,
            )
            if added.returncode not in (0, 1):
                raise RuntimeError(f"无法记录新增源码：{name}")
            diff_content += added.stdout
    return commit_id, diff_content


def _raise_keyboard_interrupt(_signal_number: int, _frame: object) -> None:
    """确保终端 SIGINT 能进入训练脚本的中断保存流程。"""

    raise KeyboardInterrupt


def main() -> None:
    # 日志监控已启动，依赖导入失败也会留下完整异常。
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import warp  # noqa: F401
    from isaaclab.app import AppLauncher

    args = parse_args()
    from ta_sru.config import EnvConfig
    from ta_sru.evaluation import require_scene_checkpoint
    from ta_sru.reproducibility import seed_torch
    from ta_sru.scene_config import training_env_config

    checkpoint = (
        torch.load(args.resume, map_location="cpu", weights_only=True)
        if args.resume
        else None
    )
    if checkpoint is not None:
        require_scene_checkpoint(checkpoint)
    saved = checkpoint["config"] if checkpoint else None
    seed = (
        args.seed
        if args.seed is not None
        else (saved["env"]["seed"] if saved else EnvConfig().seed)
    )
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed 必须位于 [0, 4294967295]")
    # 运行中设置 PYTHONHASHSEED 不会改变当前解释器；在启动仿真前重启一次。
    # exec 保留监控进程的管道、PID 和日志目录，恢复训练也沿用 checkpoint 种子。
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.execv(sys.executable, [sys.executable, *sys.argv])
    seed_torch(seed)
    algorithm = args.algorithm or (
        saved.get("algorithm", "recurrent_ppo") if saved else "recurrent_ppo"
    )
    recurrent_type = args.recurrent_type or (
        saved["network"]["recurrent_type"] if saved else "sru-lstm"
    )
    if algorithm == "ppo":
        if args.recurrent_type is not None:
            raise ValueError("普通 PPO 不接受 --recurrent-type")
        recurrent_type = "none"
    if saved and (
        algorithm != saved.get("algorithm", "recurrent_ppo")
        or recurrent_type != saved["network"]["recurrent_type"]
    ):
        raise ValueError("恢复训练时不能更换算法或循环单元")
    args.recurrent_type = recurrent_type
    repository_root = Path(__file__).resolve().parents[1]
    commit_id, diff_content = _capture_source_state(
        repository_root, args.commit_id, args.diff_file
    )
    simulation_app = None
    env = None
    agent = None
    log_dir = Path(os.environ[RUN_DIRECTORY_ENV])
    run_name = log_dir.name
    try:
        simulation_app = AppLauncher(args).app
        # 依赖 omni/PhysX 的模块只能在 AppLauncher 之后导入。
        from ta_sru.algorithms import RecurrentPPO
        from ta_sru.config import NetworkConfig, PPOConfig, TrainConfig
        from ta_sru.envs import IsaacLabWrapper, NavigationEnv, make_isaac_env_cfg
        from ta_sru.envs.depth import D455_DEPTH_NOISE_PRESET

        fields = (
            "seed",
            "maze_size",
            "train_map_count",
            "eval_map_count",
            "goals_per_map",
            "maze_cell_size",
            "maze_wall_removal_probability",
            "scene_type",
            "arena_size",
            "cylinder_count",
            "cylinder_radius",
            "u_shape_count",
            "u_shape_arm_length",
            "u_shape_arm_thickness",
            "u_shape_opening",
            "u_shape_opening_range",
            "u_shape_arm_length_range",
            "u_shape_arm_thickness_range",
            "u_shape_arm_angle_jitter_deg",
            "u_shape_yaw_jitter_deg",
            "obstacle_min_separation",
            "action_low",
            "action_high",
            "toa_resolution",
            "toa_crop_size",
            "toa_crop_spacing",
            "episode_seconds",
            "safety_margin",
            "spawn_margin",
            "min_start_goal_distance",
            "toa_cache_dir",
            "toa_normalization_max",
            "controller_type",
            "goal_velocity_weight",
            "actuator_lag_min",
            "actuator_lag_max",
            "actuator_gain_min",
            "actuator_gain_max",
            "depth_noise_std_base",
            "depth_noise_std_quad",
            "depth_edge_dropout_prob",
            "depth_edge_threshold",
            "depth_patch_dropout_prob",
            "depth_left_blind_cols",
        )
        overrides = {field: getattr(args, field) for field in fields}
        if args.d455_noise:
            for key, preset_value in D455_DEPTH_NOISE_PRESET.items():
                if overrides.get(key) is None:
                    overrides[key] = preset_value
        overrides.update(
            num_envs=args.num_envs,
            debug=args.debug,
            debug_output_dir=str(log_dir / "debug") if args.debug else None,
        )
        task_config = training_env_config(saved["env"] if saved else None, overrides)
        if args.toa_progress_weight is not None:
            # 消融开关：0 表示只保留稀疏到达奖励，不再使用 TOA 稠密进度项。
            task_config.toa_progress_weight = float(args.toa_progress_weight)
        if args.goal_reached_weight is not None:
            task_config.goal_reached_weight = float(args.goal_reached_weight)
        if args.contact_force_weight is not None:
            task_config.contact_force_weight = float(args.contact_force_weight)
        if args.action_smoothness_weight is not None:
            task_config.action_smoothness_weight = float(args.action_smoothness_weight)
        checkpoint_dir = (
            log_dir / "checkpoints"
            if args.checkpoint_dir is None
            else Path(args.checkpoint_dir) / run_name
        )
        if args.symmetric_critic and args.pure_privileged_critic:
            raise ValueError("--symmetric-critic 与 --pure-privileged-critic 不能同时指定")
        if saved:
            network_config = NetworkConfig.from_checkpoint(saved["network"])
            if (
                args.symmetric_critic
                and network_config.architecture != "tutorial_cnn_sym_v1"
            ):
                raise ValueError("恢复训练时不能将非对称 Critic 切换为 --symmetric-critic")
            if (
                args.pure_privileged_critic
                and network_config.architecture
                not in ("tutorial_priv_v3", "tutorial_priv_v4")
            ):
                raise ValueError(
                    "恢复训练时不能将 Critic 结构切换为 --pure-privileged-critic"
                )
        elif args.symmetric_critic:
            default_actor_hidden = NetworkConfig().actor_hidden_sizes
            network_config = NetworkConfig(
                architecture="tutorial_cnn_sym_v1",
                recurrent_type=args.recurrent_type,
                critic_hidden_sizes=default_actor_hidden,
            )
        elif args.pure_privileged_critic:
            # 保持与 tutorial_cnn_v2 一致的默认 [256, 256] Critic MLP，配合 LayerNorm 消除初期 VLoss 震荡。
            network_config = NetworkConfig(
                architecture="tutorial_priv_v4",
                recurrent_type=args.recurrent_type,
            )
        else:
            network_config = NetworkConfig(recurrent_type=args.recurrent_type)
        config = TrainConfig(
            env=task_config,
            network=network_config,
            algorithm=algorithm,
            ppo=PPOConfig(
                rollout_steps=args.rollout_steps,
                batch_size=args.batch_size,
                recurrent_sequence_length=args.sequence_length,
            ),
            total_timesteps=args.total_timesteps,
            device=args.network_device or args.device,
            log_interval=args.log_interval,
            checkpoint_interval=args.checkpoint_interval,
            log_dir=str(log_dir),
            checkpoint_dir=str(checkpoint_dir),
        )
        config.validate()
        (log_dir / "config.json").write_text(
            json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (log_dir / "command.txt").write_text(
            shlex.join(sys.argv) + "\n", encoding="utf-8"
        )
        (log_dir / "commit_id.txt").write_text(commit_id + "\n", encoding="utf-8")
        (log_dir / "diff.patch").write_bytes(diff_content)
        print(f"循环单元：{args.recurrent_type}")
        print(f"随机种子：{task_config.seed}（PyTorch 确定性计算已启用）")
        print(f"训练日志：{log_dir}")
        print(f"模型目录：{checkpoint_dir}")
        print(f"基准提交：{commit_id}")
        if args.debug:
            print(f"调试输出：{task_config.debug_output_dir}")
        isaac_config = make_isaac_env_cfg(task_config, sim_device=args.device)
        # 启动器或扩展可能消耗随机数；创建场景前再次固定随机状态。
        seed_torch(task_config.seed)
        env = IsaacLabWrapper(NavigationEnv(isaac_config, task_config))
        (log_dir / "scene_manifest.json").write_text(
            json.dumps(env.scene_manifest, indent=2), encoding="utf-8"
        )
        (log_dir / "config.json").write_text(
            json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        agent = RecurrentPPO(env, config)
        if args.resume:
            agent.load(args.resume)
        previous_sigint_handler = signal.signal(
            signal.SIGINT, _raise_keyboard_interrupt
        )
        try:
            agent.learn()
        except KeyboardInterrupt as error:
            record_failure(log_dir, error)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            interrupted_checkpoint = (
                checkpoint_dir / f"model_interrupted_{agent.timesteps}.pt"
            )
            print(f"\n收到中断，正在保存 checkpoint：{interrupted_checkpoint}")
            try:
                agent.save(interrupted_checkpoint)
                print("中断 checkpoint 已保存，可以使用 --resume 继续训练。")
            except Exception:  # noqa: BLE001
                # 保存或记录失败时保留原始训练异常。
                traceback.print_exc()
            raise
        else:
            agent.save(checkpoint_dir / "model_final.pt")
            # Isaac Sim 的 close() 可能直接结束进程（退出码 0），来不及由
            # run_child 写 completed；训练一结束就先落盘，避免正常跑完的 run
            # 被 supervisor 判成 failed。
            write_status(log_dir, state="completed", last_training_step=agent.timesteps)
        finally:
            signal.signal(signal.SIGINT, previous_sigint_handler)
    except BaseException as error:
        # Isaac Sim 的关闭流程可能结束进程，必须提前保存原始异常。
        record_failure(log_dir, error)
        traceback.print_exc()
        raise
    finally:
        active_error = sys.exc_info()[0] is not None
        if agent is not None:
            try:
                write_status(log_dir, last_training_step=agent.timesteps)
            except Exception:  # noqa: BLE001
                # 保存或记录失败时保留原始训练异常。
                traceback.print_exc()
        cleanup_error = None
        for resource in (env, simulation_app):
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as error:  # noqa: BLE001
                # 关闭阶段的异常不能覆盖训练异常，也不能阻止关闭其他资源。
                traceback.print_exc()
                if not active_error:
                    record_failure(log_dir, error)
                cleanup_error = cleanup_error or error
        if cleanup_error is not None and not active_error:
            raise cleanup_error


if __name__ == "__main__":
    if RUN_DIRECTORY_ENV in os.environ:
        # 帮助路径直接退出，不生成训练状态。
        if not os.environ[RUN_DIRECTORY_ENV]:
            main()
        else:
            sys.exit(run_child(main))
    else:
        sys.exit(supervise(Path(__file__).resolve()))
