#!/usr/bin/env python3
"""在 Isaac Sim 中运行已训练的策略。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

import numpy as np
import torch
import warp  # noqa: F401
from isaaclab.app import AppLauncher


def _range_pair(text: str) -> tuple[float, float]:
    """解析逗号分隔的 (min, max) 区间，例如 ``2.4,6.0``。"""
    parts = [float(item) for item in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("需要 min,max 两个逗号分隔的数值")
    return (parts[0], parts[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估 Hummingbird 导航策略")
    parser.add_argument("checkpoint")
    parser.add_argument("--num-envs", type=int, default=6)
    parser.add_argument(
        "--steps", type=int, default=None, help="可选的提前停止步数上限"
    )
    parser.add_argument("--episodes-per-map", type=int, default=100)
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=None,
        help="单回合仿真时限（秒）；不指定时沿用 checkpoint 的训练配置",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--network-device", default=None)
    parser.add_argument("--set-cylinder-count", type=int, default=None,
                        help="评估时覆盖圆柱数量（环境泛化测试，不重新训练）")
    parser.add_argument("--set-u-shape-count", type=int, default=None,
                        help="评估时覆盖 U 形障碍数量（环境泛化测试）")
    parser.add_argument("--set-u-shape-opening-range", type=_range_pair, default=None,
                        help="评估时启用 U 形开口宽度随机化区间 min,max（米，如 2.4,6.0）")
    parser.add_argument("--set-u-shape-arm-length-range", type=_range_pair, default=None,
                        help="评估时启用 U 形臂长随机化区间 min,max（米，如 1.5,4.5）")
    parser.add_argument("--set-u-shape-arm-thickness-range", type=_range_pair, default=None,
                        help="评估时启用 U 形臂厚随机化区间 min,max（米，如 0.2,0.5）")
    parser.add_argument("--set-d455-noise", action="store_true",
                        help="评估时强制启用 RealSense D455 深度退化预设（零样本鲁棒性测试）")
    parser.add_argument("--set-no-depth-noise", action="store_true",
                        help="评估时强制关闭深度退化（干净深度对照测试）")
    parser.add_argument("--allow-scene-mismatch", action="store_true",
                        help="允许评估地图与 checkpoint 场景清单不一致（环境泛化测试）")
    parser.add_argument(
        "--debug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="显示导航标记并保存 TOA 图、原始深度视频和 HTML 回放（默认开启，--no-debug 关闭）",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs <= 0:
        parser.error("--num-envs 必须为正数")
    if args.episodes_per_map <= 0 or (args.steps is not None and args.steps <= 0):
        parser.error("回合数量和步数上限必须为正数")
    if args.episode_seconds is not None and (
        not isfinite(args.episode_seconds) or args.episode_seconds <= 0
    ):
        parser.error("--episode-seconds 必须为有限正数")
    return args


def _print_error(stage: str, error: BaseException) -> None:
    """立即输出异常阶段、异常类型和完整调用栈。"""

    print(
        f"\n[错误] 评估失败（阶段：{stage}）：{type(error).__name__}: {error}",
        file=sys.stderr,
        flush=True,
    )
    traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
    sys.stderr.flush()


def main() -> int:
    args = parse_args()
    stage = "启动 Isaac Sim"
    simulation_app = None
    env = None
    debug_recorder = None
    stats = None
    results_dir = None
    episode_file = None
    report_metadata = {}
    exit_code = 0
    try:
        simulation_app = AppLauncher(args).app

        stage = "导入项目模块"
        from ta_sru.config import EnvConfig
        from ta_sru.envs import IsaacLabWrapper, NavigationEnv, make_isaac_env_cfg
        from ta_sru.envs.depth import D455_DEPTH_NOISE_PRESET
        from ta_sru.evaluation import (
            EvaluationStats,
            configure_evaluation,
            format_evaluation_table,
            load_evaluation_policy,
            require_scene_checkpoint,
        )

        stage = "读取 checkpoint"
        checkpoint_path = Path(args.checkpoint).resolve()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        require_scene_checkpoint(checkpoint)
        values = checkpoint["config"]
        env_values = configure_evaluation(values["env"])
        # 显式覆盖本次评估时限，避免 checkpoint 中的旧值覆盖用户指定值。
        if args.episode_seconds is not None:
            env_values["episode_seconds"] = args.episode_seconds
        if args.set_cylinder_count is not None:
            env_values["cylinder_count"] = args.set_cylinder_count
        if args.set_u_shape_count is not None:
            env_values["u_shape_count"] = args.set_u_shape_count
        if args.set_u_shape_opening_range is not None:
            env_values["u_shape_opening_range"] = args.set_u_shape_opening_range
        if args.set_u_shape_arm_length_range is not None:
            env_values["u_shape_arm_length_range"] = args.set_u_shape_arm_length_range
        if args.set_u_shape_arm_thickness_range is not None:
            env_values["u_shape_arm_thickness_range"] = (
                args.set_u_shape_arm_thickness_range
            )
        if args.set_d455_noise and args.set_no_depth_noise:
            raise ValueError("--set-d455-noise 与 --set-no-depth-noise 不能同时指定")
        if args.set_d455_noise:
            env_values.update(D455_DEPTH_NOISE_PRESET)
        elif args.set_no_depth_noise:
            env_values.update(
                depth_noise_std_base=0.0,
                depth_noise_std_quad=0.0,
                depth_edge_dropout_prob=0.0,
                depth_patch_dropout_prob=0.0,
                depth_left_blind_cols=0,
            )
        env_values["num_envs"] = args.num_envs
        env_values["evaluation_episodes_per_map"] = args.episodes_per_map
        run_dir = (
            checkpoint_path.parent.parent
            if checkpoint_path.parent.name == "checkpoints"
            else checkpoint_path.parent
        )
        # 不继承 checkpoint 中的调试状态；默认开启录制，传入 --no-debug 关闭。
        env_values["debug"] = args.debug
        env_values["debug_output_dir"] = str(run_dir / "debug") if args.debug else None
        task_config = EnvConfig(**env_values)
        task_config.validate()
        results_dir = args.output_dir or (
            run_dir
            / "evaluation"
            / datetime.now(timezone.utc).astimezone().strftime("eval_%Y%m%d_%H%M%S_%f")
        )
        results_dir.mkdir(parents=True, exist_ok=False)
        stats = EvaluationStats(
            args.episodes_per_map,
            [item["name"] for item in checkpoint["scene_manifest"]["pools"]["eval"]],
        )
        report_metadata = {
            "checkpoint": str(checkpoint_path),
            "num_envs": args.num_envs,
            "episode_seconds": task_config.episode_seconds,
            "policy_dt": task_config.policy_dt,
            "collision_force_threshold": task_config.collision_force_threshold,
            "scene_manifest": checkpoint["scene_manifest"],
            "seed": task_config.seed,
            "toa_normalization_max": task_config.toa_normalization_max,
        }
        episode_file = (results_dir / "episodes.csv").open(
            "w", encoding="utf-8", newline=""
        )
        episode_writer = csv.DictWriter(
            episode_file,
            fieldnames=(
                "maze",
                "map_hash",
                "goal_id",
                "start_xy",
                "episode_start_toa",
                "env_id",
                "episode",
                "outcome",
                "steps",
                "path_length",
                "return",
            ),
        )
        episode_writer.writeheader()
        print(f"评估结果：{results_dir}；每张地图 {stats.target} 回合", flush=True)
        print(f"循环单元：{values['network']['recurrent_type']}")
        print(
            f"单回合仿真时限：{task_config.episode_seconds:g} 秒；"
            f"策略步长：{task_config.policy_dt:g} 秒",
            flush=True,
        )
        if args.debug:
            print(f"调试输出：{task_config.debug_output_dir}")

        stage = "创建仿真环境"
        isaac_config = make_isaac_env_cfg(task_config, sim_device=args.device)
        env = IsaacLabWrapper(NavigationEnv(isaac_config, task_config))
        if not args.allow_scene_mismatch and env.scene_manifest != checkpoint["scene_manifest"]:
            raise ValueError("评估地图/目标池与 checkpoint 记录不一致")

        stage = "创建策略并加载 checkpoint"
        policy = load_evaluation_policy(checkpoint, args.network_device or args.device)
        # 同步 checkpoint 的累计训练步数；奖励不再依赖训练进度。
        env.set_training_progress(int(checkpoint.get("timesteps", 0)))
        del checkpoint
        observation, _ = env.reset()
        if args.debug:
            from ta_sru.debug.playback import PlayDebugRecorder

            debug_recorder = PlayDebugRecorder(
                task_config.debug_output_dir,
                task_config.policy_dt,
                max_episodes_per_map=min(4, args.episodes_per_map),
                episodes_per_map=args.episodes_per_map,
            )
            env.env.play_debug_recorder = debug_recorder
            print(
                f"[DEBUG] 回放索引：{debug_recorder.output_dir / 'index.html'}",
                flush=True,
            )
            print(
                f"[DEBUG] 每张地图按开始顺序录制第 {debug_recorder.selection_range[0]}–{debug_recorder.selection_range[1]} 个回合",
                flush=True,
            )
        state = policy.initial_state(env.num_envs)
        episode_starts = np.ones(env.num_envs, dtype=bool)
        episode_lengths = np.zeros(env.num_envs, dtype=np.int64)
        episode_returns = np.zeros(env.num_envs, dtype=np.float64)
        step = 0

        stage = "执行策略推理"
        # 统计满额后，允许已选中的回放完成；额外回合不再计入统计。
        while (
            not stats.complete
            or (debug_recorder is not None and debug_recorder.episodes)
        ) and (args.steps is None or step < args.steps):
            if not simulation_app.is_running():
                break
            tensor_observation = {
                key: torch.as_tensor(value, dtype=torch.float32, device=policy.device)
                for key, value in observation.items()
                if key in ("camera", "robot_state")
            }
            with torch.inference_mode():
                action, state = policy.act_actor(
                    tensor_observation,
                    state,
                    torch.as_tensor(episode_starts, device=policy.device),
                )
            if debug_recorder is not None:
                debug_recorder.begin_step(env.env, action)
            observation, reward, terminated, truncated, infos = env.step(action)
            step += 1
            episode_lengths += 1
            episode_returns += reward
            episode_starts = terminated | truncated
            for env_id in np.flatnonzero(episode_starts):
                info = infos[env_id]
                maze = env.env.map_names[info["map_id"]]
                outcome = (
                    stats.record(maze, info, info.get("path_length"))
                    if info["evaluation_active"]
                    else None
                )
                if outcome is not None:
                    episode_writer.writerow(
                        {
                            "maze": maze,
                            "map_hash": env.env.map_definitions[
                                info["map_id"]
                            ].content_hash,
                            "goal_id": info["goal_id"],
                            "start_xy": json.dumps(info["start_xy"]),
                            "episode_start_toa": info["episode_start_toa"],
                            "env_id": int(env_id),
                            "episode": info["episode_id"],
                            "outcome": outcome,
                            "steps": int(episode_lengths[env_id]),
                            "path_length": float(info.get("path_length", float("nan"))),
                            "return": float(episode_returns[env_id]),
                        }
                    )
                episode_lengths[env_id] = 0
                episode_returns[env_id] = 0
            if np.any(episode_starts):
                episode_file.flush()
                report = {**report_metadata, **stats.summary()}
                temporary = results_dir / "summary.json.tmp"
                temporary.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                temporary.replace(results_dir / "summary.json")
            if step % 100 == 0:
                print(
                    "评估进度："
                    + "，".join(
                        f"{maze}={sum(counts.values())}/{stats.target}"
                        for maze, counts in stats.counts.items()
                    ),
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n评估已中断，保存已完成回合的统计。", flush=True)
        exit_code = 130
    # 评估入口必须截获所有常规异常，确保 Isaac Sim 关闭前输出完整调用栈。
    except Exception as error:  # noqa: BLE001
        _print_error(stage, error)
        exit_code = 1
    finally:
        if episode_file is not None:
            try:
                episode_file.close()
            except Exception as error:  # noqa: BLE001
                _print_error("关闭评估明细文件", error)
                exit_code = 1
        if stats is not None and results_dir is not None:
            try:
                report = {**report_metadata, **stats.summary()}
                (results_dir / "summary.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(
                    f"\n评估{'完成' if stats.complete else '提前结束'}"
                    f"（每张地图目标：{stats.target} 回合）\n"
                    f"{format_evaluation_table(report)}\n"
                    f"评估结果：{results_dir}",
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                _print_error("保存评估统计", error)
                exit_code = 1
        if debug_recorder is not None:
            try:
                debug_recorder.close()
            except Exception as error:  # noqa: BLE001
                _print_error("保存调试回放", error)
                exit_code = 1
        if env is not None:
            try:
                env.close()
            # 清理失败也需要明确输出，避免被 Isaac Sim 的关闭日志掩盖。
            except Exception as error:  # noqa: BLE001
                _print_error("关闭仿真环境", error)
                exit_code = 1
        if simulation_app is not None:
            try:
                simulation_app.close()
            # 清理失败也需要明确输出，避免被 Isaac Sim 的关闭日志掩盖。
            except Exception as error:  # noqa: BLE001
                _print_error("关闭 Isaac Sim", error)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
