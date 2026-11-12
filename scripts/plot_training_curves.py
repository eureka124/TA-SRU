"""从 TensorBoard 事件文件画训练曲线对比图（不需要启动 TensorBoard）。

用法：python scripts/plot_training_curves.py --runs abl10_full abl10_no_critic ...
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PANELS = (
    ("Metrics/Success_Rate", "success rate"),
    ("Metrics/Collision_Rate", "collision rate"),
    ("rollout/ep_rew_mean", "episode reward (mean)"),
    ("rollout/ep_len_mean", "episode length (steps)"),
)


def load(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / "events.out.tfevents.*")))
    if not files:
        raise SystemExit(f"{run_dir} 没有事件文件")
    acc = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for tag, _ in PANELS:
        if tag in acc.Tags()["scalars"]:
            events = acc.Scalars(tag)
            data[tag] = (np.array([e.step for e in events]), np.array([e.value for e in events]))
    return data


def smooth(values: np.ndarray, window: int = 15) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=[
        "abl10_full", "abl10_no_critic", "abl10_no_reward", "abl10_none", "abl10_dfs",
    ])
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures/training_curves.png"))
    args = parser.parse_args()
    args.output = args.output if args.output.is_absolute() else Path.cwd() / args.output

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for name in args.runs:
        data = load(args.root / name)
        for ax, (tag, label) in zip(axes.ravel(), PANELS):
            if tag not in data:
                continue
            steps, values = data[tag]
            y = smooth(values)
            ax.plot(steps[len(steps) - len(y):], y, lw=1.2, label=name)
    for ax, (tag, label) in zip(axes.ravel(), PANELS):
        ax.set_title(label)
        ax.set_xlabel("steps")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Training curves (10 m/s ablation, seed 123)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140)
    print("saved", args.output)


if __name__ == "__main__":
    main()
