#!/usr/bin/env bash
# TA-SRU 标准评估入口：批量评估 2026-10-18 下午至 2026-10-19 凌晨的四次 DFS 训练。

set -u

# 固定从脚本目录执行，保证 checkpoint 相对路径与 evaluation/ 输出位置一致。
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir"

# Conda 初始化脚本会读取未定义变量，激活期间暂时关闭未绑定变量检查。
set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
set -u

# 保留 64 环境、每张地图 100 回合，将本次评估的单回合仿真时限延长为 320 秒。
device=cuda:0
num_envs=64
episodes_per_map=100
episode_seconds=320

# 四次训练均采用 tutorial_cnn_v1 架构和 DFS 场景，统一评估按训练回报选出的最佳模型。
checkpoints=(
  "runs/20261027-095531_ppo/checkpoints/model_best.pt"
  "runs/20261027-074525_lstm/checkpoints/model_best.pt"
  "runs/20261026-231358_sru-lstm/checkpoints/model_best.pt"
  "runs/20261026-144058_sru-lstm-gate/checkpoints/model_best.pt"
)
# checkpoints=(
#   "runs/sru-lstm-gate_20261016-171640/checkpoints/model_best.pt"
#   "runs/sru-lstm_20261016-214407/checkpoints/model_best.pt"
#   "runs/lstm_20261017-061012/checkpoints/model_best.pt"
#   "runs/ppo_20261017-143552/checkpoints/model_best.pt"
# )
# 串行评估：显存和磁盘 I/O 只留给当前这一次；单条失败记录后继续，不影响整批。
failed=()
for checkpoint in "${checkpoints[@]}"; do
  echo
  echo "[TA-SRU] === 开始评估：$checkpoint ==="
  started=$SECONDS
  python -u scripts/play.py "$checkpoint" \
    --headless \
    --device "$device" \
    --network-device "$device" \
    --num-envs "$num_envs" \
    --episodes-per-map "$episodes_per_map" \
    --episode-seconds "$episode_seconds" \
    --debug
  exit_code=$?
  elapsed=$((SECONDS - started))
  if [[ $exit_code -eq 0 ]]; then
    echo "[TA-SRU] 完成：$checkpoint（用时 ${elapsed} 秒）"
  else
    echo "[TA-SRU] 失败：$checkpoint（退出码 $exit_code，用时 ${elapsed} 秒）" >&2
    failed+=("$checkpoint")
  fi
done

# 汇总涉及到的运行目录（去重），交给下方脚本打印各自 checkpoint 的最新评估结果。
declare -A seen_runs=()
run_dirs=()
for checkpoint in "${checkpoints[@]}"; do
  run_dir=$(dirname -- "$(dirname -- "$checkpoint")")
  if [[ -z ${seen_runs[$run_dir]:-} ]]; then
    seen_runs[$run_dir]=1
    run_dirs+=("$run_dir")
  fi
done

echo
echo "[TA-SRU] === 汇总（每个 checkpoint 最新一次评估）==="
python -u - "${run_dirs[@]}" <<'PY'
"""打印各 run 下每个 checkpoint 最新一次评估的关键指标。"""

import json
import sys
import unicodedata
from pathlib import Path


def display_width(text: str) -> int:
    """按终端显示宽度计数，中日韩字符占两列。"""

    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def pad(text: str, width: int) -> str:
    return text + " " * max(0, width - display_width(text))


def percentage(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


rows = []
for run_dir in (Path(item) for item in sys.argv[1:]):
    # 同一 checkpoint 可能评估多次，目录名按时间戳递增，保留最后一个即为最新。
    latest = {}
    for summary_path in sorted(run_dir.glob("evaluation/eval_*/summary.json")):
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        latest[report["checkpoint"]] = (summary_path.parent.name, report)
    for checkpoint, (stamp, report) in sorted(latest.items()):
        overall = report["overall"]
        rows.append(
            (
                f"{run_dir.name}/{Path(checkpoint).name}",
                stamp,
                "是" if report["complete"] else "否",
                str(overall["episodes"]),
                percentage(overall["success_rate"]),
                percentage(overall["collision_rate"]),
                percentage(overall["timeout_rate"]),
            )
        )

if not rows:
    print("没有找到 evaluation/eval_*/summary.json。")
    raise SystemExit(0)

header = ("记录", "评估时间戳", "完成", "回合", "成功", "碰撞", "超时")
widths = [
    max(display_width(row[index]) for row in (header, *rows))
    for index in range(len(header))
]
for row in (header, *rows):
    print("  ".join(pad(cell, widths[index]) for index, cell in enumerate(row)).rstrip())
PY

# 任一条失败时以非零退出，便于外部脚本判断批次结果。
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "[TA-SRU] 批次结束，失败 ${#failed[@]} 条：${failed[*]}" >&2
  exit 1
fi
echo "[TA-SRU] 批次结束，全部评估成功。"
exit 0
