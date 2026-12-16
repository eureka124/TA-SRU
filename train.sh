#!/usr/bin/env bash
set -euo pipefail

# 从脚本目录启动，避免调用位置改变训练输出目录。
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
script_path="$script_dir/$(basename -- "${BASH_SOURCE[0]}")"
cd -- "$script_dir"

if [[ ${1:-} != --run-batch ]]; then
  command -v tmux >/dev/null || { echo "[TA-SRU] 未安装 tmux" >&2; exit 1; }
  session_name="train-$(date +%Y%m%d-%H%M%S)-$$"
  printf -v batch_command 'exec bash %q --run-batch' "$script_path"

  # 先设置退出后保留窗格，再启动批次，确保启动失败也能查看输出。
  tmux new-session -d -s "$session_name" -c "$script_dir"
  tmux set-option -w -t "$session_name:0" remain-on-exit on
  tmux respawn-pane -k -t "$session_name:0.0" "$batch_command"

  echo "[TA-SRU] 已在后台启动：$session_name"
  echo "[TA-SRU] 查看训练：tmux attach -t $session_name"
  echo "[TA-SRU] 分离会话：按 Ctrl+B，再按 D"
  echo "[TA-SRU] 训练结束后窗格保留，可查看最后输出和退出状态。"
  exit 0
fi

# 训练程序自动记录实际运行源码的提交号和差异。
# 机体外力接口由 ta_sru.envs.wrench 在运行时适配版本，不再用 sed 改写源码。

# Conda 和 Isaac Sim 激活脚本会读取未定义变量，初始化期间暂时关闭未绑定变量检查。
set +u
# Conda 初始化文件由本机环境提供，不展开检查其内部代码。
# shellcheck source=/dev/null
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
set -u
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

# 场景参数：训练随机障碍场地（30×30 m，60 个半径 0.3 m 的圆柱 + 5 个 U 形障碍）。
# 下面的取值与 src/ta_sru/config.py 的默认值一致，写在脚本里是为了把场景固定在
# 训练记录里；只留 --scene-type obstacles 也可以。
# 切回 DFS 迷宫：改成 scene_args=(--scene-type dfs) 并按需补 --maze-size/--maze-cell-size。
scene_args=(
  --scene-type obstacles
  --arena-size 50
  --cylinder-count 100
  --cylinder-radius 0.5
  --u-shape-count 5
  --u-shape-arm-length 3.0
  --u-shape-arm-thickness 0.3
  --u-shape-opening 4.8
  --obstacle-min-separation 1.2
)
# scene_args=(
#   --scene-type dfs
#   --maze-size 15
#   --maze-cell-size 4.0
#   --maze-wall-removal-probability 0.25
# )
if ((${#scene_args[@]} == 0)); then
  echo "[TA-SRU] scene_args 为空，检查场景参数是否漏写或数组名不一致" >&2
  exit 1
fi

# 新场景首次启动会为 64 张地图 × 8 个目标计算 TOA 并写入 .cache/dfs_toa，
# 之后同一场景参数的训练直接命中缓存；换场地尺寸或障碍物参数会重新计算。

# 按顺序训练四种模型；失败时继续，任一次失败则整个批次返回非零。
batch_exit=0
for model in ppo; do
# for model in sru-lstm-gate sru-lstm lstm ppo; do
  if [[ $model == ppo ]]; then
    model_args=(--algorithm ppo)
  else
    model_args=(--recurrent-type "$model")
  fi
  echo "[TA-SRU] 开始训练：$model"
  training_exit=0
  python -u scripts/train.py \
    --headless \
    --device cuda:0 \
    --network-device cuda:0 \
    --num-envs 1024 \
    --total-timesteps 30000000 \
    --rollout-steps 256 \
    --batch-size 4096 \
    --sequence-length 16 \
    --controller-type lee \
    "${scene_args[@]}" \
    "${model_args[@]}" \
    --log-dir runs || training_exit=$?
  echo "[TA-SRU] $model 退出码：$training_exit"
  if [[ $training_exit -ne 0 ]]; then
    batch_exit=1
  fi
done

echo "[TA-SRU] 批次结束，退出码：$batch_exit"
exit "$batch_exit"
