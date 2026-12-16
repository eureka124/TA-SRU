#!/usr/bin/env bash
set -euo pipefail

# 承接 20261021-085530_sru-lstm 的中断训练：
# 先恢复 sru-lstm 到 70M 步，再按 train.sh 原顺序训练其余模型。
# 环境/场景参数与中断前的命令保持一致。

# 从脚本目录启动，避免调用位置改变训练输出目录。
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
script_path="$script_dir/$(basename -- "${BASH_SOURCE[0]}")"
cd -- "$script_dir"

if [[ ${1:-} != --run-batch ]]; then
  command -v tmux >/dev/null || { echo "[TA-SRU] 未安装 tmux" >&2; exit 1; }
  session_name="resume-$(date +%Y%m%d-%H%M%S)-$$"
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

# 被中断的运行及其最后一份周期 checkpoint。
resume_checkpoint="runs/20261021-085530_sru-lstm/checkpoints/model_55050240.pt"
resume_run_name="20261021-085530-resume"

# 场景参数与 train.sh 保持一致（也与 checkpoint 内保存的参数一致）。
scene_args=(
  --scene-type dfs
  --maze-size 15
  --maze-cell-size 2.0
  --maze-wall-removal-probability 0.1
)

batch_exit=0
echo "[TA-SRU] 开始恢复训练：sru-lstm（从 $(basename "$resume_checkpoint")）"
training_exit=0
python -u scripts/train.py \
  --resume "$resume_checkpoint" \
  --run-name "$resume_run_name" \
  --headless \
  --device cuda:0 \
  --network-device cuda:0 \
  --num-envs 1024 \
  --total-timesteps 70000000 \
  --rollout-steps 256 \
  --batch-size 4096 \
  --sequence-length 16 \
  "${scene_args[@]}" \
  --log-dir runs || training_exit=$?
echo "[TA-SRU] sru-lstm（恢复）退出码：$training_exit"
if [[ $training_exit -ne 0 ]]; then
  batch_exit=1
fi

# 按 train.sh 原顺序继续其余模型；失败时继续，任一次失败则整个批次返回非零。
for model in lstm sru-lstm-gate ppo; do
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
    --total-timesteps 70000000 \
    --rollout-steps 256 \
    --batch-size 4096 \
    --sequence-length 16 \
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
