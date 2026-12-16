#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir"

set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
set -u

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
unset TA_SRU_SYMMETRIC_CRITIC || true

# D 组消融：去掉 TOA 进度奖励（goal_velocity_weight=5.0）且使用网络对称 Critic（tutorial_cnn_sym_v1）。
seeds=(123 124 125 126 127)
batch_exit=0

for seed in "${seeds[@]}"; do
  run_name="abl_v2_none_s${seed}"
  echo "[TA-SRU] === 开始 D 组（去 TOA 奖励 + 网络对称 Critic）训练：seed=${seed}（run=${run_name}_ppo）==="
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
    --seed "${seed}" \
    --scene-type obstacles \
    --arena-size 50 \
    --cylinder-count 100 \
    --cylinder-radius 0.5 \
    --u-shape-count 5 \
    --u-shape-arm-length 3.0 \
    --u-shape-arm-thickness 0.3 \
    --u-shape-opening 4.8 \
    --obstacle-min-separation 1.2 \
    --toa-progress-weight 0.0 \
    --goal-velocity-weight 5.0 \
    --algorithm ppo \
    --symmetric-critic \
    --log-dir runs \
    --run-name "${run_name}" || training_exit=$?
  echo "[TA-SRU] === 结束 D 组 seed=${seed}，退出码：${training_exit} ==="
  if [[ ${training_exit} -ne 0 ]]; then
    batch_exit=1
  fi
done

echo "[TA-SRU] D 组 5 种子批次结束，总退出码：${batch_exit}"
exit "${batch_exit}"
