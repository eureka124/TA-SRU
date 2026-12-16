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

# D455 深度退化（保持 0.25–10m 量程不变）+ 网络对称 Critic（tutorial_cnn_sym_v1，与纯特权 Critic 严格对照）
seed=123
run_name="d455_sym_s${seed}"
echo "[TA-SRU] === 开始 D455 网络对称 Critic 训练：seed=${seed}（run=${run_name}_ppo）==="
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
  --d455-noise \
  --symmetric-critic \
  --algorithm ppo \
  --log-dir runs \
  --run-name "${run_name}"
