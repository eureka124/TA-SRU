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

# D455 深度退化（保持 0.25–10m 量程不变）+ 稳定版纯特权 Critic（tutorial_priv_v4：
# 去深度 CNN + ToaSpatialEncoder 输出 LayerNorm + [256, 256] Critic MLP + 32x32 @ 0.25m = 8m×8m TOA）
seed=123
run_name="d455_priv_v4_s${seed}"
echo "[TA-SRU] === 开始 D455 纯特权 Critic v4 训练：seed=${seed}（run=${run_name}_ppo）==="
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
  --pure-privileged-critic \
  --toa-crop-size 32 \
  --toa-crop-spacing 0.25 \
  --algorithm ppo \
  --log-dir runs \
  --run-name "${run_name}"
