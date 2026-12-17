#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir"

set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
set -u

export PYTHONUNBUFFERED=1

# 1) 上一轮无噪 A_s123 在 D455 噪声下的零样本迁移评估
# 2) D455 训练的纯特权 Critic (d455_priv_v3_s123_ppo) 与对称 Critic (d455_sym_s123_ppo) 同分布评估
jobs=(
  "20261211-002747_ppo|d455_zeroshot_|--set-d455-noise"
  "d455_priv_v3_s123_ppo||"
  "d455_sym_s123_ppo||"
)

configs=(
  "eval_base_100_5|base|0|0"
  "gen_sparse_50_0|gen|50|0"
  "gen_cylinders_150_5|gen|150|5"
  "gen_ushapes_100_10|gen|100|10"
  "gen_extreme_150_10|gen|150|10"
)

failed=0
for job in "${jobs[@]}"; do
  IFS='|' read -r run prefix noise_flag <<< "${job}"
  ckpt="runs/${run}/checkpoints/model_best.pt"
  if [[ ! -f "${ckpt}" ]]; then
    echo "[ERROR] 缺少 checkpoint: ${ckpt}" >&2
    failed=1
    continue
  fi
  for spec in "${configs[@]}"; do
    IFS='|' read -r out_name mode cyl u <<< "${spec}"
    out_dir="runs/${run}/evaluation/${prefix}${out_name}"
    if [[ -f "${out_dir}/summary.json" ]] && python -c "import json; assert json.load(open('${out_dir}/summary.json')).get('complete') is True" 2>/dev/null; then
      echo "[SKIP] ${run} / ${prefix}${out_name} 已完成"
      continue
    fi
    rm -rf "${out_dir}"
    echo "[EVAL] $(date +%H:%M:%S) ${run} / ${prefix}${out_name}"
    extra_args=()
    if [[ -n "${noise_flag}" ]]; then
      extra_args+=("${noise_flag}")
    fi
    if [[ "${mode}" == "gen" ]]; then
      extra_args+=(--set-cylinder-count "${cyl}" --set-u-shape-count "${u}" --allow-scene-mismatch)
    fi
    python -u scripts/play.py "${ckpt}" \
      --headless \
      --device cuda:0 \
      --network-device cuda:0 \
      --num-envs 64 \
      --episodes-per-map 100 \
      --no-debug \
      --output-dir "${out_dir}" \
      "${extra_args[@]}" || {
        echo "[FAIL] ${run} / ${prefix}${out_name}" >&2
        failed=1
      }
  done
done

echo "[DONE] D455 s123 对比评估结束，failed=${failed}"
exit "${failed}"
