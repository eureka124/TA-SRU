#!/usr/bin/env bash
# TA-SRU 标准训练入口。
commit_id=$(git rev-parse HEAD)
diff_file="/tmp/diff_${commit_id}.patch"
git diff HEAD > "$diff_file"   # 将 diff 写入临时文件
# 机体外力接口由 ta_sru.envs.wrench 在运行时适配版本，不再用 sed 改写源码。
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab

screen -S train bash -c "  
python scripts/train.py \
  --headless \
  --device cuda:0 \
  --network-device cuda:0 \
  --num-envs 2048 \
  --total-timesteps 70000000 \
  --rollout-steps 256 \
  --batch-size 20480 \
  --algorithm ppo \
  --toa-grid-size 401 \
  --cylinders 60 \
  --log-dir runs \
  --diff_file ${diff_file}
" 
