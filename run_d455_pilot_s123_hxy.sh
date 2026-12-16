#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir"

# 顺次在本机 HXY 跑完 D455 单种子探路对照：
# 1) d455_priv_v3_s123_ppo：纯特权 Critic（去深度 CNN + 32×32 @ 0.25m = 8m×8m TOA）
# 2) d455_sym_s123_ppo：网络对称 Critic（与 Actor 同构 3 层深度 CNN + [512,512] MLP）
bash "${script_dir}/run_d455_priv_v3_s123_hxy.sh"
bash "${script_dir}/run_d455_sym_s123_jyyan.sh"
