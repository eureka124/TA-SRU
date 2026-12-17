#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir"

# 顺次在本机 HXY（RTX 5080）补齐 D455 两组实验其余 4 个种子（s124–s127）：
# 1) D455 Priv-v4 s124–s127（约 12.3h）
# 2) D455 Sym-v1  s124–s127（约 15.3h）
# 同机同卡训练，确保 5 种子壁钟时间与 FPS 严格可比；每个种子自带已完成跳过逻辑。
bash "${script_dir}/run_d455_priv_v4_seeds_hxy.sh"
bash "${script_dir}/run_d455_sym_seeds_hxy.sh"
