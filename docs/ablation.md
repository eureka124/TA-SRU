# 消融实验：非对称 TOA critic 与 TOA 进度奖励

对应论文三条贡献中的 (i) 非对称 TOA 特权 critic 与 (ii) TOA 进度奖励与 critic 输入的
组合设计。所有实验固定随机种子 123，A–D 使用完全相同的障碍场地地图池与评估地图池
（`scene_manifest.json` 逐字节相同），仅切换奖励项与 critic 输入。

## 设计

| 组 | 场景 | TOA 进度奖励 | Critic 看 TOA | 步数 | 种子 |
|---|---|---|---|---|---|
| A `full` | 障碍 50 m | 5.0 | 是 | 12M | 123 |
| B `no_critic` | 障碍 50 m | 5.0 | 否（对称） | 12M | 123 |
| C `no_reward` | 障碍 50 m | 0 | 是 | 12M | 123 |
| D `none` | 障碍 50 m | 0 | 否 | 12M | 123 |
| E `dfs` | DFS 迷宫 15×15 | 5.0 | 是 | 12M | 123 |

统一：1024 env、PPO、rollout 256 / batch 4096 / seq 16、Lee 控制器；
评估：16 张 held-out 地图 × 100 回合（64 env 并行）。

## 结果

| 组 | Isaac 成功 | 碰撞 | 超时 |
|---|---|---|---|
| A `full` | **1516/1600 = 94.75%** | 84 | 0 |
| B `no_critic` | **1537/1600 = 96.06%** | 63 | 0 |
| C `no_reward` | 0/1600 = 0% | 99 | 1501 |
| D `none` | 0/1600 = 0% | 146 | 1454 |
| E `dfs` | 1096/1600 = 68.50% | 12 | 492 |

## 结论

1. **TOA 进度奖励是必需的**：去掉后（C、D）策略在 12M 步内完全学不会，全部超时或
   碰撞——仅有稀疏到达奖励 + 接触惩罚不足以支撑该任务。
2. **本预算下 TOA 特权 critic 没有带来收益**：B（对称 critic）96.06% 略高于 A 的
   94.75%，差 1.3 个百分点，在当前单种子、1600 回合下不构成显著优势。需要多种子
   或更长训练才能判断 critic 输入的收益；不能据此宣称"非对称结构更好"。
3. **场景难度差异明显**：DFS 迷宫 68.5%，障碍场地 94.75%（同为 12M 步、held-out 图）。

## 局限

- 单种子；critic 组间差异小于典型评估噪声（约 ±1%）；
- 12M 步为压缩预算，此前 30M 步训练可达 98.9%，更长预算下 A/B 差距可能变化。

## 复现

```bash
# 训练（示例：A 组）
TA_SRU_LOGGED_RUN_DIRECTORY=runs/abl_full TA_SRU_SYMMETRIC_CRITIC=0 \
  python scripts/train.py --headless --seed 123 --num-envs 1024 \
  --total-timesteps 12000000 --rollout-steps 256 --batch-size 4096 \
  --sequence-length 16 --algorithm ppo --controller-type lee \
  --scene-type obstacles --arena-size 50 --cylinder-count 100 --cylinder-radius 0.5 \
  --u-shape-count 5 --u-shape-arm-length 3.0 --u-shape-arm-thickness 0.3 \
  --u-shape-opening 4.8 --obstacle-min-separation 1.2 --toa-progress-weight 5.0
# 评估
python scripts/play.py runs/abl_full/checkpoints/model_best.pt --num-envs 64 \
  --episodes-per-map 100 --headless
```

原始日志：`runs/abl_*/train.log`、`runs/abl_*/eval.log`、`runs/abl_*/evaluation/`。
