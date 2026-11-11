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

12M 步（首次评估）与 30M 步（续训到 30.1M，A–D 场景清单逐字节一致）：

| 组 | 12M 成功率 | 30M 成功率 | 30M 碰撞 | 30M 超时 |
|---|---|---|---|---|
| A `full` | 94.75% | **98.25%** | 28 | 0 |
| B `no_critic` | 96.06% | **98.81%** | 18 | 1 |
| C `no_reward` | 0% | **0%** | 126 | 1474 |
| D `none` | 0% | **0%** | 107 | 1493 |
| E `dfs` | 68.50% | **68.06%** | 10 | 501 |

## 结论

1. **TOA 进度奖励是必需的**：去掉后（C、D）无论 12M 还是 30M 都完全学不会，
   全部超时/碰撞——仅有稀疏到达奖励 + 接触惩罚不足以支撑该任务。
2. **特权 TOA critic 没有带来性能收益**：两个预算下 B（对称 critic）都略高于 A
   （12M：96.06% vs 94.75%；30M：98.81% vs 98.25%），差距 0.6–1.3 个百分点，
   方向一致但幅度落在单种子评估噪声附近。因此不能宣称"非对称结构提升性能"；
   若要保留这条贡献，应改写为信息利用/训练机制设计，并补充多种子实验。
3. **场景难度差异明显且 DFS 提前饱和**：DFS 迷宫 68%（12M 与 30M 基本不变，
   501 次超时），障碍场地 98.25%。
4. 30M 训练全程无崩溃（改用脱离 DSH 的独立 tmux 会话后）。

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

## 10 m/s 复跑（最大速度改为前向 10 m/s、侧向 ±2.5 m/s）

动作上限整体放大 5 倍后重跑五组；C/D 改为"无 TOA 奖励 + 目标方向奖励
（`goal_velocity_weight=5.0`，即 v·cosθ）"，作为 TOA 进度奖励的对照。

| 组 | TOA 奖励 | 目标方向奖励 | Critic 看 TOA | 成功率 | 碰撞 | 超时 |
|---|---|---|---|---|---|---|
| A `full` | 5.0 | 0 | 是 | **98.19%** | 29 | 0 |
| B `no_critic` | 5.0 | 0 | 否 | **96.75%** | 52 | 0 |
| C `no_reward` | 0 | 5.0 | 是 | **74.12%** | 414 | 0 |
| D `none` | 0 | 5.0 | 否 | **53.62%** | 742 | 0 |
| E `dfs` | 5.0 | 0 | 是 | **88.50%** | 3 | 181 |

结论：

1. **TOA 进度奖励显著优于目标方向奖励**：Critic 看 TOA 时 98.19% vs 74.12%，
   对称时 96.75% vs 53.62%；碰撞数 29/52 vs 414/742。目标方向奖励能让策略学起来
   （2 m/s 下完全无 shaping 时是 0%），但策略倾向"直冲目标、贴着障碍飞"，
   碰撞率大幅上升。
2. **特权 TOA critic 仍无稳定收益**：10 m/s 下 A 比 B 高 1.4 个点，2 m/s 下 B 比 A
   高 0.6–1.3 个点，方向不一致，均落在单种子噪声范围内。
3. **10 m/s 对迷宫场景帮助明显**：DFS 从 2 m/s 的 68.06% 提升到 88.50%，
   超时从 501 次降到 181 次——限速过低是迷宫场景的主要瓶颈。
4. 主方法在提速后仍有 98.19%，说明动作上限放大 5 倍不破坏方法本身。
