# 障碍物场景生成方式

本文总结 `scene_type="obstacles"` 的当前实现：随机边界场地内的 U 形障碍、圆柱、间距约束，以及起点/目标和 TOA 地图的生成方式。

对应代码：

- `src/ta_sru/envs/obstacles.py`：U 形/圆柱摆放、边界图元
- `src/ta_sru/envs/maze.py`：地图定义、地图池、生成器/场景版本
- `src/ta_sru/envs/toa.py`：TOA 距离场、起点/目标、清单与缓存
- `src/ta_sru/config.py`：参数默认值与校验
- `src/ta_sru/envs/primitives.py`：长方体/圆盘图元与水平截面距离

当前场景版本：`obstacle-field-opposite-sides-point-toa-v5`；生成器版本：`obstacle-field-bridson-random-yaw-arm-tilt-u-v5`。

## 1. 场景组成

障碍场地是一个四面由围墙围出的方形空地，内部随机摆放：

- `u_shape_count` 个 U 形障碍（默认 10 个）；
- `cylinder_count` 个竖直圆柱（默认 60 个，半径 0.3 m）。

默认场地参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `arena_size` | 30 m | 场地边长 |
| `maze_size` | 15 | 包含外墙的网格数，必须为奇数 |
| `cell_size` | 2 m | `arena_size / maze_size`，同时决定围墙厚度 |
| `arena_height` | 4 m | 墙体/障碍物高度 |
| `seed` | 123 | 地图、目标、回合采样的共同种子 |

所有障碍物高度等于 `arena_height`，高于无人机的飞行高度（默认 2 m），因此不能从上方越过。

## 2. 边界与网格

障碍场地的占据栅格只有最外一圈是围墙：

- `cell_size = arena_size / maze_size`；
- `arena_half_extent = maze_size * cell_size / 2`；
- 边界占据：`occupied[[0, -1], :] = True`，`occupied[:, [0, -1]] = True`。

围墙同时用四个长方体表示（`_boundary_solids`），与占据栅格的并集一致：

- 上下墙：中心在 `y = ±(half_extent - cell_size/2)`，尺寸为 `(2 * half_extent, cell_size)`；
- 左右墙：中心在 `x = ±(half_extent - cell_size/2)`，尺寸为 `(cell_size, 2 * half_extent - 2 * cell_size)`；
- 所有墙的内表面到场地中心的距离为：

```text
inner = arena_half_extent - cell_size
```

`inner` 是障碍物摆放、圆柱中心限制和起点/目标带使用的主要边界。默认 30 m 场地为 13 m；50 m 场地（`maze_size=15`）为 21.667 m。

## 3. 随机流与生成流程

### 3.1 地图级随机流

`generate_obstacle_field(config, seed, name)`：

1. 用独立随机流采样地图开口方向：

```python
direction_rng = np.random.default_rng(np.random.SeedSequence([seed, 5210]))
opening_yaw = float(direction_rng.uniform(-math.pi, math.pi))
```

`opening_yaw` 决定起点/目标所在的地图侧，也是所有 U 形朝向的基准；它和摆放重试解耦，同一地图换布局重试不会改变开口方向。

2. 最多尝试 `MAP_ATTEMPTS = 32` 次布局：

```python
rng = np.random.default_rng(
    np.random.SeedSequence([seed, PLACEMENT_SALT, attempt])
)
obstacles = _place_obstacles(config, rng, opening_yaw)
```

`PLACEMENT_SALT = 5209`。只要 `_place_obstacles` 返回非 `None`，就构造并返回 `MazeDefinition`；32 次全部失败则抛出 `ValueError`，错误信息包含场地边长、圆柱数量/半径、U 形数量和最小间距。

3. `MazeDefinition` 记录：

- `name`、`seed`；
- `occupied`（最外圈占据栅格）、`cell_size`、`wall_height`；
- `obstacles`：每个元素是一个障碍物分组；圆柱一组一个 `Disc`，U 形一组三个 `Box`；
- `opening_yaw`：障碍场地的地图开口方向。

地图池 `build_map_pools` 由 `[config.seed, namespace, index, attempt]` 派生 seed，按内容散列去重；`namespace` 区分 train/eval。需要注意：地图池层的 1000 次循环用于内容去重，**不捕获** `generate_obstacle_field` 的摆放异常；摆放失败由单张地图内部的 32 次重试处理，仍失败会直接抛出。

### 3.2 摆放顺序

`_place_obstacles`：

```text
boundary = _boundary_solids(config)
blocking = [boundary]
for 每个 U 形:
    采样一个 U 形，必须与 boundary 以及已摆放的 U 形保持 separation
    blocking 追加该 U 形
然后:
    在剩余自由空间里做圆柱的泊松盘生长，最后随机抽取 cylinder_count 个
```

先摆 U 形、再摆圆柱；圆柱需要同时避开边界、U 形和已摆放的圆柱。

## 4. U 形障碍几何

### 4.1 三块墙的构造

U 形由三块长方体组成：一块中间墙体（背墙）加两条臂，开口朝局部 `+x` 方向。

在 U 的局部坐标中，令：

```text
t = u_shape_arm_thickness          # 臂厚/背墙厚
W = u_shape_opening + 2 * t        # 背墙长度
L = u_shape_arm_length             # 臂的标称长度
back_x = -L / 2                    # 背墙中心 x
arm_span = L + t / 2               # 臂盒体的总长
```

则：

- 背墙：中心 `(back_x, 0)`，尺寸 `(t, W)`；
- 上臂：旋转中心在 `(back_x, +(W - t)/2)`，方向为局部 `+x` 旋转 `angle`，盒体尺寸 `(arm_span, t)`；
- 下臂：旋转中心在 `(back_x, -(W - t)/2)`，方向为局部 `+x` 旋转 `angle`，盒体尺寸 `(arm_span, t)`。

臂盒体比可见臂多出半个臂厚：臂的近端从 `x = back_x`（背墙中面）开始，伸进背墙半个臂厚，因此臂与背墙始终交叉重叠，形成实体墙角。

默认参数下：

| 量 | 默认值 | 说明 |
|---|---:|---|
| 背墙长度 `W` | 3.0 m | `u_shape_opening=2.4` + 两侧各 `0.3` 臂厚 |
| 臂长 `L` | 3.0 m | 与背墙等长 |
| 臂厚/背墙厚 `t` | 0.3 m | |
| 开口宽度 | 2.4 m | 两条臂在根部之间的净宽 |
| 外形总深 | 3.3 m | `L + t` |
| 墙角重叠 | 0.15 m | 半个臂厚 |

默认 `u_shape_arm_length = u_shape_opening + 2 * u_shape_arm_thickness`，但代码**不强制**这个等式；如果修改 `u_shape_opening` 或 `u_shape_arm_thickness`，需要同时传入匹配的 `u_shape_arm_length` 才能保持“臂长 = 中间墙长”。

### 4.2 臂的随机偏转

`u_shape_solids(config, x, y, yaw, arm_angles)` 的两条臂各自绕根部旋转：

- 臂相对背墙**法向**偏转 `±u_shape_arm_angle_jitter_deg`（默认 ±20°）；
- 两条臂独立采样 `angle ~ U(-j, j)`；
- 因此臂与背墙的夹角为 `90° ± 20°`，即 70°～110°；
- 臂的近端仍在背墙中面附近，任意偏转下墙角都重叠。

U 形整体相对地图开口方向的偏转：

```text
yaw = opening_yaw + U(-u_shape_yaw_jitter_deg, +u_shape_yaw_jitter_deg)
```

默认 ±20°。图内所有 U 形共享同一 `opening_yaw`，但每个 U 有独立的 yaw 抖动和臂角抖动。

### 4.3 U 形示意

局部坐标（`yaw = 0`，未画臂偏转）：

```text
        y
        ↑
        │   ┌──────────────────────────────┐   ← 上臂（可见长 L）
        │   │                              │
        │   │  背墙（长 W）                 │
        │   │                              │
        │   └──────────────────────────────┘   ← 下臂
        └───┴──────────────────────────────→ x（开口方向）
        x = -L/2                     x = L/2 + t/2
```

## 5. U 形摆放算法

`_sample_u_shape` 使用拒绝采样：

1. 计算 U 形的最坏情况外接圆半径：

```text
reach = hypot(
    (L + t)/2 + 0.5 * t * sin(j),
    W/2 + (L + t/2) * sin(j)
)
```

其中 `j = u_shape_arm_angle_jitter_deg`。这个半径覆盖两条臂在 ±j 范围内偏转后的所有顶点。

2. 计算摆放中心允许范围：

```text
limit = inner - separation - reach
```

若 `limit <= 0`，该配置摆不下，直接返回失败。每张地图的 U 形数量、场地尺寸和间距共同决定能否放下。

3. 最多尝试 `PLACEMENT_ATTEMPTS = 256` 次：

- 采样 `yaw = opening_yaw ± yaw_jitter`；
- 采样两条臂的 `arm_angles ~ U(-arm_jitter, arm_jitter)`；
- 采样中心 `(x, y)`，两轴均 `U(-limit, limit)`；
- 构造三块墙；
- 检查两条臂之间的最小表面距离：

```text
footprint_distance(upper_arm, lower_arm) >= obstacle_min_separation
```

- 检查与所有已摆放实体（边界和之前的障碍物）的最小表面距离：

```text
footprint_distance(候选实体, 已有实体) >= obstacle_min_separation
```

全部通过才接受；256 次都失败则整张地图本次布局失败，由外层换子种子重试。

两臂间距检查的作用是避免两条臂同时向内偏转把开口夹死，使 U 的内部变成不可进入的封闭口袋。若不检查，`clearance` 会把窄口封住，自由空间可能出现多个连通分量。

## 6. 圆柱摆放算法

圆柱使用 Bridson 风格的泊松盘采样，保证圆柱之间、圆柱与其余障碍物/围墙的间距。

### 6.1 参数

```text
radius   = cylinder_radius
spacing  = 2 * radius + obstacle_min_separation   # 圆柱中心最小间距
limit    = inner - obstacle_min_separation - radius
cell     = spacing / sqrt(2)                      # 邻域网格边长
```

默认 30 m 场景：`radius=0.3`，`separation=1.2`，`spacing=1.8 m`，`limit=11.5 m`。

### 6.2 采样过程

1. 先用最多 256 次随机采样找到一个合法的第一个圆柱中心（`_first_cylinder`）。
2. 维护：
   - `grid`：按 `cell` 划分的邻域网格，快速判断附近已有圆心；
   - `active`：当前还能继续生长的活跃点；
   - `sites`：已接受的所有圆心。
3. 从 `active` 中随机选一个点，最多尝试 `POISSON_CANDIDATES = 60` 个候选点：
   - 角度 `U(0, 2π)`，距离 `U(spacing, 2 * spacing)`；
   - 候选点必须位于 `±limit` 内；
   - 与邻域内已有圆心的距离必须 `>= spacing`；
   - 与所有实体（边界、U 形、已摆放圆柱）的表面距离必须 `>= separation`。
4. 接受第一个合法候选点；若 60 个候选都失败，把该活跃点移除。
5. 一直生长到饱和（再也放不进新点）。
6. 若饱和后的 `sites` 少于 `cylinder_count`，本次布局失败；
   否则从 `sites` 中**无放回随机抽取** `cylinder_count` 个。

先生长到饱和再抽样，是为了避免“一边长一边凑数”时整张图围着初始种子点聚成一团、对侧留出大片空区；饱和后的点集在允许区域内分布更均匀。

`POISSON_CANDIDATES=60` 是为了适配加长后的 U 形：U 形占用的面积接近场地容量，候选点太少时圆柱会提前饱和、放不满默认数量。

实现上还有一个值得注意的行为：U 的内部对圆柱中心通常是“不可达”的——圆柱中心需要离两臂各 `radius + separation`，这个距离大于 U 的 1.2 m 开口；如果泊松生长的第一个点落在 U 内部，生长会只填满这个小口袋。此时整张地图会通过外层的 32 次重试换一个初始点；不会把这个不完整的点集当作有效布局。

## 7. 间距、连通性与安全距离

### 7.1 表面间距

摆放阶段的所有距离都是**水平截面最小表面距离**，由 `primitives.footprint_distance` 计算：

- 圆盘-圆盘：圆心距减两个半径；
- 圆盘-长方体：圆心到长方体的 SDF 减圆盘半径；
- 长方体-长方体：分离轴测试；相交/接触返回 0，否则取顶点到另一多边形的最小距离。

要求：

```text
任意两个障碍物之间            >= obstacle_min_separation
任意障碍物与四面围墙之间      >= obstacle_min_separation
```

U 形自身的三块墙是例外：臂的近端与背墙故意重叠半个臂厚，属于同一障碍物内部构造，不参与间距检查。

`_keeps_distance` 会先用外接圆做快速排除（`_far_apart`），再对可能接近的实体做精确距离。U 形的外接圆半径由 `_u_shape_reach` 给出，包含臂端最坏偏转。

### 7.2 自由空间与无人机安全距离

`obstacle_clearance`：

```text
clearance(x, y) = min_{所有墙体/障碍物} SDF(x, y)
                  - (drone_radius + safety_margin)
```

- `clearance > 0` 为可通行；
- 默认 `drone_radius=0.4`，`safety_margin=0.1`，因此障碍物表面到可通行区域至少留 0.5 m；
- 起点/目标还额外要求 `clearance > spawn_margin`（默认 0.1），即距离表面至少 0.6 m。

由于所有缝隙至少 1.2 m，而无人机直径 0.8 m，自由空间在默认场景中保持单连通；测试 `test_free_space_is_single_connected_component` 会显式检查。

## 8. 起点与目标采样

### 8.1 起点

`start_candidates`：

1. 取 `clearance > spawn_margin` 的所有栅格点；
2. 换算到格子索引，只保留最外层一圈可通行格子（`cells == 1` 或 `cells == maze_size - 2`）；
3. 障碍场地再按地图开口方向做投影：

```text
projection = (x, y) · (cos(opening_yaw), sin(opening_yaw))
threshold  = (extent - 2 * cell_size) * (|cos(opening_yaw)| + |sin(opening_yaw)|)
起点：side = +1，保留 projection >= threshold 的点
```

这会把起点限制在开口侧边界带内；斜向开口时对应场地角落附近的边界带。

### 8.2 目标

`sample_goals`：

1. 取所有 `clearance > spawn_margin` 的候选点；
2. 障碍场地用 `side = -1` 选择对侧边界带：
   `projection <= -threshold`；
3. 随机排列候选点，逐个检查：
   - 与至少一个起点位于同一连通分量；
   - 与该起点的水平直线距离 `>= min_start_goal_distance`（默认 8 m）；
4. 取前 `goals_per_map`（默认 8）个。

目标位于起点对侧的环境边界带，而不是 U 形的背墙内侧。每个目标都会计算一张 FMM TOA 图，并在 `build_toa_bank` 中缓存。

### 8.3 起点池与回合采样

`build_toa_bank` 会为每个目标检查起点候选：

- 起点到目标的 TOA 有限且 `> 1e-6`；
- 水平距离 `>= min_start_goal_distance`；
- 一张地图的起点池 = 至少对一个缓存目标满足条件的起点并集。

`ToaBank.sample(config, env_id, episode_id, map_id)`：

- 用 `SeedSequence([config.seed, 2309, env_id, episode_id])` 采样；
- 先从该地图的起点池随机选起点；
- 再随机排列目标，返回第一个距离/TOA 合格的目标。

## 9. TOA 地图

### 9.1 栅格

```text
toa_grid_size = ceil(2 * arena_half_extent / toa_resolution) + 1
toa_spacing   = 2 * arena_half_extent / (toa_grid_size - 1)
```

默认 30 m、`toa_resolution=0.1` → 301×301；50 m → 501×501。

### 9.2 距离场

`build_toa_map`：

- `blocked = clearance <= 0`；
- 速度场：

```text
speed = toa_slow_speed
        + (1 - toa_slow_speed) * clip(clearance / toa_safe_distance, 0, 1)
```

默认 `toa_safe_distance=2.0 m`、`toa_slow_speed=0.2`：离障碍物越近，FMM 行进速度越慢，TOA 越大。

- `phi` 在目标栅格为 0，其余为 1；
- 用 `skfmm.travel_time` 在 `blocked` 掩码上求解；
- 不可通行区域保存为 `inf`，目标点为 0。

### 9.3 缓存

`TOA_VERSION = "fmm-point-zero-v1"`。缓存键包含：

- 版本、`skfmm` 版本；
- 地图内容散列；
- 目标栅格坐标；
- 栅格尺寸、间距；
- 无人机半径、安全余量；
- 安全距离、慢速比例。

磁盘缓存默认在 `.cache/dfs_toa`，写入使用临时文件后原子替换；损坏的缓存会自动重建。换场景参数（包括地图内容）会使缓存键变化，从而重新计算。

### 9.4 清单

`build_toa_bank` 的 `manifest` 记录：

- 场景/生成器/TOA 版本；
- 起点/目标采样规则（障碍场地为 `opening-side-to-opposite-side-v1`）；
- 两个地图池的 seed、内容散列、目标、`opening_yaw`；
- 安全参数（半径、margin、spawn margin、最小起终点距离）；
- 速度场参数、成功半径；
- 障碍场地参数（场地、圆柱、U 形的数量/尺寸/偏转幅度/开口方向）。

## 10. 版本、可复现性与地图池

### 10.1 内容散列

`MazeDefinition.content_hash` 的 payload：

```text
[occupied, cell_size, wall_height, 所有固体的 solid_record, opening_yaw]
```

`opening_yaw` 也计入，因此换开口方向会被视为不同地图。地图池用该散列去重。

### 10.2 版本

```text
OBSTACLE_GENERATOR_VERSION = "obstacle-field-bridson-random-yaw-arm-tilt-u-v5"
OBSTACLE_SCENE_VERSION     = "obstacle-field-opposite-sides-point-toa-v5"
```

checkpoint 通过 `require_scene_checkpoint` 校验场景版本；v1～v4 的障碍场地 checkpoint 不能用于当前 v5 场景。TOA 缓存键也包含地图散列，换 U 形几何会重新计算。

### 10.3 种子分配

| 用途 | SeedSequence |
|---|---|
| 地图开口方向 | `[seed, 5210]` |
| 布局重试 | `[seed, 5209, attempt]` |
| 目标挑选 | `[maze.seed, 1701]` |
| 回合采样 | `[config.seed, 2309, env_id, episode_id]` |
| 地图池 | `[config.seed, namespace, index, attempt]` |

相同 seed、相同场景参数下，地图、目标、起点池和回合采样均可复现。

## 11. 参数速查

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `scene_type` | `dfs` | 设为 `obstacles` 启用本文场景 |
| `arena_size` | 30 m | 场地边长 |
| `maze_size` | 15 | 网格数，决定 `cell_size` 和围墙厚度 |
| `cylinder_count` | 60 | 圆柱数量 |
| `cylinder_radius` | 0.3 m | 圆柱半径 |
| `u_shape_count` | 10 | U 形数量 |
| `u_shape_arm_length` | 3.0 m | 臂标称长度；默认等于中间墙长 |
| `u_shape_arm_thickness` | 0.3 m | 臂厚/背墙厚 |
| `u_shape_opening` | 2.4 m | 开口宽度 |
| `u_shape_arm_angle_jitter_deg` | 20° | 每条臂相对法向的独立偏转幅度 |
| `u_shape_yaw_jitter_deg` | 20° | 每个 U 相对地图开口方向的偏转幅度 |
| `obstacle_min_separation` | 1.2 m | 障碍物之间/与墙的最小表面间距 |
| `arena_height` | 4.0 m | 障碍物高度 |
| `drone_radius` | 0.4 m | 无人机半径 |
| `safety_margin` | 0.1 m | 障碍膨胀余量 |
| `spawn_margin` | 0.1 m | 起点/目标的额外出生余量 |
| `min_start_goal_distance` | 8.0 m | 起终点最小水平直线距离 |
| `goals_per_map` | 8 | 每张地图缓存的目标数 |
| `toa_resolution` | 0.1 m | TOA 栅格间距 |
| `toa_safe_distance` | 2.0 m | 速度场开始降速的距离 |
| `toa_slow_speed` | 0.2 | 贴近障碍物时的最低速度比例 |
| `seed` | 123 | 地图/目标/回合种子 |

### 11.1 默认 30 m 场景

```bash
python scripts/preview_scene.py --scene-type obstacles --maps 4 \
  --pixels 900 --episodes 2
```

### 11.2 50 m / 10 U / 100 圆柱实验场景

```bash
python scripts/preview_scene.py --scene-type obstacles --seed 123 \
  --arena-size 50 --maze-size 15 \
  --cylinder-count 100 --cylinder-radius 0.5 \
  --u-shape-count 10 --u-shape-opening 4.8 \
  --u-shape-arm-length 5.4 --u-shape-arm-thickness 0.3 \
  --u-shape-arm-angle-jitter 20 \
  --maps 4 --pixels 1000 --episodes 2
```

该场景的关键尺寸：

- 场地 50 m，`cell_size = 50/15 = 3.333 m`；
- 中间墙 `W = 4.8 + 2 × 0.3 = 5.4 m`；
- 臂长 `L = 5.4 m`，外形总深 `L + t = 5.7 m`；
- TOA 栅格 `501 × 501`（0.1 m）。

该参数组合已验证 64 张训练图 + 16 张评估图均可生成，每张 10 个 U；4 张预览图的 TOA 有效值 P50/P95/max 约为 64.7 / 99.0 / 130.1 s。

`train.sh` 是本地脚本（按 `AGENTS.md` 不纳入版本管理）；其 `scene_args` 仍固定为旧的 50 m / 5 U / 3.0 m 臂配置。如果要用 50 m / 10 U / 5.4 m 臂训练，需要显式传参或更新本地脚本，不能直接依赖脚本当前值。

## 12. 预览与测试

### 12.1 预览

`scripts/preview_scene.py` 不需要 Isaac Sim，只依赖 NumPy、Pillow 和 scikit-fmm：

- `--episodes 0`：只画几何，不计算 TOA，不需要 scikit-fmm；
- `--episodes N`：计算 TOA 并叠加起点池、目标点和采样回合；
- 可覆盖 `--arena-size`、`--cylinder-count/radius`、`--u-shape-count/opening/arm-length/arm-thickness`、`--u-shape-yaw-jitter`、`--u-shape-arm-angle-jitter`、`--obstacle-min-separation`、`--seed` 等参数。

输出包括每张图的 PNG 和终端统计（圆柱/U 数量、最小间距、开口方向、起点→目标距离和起点 TOA）。

### 12.2 测试

`tests/test_obstacles.py` 覆盖：

- 数量、尺寸、最小表面间距；
- 沿水平截面边界采样独立复核间距；
- 自由空间单连通；
- 圆柱中心/障碍物中心落在占据区域；
- 障碍场地的 U 形臂长、±20° 偏转、墙角重叠、开口最小间距；
- 起点在地图开口侧、目标在对侧；
- 种子可复现、地图池内容不重复；
- 网格、场景版本、清单字段；
- 场地尺寸、圆柱覆盖均匀性；
- 旧 checkpoint 缺省字段兼容与非法参数拒绝。

运行：

```bash
python -m pytest tests/test_obstacles.py -q
```

Isaac Sim 场景检查（需要 GPU）：

```bash
python scripts/check_dfs_scene.py --headless --device cuda:0 --scene-type obstacles
```

## 13. 当前限制与注意事项

1. **暂不支持贴墙生成**：当前所有 U 形和圆柱都必须与四面边界墙保持至少 `obstacle_min_separation`（1.2 m）的表面间距；U 形不会紧贴或嵌入边界墙。
2. **臂长与中间墙长的关系是默认值，不是强制约束**：`u_shape_arm_length` 可以单独覆盖；改 `u_shape_opening` 时要同步改 `u_shape_arm_length`。
3. **两臂偏转受开口间距约束**：两条臂同时向内偏转过多时会被拒绝；实际臂角仍在 ±20° 内，但极端内收组合不会出现。
4. **U 形朝向只有 ±20° 抖动**：所有 U 形共享地图的 `opening_yaw`，没有任意 yaw 的 U 形。
5. **U 形内部对圆柱中心通常不可达（开口较窄时）**：圆柱中心需要离两臂各 `radius + separation`，通常大于 U 的口袋入口；若泊松生长的起点落在 U 内部，生长可能只填满口袋。整张图会通过 32 次布局重试处理，地图池层不会为摆放失败自动换 seed。
6. **地图池为内容去重**：`build_map_pools` 的 1000 次尝试只针对重复内容，不捕获 `ValueError`；单张地图摆放失败会直接抛出。
7. **场地容量**：默认 30 m / 10 U / 60 圆柱已接近容量，`POISSON_CANDIDATES` 取 60；继续增加障碍物数量或尺寸时，应先用 `preview_scene.py` 验证，必要时放大场地或减少数量。
8. **TOA 输出的 `[DFS]` 前缀**：`build_toa_bank` 的终端打印沿用了旧的 `[DFS]` 标签，实际对障碍场地同样生效。
