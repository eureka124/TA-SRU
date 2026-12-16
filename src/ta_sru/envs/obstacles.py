"""随机圆柱与 U 形障碍场地生成，不依赖 Isaac Sim。

场地是四面围墙围出的空地：先摆 U 形障碍，再用泊松盘采样摆圆柱。圆柱一直生长到饱和
（再加不进新点）才随机抽取目标数量，否则布局会围着初始种子点聚成一团、对侧留出空区。
摆放阶段要求障碍物之间、障碍物与围墙之间至少留出 ``obstacle_min_separation`` 的表面
间距，因此场地内每条缝隙都宽于无人机直径加安全余量，起点与目标之间始终存在可行路径。
"""

from __future__ import annotations

import math

import numpy as np

from ta_sru.config import EnvConfig
from ta_sru.envs.maze import MazeDefinition
from ta_sru.envs.primitives import Box, Disc, Solid, footprint_distance

# 一张地图摆不下时换子种子重试的总次数，以及单个障碍物的采样次数上限。
MAP_ATTEMPTS = 32
PLACEMENT_ATTEMPTS = 256
# 泊松盘采样中每个活跃点尝试新候选点的次数。U 形加长后占用面积接近场地容量，
# 候选点太少时圆柱会提前饱和、放不满默认数量，因此取 60。
POISSON_CANDIDATES = 60
# 摆放随机子流编号，与地图种子共同决定障碍物布局。
PLACEMENT_SALT = 5209


def generate_obstacle_field(
    config: EnvConfig, seed: int, name: str = "obstacles"
) -> MazeDefinition:
    """生成一张随机障碍场地；单个子种子摆不下时自动换种子重试。"""

    # 朝向使用独立随机流，摆放重试不会改变同一地图的开口方向。
    direction_rng = np.random.default_rng(np.random.SeedSequence([seed, 5210]))
    opening_yaw = float(direction_rng.uniform(-math.pi, math.pi))
    for attempt in range(MAP_ATTEMPTS):
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, PLACEMENT_SALT, attempt])
        )
        obstacles = _place_obstacles(config, rng, opening_yaw)
        if obstacles is not None:
            return MazeDefinition(
                name,
                seed,
                _boundary_occupancy(config),
                config.cell_size,
                config.arena_height,
                tuple(obstacles),
                opening_yaw=opening_yaw,
            )
    raise ValueError(
        f"{name} 在 {config.arena_size:g} m 见方的场地内摆不下 "
        f"{config.cylinder_count} 个半径 {config.cylinder_radius:g} m 的圆柱与 "
        f"{config.u_shape_count} 个 U 形障碍（最小表面间距 "
        f"{config.obstacle_min_separation:g} m），请缩小障碍物或放大场地"
    )


def _sample_u_shape_specs(
    config: EnvConfig, rng: np.random.Generator
) -> list[tuple[float, float, float]]:
    """采样每个 U 形障碍的 (opening, arm_length, thickness)；全固定时不消耗随机数。"""

    ranges = (
        config.u_shape_opening_range,
        config.u_shape_arm_length_range,
        config.u_shape_arm_thickness_range,
    )
    if all(item is None for item in ranges):
        fixed = (
            config.u_shape_opening,
            config.u_shape_arm_length,
            config.u_shape_arm_thickness,
        )
        return [fixed] * config.u_shape_count

    specs: list[tuple[float, float, float]] = []
    for _ in range(config.u_shape_count):
        opening = (
            config.u_shape_opening
            if config.u_shape_opening_range is None
            else float(rng.uniform(*config.u_shape_opening_range))
        )
        arm_length = (
            config.u_shape_arm_length
            if config.u_shape_arm_length_range is None
            else float(rng.uniform(*config.u_shape_arm_length_range))
        )
        thickness = (
            config.u_shape_arm_thickness
            if config.u_shape_arm_thickness_range is None
            else float(rng.uniform(*config.u_shape_arm_thickness_range))
        )
        specs.append((opening, arm_length, thickness))
    # 先摆外接半径最大的 U 形，减少高密度场地中大障碍被先摆小障碍堵死的情况。
    specs.sort(
        key=lambda spec: _u_shape_reach(
            config, opening=spec[0], arm_length=spec[1], thickness=spec[2]
        ),
        reverse=True,
    )
    return specs


def _place_obstacles(
    config: EnvConfig, rng: np.random.Generator, opening_yaw: float
) -> list[tuple[Solid, ...]] | None:
    """返回障碍物分组；任一障碍物摆不下时返回 None 触发整体重采样。"""

    inner = config.arena_half_extent - config.cell_size
    separation = config.obstacle_min_separation
    blocking: list[tuple[Solid, ...]] = [_boundary_solids(config)]
    obstacles: list[tuple[Solid, ...]] = []
    for opening, arm_length, thickness in _sample_u_shape_specs(config, rng):
        group = _sample_u_shape(
            config,
            rng,
            inner,
            separation,
            blocking,
            opening_yaw,
            opening=opening,
            arm_length=arm_length,
            thickness=thickness,
        )
        if group is None:
            return None
        obstacles.append(group)
        blocking.append(group)
    cylinders = _poisson_cylinders(config, rng, inner, separation, blocking)
    if cylinders is None:
        return None
    return obstacles + [(cylinder,) for cylinder in cylinders]


def _sample_u_shape(
    config: EnvConfig,
    rng: np.random.Generator,
    inner: float,
    separation: float,
    blocking: list[tuple[Solid, ...]],
    opening_yaw: float,
    *,
    opening: float | None = None,
    arm_length: float | None = None,
    thickness: float | None = None,
) -> tuple[Solid, ...] | None:
    """使用地图共用朝向采样 U 形障碍，并与其他障碍物保持间距。"""

    reach = _u_shape_reach(
        config, opening=opening, arm_length=arm_length, thickness=thickness
    )
    limit = inner - separation - reach
    if limit <= 0.0:
        return None
    jitter = math.radians(config.u_shape_yaw_jitter_deg)
    arm_jitter = math.radians(config.u_shape_arm_angle_jitter_deg)
    for _ in range(PLACEMENT_ATTEMPTS):
        # 每个 U 形在地图开口方向附近随机旋转；两条臂再各自随机偏转，
        # 打破平行臂的整齐结构、增加穿行难度。
        yaw = opening_yaw + (rng.uniform(-jitter, jitter) if jitter > 0.0 else 0.0)
        arm_angles = rng.uniform(-arm_jitter, arm_jitter, size=2)
        group = u_shape_solids(
            config,
            rng.uniform(-limit, limit),
            rng.uniform(-limit, limit),
            yaw,
            arm_angles,
            opening=opening,
            arm_length=arm_length,
            thickness=thickness,
        )
        # 两条臂都向内偏时开口会收窄；保留至少一个最小间距的缝，
        # 避免 U 形自己围成不可进入的封闭口袋。
        if footprint_distance(group[1], group[2]) < separation:
            continue
        if _keeps_distance(group, blocking, separation):
            return group
    return None


def _poisson_cylinders(
    config: EnvConfig,
    rng: np.random.Generator,
    inner: float,
    separation: float,
    blocking: list[tuple[Solid, ...]],
) -> list[Disc] | None:
    """泊松盘采样圆柱中心：邻域网格保证圆柱互不重叠，其余障碍物逐个精确测距。

    生长一直进行到饱和（再也放不下新点）才随机抽取目标数量。若一边生长一边在凑够
    数量时停止，每张地图都会是围绕初始种子点的一团，种子对侧留出大片空白。
    """

    if config.cylinder_count == 0:
        return []
    radius = config.cylinder_radius
    spacing = 2.0 * radius + separation
    limit = inner - separation - radius
    if limit <= 0.0:
        return None
    cell = spacing / math.sqrt(2.0)
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def neighbours(point: tuple[float, float]):
        column, row = _cell_key(point, limit, cell)
        for x in range(column - 2, column + 3):
            for y in range(row - 2, row + 3):
                yield from grid.get((x, y), ())

    def accepts(point: tuple[float, float]) -> bool:
        if abs(point[0]) > limit or abs(point[1]) > limit:
            return False
        if any(math.dist(point, other) < spacing for other in neighbours(point)):
            return False
        disc = Disc(point[0], point[1], radius, 0.0, config.arena_height)
        return _keeps_distance((disc,), blocking, separation)

    def remember(point: tuple[float, float]) -> None:
        grid.setdefault(_cell_key(point, limit, cell), []).append(point)

    start = _first_cylinder(config, rng, limit, accepts)
    if start is None:
        return None
    remember(start)
    sites = [start]
    active = [start]
    while active:
        chosen = int(rng.integers(len(active)))
        anchor = active[chosen]
        for _ in range(POISSON_CANDIDATES):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            distance = rng.uniform(spacing, 2.0 * spacing)
            candidate = (
                anchor[0] + distance * math.cos(angle),
                anchor[1] + distance * math.sin(angle),
            )
            if not accepts(candidate):
                continue
            remember(candidate)
            sites.append(candidate)
            active.append(candidate)
            break
        else:
            active[chosen] = active[-1]
            active.pop()
    if len(sites) < config.cylinder_count:
        return None
    if len(sites) > config.cylinder_count:
        kept = rng.choice(len(sites), size=config.cylinder_count, replace=False)
        sites = [sites[int(index)] for index in kept]
    return [Disc(x, y, radius, 0.0, config.arena_height) for x, y in sites]


def _first_cylinder(
    config: EnvConfig,
    rng: np.random.Generator,
    limit: float,
    accepts,
) -> tuple[float, float] | None:
    """采出第一个可用圆柱中心，作为泊松盘生长的种子点。"""

    for _ in range(PLACEMENT_ATTEMPTS):
        point = (rng.uniform(-limit, limit), rng.uniform(-limit, limit))
        if accepts(point):
            return point
    return None


def u_shape_solids(
    config: EnvConfig,
    x: float,
    y: float,
    yaw: float,
    arm_angles: tuple[float, float] = (0.0, 0.0),
    *,
    opening: float | None = None,
    arm_length: float | None = None,
    thickness: float | None = None,
) -> tuple[Solid, ...]:
    """U 形障碍的三块墙：背墙加两条近垂直的臂，开口朝局部 +x 方向。

    背墙长度由开口宽度与臂厚决定；两条臂默认与背墙等长，并各自绕背墙中面
    与臂中线的交点旋转 ``arm_angles``（弧度）。臂的近端多伸出半个臂厚埋进
    背墙，所以即使偏转 ±20°，墙角也始终交叉重叠、不会漏缝。
    """

    thickness = config.u_shape_arm_thickness if thickness is None else thickness
    opening = config.u_shape_opening if opening is None else opening
    wall = opening + 2.0 * thickness
    arm_length = config.u_shape_arm_length if arm_length is None else arm_length
    height = config.arena_height
    # 从背墙中面到臂端的总长；多出的半个臂厚用来和背墙重叠成墙角。
    arm_span = arm_length + thickness / 2.0
    back_x = -arm_length / 2.0
    solids = [_rotated_box(x, y, yaw, back_x, 0.0, thickness, wall, height)]
    for side, angle in zip((1.0, -1.0), arm_angles):
        cosine, sine = math.cos(angle), math.sin(angle)
        solids.append(
            _rotated_box(
                x,
                y,
                yaw,
                back_x + 0.5 * arm_span * cosine,
                side * (wall - thickness) / 2.0 + 0.5 * arm_span * sine,
                arm_span,
                thickness,
                height,
                box_yaw=yaw + angle,
            )
        )
    return tuple(solids)


def _rotated_box(
    x: float,
    y: float,
    yaw: float,
    local_x: float,
    local_y: float,
    size_x: float,
    size_y: float,
    height: float,
    box_yaw: float | None = None,
) -> Box:
    """把局部坐标下的长方体按 yaw 旋转后平移到 (x, y)。

    ``box_yaw`` 可单独指定长方体自身的朝向；省略时与摆放坐标系相同。
    """

    cosine, sine = math.cos(yaw), math.sin(yaw)
    return Box(
        x + local_x * cosine - local_y * sine,
        y + local_x * sine + local_y * cosine,
        yaw if box_yaw is None else box_yaw,
        size_x,
        size_y,
        0.0,
        height,
    )


def _u_shape_reach(
    config: EnvConfig,
    *,
    opening: float | None = None,
    arm_length: float | None = None,
    thickness: float | None = None,
) -> float:
    """U 形障碍相对标称中心的最大外接圆半径，计入臂端最坏偏转。"""

    thickness = config.u_shape_arm_thickness if thickness is None else thickness
    opening = config.u_shape_opening if opening is None else opening
    wall = opening + 2.0 * thickness
    arm_length = config.u_shape_arm_length if arm_length is None else arm_length
    jitter = math.radians(config.u_shape_arm_angle_jitter_deg)
    # 臂端最多向外摆 arm_length * sin(jitter)；半个臂厚的旋转余量一并计入。
    half_x = (arm_length + thickness) / 2.0 + 0.5 * thickness * math.sin(jitter)
    half_y = wall / 2.0 + (arm_length + thickness / 2.0) * math.sin(jitter)
    return math.hypot(half_x, half_y)


def _keeps_distance(
    group: tuple[Solid, ...],
    blocking: list[tuple[Solid, ...]],
    separation: float,
) -> bool:
    """待放障碍物的每个实体都要与已摆放实体保持最小表面间距。"""

    for solid in group:
        for existing in blocking:
            for other in existing:
                if _far_apart(solid, other, separation):
                    continue
                if footprint_distance(solid, other) < separation:
                    return False
    return True


def _far_apart(a: Solid, b: Solid, separation: float) -> bool:
    """外接圆相距超过间距时无需再做精确几何测试。"""

    reach = separation + _bounding_radius(a) + _bounding_radius(b)
    return (a.x - b.x) ** 2 + (a.y - b.y) ** 2 >= reach * reach


def _bounding_radius(solid: Solid) -> float:
    """图元水平截面的外接圆半径。"""

    if isinstance(solid, Disc):
        return solid.radius
    return math.hypot(solid.size_x, solid.size_y) / 2.0


def _cell_key(
    point: tuple[float, float], limit: float, cell: float
) -> tuple[int, int]:
    return (int((point[0] + limit) / cell), int((point[1] + limit) / cell))


def _boundary_solids(config: EnvConfig) -> list[Box]:
    """围墙的四个长方体，与占据栅格导出的墙体并集一致。"""

    half = config.arena_half_extent
    cell = config.cell_size
    height = config.arena_height
    span = 2.0 * half
    offset = half - cell / 2.0
    return [
        Box(0.0, offset, 0.0, span, cell, 0.0, height),
        Box(0.0, -offset, 0.0, span, cell, 0.0, height),
        Box(offset, 0.0, 0.0, cell, span - 2.0 * cell, 0.0, height),
        Box(-offset, 0.0, 0.0, cell, span - 2.0 * cell, 0.0, height),
    ]


def _boundary_occupancy(config: EnvConfig) -> np.ndarray:
    """障碍场地只有最外一圈格子是围墙，内部完全空出来给障碍物。"""

    occupied = np.zeros((config.maze_size, config.maze_size), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    occupied.flags.writeable = False
    return occupied
