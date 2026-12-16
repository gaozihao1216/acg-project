# -*- coding: utf-8 -*-
"""生成性能分析实验场景 E1–E7（确定性、可复现、无初始穿透）。

与研究目标的对应关系
--------------------
+--------+--------------------------------+----------+--------------------------------+
| 编号   | 场景                           | 刚体数量 | 主要研究问题                   |
+--------+--------------------------------+----------+--------------------------------+
| E1     | 自由落体                       | 10–1000  | 积分与基础计算开销             |
| E2     | 大规模同时落地                 | 10–500   | 瞬时接触与求解器性能           |
| E3     | 稳定堆叠                       | 10–500   | 持续接触、缓存及睡眠机制       |
| E4     | 随机密集堆积                   | 25–200   | TOI 重复检测与事件传播         |
| E5     | 高速连锁碰撞                   | 5–100    | CCD 正确性与事件复杂度         |
| E6     | 复杂几何混合碰撞               | 10–100   | SAT、GJK、组合体等窄相性能     |
| E7     | 多组独立碰撞系统               | 10–500   | 接触岛与局部更新收益           |
+--------+--------------------------------+----------+--------------------------------+

E4 的**核心验收场景固定为 `Code/scenes/demo_pile.json`**，本脚本只生成同构的
规模变体（25/50/100/200），不覆盖原文件。

设计约定
--------
1. 每个 ``count`` 对应一个场景文件，固定随机种子，同一条命令永远得到逐字节相同的 JSON。
2. 所有场景都必须通过 ``PhysicsWorld.from_scene`` 的初始穿透校验：布局按包围半径留间隙，
   不靠 ``allow_initial_overlap`` 放行。
3. ``count`` 的语义逐场景写明在 manifest 的 ``count_semantics`` 里：E1/E2/E3/E6
   等于全部刚体数；E4 等于动态物体数（另有 4 面静态墙）；E7 等于全部刚体数
   （每 5 个里有 1 块静态托盘）。
4. 每个场景只把**一个阶段**放到前台，其余阶段尽量压平：
   E1 关 TOI 且把地面放到 z=-50（无接触）；E2 关 TOI（只看瞬时求解）；E3/E7 关 TOI
   （持续接触靠暖启动与子步）；E4/E5 开 TOI（TOI 是研究对象）；E6 开 TOI 但关重力
   （只看窄相）。
5. 场景 JSON 保持 ``SceneSpec`` 原生结构，不含自定义字段；元信息单独写进 manifest。

用法
----
::

    python Code/scripts/make_bench_scenes.py --list
    python Code/scripts/make_bench_scenes.py --all            # 写出全部默认规模 + manifest
    python Code/scripts/make_bench_scenes.py --validate       # 内存构建并试跑 2 步
    python Code/scripts/make_bench_scenes.py --experiment E4 --count 50 \
        --out Code/scenes/bench/E4_dense_pile_n0050.json

扩展 bench 脚本时可直接导入（无需读写文件）::

    sys.path.insert(0, str(ROOT / "Code"))
    from scripts.make_bench_scenes import make_scene
    scene_dict = make_scene("E4", 100)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_HERE)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec

#: 场景目录（相对仓库根），与 docs/user-guide 的场景约定一致
SCENES_DIR = os.path.join(_CODE_ROOT, "scenes", "bench")
#: E4 核心验收场景，固定为已有的 demo_pile
E4_CORE = "Code/scenes/demo_pile.json"
#: 固定种子：每种实验用不同的派生种子，避免不同场景碰巧同构
BASE_SEED = 20261216

PALETTE = [
    [0.16, 0.40, 0.78],
    [0.78, 0.28, 0.20],
    [0.20, 0.55, 0.42],
    [0.82, 0.62, 0.22],
    [0.50, 0.32, 0.70],
    [0.72, 0.72, 0.74],
]

DEFAULT_SIZES = {
    "E1": (10, 50, 100, 500, 1000),
    "E2": (10, 50, 100, 500),
    "E3": (10, 50, 100, 500),
    "E4": (25, 50, 100, 200),
    "E5": (5, 20, 50, 100),
    "E6": (10, 30, 60, 100),
    "E7": (10, 50, 100, 500),
}

DESCRIPTIONS = {
    "E1": ("自由落体", "积分与基础计算开销"),
    "E2": ("大规模同时落地", "瞬时接触与求解器性能"),
    "E3": ("稳定堆叠", "持续接触、缓存及睡眠机制"),
    "E4": ("随机密集堆积", "TOI 重复检测与事件传播"),
    "E5": ("高速连锁碰撞", "CCD 正确性与事件复杂度"),
    "E6": ("复杂几何混合碰撞", "SAT、GJK、组合体等窄相性能"),
    "E7": ("多组独立碰撞系统", "接触岛与局部更新收益"),
}

COUNT_SEMANTICS = {
    "E1": "全部刚体数；全程零接触",
    "E2": "全部刚体数；相邻盒子留 0.5 mm 间隙，同步触地",
    "E3": "全部刚体数；每 5 个堆成一列",
    "E4": "动态物体数；另有 4 面静态墙，文件内容为 count+4 个刚体",
    "E5": "全部刚体数；每 20 个组成一条球链",
    "E6": "全部刚体数；10 种几何轮转",
    "E7": "全部刚体数；每 5 个为 1 块静态托盘和一列 4 个球，末组按余数截断",
}

BUILDERS = {}


def _material(index: int) -> dict:
    return {
        "name": f"bench_mat_{index % len(PALETTE)}",
        "base_color": PALETTE[index % len(PALETTE)],
        "roughness": 0.5,
        "metallic": 0.0,
    }


def _object(
    index: int,
    name: str,
    geometry: dict,
    position,
    *,
    velocity=(0.0, 0.0, 0.0),
    angular=(0.0, 0.0, 0.0),
    euler=None,
    mass=None,
    restitution=0.1,
    friction=0.5,
    static=False,
) -> dict:
    transform = {"position": [float(v) for v in position]}
    if euler is not None:
        transform["orientation_euler_deg"] = [float(v) for v in euler]
    physics = {
        "linear_velocity": [float(v) for v in velocity],
        "angular_velocity": [float(v) for v in angular],
        "restitution": restitution,
        "friction": friction,
    }
    if static:
        physics["static"] = True
    entry = {
        "name": name,
        "geometry": geometry,
        "transform": transform,
        "material": _material(index),
        "physics": physics,
    }
    if mass is not None:
        entry["mass"] = float(mass)
    return entry


def _simulation(**overrides) -> dict:
    data = {
        "enabled": True,
        "physics_dt": 1.0 / 240.0,
        "substeps": 3,
        "iterations": 8,
        "baumgarte": 0.25,
        "slop": 0.002,
        "restitution_threshold": 0.6,
        "gravity": [0.0, 0.0, -9.81],
        "ground_z": 0.0,
        "ground_friction": 0.6,
        "ground_restitution": 0.05,
        "linear_damping": 0.05,
        "angular_damping": 1.0,
        "use_toi_splitting": False,
        "warm_start": True,
        "broadphase": "spatial_hash",
        "render_fps": 24,
        "duration": 1.0,
    }
    data.update(overrides)
    return data


def _scene(name: str, objects: list, simulation: dict) -> dict:
    return {
        "name": name,
        "ground": {"enabled": True},
        "objects": objects,
        "simulation": simulation,
    }


def _seed(experiment: str, seed: int) -> int:
    """按实验编号派生种子：同一 seed 下各场景独立且可复现。"""
    return seed + sum((ord(ch) - ord("A") + 1) * 101 for ch in experiment)


# ---------------------------------------------------------------------------
# E1 自由落体：只有积分与宽相遍历，地面远在下方，全程零接触
# ---------------------------------------------------------------------------

def build_e1(count: int, seed: int = BASE_SEED) -> dict:
    radius = 0.15
    spacing = 2.0 * radius * 1.25
    side = max(1, math.ceil(count ** (1.0 / 3.0)))
    objects = []
    for index in range(count):
        ix = index % side
        iy = (index // side) % side
        iz = index // (side * side)
        position = (ix * spacing, iy * spacing, 0.5 + iz * spacing)
        objects.append(_object(
            index, f"free_{index:04d}", {"type": "sphere", "radius": radius},
            position, mass=1.0,
        ))
    simulation = _simulation(
        ground_z=-50.0, duration=0.5, substeps=1, use_toi_splitting=False,
    )
    return _scene(f"E1_free_fall_{count}", objects, simulation)


# ---------------------------------------------------------------------------
# E2 大规模同时落地：同高度、同速度、同姿态，把求解器压力放到前台
# ---------------------------------------------------------------------------

def build_e2(count: int, seed: int = BASE_SEED) -> dict:
    size = 0.5
    # 保持正间隙，避免下落阶段出现侧向接触。
    spacing = size + 0.0005
    side = max(1, math.ceil(math.sqrt(count)))
    objects = []
    for index in range(count):
        position = ((index % side) * spacing, (index // side) * spacing, 3.0)
        objects.append(_object(
            index, f"drop_{index:04d}", {"type": "box", "size": [size] * 3},
            position, velocity=(0.0, 0.0, -2.0), mass=1.0,
            restitution=0.05, friction=0.5,
        ))
    simulation = _simulation(
        duration=1.0, ground_friction=0.6, use_toi_splitting=False,
    )
    return _scene(f"E2_sync_landing_{count}", objects, simulation)


# ---------------------------------------------------------------------------
# E3 稳定堆叠：短柱阵列，起步留 2 mm 间隙，靠暖启动维持持续接触
# ---------------------------------------------------------------------------

def build_e3(count: int, seed: int = BASE_SEED) -> dict:
    layers_per_column = 5
    size = 0.5
    layer_gap = 0.002
    column_spacing = 0.75
    columns = max(1, math.ceil(count / layers_per_column))
    side = max(1, math.ceil(math.sqrt(columns)))
    objects = []
    for index in range(count):
        column, layer = divmod(index, layers_per_column)
        position = (
            (column % side) * column_spacing,
            (column // side) * column_spacing,
            size / 2.0 + layer * (size + layer_gap),
        )
        objects.append(_object(
            index, f"stack_{index:04d}", {"type": "box", "size": [size] * 3},
            position, mass=1.0, restitution=0.0, friction=0.8,
        ))
    simulation = _simulation(
        duration=0.6, ground_friction=0.8, warm_start=True,
        use_toi_splitting=False,
    )
    return _scene(f"E3_stable_stack_{count}", objects, simulation)


# ---------------------------------------------------------------------------
# E4 随机密集堆积：同构缩放 demo_pile，容器随规模放大，网格化播种保证无初始穿透
# ---------------------------------------------------------------------------

def build_e4(count: int, seed: int = BASE_SEED) -> dict:
    rng = random.Random(_seed("E4", seed))
    cell = 0.42
    layers = 4
    per_layer = max(1, math.ceil(math.sqrt(count / layers)))
    cells = per_layer * per_layer
    inner_half = per_layer * cell / 2.0 + 0.30
    wall_thickness = 0.14
    wall_height = layers * cell + 0.35

    walls = [
        ("wall_x_neg", (-inner_half - wall_thickness / 2.0, 0.0, wall_height / 2.0),
         (wall_thickness, 2.0 * inner_half + 2.0 * wall_thickness, wall_height)),
        ("wall_x_pos", (inner_half + wall_thickness / 2.0, 0.0, wall_height / 2.0),
         (wall_thickness, 2.0 * inner_half + 2.0 * wall_thickness, wall_height)),
        ("wall_y_neg", (0.0, -inner_half - wall_thickness / 2.0, wall_height / 2.0),
         (2.0 * inner_half, wall_thickness, wall_height)),
        ("wall_y_pos", (0.0, inner_half + wall_thickness / 2.0, wall_height / 2.0),
         (2.0 * inner_half, wall_thickness, wall_height)),
    ]
    objects = []
    for index, (name, position, size) in enumerate(walls):
        objects.append(_object(
            index, name, {"type": "box", "size": list(size)}, position,
            mass=500.0, restitution=0.10, friction=0.75, static=True,
        ))

    for index in range(count):
        layer, slot = divmod(index, cells)
        cx, cy = slot % per_layer, slot // per_layer
        x = (cx - (per_layer - 1) / 2.0) * cell + rng.uniform(-0.01, 0.01)
        y = (cy - (per_layer - 1) / 2.0) * cell + rng.uniform(-0.01, 0.01)
        z = 0.26 + layer * cell + rng.uniform(-0.01, 0.01)
        if rng.random() < 0.55:
            geometry = {"type": "sphere", "radius": rng.uniform(0.10, 0.15)}
        else:
            side = rng.uniform(0.22, 0.30)
            geometry = {"type": "box", "size": [side, side, side]}
        objects.append(_object(
            len(walls) + index, f"pile_{index:04d}", geometry, (x, y, z),
            mass=2.0, restitution=0.12, friction=0.65,
        ))

    simulation = _simulation(
        duration=1.5, use_toi_splitting=True, ground_friction=0.72,
    )
    return _scene(f"E4_dense_pile_{count}", objects, simulation)


# ---------------------------------------------------------------------------
# E5 高速连锁碰撞：多条彼此独立的球链，首球高速撞入，逐次传递
# ---------------------------------------------------------------------------

def build_e5(count: int, seed: int = BASE_SEED, *, staggered: bool = False) -> dict:
    radius = 0.12
    gap = 0.03
    pitch = 2.0 * radius + gap
    lane_size = min(20, count)
    lanes = max(1, math.ceil(count / lane_size))
    lane_gap = 2.0
    objects = []
    for index in range(count):
        lane, slot = divmod(index, lane_size)
        size_this_lane = min(lane_size, count - lane * lane_size)
        x = (slot - (size_this_lane - 1) / 2.0) * pitch
        if staggered and slot == 0:
            # 每条球链增加 1 ms 的名义入射延迟，保留初速度和碰撞材料。
            x -= 12.0 * 0.001 * lane
        y = (lane - (lanes - 1) / 2.0) * lane_gap
        velocity = (12.0, 0.0, 0.0) if slot == 0 else (0.0, 0.0, 0.0)
        objects.append(_object(
            index, f"chain_{index:04d}", {"type": "sphere", "radius": radius},
            (x, y, 0.0), velocity=velocity, mass=1.0,
            restitution=0.95, friction=0.0,
        ))
    simulation = _simulation(
        gravity=[0.0, 0.0, 0.0], ground_z=-10.0, duration=0.4,
        use_toi_splitting=True, restitution_threshold=0.0,
    )
    return _scene(f"E5_high_speed_chain_{count}", objects, simulation)


# ---------------------------------------------------------------------------
# E6 复杂几何混合：10 种几何轮转，同速度指向中心，关重力只留窄相与 TOI
# ---------------------------------------------------------------------------

E6_GEOMETRIES = (
    {"type": "sphere", "radius": 0.22},
    {"type": "box", "size": [0.40, 0.40, 0.40]},
    {"type": "cylinder", "radius": 0.22, "height": 0.40},
    {"type": "capsule", "radius": 0.16, "height": 0.30},
    {"type": "cone", "radius": 0.25, "height": 0.45},
    {"type": "frustum", "bottom_radius": 0.25, "top_radius": 0.12, "height": 0.45},
    {"type": "ellipsoid", "radii": [0.28, 0.20, 0.18]},
    {"type": "spherical_cap", "radius": 0.28, "height": 0.16},
    {"type": "hull", "points": [
        [0.30, 0.30, 0.30], [0.30, -0.30, -0.30],
        [-0.30, 0.30, -0.30], [-0.30, -0.30, 0.30],
    ]},
    {"type": "compound", "overlap": "disjoint", "parts": [
        {"geometry": {"type": "sphere", "radius": 0.14}, "position": [-0.25, 0.0, 0.0]},
        {"geometry": {"type": "sphere", "radius": 0.14}, "position": [0.25, 0.0, 0.0]},
    ]},
)


def build_e6(count: int, seed: int = BASE_SEED) -> dict:
    spacing = 1.0                    # 最大包围半径约 0.45，中心距 1.0 保证无初始接触
    side = max(1, math.ceil(math.sqrt(count)))
    half = (side - 1) * spacing / 2.0
    objects = []
    for index in range(count):
        x = (index % side) * spacing - half
        y = (index // side) * spacing - half
        length = math.hypot(x, y)
        if length > 1e-9:
            velocity = (-0.6 * x / length, -0.6 * y / length, 0.0)
        else:
            velocity = (0.0, 0.0, 0.0)
        angular = (0.0, 0.0, 1.5) if index % 3 == 0 else (0.0, 0.0, 0.0)
        objects.append(_object(
            index, f"mixed_{index:04d}", E6_GEOMETRIES[index % len(E6_GEOMETRIES)],
            (x, y, 0.0), velocity=velocity, angular=angular,
            mass=1.0, restitution=0.25, friction=0.5,
        ))
    simulation = _simulation(
        gravity=[0.0, 0.0, 0.0], ground_z=-5.0, duration=1.2,
        use_toi_splitting=True,
    )
    return _scene(f"E6_mixed_geometry_{count}", objects, simulation)


# ---------------------------------------------------------------------------
# E7 多组独立碰撞系统：每组 1 块静态托盘 + 4 个球，组间距离远，互不干扰
# ---------------------------------------------------------------------------

def build_e7(count: int, seed: int = BASE_SEED) -> dict:
    group_size = 5                   # 1 静态托盘 + 4 动态球
    cluster_gap = 4.0
    clusters = max(1, math.ceil(count / group_size))
    side = max(1, math.ceil(math.sqrt(clusters)))
    objects = []
    for cluster in range(clusters):
        remaining = count - cluster * group_size
        if remaining <= 0:
            break
        dynamic_count = min(group_size - 1, remaining - 1)
        ox = (cluster % side) * cluster_gap
        oy = (cluster // side) * cluster_gap
        objects.append(_object(
            len(objects), f"island_{cluster:03d}_tray",
            {"type": "box", "size": [1.2, 1.2, 0.2]}, (ox, oy, 0.1),
            mass=500.0, restitution=0.05, friction=0.7, static=True,
        ))
        for slot in range(dynamic_count):
            # 竖直排列，同组内动态球相互支撑。静态托盘不连接独立接触岛。
            objects.append(_object(
                len(objects), f"island_{cluster:03d}_ball_{slot}",
                {"type": "sphere", "radius": 0.15},
                (ox, oy, 1.0 + slot * 0.302),
                velocity=(0.0, 0.0, -1.0), mass=1.0,
                restitution=0.10, friction=0.6,
            ))
    simulation = _simulation(
        duration=0.8, use_toi_splitting=False, ground_friction=0.6,
    )
    return _scene(f"E7_islands_{count}", objects, simulation)


BUILDERS = {
    "E1": build_e1,
    "E2": build_e2,
    "E3": build_e3,
    "E4": build_e4,
    "E5": build_e5,
    "E6": build_e6,
    "E7": build_e7,
}


def make_scene(experiment: str, count: int, seed: int = BASE_SEED, *, staggered: bool = False) -> dict:
    """按实验编号与规模构造场景字典（bench 脚本可直接导入使用）。"""
    code = str(experiment).upper()
    if code not in BUILDERS:
        raise ValueError(f"未知实验编号 {experiment!r}，可用：{', '.join(BUILDERS)}")
    if count < 1:
        raise ValueError(f"刚体数量必须为正，收到：{count}")
    if staggered:
        if code != "E5":
            raise ValueError("只有 E5 支持错峰入射")
        return build_e5(count, seed, staggered=True)
    return BUILDERS[code](count, seed)


def scene_filename(experiment: str, count: int) -> str:
    title = DESCRIPTIONS[experiment][0]
    slug = {
        "自由落体": "free_fall",
        "大规模同时落地": "sync_landing",
        "稳定堆叠": "stable_stack",
        "随机密集堆积": "dense_pile",
        "高速连锁碰撞": "high_speed_chain",
        "复杂几何混合碰撞": "mixed_geometry",
        "多组独立碰撞系统": "islands",
    }[title]
    return f"{experiment}_{slug}_n{count:04d}.json"


def _validate(scene: dict) -> str:
    """加载 + 初始穿透校验 + 试跑 2 步，返回摘要。"""
    spec = SceneSpec.from_dict(scene)
    world = PhysicsWorld.from_scene(spec)
    for _ in range(2):
        world.step()
    world.check_finite()
    return (
        f"bodies={len(spec.objects)} candidates={world.last_candidate_count} "
        f"events={world.last_event_count} probes={world.last_probe_count}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="打印实验清单后退出")
    parser.add_argument("--all", action="store_true", help="写出全部默认规模场景与 manifest")
    parser.add_argument("--validate", action="store_true", help="内存构建全部默认规模并试跑 2 步")
    parser.add_argument("--experiment", choices=sorted(BUILDERS), help="只写一个场景")
    parser.add_argument("--count", type=int, help="与 --experiment 配合的刚体数量")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--out", help="与 --experiment 配合的输出文件")
    parser.add_argument("--out-dir", default=SCENES_DIR, help="--all 的输出目录")
    args = parser.parse_args()

    if args.list:
        for code in sorted(BUILDERS):
            name, question = DESCRIPTIONS[code]
            sizes = ", ".join(str(n) for n in DEFAULT_SIZES[code])
            print(f"{code}  {name}  N=[{sizes}]  {question}")
        print(f"E4 核心验收场景：{E4_CORE}")
        return 0

    if args.all:
        out_dir = os.path.abspath(args.out_dir)
        os.makedirs(out_dir, exist_ok=True)
        files = []
        for code in sorted(BUILDERS):
            for count in DEFAULT_SIZES[code]:
                scene = make_scene(code, count, args.seed)
                filename = scene_filename(code, count)
                path = os.path.join(out_dir, filename)
                with open(path, "w", encoding="utf-8", newline="\n") as handle:
                    json.dump(scene, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                files.append({
                    "experiment": code,
                    "count": count,
                    "file": os.path.relpath(path, _CODE_ROOT).replace("\\", "/"),
                })
                print(f"写出 {path}（{len(scene['objects'])} 个刚体）")
        manifest = {
            "method": "bench_scenes/1",
            "seed": args.seed,
            "experiments": [
                {
                    "id": code,
                    "name": DESCRIPTIONS[code][0],
                    "research_question": DESCRIPTIONS[code][1],
                    "count_semantics": COUNT_SEMANTICS[code],
                    "sizes": list(DEFAULT_SIZES[code]),
                }
                for code in sorted(BUILDERS)
            ],
            "core_scenes": {"E4": E4_CORE},
            "files": files,
        }
        manifest_path = os.path.join(out_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"写出 {manifest_path}")
        return 0

    if args.validate:
        for code in sorted(BUILDERS):
            for count in DEFAULT_SIZES[code]:
                scene = make_scene(code, count, args.seed)
                try:
                    summary = _validate(scene)
                except Exception as exc:
                    print(f"[FAIL] {code} N={count}: {type(exc).__name__}: {exc}")
                    return 1
                print(f"[PASS] {scene['name']}: {summary}")
        return 0

    if args.experiment:
        if args.count is None:
            parser.error("--experiment 需要同时给出 --count")
        scene = make_scene(args.experiment, args.count, args.seed)
        path = args.out or os.path.join(SCENES_DIR, scene_filename(args.experiment, args.count))
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(scene, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"写出 {path}（{len(scene['objects'])} 个刚体）")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
