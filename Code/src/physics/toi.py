# -*- coding: utf-8 -*-
"""预测接触时刻（time of impact, TOI）。

为什么需要它
------------
窄相检测只能看到"此刻已经穿透"的物体。但一个子步内可能发生**多次先后碰撞**：
A 先撞 B，B 被推动后再撞 C。如果只在一个时刻做一次检测、一次联立求解，
这三者会被当成"同时接触"，求解器于是给出"整体同时变形"的解——那是软材料的物理。

对硬物（钢球等），正确行为是**接触逐个传递**：A→B 完全解算完，B 才带着新速度去撞 C。
这正是牛顿摆只飞出一个球的原因。

所以在推进位置之前，先解析地算出"下一次接触会发生在什么时刻"，
把子步切分成若干段，每段只解算此刻真正发生的接触。

算法
----
在两段位置之间，物体近似做匀速直线运动（子步内速度只被冲量改变），
因此球-球接触时刻是一个**一元二次方程**的较小正根：

    |d₀ + w·t| = R        （d₀ 相对位置，w 相对速度，R 半径和）

展开得 ``(w·w)t² + 2(d₀·w)t + (d₀·d₀ - R²) = 0``。

球-地面同理，退化为一元一次：``t = gap / (-v_z)``。

只考虑"尚未接触且正在接近"的情形。已经重叠的物体不产生 TOI 事件——
它们属于**持续接触**，由正常求解流程处理。
"""

from __future__ import annotations

import math
from typing import NamedTuple

from ..mathutils import vec3
from ..geom.geometry import (
    BoxGeometry,
    CompoundGeometry,
    ConvexHullGeometry,
    SphereGeometry,
)
from . import gjk as _gjk
from . import capabilities
from .body import RigidBody, iter_parts
from .convex_sat import (
    Polytope,
    candidate_axes,
    closest_point_on_polytope,
    polytope_from_box,
    polytope_from_hull,
    separation_with_side,
    _separation,
)
from .narrowphase import (
    GroundPlane, collide_sphere_box, collide_sphere_hull, collide_sphere_sphere,
)
from .support import support_world

#: 判定"相对速度可忽略"的阈值（m/s）。低于此值不认为会再次碰撞。
_MIN_CLOSING_SPEED_SQUARED = 1e-20

# 相切且闭合的状态允许返回 0；world 会略微越过接触以生成窄相约束。
# 不能用时间/正间隙阈值丢弃事件：窄相要求真实穿透，这会留下无人处理的空档。

#: 闭合速度下界（m/s）。低于它认为窗口内不会接触，直接判为"无事件"。
_MIN_CLOSING = 1e-9

#: 切分时刻**故意**多推进的穿透量（米）。
#:
#: 为什么不精确切在"间隙=0"
#: ------------------------
#: 凸多面体的接触流形靠面裁剪生成。两盒恰好相切（间隙 0）时，裁剪多边形的
#: 面积退化为零，窄相只能给出 **1 个** 接触点。单点约束解不掉整体的法向速度：
#: 实测一次求解只把 -7.22 m/s 降到 -4.95 m/s，剩下的速度在本子步继续推进，
#: 于是穿透 3.9 mm——比不做切分还差。
#:
#: 留一点穿透（200 µm，远小于 slop 2 mm）就能拿到完整的 4 点面流形，
#: 求解器一次把法向速度压到零。这个量必须小到不影响视觉与后续判据，
#: 又必须大到能撑起裁剪多边形。
_CONTACT_OVERLAP = 2e-4


def sphere_sphere_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
) -> float | None:
    """预测两个球体的接触时刻。

    参数
    ----
    body_a, body_b : 两个球刚体（静态物体的速度视为 0）
    max_time       : 只关心 ``[0, max_time]`` 区间内的事件（0 表示相切且闭合）

    返回
    ----
    float | None : 接触时刻（秒）；不会碰撞、真实穿透或超出区间时返回 None
    """
    if not isinstance(body_a.geometry, SphereGeometry) or not isinstance(
        body_b.geometry, SphereGeometry
    ):
        return None

    radius_sum = body_a.geometry.radius + body_b.geometry.radius

    dx = body_b.position[0] - body_a.position[0]
    dy = body_b.position[1] - body_a.position[1]
    dz = body_b.position[2] - body_a.position[2]

    wx = body_b.linear_velocity[0] - body_a.linear_velocity[0]
    wy = body_b.linear_velocity[1] - body_a.linear_velocity[1]
    wz = body_b.linear_velocity[2] - body_a.linear_velocity[2]

    # 二次项系数
    a = wx * wx + wy * wy + wz * wz
    if a < _MIN_CLOSING_SPEED_SQUARED:
        # 相对静止：不会在未来发生新的接触
        return None

    # 一次项与常数项
    b = 2.0 * (dx * wx + dy * wy + dz * wz)
    c = dx * dx + dy * dy + dz * dz - radius_sum * radius_sum

    if c < 0.0:
        # 平方距离与窄相的 sqrt 距离在相切处可能有一位舍入差异。
        # 持续接触必须真的存在，不能仅凭负的平方间隙跳过闭合事件。
        if collide_sphere_sphere(body_a, body_b) is not None:
            return None
        c = 0.0

    if b >= 0.0:
        return None  # 分离或擦过，相切本身不是闭合事件。

    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        # 轨迹与接触球面不相交，不会碰撞
        return None

    sqrt_disc = math.sqrt(discriminant)
    # 较小根 = 首次接触时刻；较大根 = 若穿透后继续运动则会分离的时刻
    # 等价的小根写法，避免近接触时两个相近浮点数相减丢失精度。
    t = 2.0 * c / (-b + sqrt_disc)

    if t < 0.0 or t > max_time:
        return None
    return t


def sphere_ground_toi(
    body: RigidBody,
    ground: GroundPlane,
    max_time: float,
) -> float | None:
    """预测球体与水平地面的接触时刻。

    地面静止且无限大，因此退化为一元一次方程。

    参数
    ----
    body     : 球刚体
    ground   : 地面
    max_time : 只关心 ``[0, max_time]`` 区间内的事件

    返回
    ----
    float | None : 接触时刻（秒）；不适用时返回 None
    """
    if not isinstance(body.geometry, SphereGeometry):
        return None

    gap = body.position[2] - ground.z - body.geometry.radius

    if gap < 0.0:
        # 真实穿透由持续接触求解；间隙为 0 且下降时仍需激活约束。
        return None

    vz = body.linear_velocity[2]
    if vz >= 0.0:
        # 没在下降，不会接触地面
        return None

    t = gap / (-vz)
    if t < 0.0 or t > max_time:
        return None
    return t


def _overlapping(polytope_a: Polytope, polytope_b: Polytope) -> bool:
    """两个多面体**此刻**是否已经互相嵌入。

    为什么需要这个前置判断
    ----------------------
    按 TOI 切分之后，两个物体往往已经压进 ``_CONTACT_OVERLAP``（200 µm）。
    此时"约束轴"的间隙是负的、会被跳过，但**别的轴**仍可能是正的（斜面接触时
    很常见）。于是那条轴算出 ``t = (小间隙 + 200 µm) / 闭合速度`` —— 一个极小
    的正数，又被当成"未来事件"→ 再切一次 → 时间几乎没推进，却多做一次全量
    接触求解（还带着完整的 Baumgarte 修正）。

    实测后果：8 层棱柱堆叠的事件数暴涨、耗时 +160%，峰值穿透反而从 30 mm
    升到 36 mm（多余的求解在往塔里注入位移）。

    判据：只要存在一条间隙非负的轴，就没有严格嵌入；相切仍需检查闭合速度。
    去重后轴只有个位数，这个检查很便宜。
    """
    for axis, _kind, _index_a, _index_b in candidate_axes(polytope_a, polytope_b, with_indices=False):
        if _separation(polytope_a, polytope_b, axis) >= 0.0:
            return False
    return True


def _cached_polytope(body: RigidBody, cache: dict | None) -> Polytope | None:
    """取多面体；给定缓存时同一次 TOI 调用内不重复构造。

    为什么值得缓存：``earliest_toi`` 对每一对物体都要求世界坐标多面体。
    N 个物体就是 N(N-1)/2 对，而每个物体的多面体在其中会被**重建 N-1 次**
    ——8 个物体时同一个物体的顶点被变换了 7 遍。实测堆叠场景的耗时因此翻倍，
    而结果完全一样（同一时刻的姿态是固定的）。
    """
    if cache is None:
        return _polytope(body)
    # 不能用 id(body)：复合体的 PartView 是临时对象，上一对部件释放后地址可能被
    # 下一对复用，而缓存里还留着旧部件的世界多面体——会把 A 的几何当成 B 的。
    # 用对象本身作键会让缓存持有强引用，地址在缓存生命周期内就不再被复用。
    if body not in cache:
        cache[body] = _polytope(body)
    return cache[body]


def _polytope(body: RigidBody) -> Polytope | None:
    """把一个刚体变成世界坐标多面体；不支持的类型返回 ``None``。

    只支持盒与凸包：柱与胶囊的侧面是曲面，SAT 轴集合不成立（面法向不够用），
    硬套会给出偏晚的 TOI——那比不做更糟，因为它会让子步切分"以为算准了"。
    """
    geometry = body.geometry
    if isinstance(geometry, ConvexHullGeometry):
        return polytope_from_hull(geometry, body.position, body.orientation)
    if isinstance(geometry, BoxGeometry):
        return polytope_from_box(geometry.size, body.position, body.orientation)
    return None


def _spin_tip_speed(body: RigidBody) -> float:
    """``|ω| × 包围半径``：物体上任何一点因自转而获得的速度上限。

    这是整个凸包 TOI 的关键界。没有任何解析式能直接给出"旋转的凸包何时碰到
    另一个旋转的凸包"——棱扫过的是一条曲纹面。但"任一点的速度不超过
    ``|ω|R``"是**严格**的，于是可以把它当成间隙的收缩速度上限，
    得到一个**保守**（永不偏晚）的接触时刻。
    """
    omega = body.angular_velocity
    spin = math.sqrt(omega[0] ** 2 + omega[1] ** 2 + omega[2] ** 2)
    spin = getattr(body, "angular_speed_bound", spin)
    if spin <= 0.0:
        return 0.0
    return spin * body.geometry.bounding_radius()


def hull_hull_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """预测两个**盒子/凸包**的接触时刻（分离轴推进，含接触余量）。

    算法：沿 SAT 候选轴逐条求"间隙何时收完"
    ---------------------------------------
    对任意单位轴 ``n``，两个多面体在该轴上的间隙是

        ``g_n = max(a_low - b_high, b_low - a_high)``

    它随时间收缩的速率不超过

        ``闭合速率 ≤ max(0, 侧 · (v_B - v_A)·n) + |ω_A|R_A + |ω_B|R_B``

    第一项是平移沿该轴的投影（侧符号说明是哪一侧的投影给出的间隙），
    后两项是自转——凸包上任意点因自转获得的速度不超过 ``|ω|R``。

    ``t_n = g_n / 闭合速率`` 是这条分离轴消失的时间下界。接触要求所有轴都
    不再分离，所以取所有下界的最大值。纯平移时这就是区间进入时间；有自转时
    仍是安全推进下界，之后重新查询。取最小值会反复切向尚未闭合的另一条轴。

    为什么"保守"在这里是安全的
    -------------------------
    偏早只会让子步切得更细——推进到那一刻、检测、发现没接触、继续推进，
    代价是一两次多余的窄相查询。偏晚则会漏掉切分、让接触在同一时刻联立求解，
    那才是要避免的（牛顿摆会飞出两个球）。所以宁可偏早。

    实际返回值还加了 ``_CONTACT_OVERLAP``，不能把这个含余量的推进时刻等同于
    无余量的严格下界；世界层仍须重查窄相并限制探测工作量。

    对纯平移的情形（不旋转），不计余量时沿正确轴的估计是**精确**的：面-面接近由面法向
    给出精确解，棱-棱接近由叉积轴给出精确解。

    返回值
    ------
    float | None : ``(0, max_time]`` 内的接触时刻；不适用/不会接触/已接触时 None
    """
    if body_a.is_static and body_b.is_static:
        return None

    polytope_a = _cached_polytope(body_a, cache)
    polytope_b = _cached_polytope(body_b, cache)
    if polytope_a is None or polytope_b is None:
        return None

    # 已经嵌在一起 ⇒ 属于持续接触，由求解器推出，不再报未来事件
    if _overlapping(polytope_a, polytope_b):
        return None

    velocity_x = body_b.linear_velocity[0] - body_a.linear_velocity[0]
    velocity_y = body_b.linear_velocity[1] - body_a.linear_velocity[1]
    velocity_z = body_b.linear_velocity[2] - body_a.linear_velocity[2]

    # --- 包围球剪枝 ---
    # 两球的闭合速率同样有上界，若 gap 在窗口内收不完，整对物体直接跳过。
    # 这一步很关键：两个 64 面凸包的候选轴有上千条，逐个算会拖慢整个仿真，
    # 而绝大多数物体对在任一时刻都离得很远。
    dx = body_b.position[0] - body_a.position[0]
    dy = body_b.position[1] - body_a.position[1]
    dz = body_b.position[2] - body_a.position[2]
    center_distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    radius_sum = body_a.geometry.bounding_radius() + body_b.geometry.bounding_radius()
    sphere_gap = center_distance - radius_sum
    if sphere_gap > 0.0:
        speed = math.sqrt(
            velocity_x ** 2 + velocity_y ** 2 + velocity_z ** 2
        ) + _spin_tip_speed(body_a) + _spin_tip_speed(body_b)
        if speed <= _MIN_CLOSING or sphere_gap / speed > max_time:
            return None

    spin_bound = _spin_tip_speed(body_a) + _spin_tip_speed(body_b)
    best: float | None = None

    for axis, _kind, _index_a, _index_b in candidate_axes(polytope_a, polytope_b, with_indices=False):
        gap, side = separation_with_side(polytope_a, polytope_b, axis)

        if gap < 0.0:
            # 仅跳过已重叠的轴，正间隙和相切轴仍可能需要激活接触。
            continue

        closing = max(
            0.0, side * (velocity_x * axis[0]
                         + velocity_y * axis[1]
                         + velocity_z * axis[2])
        ) + spin_bound

        if closing <= _MIN_CLOSING:
            return None  # 存在整个窗口内都不能闭合的分离轴。

        # 多推进 _CONTACT_OVERLAP，让裁剪多边形有面积（见常量说明）
        t = (gap + _CONTACT_OVERLAP) / closing
        if t > max_time:
            return None
        if best is None or t > best:
            best = t

    return best


def hull_ground_toi(
    body: RigidBody,
    ground: GroundPlane,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """盒/凸包落地推进：纯平移使用顶点解，自转使用支撑高度与角动量速度上界。

纯平移返回值是首次接触加 200 微米接触余量；不是无余量的精确 TOI。
有自转时改用 curved_ground_toi：自由转动的 omega 会随姿态变化，不能继续
把首帧顶点瞬时速度当常数。速度上界来自 |L|/min(I)，之后仍须重查窄相。
实际推进包含接触余量和有限工作预算，不把它宣称为任意旋转的精确 CCD。
"""
    # 自由转动时 omega 会随姿态变化，首帧顶点速度外推不再与动力学一致。
    # 支撑高度 + |L| / min(I) 给出整个姿态推进期间可用的速度上界。
    if body.angular_velocity != (0.0, 0.0, 0.0):
        return curved_ground_toi(body, ground, max_time, cache)
    polytope = _cached_polytope(body, cache)
    if polytope is None:
        return None

    vx, vy, vz = body.linear_velocity
    wx, wy, wz = body.angular_velocity
    cx, cy, cz = body.position

    # 有顶点真实穿入地面时，物体已处在持续接触里，不产生未来事件。
    # 恰好相切或仍有微小正间隙则不能跳过：窄相此时还没有穿透约束。
    #
    # 已有真实穿透时整体返回 None，不另报另一侧顶点的事件。
    # 恰好相切的静止物体则由下方的闭合速度判据排除。
    for vertex in polytope.vertices:
        if vertex[2] - ground.z < 0.0:
            return None

    best: float | None = None
    for vertex in polytope.vertices:
        gap = vertex[2] - ground.z

        # 该顶点相对质心的位置（自转绕质心）
        rx = vertex[0] - cx
        ry = vertex[1] - cy
        rz = vertex[2] - cz

        # (ω × r) 的 z 分量
        vertex_vz = vz + (wx * ry - wy * rx)

        if vertex_vz >= -_MIN_CLOSING:
            continue   # 这个顶点不在下降

        # 与 hull_hull_toi 同样的理由：留 200 µm 让接触流形撑得开
        t = (gap + _CONTACT_OVERLAP) / (-vertex_vz)
        if t < 0.0 or t > max_time:
            continue
        if best is None or t < best:
            best = t

    return best


def _rotating_plane_time(sphere, hull, normal, gap: float, max_time: float) -> float:
    """在随多面体转动的分离平面上，界定球心到平面的最早到达时间。

    只用于单段中点积分。令 B=|L|/I_min，r、v 为相对位置和速度。
    在初始坐标系下，逆旋转后的球心为 r + (v - ω×r)t + 余项。
    中点姿态相对初始旋转至多 Bt/2，逆惯量矩阵左右各一次旋转，
    因而 |ω_mid - ω| ≤ B²t。归一化四元数更新的旋转矩阵减去
    一阶项的范数 ≤ (Bt)²/2，平移旋转交叉项 ≤ B|v|t²。
    用合计误差上界解二次式；长窗口和走圆弧的部件沿用原速度界。
    """
    if not isinstance(sphere, RigidBody) or not isinstance(hull, RigidBody):
        return 0.0
    bound = hull.angular_speed_bound
    if bound == 0.0 or bound * max_time > .25 or gap <= 0.0:
        return 0.0
    r = vec3.sub(sphere.position, hull.position)
    v = vec3.sub(sphere.linear_velocity, hull.linear_velocity)
    closing = vec3.dot(normal, vec3.sub(vec3.cross(hull.angular_velocity, r), v))
    error = bound * (1.5 * bound * vec3.length(r) + vec3.length(v))
    # gap - closing*t - error*t² = 0 的正根，按符号避免相消。
    root = math.sqrt(closing * closing + 4.0 * error * gap)
    if closing >= 0.0:
        return 2.0 * gap / (root + closing)
    return (root - closing) / (2.0 * error)


def sphere_hull_toi(
    sphere_body: RigidBody,
    polytope_body: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """预测球与盒子/凸包的接触时刻（保守）。

    球退化成"点 + 半径"：先求球心到多面体表面的最近距离，再沿该处的法向
    看它收得多快。凸包的自转同样用 ``|ω|R`` 作为上界。
    """
    polytope = _cached_polytope(polytope_body, cache)
    if polytope is None:
        return None

    point, distance, normal = closest_point_on_polytope(
        polytope, sphere_body.position
    )
    # distance 为负表示球心在多面体内部
    gap = distance - sphere_body.geometry.radius
    if gap < 0.0:
        # 世界多面体查询与窄相的局部查询可能在相切处有舍入差异。
        # 只有窄相确实生成了持续接触，才可以把这个事件交给它处理。
        collide = collide_sphere_box if isinstance(polytope_body.geometry, BoxGeometry) else collide_sphere_hull
        if collide(sphere_body, polytope_body) is not None:
            return None
        gap = 0.0

    relative_x = sphere_body.linear_velocity[0] - polytope_body.linear_velocity[0]
    relative_y = sphere_body.linear_velocity[1] - polytope_body.linear_velocity[1]
    relative_z = sphere_body.linear_velocity[2] - polytope_body.linear_velocity[2]

    # 法向指向多面体外部（朝球），间隙收缩 = 球沿 -normal 靠近
    approach = -(
        relative_x * normal[0] + relative_y * normal[1] + relative_z * normal[2]
    )
    closing = max(0.0, approach) + _spin_tip_speed(polytope_body)
    if closing <= _MIN_CLOSING:
        return None

    t = gap / closing
    if t > max_time:
        return None
    if polytope_body.angular_speed_bound == 0.0:
        return t

    # 同一对的两个时间下界取较大者。先判断无余量的窗口，再计算探测时刻，
    # 避免余量把窗口末尾的真实撞击直接排除。全场仍由所有候选取最小值。
    if _rotating_plane_time(sphere_body, polytope_body, normal, gap, max_time) > max_time:
        return None
    probe_gap = gap + min(_CONTACT_OVERLAP, .001 * sphere_body.geometry.radius)
    probe = max(probe_gap / closing,
                _rotating_plane_time(sphere_body, polytope_body, normal, probe_gap, max_time))
    return min(max_time, probe)


def curved_pair_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """含柱/胶囊的物体对：GJK 距离 + **保守推进**（永不偏晚）。

    为什么曲面不能用 SAT 那套
    ------------------------
    SAT 的前提是"有限条候选轴"：多面体的棱与面能生成这几条轴，曲面生成不了
    （柱的侧面有无穷多条法向）。硬凑一个有限集会给出**偏晚**的 TOI，而偏晚
    等于漏切分——牛顿摆会一次飞出两个球。

    这里改用间隙收缩速率的严格上界：

        gap(t) ≥ gap - ( max(0, (v_B - v_A)·n) + |ω_A|R_A + |ω_B|R_B ) · t

    右边括号里是"任何一点的相对速度沿法向投影"的上界（自转对一个点的贡献
    不超过 ``|ω|R``）。于是 ``t = gap / closing`` 一定**不晚于**真实接触时刻，
    属于"保守"一档：偏早只会多重切一刀，代价是一两次多余的窄相查询。

    对称性
    ------
    ``distance`` 对称、``(v_B - v_A)·n`` 交换后符号同时翻转，所以
    ``curved_pair_toi(a, b)`` 与 ``curved_pair_toi(b, a)`` 逐位相等——
    能力表测试会检查这一点。
    """
    gap, point_a, point_b, simplex = _gjk.distance(body_a, body_b, source="toi")
    delta = vec3.sub(point_b, point_a)
    length = vec3.length(delta)
    normal = None
    if gap == 0.0:
        # GJK 的零距离还包括其容差内的正间隙。只有真实穿透才能交给持续接触。
        penetration = _gjk.penetration(body_a, body_b, simplex)
        if penetration is not None:
            normal, depth = penetration
            if depth > 0.0:
                return None
        gap = length
    if length > 1e-12:
        normal = vec3.scale(delta, 1.0 / length)

    relative_x = body_b.linear_velocity[0] - body_a.linear_velocity[0]
    relative_y = body_b.linear_velocity[1] - body_a.linear_velocity[1]
    relative_z = body_b.linear_velocity[2] - body_a.linear_velocity[2]

    # 法向是 A→B，所以"接近"是相对速度在 -n 上的投影
    if normal is None:
        # 退化相切、见证点重合且 EPA 无法建四面体时，不能直接宣布无事件。
        # 用相对速度模长作保守探测上界，随后重新查询；事件预算仍限制工作量。
        approach = math.sqrt(relative_x**2 + relative_y**2 + relative_z**2)
    else:
        approach = -(relative_x * normal[0] + relative_y * normal[1] + relative_z * normal[2])
    closing = max(0.0, approach) + _spin_tip_speed(body_a) + _spin_tip_speed(body_b)
    if closing <= _MIN_CLOSING:
        return None

    # 多推进一点穿透，让窄相能报出"真实穿透"（见 _CONTACT_OVERLAP 的说明）
    t = (gap + _CONTACT_OVERLAP) / closing
    if t < 0.0 or t > max_time:
        return None
    return t


def curved_ground_toi(
    body: RigidBody,
    ground: GroundPlane,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """支撑点最低高度 + 保守推进：柱/胶囊的专属解，也是所有未登记几何的兜底。

    最低点用 ``support(-Z)`` 直接取到（对柱是端面圆周上的精确最低点，对胶囊
    是端球底部，对圆锥/圆台/椭球/球冠同理），所以**间隙是精确的**；不确定的
    只有"它下降得多快"，用 ``max(0, -v_z) + |ω|R`` 作为上界，因此整体是保守估计。

    这个函数不假设任何具体形状，只依赖 ``support()``，所以圆锥、圆台、椭球、
    球冠不用再各写一个 TOI。保守只意味着"可能提前一点点切分"，不会漏碰撞。
    """
    lowest = support_world(body, (0.0, 0.0, -1.0))
    gap = lowest[2] - ground.z
    if gap < 0.0:
        return None

    closing = max(0.0, -body.linear_velocity[2]) + _spin_tip_speed(body)
    if closing <= _MIN_CLOSING:
        return None

    t = (gap + _CONTACT_OVERLAP) / closing
    if t < 0.0 or t > max_time:
        return None
    return t


def _omega_bound(body: RigidBody, max_time: float) -> float:
    """固定世界角动量段取 |L| / I_min。冲量后随新查询重算。

    若角速度与角动量平行，绕主轴的自由转动不改变角速度，中点积分也
    保持这个解。此时使用恒定转速，避免细长哑铃的最小惯量导致大量空探测。
    """
    if body.is_static or max_time <= 0.0:
        return 0.0
    omega = body.angular_velocity
    if vec3.cross(omega, body.angular_momentum) == (0.0, 0.0, 0.0):
        return vec3.length(omega)
    return body.angular_speed_bound


def _compound_conservative_toi(
    view_a, view_b, omega_a: float, omega_b: float, max_time: float
) -> float | None:
    """旋转部件的圆弧轨迹相对切线近似的保守推进时刻。

    部件中心绕父质心走半径 rho 的圆弧。切到 v + omega×r 当常速度会丢掉
    二阶量；但任意表面点相对父质心的速度不超过 ``omega*(rho + R)``，于是用
    当前间隙除以闭合速度上界得到无余量的时间下界。实际返回值在分子
    加入 200 µm 接触余量，探测可能晚于首次相切，仍需窄相确认。
    """
    if omega_a <= 0.0 and omega_b <= 0.0:
        return None
    if isinstance(view_a.geometry, CompoundGeometry) or isinstance(view_b.geometry, CompoundGeometry):
        return None
    gap, point_a, point_b, _simplex = _gjk.distance(view_a, view_b, source="compound")
    if gap <= 0.0:
        return None
    delta = vec3.sub(point_b, point_a)
    length = vec3.length(delta)
    if length <= 1e-12:
        return None
    normal = vec3.scale(delta, 1.0 / length)

    com_a = getattr(view_a, "com_velocity", view_a.linear_velocity)
    com_b = getattr(view_b, "com_velocity", view_b.linear_velocity)
    relative = vec3.sub(com_b, com_a)
    approach = -(
        relative[0] * normal[0]
        + relative[1] * normal[1]
        + relative[2] * normal[2]
    )
    orbit_a = getattr(view_a, "orbit_radius", 0.0)
    orbit_b = getattr(view_b, "orbit_radius", 0.0)
    closing = (
        max(0.0, approach)
        + omega_a * (orbit_a + view_a.geometry.bounding_radius())
        + omega_b * (orbit_b + view_b.geometry.bounding_radius())
    )
    if closing <= _MIN_CLOSING:
        return None
    t = (gap + _CONTACT_OVERLAP) / closing
    if t < 0.0 or t > max_time:
        return None
    return t


def compound_pair_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """复合体参与的一对刚体：逐部件对预测，取**最小**时刻。

    取最小是对的：任何一对部件先碰上，那次碰撞就是真实事件，必须在那一刻
    切开子步。取错了（比如取首个非空结果）会让后发生的部件碰撞被提前处理，
    表现为"还没接触就被弹开"。

    部件速度用 ``v + ω × r`` 换算（见 ``body.PartView``）。用整体质心速度会
    得出"旋转中的哑铃没有接近"——高速自转的复合体就会穿模。但瞬时的
    ``ω × r`` 只切线近似圆弧轨迹，二阶误差仍会漏碰撞；这里再用
    ``ω·(ρ + R)`` 的保守上界兜底，取两者更早的时刻。

    空探测只消耗推进预算。含接触余量的探测时刻不保证早于首次相切。
    """
    earliest: float | None = None
    window = max_time
    omega_a = _omega_bound(body_a, max_time)
    omega_b = _omega_bound(body_b, max_time)
    batch = _gjk.query_scope.get()
    record = getattr(batch.observer, "part_minimum", None) if batch is not None else None

    for _index_a, view_a in iter_parts(body_a):
        for _index_b, view_b in iter_parts(body_b):
            t = _dispatch_toi(view_a, view_b, window, cache)
            conservative = _compound_conservative_toi(
                view_a, view_b, omega_a, omega_b, window
            )
            if conservative is not None and (t is None or conservative < t):
                t = conservative
            if t is not None and (earliest is None or t < earliest):
                earliest = t
                if record is not None:
                    record(body_a, _index_a, body_b, _index_b, t)
                window = t    # 窗口收窄：后续只关心更早的事件

    return earliest


def _compound_conservative_ground_toi(
    view, omega: float, ground: GroundPlane, max_time: float
) -> float | None:
    """法向固定为 +Z，沿用物体对的转速界和 200 µm 探测余量。"""
    if omega <= 0.0 or isinstance(view.geometry, CompoundGeometry):
        return None
    lowest = support_world(view, (0.0, 0.0, -1.0))
    gap = lowest[2] - ground.z
    if gap < 0.0:
        return None
    com_v = getattr(view, "com_velocity", view.linear_velocity)
    orbit = getattr(view, "orbit_radius", 0.0)
    closing = max(0.0, -com_v[2]) + omega * (orbit + view.geometry.bounding_radius())
    if closing <= _MIN_CLOSING:
        return None
    t = (gap + _CONTACT_OVERLAP) / closing
    if t < 0.0 or t > max_time:
        return None
    return t


def compound_ground_toi(
    body: RigidBody,
    ground: GroundPlane,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """复合体与地面：逐部件预测，取最早时刻（含旋转保守上界）。"""
    earliest: float | None = None
    window = max_time
    omega = _omega_bound(body, max_time)

    for _index, view in iter_parts(body):
        t = ground_toi(view, ground, window, cache)
        conservative = _compound_conservative_ground_toi(view, omega, ground, window)
        if conservative is not None and (t is None or conservative < t):
            t = conservative
        if t is not None and (earliest is None or t < earliest):
            earliest = t
            window = t

    return earliest


def may_collide(body_a: RigidBody, body_b: RigidBody, max_time: float) -> bool:
    """包围球层面的**精确**拒绝：这对物体在 ``max_time`` 内不可能相碰。

    为什么这层剪枝值得单独写
    ------------------------
    ``earliest_toi`` 是 O(N²) 的：N 个物体就是 N(N-1)/2 对，每一对都可能去算
    "球心到多面体最近点"（要遍历所有面、还要做多边形投影）。56 个物体的堆积
    场景里，单次子步有 1 534 对，其中绝大多数相隔很远、**根本不可能在这一子步里
    碰上**，却在做完整的最近点计算。剖析显示它是单步耗时的 98%（见
    ``Code/README.md`` 的"性能"一节与 ``docs/experiments/02_broadphase.md`` 的耗时
    拆解）。

    判据是严格的：物体各自被包围球包住，包围球都不相交 ⇒ 物体必然不接触。
    而包围球**不旋转**，球心距离的变化速率不超过相对平动速度
    ``|Δv|``。于是"``R_a + R_b + |Δv|·t`` 仍然小于球心距"就意味着到 ``t`` 为
    止都不可能有事件。这里连 ``sqrt`` 都不做：用 L1 范数作 ``|Δv|`` 的上界，
    再比较平方。

    这一步不会改变任何结果，只是把"算不出来的拒绝"提前成"一眼看得出"。
    """
    pa = body_a.position
    pb = body_b.position
    dx = pb[0] - pa[0]
    dy = pb[1] - pa[1]
    dz = pb[2] - pa[2]
    distance_sq = dx * dx + dy * dy + dz * dz

    reach = body_a.geometry.bounding_radius() + body_b.geometry.bounding_radius()
    va = body_a.linear_velocity
    vb = body_b.linear_velocity
    # L1 ≥ L2，所以它是相对速度的严格上界，不需要开方
    relative_speed = (
        abs(vb[0] - va[0]) + abs(vb[1] - va[1]) + abs(vb[2] - va[2])
    )
    limit = reach + relative_speed * max_time
    return distance_sq <= limit * limit


def body_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """两个刚体之间的接触时刻（按几何类型分派）。

    球-球走精确的一元二次方程；含球的其他组合走"最近点 + 法向"；其余走
    ``hull_hull_toi`` 的分离轴推进。部分路径包含接触余量，不能据此声称全流程
    严格不漏碰撞；旋转地面查询等近似边界仍须单独验证。

    进入分派前先做一次包围球拒绝（:func:`may_collide`）——它不改结果，只把
    绝大多数"隔着半个场景"的物体对挡在外面。
    """
    if not may_collide(body_a, body_b, max_time):
        return None
    return _dispatch_toi(body_a, body_b, max_time, cache)


def _sphere_pair_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """``sphere_sphere_toi`` 的表格化包装（它不需要 cache，签名对齐而已）。"""
    return sphere_sphere_toi(body_a, body_b, max_time)


#: 物体对 TOI 分派表。键按 :func:`capabilities.pair_key` 排序，与能力矩阵同一套
#: 写法；值是 ``(函数, 球是否必须在第一个参数)``。
#:
#: 表里只放有**专属推导**的组合：球的一元二次、球到多面体的最近点、多面体之间的
#: SAT 轴推进。其余（柱、胶囊、圆锥、圆台、椭球、球冠）统一走
#: ``curved_pair_toi``——GJK 距离 + 保守推进，只依赖支撑映射，所以加图元不写代码。
#:
#: 第二个元素不能省：``sphere_hull_toi`` 的推导以球为第一人称（球心到多面体最近
#: 点），参数顺序反了不会报错，会算出一个错误的间隙——这正是最该被表格钉住的那类
#: 隐含前提。
_PAIR_TOI_DISPATCH = {
    ("sphere", "sphere"): (_sphere_pair_toi, False),
    ("sphere", "box"): (sphere_hull_toi, True),
    ("sphere", "hull"): (sphere_hull_toi, True),
    ("box", "box"): (hull_hull_toi, False),
    ("box", "hull"): (hull_hull_toi, False),
    ("hull", "hull"): (hull_hull_toi, False),
}


def _dispatch_toi(
    body_a: RigidBody,
    body_b: RigidBody,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """查表分派，**不做**包围球预判；表里没有的组合一律走保守推进。

    单独拆出来是给 :func:`earliest_toi` 用的：那里已经把包围球判断内联进了内层
    循环（省掉一次函数调用），再走一遍 :func:`may_collide` 属于重复计算。
    所以这里的类型查表用 O(1) 的精确类型字典，而不是线性 ``isinstance`` 扫描。
    """
    kind_a = capabilities.kind_of_exact(body_a.geometry)
    kind_b = capabilities.kind_of_exact(body_b.geometry)
    if kind_a is None or kind_b is None:
        raise TypeError(
            f"几何类型未登记到能力矩阵，无法分派 TOI："
            f"{type(body_a.geometry).__name__} / {type(body_b.geometry).__name__}"
        )

    if kind_a == "compound" or kind_b == "compound":
        return compound_pair_toi(body_a, body_b, max_time, cache)

    entry = _PAIR_TOI_DISPATCH.get(capabilities.pair_key(kind_a, kind_b))
    if entry is None:
        return curved_pair_toi(body_a, body_b, max_time, cache)

    handler, sphere_first = entry
    if sphere_first and kind_a != "sphere":
        return handler(body_b, body_a, max_time, cache)
    return handler(body_a, body_b, max_time, cache)


def _sphere_ground_toi(
    body: RigidBody,
    ground: GroundPlane,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """``sphere_ground_toi`` 的表格化包装（它不需要 cache，签名对齐而已）。"""
    return sphere_ground_toi(body, ground, max_time)


#: 地面 TOI 分派表：几何种类 -> 处理函数。
#:
#: 与窄相的地面分派表同一套思路，表里只放**有精确解**的几何：
#:
#: - 球：一元一次（``z_center - r`` 线性下降），精确
#: - 盒 / 凸包：顶点做直线运动，取各顶点到达地面的最早时刻，精确
#: - 柱 / 胶囊：最低点解析、下降速度取上界，保守
#:
#: 表里没有的种类走 ``curved_ground_toi``：它只依赖 ``support(-Z)`` 与
#: ``|ω|R``，不假设任何具体形状，所以圆锥、圆台、椭球、球冠天然可用。
#: 保守只意味着"可能提前切分"，不会漏碰撞。
_GROUND_TOI_DISPATCH = {
    "sphere": _sphere_ground_toi,
    "box": hull_ground_toi,
    "hull": hull_ground_toi,
    "cylinder": curved_ground_toi,
    "capsule": curved_ground_toi,
}


def ground_toi(
    body: RigidBody,
    ground: GroundPlane,
    max_time: float,
    cache: dict | None = None,
) -> float | None:
    """刚体与地面的接触时刻（查表；未登记的几何走保守支撑点解）。"""
    if isinstance(body, RigidBody):
        # A COM-centred bounding sphere encloses every orientation, so no angular
        # approximation is needed for this rejection. Re-query after impulses as
        # usual. PartView centres follow arcs rather than straight COM motion;
        # they deliberately retain the detailed path.
        lowest_bound = body.position[2] - body.bounding_radius
        fall = max(0.0, -body.linear_velocity[2]) * max_time
        if lowest_bound > ground.z + fall:
            return None
    if isinstance(body.geometry, CompoundGeometry):
        return compound_ground_toi(body, ground, max_time, cache)

    handler = _GROUND_TOI_DISPATCH.get(capabilities.kind_of(body.geometry))
    if handler is None:
        return curved_ground_toi(body, ground, max_time, cache)
    return handler(body, ground, max_time, cache)


class TOIEvent(NamedTuple):
    """一次预测推进及其物体对；是否真的接触要由推进后的窄相确认。"""

    time: float
    label: str
    body_a: int
    body_b: int


def earliest_toi_event(
    bodies: list[RigidBody],
    ground: GroundPlane | None,
    max_time: float,
    pairs: list[tuple[int, int]] | None = None,
    *,
    previous_contacts: set[tuple[int, int]] | None = None,
    slop: float = 0.0,
    prediction_cache=None,
) -> TOIEvent | None:
    """找出整个场景中最早发生的接触事件。

    参数
    ----
    bodies   : 刚体列表
    ground   : 地面；None 表示自由空间
    max_time : 时间窗口（秒）
    pairs    : 可选候选对。给定后只检查这些对——由宽阶段把 AABB 按"本子步最大
               位移"膨胀后给出，是**超集**（不会漏事件），但把 O(N²) 降成了 O(邻居)。
               为 ``None`` 时退化为全枚举，供单元测试与小型场景使用。
    previous_contacts : 子步内曾确认的物体对，仅影响非完全弹性球的再次探测容差。
    slop : 回撞允许的接触余量上限（米）。默认 0，球的独立查询仍返回解析时刻。

    返回
    ----
    TOIEvent；除时间/描述外保留物体对索引，供推进后确认实际接触。
    没有任何事件时返回 None。

    为什么内层要摊平
    ----------------
    未给候选对的兼容路径全枚举 O(N²)；正常世界流程只遍历扫掠宽阶段给出的候选。
    两种路径都把位置、速度、半径、静态标记预先摊平，避免内层重复属性访问。
    """
    best_time: float | None = None
    best_label = ""
    best_pair = (-1, -1)

    count = len(bodies)
    # 同一次调用内复用世界坐标多面体：每对物体都要用，重建 N-1 次是浪费
    cache: dict = {}

    # 内层循环的摊平数据（见上面"为什么内层要摊平"）
    flat = [
        (
            body.position[0], body.position[1], body.position[2],
            body.linear_velocity[0], body.linear_velocity[1], body.linear_velocity[2],
            body.bounding_radius,
            body.is_static,
        )
        for body in bodies
    ]

    if ground is not None:
        for index, body in enumerate(bodies):
            if body.is_static:
                continue
            t = (ground_toi(body, ground, max_time, cache) if prediction_cache is None else
                 prediction_cache.ground(index, body, ground, max_time, cache, ground_toi))
            if (t is not None and previous_contacts and (-1, index) in previous_contacts
                    and isinstance(body.geometry, SphereGeometry)
                    and max(body.restitution, ground.restitution) < 1.0):
                overlap = min(_CONTACT_OVERLAP, slop, .001 * body.geometry.radius)
                t = min(max_time, t + overlap / -body.linear_velocity[2])
            if t is not None and (best_time is None or t < best_time):
                best_time = t
                best_label = f"地面 <-> '{body.name}'"
                best_pair = (-1, index)

    if pairs is None:
        candidate_iter = (
            (i, j) for i in range(count) for j in range(i + 1, count)
        )
    else:
        candidate_iter = pairs

    for i, j in candidate_iter:
        xi, yi, zi, vxi, vyi, vzi, ri, static_i = flat[i]
        xj, yj, zj, vxj, vyj, vzj, rj, static_j = flat[j]
        if static_i and static_j:
            continue

        # 已经找到更早的事件时，窗口收窄，剪枝更狠
        window = max_time if best_time is None else (
            best_time if best_time < max_time else max_time
        )

        # 包围球拒绝（同 may_collide，但内联以省掉 N² 次函数调用）
        dx = xj - xi
        dy = yj - yi
        dz = zj - zi
        limit = ri + rj + (
            abs(vxj - vxi) + abs(vyj - vyi) + abs(vzj - vzi)
        ) * window
        if dx * dx + dy * dy + dz * dz > limit * limit:
            continue

        t = (_dispatch_toi(bodies[i], bodies[j], window, cache) if prediction_cache is None else
             prediction_cache.pair(i, j, bodies[i], bodies[j], window, cache, _dispatch_toi))
        if (t is not None and previous_contacts and (i, j) in previous_contacts
                and isinstance(bodies[i].geometry, SphereGeometry)
                and isinstance(bodies[j].geometry, SphereGeometry)
                and max(bodies[i].restitution, bodies[j].restitution) < 1.0):
            # 非弹性堆积会在极小间隙内反复回撞。只给该对加有界的接触余量，
            # 不越过最近点，且在与其他物体对取最小值之前完成计算。
            dv = (vxj - vxi, vyj - vyi, vzj - vzi)
            speed = vec3.length(dv)
            closest = -(dx * dv[0] + dy * dv[1] + dz * dv[2]) / (speed * speed)
            overlap = min(_CONTACT_OVERLAP, slop, .001 * min(ri, rj))
            t = min(max_time, max(t, closest), t + overlap / speed)
        if t is not None and (best_time is None or t < best_time):
            best_time = t
            best_label = f"'{bodies[i].name}' <-> '{bodies[j].name}'"
            best_pair = (i, j)

    if best_time is None:
        return None
    return TOIEvent(best_time, best_label, *best_pair)


def earliest_toi(
    bodies: list[RigidBody],
    ground: GroundPlane | None,
    max_time: float,
    pairs: list[tuple[int, int]] | None = None,
) -> tuple[float, str] | None:
    """兼容原来的二元组查询接口；世界推进使用带物体对身份的结构化结果。"""
    event = earliest_toi_event(bodies, ground, max_time, pairs)
    return None if event is None else (event.time, event.label)
