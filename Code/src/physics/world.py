# -*- coding: utf-8 -*-
"""物理世界：外力、接触速度约束、CCD 与独立几何纠正。

每个子步先积分线速度与世界角动量，再按碰撞事件推进位姿、求解速度约束。
位姿旋转采用固定世界角动量的中点积分；子步结束后执行一次 split-impulse
几何纠正。完整 step 结束才清空外力/力矩，防止多子步重复或少算载荷。
保守探测与真实接触事件分别限额；无法完成 CCD 时明确抛出异常。
"""

from __future__ import annotations

import math

from ..mathutils import quaternion as quat
from ..mathutils import vec3
from ..scene.scene_spec import SceneSpec, SimulationSpec
from .gjk import QueryBatch, query_scope
from .body import RigidBody, make_ground_proxy
from .broadphase import BruteForceBroadphase, SpatialHashBroadphase, world_aabb
from .contact import GROUND_BODY
from .islands import EventIslands, IslandTracker
from .narrowphase import (
    GroundPlane,
    detect_contacts,
    detect_pair,
    is_supported,
    supported_pair,
)
from .solver import SequentialImpulseSolver
from .sleep import SleepManager, SleepSettings
from .toi import earliest_toi_event
from .validate import find_initial_overlaps, format_violations

#: 小于该时长（秒）的剩余时间不再切分，直接推进。
_MIN_TIME = 1e-12

#: 越过预测接触时刻的微小提前量（秒）。
#: 窄相只有在**真实穿透**时才报告接触，所以必须略微越过接触时刻，
#: 让穿透量变成一个可被浮点数表示的正值。1e-8 秒在 20 m/s 下只有 0.2 微米。
_TOI_NUDGE = 1e-8

# 保守预测可能需要多次推进才真正接触，不能把这些探测都扣作碰撞事件。
# 单独限制探测工作量，耗尽时明确停止，避免退化查询死循环。
_MIN_TOI_ADVANCE_BUDGET = 64


def _snap_integer(value: float) -> float | int:
    """消除时间换算在整数边界的舍入误差，如 0.29 × 100 略小于 29。"""
    nearest = round(value)
    return nearest if abs(value - nearest) <= 4 * math.ulp(value) else value


class CollisionStepError(RuntimeError):
    """CCD 预算不足，子步未完成。状态已部分推进，调用者应停止并重新加载场景。"""


class PhysicsWorld:
    """一个独立的物理仿真世界。"""

    __slots__ = (
        "bodies",
        "ground",
        "simulation",
        "solver",
        "broadphase",
        "time",
        "step_count",
        "last_event_count",
        "last_probe_count",
        "last_candidate_count",
        "profiler",
        "event_island_mode", "event_island_stats", "sleep", "gjk_queries",
        "islands_enabled", "island_tracker", "last_island_stats", "_island_manifolds",
        "_ground_proxy",
        "_name_to_index",
    )

    def __init__(
        self,
        bodies: list[RigidBody],
        ground: GroundPlane | None,
        simulation: SimulationSpec,
    ) -> None:
        """直接构造物理世界。

        一般不建议手工调用，用 ``from_scene`` 更方便。

        参数
        ----
        bodies     : 刚体列表
        ground     : 地面；None 表示自由空间
        simulation : 仿真参数（步长、迭代次数等）
        """
        self.bodies = list(bodies)
        self.ground = ground
        self.simulation = simulation
        self.solver = SequentialImpulseSolver(
            iterations=simulation.iterations,
            baumgarte=simulation.baumgarte,
            slop=simulation.slop,
            restitution_threshold=simulation.restitution_threshold,
            warm_start=simulation.warm_start,
        )
        # 宽阶段：决定"哪些物体对需要送进窄相"
        if simulation.broadphase == "brute":
            self.broadphase = BruteForceBroadphase()
        else:
            cell = simulation.broadphase_cell_size
            self.broadphase = SpatialHashBroadphase(
                bodies=self.bodies if self.bodies else None,
                cell_size=cell if cell > 0.0 else None,
            )

        self.time = 0.0
        self.step_count = 0
        #: 最近一个子步内由窄相确认的 TOI 接触事件数（不含尚未接触的保守探测）
        self.last_event_count = 0
        #: 最近一个子步内的预测推进次数，包含未确认的空探测
        self.last_probe_count = 0
        #: 最近一次宽阶段产生的候选对数（用于诊断与加速比分析）
        self.last_candidate_count = 0
        #: 可选性能采集器；None 时 CCD 路径不产生任何额外调用
        self.profiler = None
        #: P4-B3 近似睡眠独立于 B1 统计和 B2 事件求解，默认关闭
        self.gjk_queries = None
        self.sleep = None
        self.event_island_mode = "off"
        self.event_island_stats = None
        self.islands_enabled = False
        self.island_tracker = IslandTracker()
        self.last_island_stats = None
        self._island_manifolds = []
        self._ground_proxy = make_ground_proxy()
        self._name_to_index = {b.name: i for i, b in enumerate(self.bodies)}

    def __setstate__(self, state):
        """旧版 slots 快照没有采集器、优化开关和岛状态。兼容加载且保留新版状态。"""
        attrs, slots = state
        for key, value in (attrs or {}).items():
            setattr(self, key, value)
        for key, value in slots.items():
            setattr(self, key, value)
        for key, value in (("profiler", None), ("last_probe_count", 0), ("sleep", None),
                           ("gjk_queries", None), ("event_island_mode", "off"), ("event_island_stats", None),
                           ("islands_enabled", False), ("last_island_stats", None),
                           ("_island_manifolds", [])):
            if key not in slots:
                setattr(self, key, value)
        if "island_tracker" not in slots:
            self.island_tracker = IslandTracker()
        for flag in ("opt_a1", "opt_a2", "opt_a3"):
            if not hasattr(self.solver, flag):
                setattr(self.solver, flag, False)
        if not hasattr(self.solver.contacts, "stats"):
            self.solver.contacts.stats = None

    def configure_broadphase(self, *, d1=False, d2=False, collect=False, reuse_neighbours=True):
        """P4-D 只作用于空间哈希，保留 brute 作为独立全枚举对照。"""
        if isinstance(self.broadphase, SpatialHashBroadphase):
            self.broadphase.configure(d1=d1, d2=d2, collect=collect,
                                      reuse_neighbours=reuse_neighbours)

    def configure_gjk(self, *, c1=False, c2=False, observer=None):
        """C1 等价内核、C2 物理步内距离复用。诊断回调不参与无插桩计时。"""
        self.gjk_queries = QueryBatch(c1, c2, observer) if c1 or c2 or observer else None

    def configure_sleep(self, settings: SleepSettings | None = None):
        """启用整岛睡眠。传入 None 恢复默认全局求解并丢弃计时状态。"""
        if settings is not None and not isinstance(settings, SleepSettings):
            raise TypeError("expected SleepSettings or None")
        self.sleep = SleepManager(settings) if settings is not None else None

    def _moving_bodies(self):
        if self.sleep is None or not self.sleep.sleepers:
            return self.bodies
        return (b for i, b in enumerate(self.bodies) if i not in self.sleep.sleepers)

    def _solver_contacts(self, pairs=None):
        contacts = self._current_contacts(pairs)
        return contacts if self.sleep is None else self.sleep.active_contacts(self, contacts)

    def configure_event_islands(self, mode="off", *, collect=False):
        """B2 只作用于确认 TOI 后的速度迭代。工作量统计可独立关闭。"""
        if mode not in ("off", "build", "shadow", "local"):
            raise ValueError(f"unknown event island mode: {mode}")
        self.event_island_mode = mode
        self.event_island_stats = (dict(events=0, components=0, constraints=0,
                                        outside_affected=0, safe_to_skip=0, skipped=0)
                                   if collect else None)

    # -- 构建 -------------------------------------------------------------

    @classmethod
    def from_scene(cls, scene: SceneSpec) -> "PhysicsWorld":
        """从场景描述构建物理世界。

        参数
        ----
        scene : 已解析的场景（必须包含 ``simulation`` 段且 ``enabled=true``）

        异常
        -----
        ValueError : 未启用仿真，或场景中存在当前窄相尚不支持的几何体。
        """
        sim = scene.simulation
        if not sim.enabled:
            raise ValueError(
                f"场景 '{scene.name}' 没有启用物理仿真；"
                f"请在 JSON 中加入 \"simulation\": {{\"enabled\": true, ...}}"
            )

        bodies: list[RigidBody] = []
        for spec in scene.objects:
            if not is_supported(spec.geometry):
                raise ValueError(
                    f"物体 '{spec.name}' 的几何类型 {spec.geometry.type_name!r} "
                    f"暂未被窄相支持。实际覆盖范围请以 capabilities.py 的能力表为准。"
                )
            bodies.append(RigidBody.from_object_spec(spec))

        # 物体对层面的校验：单个几何体都被支持，不代表任意**组合**都被支持。
        # 能力表当前覆盖全部 10 种几何的物体对与地面组合；保留这一层检查，
        # 以便将来加入"单独支持、组合未支持"的几何时
        # 能在加载阶段就拦下，而不是让物体在仿真里静默穿过彼此。
        #
        # 判据用**包围球是否相交**：不相交 ⇒ 必然不接触，可以放行；
        # 相交却无实现时才报错。这样"同一场景里放两个永远不会相遇的物体"仍然可运行。
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                body_i, body_j = bodies[i], bodies[j]
                if supported_pair(body_i.geometry, body_j.geometry):
                    continue
                delta = vec3.sub(body_j.position, body_i.position)
                reach = body_i.bounding_radius + body_j.bounding_radius
                if vec3.length_squared(delta) > reach * reach:
                    continue
                raise ValueError(
                    f"物体 '{body_i.name}'（{body_i.geometry.type_name}）与 "
                    f"'{body_j.name}'（{body_j.geometry.type_name}）之间"
                    f"的碰撞尚未实现，请暂时避免让它们互相接触。"
                )

        ground = GroundPlane(
            z=sim.ground_z,
            friction=sim.ground_friction,
            restitution=sim.ground_restitution,
        )
        world = cls(bodies, ground, sim)
        world.validate_initial_state()
        return world

    # -- 初始状态校验 -----------------------------------------------------

    def validate_initial_state(self) -> None:
        """检查仿真开始时是否存在物体互相嵌入。

        为什么必须拦下来
        ----------------
        初始就嵌入的接触会在第一个子步**同时生效**，求解器只能给出
        "整体同时变形"的解——那对应软材料的物理。对硬物，正确行为是
        接触按时间先后逐个传递。实测仅一微米的重叠就会让三球对撞的结果
        从 ``[0,0,3]`` 跳到 ``[-1,2,2]``。

        异常
        -----
        ValueError : 存在超过 ``overlap_tolerance`` 的初始穿透，
                     且场景没有显式声明 ``allow_initial_overlap``。
        """
        if self.simulation.allow_initial_overlap:
            return

        violations = find_initial_overlaps(
            self.bodies, self.ground, self.simulation.overlap_tolerance
        )
        if violations:
            raise ValueError(format_violations(violations))

    # -- 索引解析 ---------------------------------------------------------

    def get_body(self, index: int) -> RigidBody:
        """把接触流形里的物体索引解析成刚体。

        ``GROUND_BODY(-1)`` 返回静态替身，使求解器无需为地面写分支。
        """
        if index == GROUND_BODY:
            return self._ground_proxy
        return self.bodies[index]

    def body_by_name(self, name: str) -> RigidBody:
        """按名字取刚体，便于测试脚本定位对象。"""
        return self.bodies[self._name_to_index[name]]

    # -- 单步 -------------------------------------------------------------

    def _integrate_velocities(self, h: float) -> None:
        """给动态物体加重力并施加阻尼（显式欧拉的一步）。

        静态物体速度恒为 0，不受重力影响。

        阻尼用指数衰减 ``v *= exp(-k*h)`` 而不是 ``v -= k*v*h``：
        指数形式与步长解耦（改变 dt 不会改变衰减速率），且在 k 很大时
        也不会把速度减成负数。

        为什么需要阻尼
        --------------
        理想刚性球在水平面上**纯滚动**时，接触点速度恰好为零，摩擦冲量为零，
        于是球会以恒定速度永远滚下去。真实世界之所以会停，是滚动阻力起作用。
        这里用角速度衰减近似它：角速度掉了之后纯滚动被破坏、开始打滑，
        摩擦自然就会把平动也刹住——效果与真实滚动阻力一致。
        """
        gx, gy, gz = self.simulation.gravity
        linear_decay = math.exp(-self.simulation.linear_damping * h)
        angular_decay = math.exp(-self.simulation.angular_damping * h)

        for body in self._moving_bodies():
            if body.is_static:
                continue
            body.linear_velocity = (
                (body.linear_velocity[0] + (gx + body.force[0] * body.inv_mass) * h) * linear_decay,
                (body.linear_velocity[1] + (gy + body.force[1] * body.inv_mass) * h) * linear_decay,
                (body.linear_velocity[2] + (gz + body.force[2] * body.inv_mass) * h) * linear_decay,
            )
            body.angular_momentum = vec3.scale(vec3.madd(body.angular_momentum, body.torque, h), angular_decay)

    def _integrate_positions(self, h: float) -> None:
        """用线速度与固定世界角动量推进位姿；旋转由 RigidBody 的中点积分承担。"""
        for body in self._moving_bodies():
            if body.is_static:
                continue
            body.integrate_pose(h)

    def _current_contacts(self, pairs: list[tuple[int, int]] | None = None):
        """查询当前位置的接触，并统一处理扫掠候选到当前候选的筛选。"""
        if pairs is None:
            pairs = self.broadphase.candidate_pairs(self.bodies)
        else:
            pairs = self._pairs_inside_now(pairs)
        self.last_candidate_count = len(pairs)
        return detect_contacts(self.bodies, self.ground, pairs)

    def _solve_current_contacts(
        self, h: float, pairs: list[tuple[int, int]] | None = None
    ) -> int:
        """检测并求解"此刻"存在的接触，返回参与求解的接触点数。

        参数
        ----
        h : 用于 Baumgarte 位置修正的子步时长（不是实际推进的时间）
        pairs : 已有候选对。TOI 路径传进来的是**按本子步最大位移膨胀过**的集合
            （真实接触的超集），这里再用"此刻"的真实 AABB 筛一遍。
            传 None 时自行调用宽阶段，保持"一子步一次检测"的老路径不变。
        """
        manifolds = self._solver_contacts(pairs)
        if self.profiler is not None:
            self.profiler.record_persistent_contacts(manifolds)
        if not manifolds:
            return 0
        if self.islands_enabled:
            self._island_manifolds.append(manifolds)
        return self.solver.solve(manifolds, self.get_body, h)

    def _pairs_inside_now(self, pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """把膨胀过的候选对筛回"此刻 AABB 真的相交"。

        为什么需要筛
        ------------
        膨胀是为了不漏掉**未来**的碰撞，代价是放进一批当前还没贴近的对。
        这些多余的对照样要走窄相：盒-盒是 SAT、球-凸包要算最近点，都不是免费的。

        为什么这样筛是对的
        ------------------
        一是**不漏**：膨胀量是本子步内任意点的位移上界，所以"现在相交"必然
        蕴含"在膨胀盒里相交"；AABB 相交又是接触的必要条件，两步都不会误杀。
        二是**等价**：真实 AABB + 无余量的判据，正是原先 ``candidate_pairs()``
        交付给窄相的那个集合，因此接触流形逐位不变。

        全体 AABB 只算一遍（O(N)），配对筛选是 O(P) 的纯区间比较，比再跑一次
        空间哈希便宜得多。顺序保持不变：``detect_contacts`` 靠 (i, j) 的字典序
        决定求解次序，重排会让数值结果漂移。
        """
        if isinstance(self.broadphase, SpatialHashBroadphase):
            return self.broadphase.filter_pairs(self.bodies, pairs)
        boxes = [world_aabb(body) for body in self.bodies]
        return [
            (index_a, index_b)
            for index_a, index_b in pairs
            if boxes[index_a].overlaps(boxes[index_b])
        ]

    def substep(self, h: float) -> int:
        """执行一个子步，返回参与求解的接触点数。

        默认走 TOI 分段流程（见 ``_solve_with_toi``）；
        若场景里关闭了 ``use_toi_splitting``，则退化为"一次检测 + 一次联立求解"。
        """
        if self.gjk_queries is query_scope.get():
            return self._substep(h)
        # 嵌套运行的另一个世界即使未启用 C，也不能读写外层世界的缓存。
        batch = self.gjk_queries
        token = query_scope.set(batch)
        try:
            return self._substep(h)
        finally:
            query_scope.reset(token)
            if batch is not None:
                batch.clear()

    def _substep(self, h: float) -> int:
        if self.sleep is not None and self.sleep.begin(self):
            self.solver.begin_substep()
            self.last_candidate_count = self.last_event_count = self.last_probe_count = 0
            if self.islands_enabled:
                self._island_manifolds = []
                self.last_island_stats = self.island_tracker.update(self._current_contacts(), self.bodies)
            else:
                self.last_island_stats = None
            self.time += h
            return 0
        self._integrate_velocities(h)
        # 一个子步内可能求解多次（TOI 切分），但暖启动只允许发生一次
        self.solver.begin_substep()
        self.last_event_count = self.last_probe_count = 0
        if self.islands_enabled:
            self._island_manifolds = []

        if not self.simulation.use_toi_splitting:
            contact_count = self._solve_current_contacts(h)
            self._integrate_positions(h)
        else:
            contact_count = self._solve_with_toi(h)

        if self.solver.baumgarte > 0 or self.sleep is not None:
            contacts = self._solver_contacts()
            if self.solver.baumgarte > 0:
                self.solver.solve_positions(contacts, self.get_body, h)
            if self.sleep is not None:
                self.sleep.finish(self, contacts, h)
        if self.islands_enabled:
            flat_manifolds = [
                manifold
                for batch in self._island_manifolds
                for manifold in batch
            ]
            if self.sleep is not None and self.sleep.sleepers:
                flat_manifolds.extend(m for m in self._current_contacts()
                                      if m.body_a in self.sleep.sleepers or m.body_b in self.sleep.sleepers)
            self.last_island_stats = self.island_tracker.update(flat_manifolds, self.bodies)
        else:
            self.last_island_stats = None
        self.time += h
        return contact_count

    def _swept_pairs(self, h: float) -> list[tuple[int, int]]:
        """给 TOI 用的候选对：AABB 按"本子步最大位移"膨胀。

        为什么不能直接复用窄相的候选对
        ------------------------------
        窄相的 AABB 是**此刻**的包络，只回答"现在重叠吗"。TOI 要回答的是"这个
        子步里会不会碰上"——一个 10 m/s 的球在 h=1.4 ms 内走 14 mm，若它此刻离
        别的物体还有 10 mm，两者的 AABB 并不重叠，但那一子步里确实会撞上。
        只查"现在重叠"的候选对，就会漏掉高速碰撞，而这正是 TOI 存在的理由。

        所以每个物体的 AABB 按 ``(|v| + |ω|R)·h`` 膨胀——这是物体上任意一点在
        这一子步内的位移上界，膨胀后的候选对是真实接触的**超集**。
        """
        inflation: list[float] = []
        for body in self.bodies:
            if body.is_static:
                inflation.append(0.0)
                continue
            spin = body.angular_speed_bound * body.bounding_radius
            inflation.append((body.speed() + spin) * h)
        return self.broadphase.candidate_pairs(self.bodies, inflation=inflation)

    def _solve_with_toi(self, h: float) -> int:
        """把子步按预测接触时刻切成若干段，逐段求解。

        分两个阶段：

        **阶段 A —— 处理已存在的接触**
        子步开始时已经贴合的物体（静置、堆叠）不属于"未来事件"，
        必须先解算，否则它们会在这个子步里自由下陷。

        **阶段 B —— 按时间顺序处理未来碰撞**
        反复找出最早的接触时刻，把位置推进到那一刻（略微越过一点点，
        使窄相能检测到正穿透），然后**只解算此刻发生的接触**。

        这样"同一子步内的多次碰撞"就被拆成了有先后顺序的独立求解，
        A→B 解算完、B 带着新速度继续走，才会去撞 C。这正是硬物碰撞的物理次序，
        也是牛顿摆只飞出一个球的原因。

        为什么要限制事件数
        ------------------
        极端情况下（大量物体、密集布置）一个子步内可能有几十次事件，
        逐个切分会显著拖慢仿真。只有预测物体对被窄相确认接触才扣碰撞事件预算；
        保守探测另受 max(64, 16 × 事件预算) 的推进次数限制。超出探测上限
        或确认了超出预算的新事件时抛出 CollisionStepError。

        每次只推进到全局最早探测时刻（加窄相容差），空探测也要重新比较
        所有候选。接触分离后可再次计费，持续接触仍可参与联立求解。
        暖启动由求解器按子步管理，与事件计数独立。

        参数
        ----
        h : 子步时长

        返回
        ----
        int : 本子步内累计求解的接触点数
        """
        # 候选对按"物体在这一段里最多走多远"膨胀。**每次事件后必须重算**：
        # 一次碰撞可以在子步中途把静止物体的速度从 0 变成几十 m/s，随后它才会
        # 去撞下一个物体。若沿用事件前的候选对（那时它速度为 0、膨胀量也是 0），
        # 链条的第二环就查不到——牛顿摆只会飞出一个球。
        #
        # 同一套候选对也喂给窄相（再按真实 AABB 筛一遍）。它只对生成时的
        # 速度有效；包括阶段 A 在内，任何接触求解都可能使它失效。
        pairs = self._swept_pairs(h)

        initial = self._solver_contacts(pairs)
        if self.profiler is not None:
            self.profiler.record_persistent_contacts(initial)
        active = {(m.body_a, m.body_b) for m in initial}
        previous_contacts = active.copy()
        total = 0
        if initial:
            if self.islands_enabled:
                self._island_manifolds.append(initial)
            total = self.solver.solve(initial, self.get_body, h)
            pairs = self._swept_pairs(h)

        remaining = h
        # 密集堆积里“新撞击数”与当前持续接触数同量级；固定 8 会把正常接触
        # 误判为预算耗尽。预算下限随本子步持续接触数自适应，但封顶 64，避免
        # 把上限当成无限大的兜底。
        max_events = max(
            self.simulation.max_events_per_substep,
            min(64, len(active)),
        )
        max_advances = max(_MIN_TOI_ADVANCE_BUDGET, max_events * 16)
        while remaining > _MIN_TIME:
            hit = earliest_toi_event(
                self.bodies, self.ground, remaining, pairs,
                previous_contacts=previous_contacts, slop=self.simulation.slop,
            )
            if hit is None:
                # 剩余时间内不会再发生碰撞，直接走完
                break

            if self.last_probe_count >= max_advances:
                raise CollisionStepError(
                    f"CCD exceeded advancement budget={max_advances}; "
                    f"events={self.last_event_count}, remaining={remaining:.9g}s, "
                    f"next={hit.label}, predicted={hit.time:.9g}s"
                )

            pair = (hit.body_a, hit.body_b)
            profiler = self.profiler
            if profiler is not None:
                # 快照必须在推进前取：事件结束后要比较"这一事件到底改了哪些刚体"。
                profiler.begin_toi_probe(pair, hit.time, remaining, getattr(hit, "label", ""))
            # 空探测之间不刷新全部流形，目标对可能已在上一次推进后分离。
            if pair in active and detect_pair(self.bodies, self.ground, pair) is None:
                active.remove(pair)
                if profiler is not None:
                    profiler.record_persistent_separated(pair)
            step_time = min(hit.time + _TOI_NUDGE, remaining)
            self._integrate_positions(step_time)
            remaining -= step_time
            self.last_probe_count += 1

            if detect_pair(self.bodies, self.ground, pair) is None:
                active.discard(pair)
                if profiler is not None:
                    profiler.record_empty_probe(pair)
            else:
                if pair not in active:
                    if self.last_event_count >= max_events:
                        raise CollisionStepError(
                            f"CCD exceeded max_events_per_substep={max_events}; "
                            f"remaining={remaining:.9g}s, next={hit.label}"
                        )
                    self.last_event_count += 1
                    kind = "new"
                else:
                    kind = "persistent"
                # 联立求解也覆盖经其他物体传来的冲量。用本次流形替换旧集合，
                # 这样已经分开的物体对在下次撞击时可以重新计数。
                manifolds = self._solver_contacts(pairs)
                if profiler is not None:
                    profiler.record_toi_event(pair, kind, manifolds, hit.time)
                plan = None
                if self.event_island_mode != "off":
                    plan = EventIslands(manifolds, self.bodies, pair, active,
                                        self.event_island_mode, self.event_island_stats)
                active = {(m.body_a, m.body_b) for m in manifolds}
                previous_contacts.update(active)
                if self.islands_enabled:
                    self._island_manifolds.append(manifolds)
                if plan is None:
                    total += self.solver.solve(manifolds, self.get_body, h)
                else:
                    total += self.solver.solve(manifolds, self.get_body, h, event_plan=plan)
                if profiler is not None:
                    profiler.finish_toi_event()
            if remaining > _MIN_TIME:
                pairs = self._swept_pairs(remaining)

        if remaining > _MIN_TIME:
            self._integrate_positions(remaining)

        return total

    def step(self) -> int:
        """执行一个完整仿真步（切分为 ``substeps`` 个子步）。

        子步越多，穿透越浅、高速碰撞越不容易漏检，代价是线性增长的计算量。

        返回
        ----
        int : 本步内累计求解的接触点数
        """
        return self._advance_step(self.simulation.physics_dt)

    def _advance_step(self, dt: float) -> int:
        """完整物理步与 run 末尾不足一步的区间共享子步和外力清理逻辑。"""
        substeps = self.simulation.substeps
        h = dt / substeps

        total = 0
        # 相邻子步共用位置修正后的姿态时可命中；独立调用 substep 仍独立清理。
        batch = self.gjk_queries
        token = query_scope.set(batch) if batch is not None else None
        try:
            for _ in range(substeps):
                total += self.substep(h)
        finally:
            if token is not None:
                query_scope.reset(token)
                batch.clear()

        for body in self.bodies:
            body.clear_forces()
        self.step_count += 1
        return total

    # -- 诊断 -------------------------------------------------------------

    def total_kinetic_energy(self) -> float:
        """所有动态物体的动能之和。"""
        return sum(b.kinetic_energy() for b in self.bodies)

    def total_potential_energy(self, reference_position: vec3.Vec3 | None = None) -> float:
        """均匀重力场中各动态物体的 -m g·(x - x_ref) 之和，单位 J。

        参考点默认取 (0, 0, 地面高度)，无地面时取世界原点。
        存在水平重力分量时，同一高度的不同位置可有不同势能。
        """
        if reference_position is None:
            reference_position = (0.0, 0.0, self.ground.z if self.ground is not None else 0.0)
        energy = 0.0
        for body in self.bodies:
            if body.is_static:
                continue
            displacement = vec3.sub(body.position, reference_position)
            energy -= body.mass * vec3.dot(self.simulation.gravity, displacement)
        return energy

    def total_energy(self, reference_position: vec3.Vec3 | None = None) -> float:
        """总机械能，势能零点与 total_potential_energy 一致。"""
        return self.total_kinetic_energy() + self.total_potential_energy(reference_position)

    def max_penetration(self) -> float:
        """当前所有接触中最深的穿透深度（米），**取最大**。

        覆盖地面接触与物体间接触两类，返回二者的最大值：

        - 有地面：``detect_contacts`` 本来就会同时产出地面流形和物体对流形，
          所以直接取全部流形的最大深度即可；
        - 自由空间（``ground is None``）：只剩物体对，同样取最大。

        这个指标是用来判定"有没有陷进去"的，任何一类接触漏算都会让断言
        **恒为 0 而假通过**。早先这里在 ``ground is None`` 时直接返回 0——
        一个自由空间场景调用它，得到的不是"没有穿透"，而是"根本没检测"。

        复杂度是 ``O(n²)``：这是**诊断**接口，不在每帧生产路径上，所以故意用
        ``detect_contacts(..., candidate_pairs=None)`` 暴力枚举。不接宽阶段是
        有意的——宽阶段一旦漏掉一对，这个指标会跟着漏报，而"漏报"恰恰是它要
        抓的东西。

        静置阶段这个值应当稳定在 ``slop`` 附近，若有持续增长说明
        Baumgarte 不足或迭代次数太少。
        """
        manifolds = detect_contacts(self.bodies, self.ground)
        if not manifolds:
            return 0.0
        return max(manifold.deepest.penetration for manifold in manifolds)

    def max_speed(self) -> float:
        """所有动态物体中最大的质心速度，用于判定是否已静置。"""
        return max((b.speed() for b in self.bodies if not b.is_static), default=0.0)

    def check_finite(self) -> None:
        """校验所有状态量都是有限值。

        数值爆炸（NaN / inf）在视觉上表现为"物体瞬间消失"，不加这个检查
        很难定位是哪一步出的问题，所以测试里会主动调用。

        异常
        -----
        ValueError : 检测到非有限数值，并指出是哪个物体的哪个量。
        """
        for body in self.bodies:
            for field_name in ("position", "orientation", "linear_velocity", "angular_velocity"):
                value = getattr(body, field_name)
                for component in value:
                    if not math.isfinite(component):
                        raise ValueError(
                            f"刚体 '{body.name}' 的 {field_name} 出现非有限数值：{value}"
                        )

    # -- 位姿导出 ---------------------------------------------------------

    def snapshot(self) -> list[dict]:
        """导出当前所有刚体的位姿，供渲染脚本使用。"""
        return [body.to_pose() for body in self.bodies]

    def _interpolated_snapshot(self, previous, fraction: float) -> list[dict]:
        """在相邻物理步端点间采样。只生成导出数据，不回写刚体。"""
        poses = []
        for body, (position, orientation) in zip(self.bodies, previous):
            delta = vec3.sub(body.position, position)
            poses.append({
                "name": body.name,
                "position": list(vec3.madd(position, delta, fraction)),
                "orientation": list(quat.quat_slerp(orientation, body.orientation, fraction)),
            })
        return poses

    def run(self, duration: float | None = None, fps: int | None = None) -> dict:
        """运行仿真并导出位姿序列。

        第 k 帧对应本次运行起点之后的 k / fps 秒，包含零帧和恰好落在
        终点的帧。末尾不足一个物理步时按剩余时长完成积分。帧率只影响
        采样，steps_per_frame 表示名义步数比，允许非整数。

        参数
        ----
        duration : 总时长（秒）；默认取 ``simulation.duration``
        fps      : 导出帧率；默认取 ``simulation.render_fps``

        返回
        ----
        dict : 形如 ``{"fps": 24, "frames": [{"frame": 0, "poses": [...]}, ...]}``
               的位姿序列，可直接 json.dump 给渲染脚本
        """
        sim = self.simulation
        total_duration = sim.duration if duration is None else float(duration)
        frame_rate = sim.render_fps if fps is None else int(fps)

        if not math.isfinite(total_duration) or total_duration < 0:
            raise ValueError("duration 必须是非负有限秒数")
        if frame_rate <= 0:
            raise ValueError("fps 必须为正整数")
        dt = sim.physics_dt
        steps_per_frame = _snap_integer(1.0 / (frame_rate * dt))
        step_count = _snap_integer(total_duration / dt)
        total_steps = math.ceil(step_count)

        frames: list[dict] = [
            {"frame": 0, "time": 0.0, "poses": self.snapshot()}
        ]

        for step_index in range(1, total_steps + 1):
            start = (step_index - 1) * dt
            end = total_duration if step_index == total_steps else step_index * dt
            # 以帧为单位比较终点，仅当有帧严格落在步内时保留左端位姿。
            end_frame = _snap_integer(end * frame_rate)
            previous = []
            if len(frames) < end_frame:
                previous = [(b.position, b.orientation) for b in self.bodies]

            if step_index > step_count:
                self._advance_step(end - start)
            else:
                self.step()

            while len(frames) <= end_frame:
                frame_index = len(frames)
                target = frame_index / frame_rate
                if frame_index == end_frame:
                    poses = self.snapshot()
                else:
                    poses = self._interpolated_snapshot(previous, (target - start) / (end - start))
                frames.append({
                    "frame": frame_index,
                    "time": target,
                    "poses": poses,
                })

        return {
            "fps": frame_rate,
            "duration": total_duration,
            "steps_per_frame": steps_per_frame,
            "physics_dt": sim.physics_dt,
            "frames": frames,
        }

    def __repr__(self) -> str:
        """调试友好的一行摘要。"""
        return (
            f"PhysicsWorld(bodies={len(self.bodies)}, "
            f"t={self.time:.3f}s, steps={self.step_count})"
        )
