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
from .body import RigidBody, make_ground_proxy
from .broadphase import BruteForceBroadphase, SpatialHashBroadphase, world_aabb
from .contact import GROUND_BODY
from .narrowphase import (
    GroundPlane,
    detect_contacts,
    is_supported,
    supported_pair,
)
from .solver import SequentialImpulseSolver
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

#: 近邻状态：预测时刻小于该阈值时，若窄相连续未确认接触，就按“即将接触 /
#: 擦边近邻”处理，改用自适应推进段，而不是每次只走几十纳秒。
_NEAR_CONTACT_TIME = 1e-4
_TOI_NEAR_PROBE_LIMIT = 2
_TOI_ADAPTIVE_GROWTH = 8.0
_MIN_ADAPTIVE_ADVANCE = 5e-5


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
        "last_candidate_count",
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
        #: 最近一次宽阶段产生的候选对数（用于诊断与加速比分析）
        self.last_candidate_count = 0
        self._ground_proxy = make_ground_proxy()
        self._name_to_index = {b.name: i for i, b in enumerate(self.bodies)}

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

        for body in self.bodies:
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
        for body in self.bodies:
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
        manifolds = self._current_contacts(pairs)
        if not manifolds:
            return 0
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
        self._integrate_velocities(h)
        # 一个子步内可能求解多次（TOI 切分），但暖启动只允许发生一次
        self.solver.begin_substep()

        if not self.simulation.use_toi_splitting:
            contact_count = self._solve_current_contacts(h)
            self._integrate_positions(h)
        else:
            contact_count = self._solve_with_toi(h)

        if self.solver.baumgarte > 0:
            self.solver.solve_positions(self._current_contacts(), self.get_body, h)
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
        保守探测另受 max(64, 16 × 事件预算) 的推进次数限制。达到任一上限后
        若还有预测事件就抛出 CollisionStepError，禁止静默穿过后续障碍。

        近邻状态分三类：已确认接触（扣事件预算并解算）、预测后确认的即将接触
        （正常切分）、预测极小时刻但窄相始终不确认的擦边近邻。第三类连续出现
        两次后改用自适应推进段，而不是把预算耗在几十纳秒的空探测上；既不无限
        提高事件预算，也不在预算耗尽后跳过剩余碰撞。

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

        # 阶段 A：本子步开始时已经贴合的持续接触先解算，并记入 settled_pairs；
        # 后续 TOI 再命中同一对时不重复计费、也不重复施加冲量。
        total = 0
        settled_pairs: set[tuple[int, int]] = set()
        initial_manifolds = self._current_contacts(pairs)
        if initial_manifolds:
            total += self.solver.solve(initial_manifolds, self.get_body, h)
            settled_pairs = {(m.body_a, m.body_b) for m in initial_manifolds}
        if total:
            pairs = self._swept_pairs(h)

        remaining = h
        events = 0
        advances = 0
        # 密集堆积里“新撞击数”与当前持续接触数同量级；固定 8 会把正常接触
        # 误判为预算耗尽。预算下限随本子步持续接触数自适应，但封顶 64，避免
        # 把上限当成无限大的兜底。
        max_events = max(
            self.simulation.max_events_per_substep,
            min(64, len(settled_pairs)),
        )
        max_advances = max(_MIN_TOI_ADVANCE_BUDGET, max_events * 16)
        self.last_event_count = 0
        # 同一子步内“预测到却没被窄相确认”的极小事件计数：区分擦边近邻与真实撞击。
        near_probes: dict[tuple[int, int], int] = {}

        while remaining > _MIN_TIME:
            hit = earliest_toi_event(self.bodies, self.ground, remaining, pairs)
            if hit is None:
                # 剩余时间内不会再发生碰撞，直接走完
                break

            if events >= max_events or advances >= max_advances:
                raise CollisionStepError(
                    f"CCD exceeded max_events_per_substep={max_events} "
                    f"or advancement budget={max_advances}; "
                    f"events={events}, advances={advances}, remaining={remaining:.9g}s, "
                    f"next={hit.label}. Reload the scene and inspect near-contact "
                    "pairs; raising the budget alone does not fix them."
                )

            pair = (hit.body_a, hit.body_b)
            misses = near_probes.get(pair, 0)
            step_time = min(hit.time + _TOI_NUDGE, remaining)
            # 连续两次未确认且预测时刻极小：这是保守旋转上界造成的擦边近邻，
            # 不再每次只走几十纳秒。真实撞击在前两次就会被窄相确认。
            if misses >= _TOI_NEAR_PROBE_LIMIT and hit.time < _NEAR_CONTACT_TIME:
                step_time = min(
                    remaining,
                    max(step_time * _TOI_ADAPTIVE_GROWTH, _MIN_ADAPTIVE_ADVANCE),
                )
            self._integrate_positions(step_time)
            remaining -= step_time

            if pair in settled_pairs:
                # 持续接触：阶段 A 已经解算过，不能伪装成新撞击重复计费。
                if hit.time < _NEAR_CONTACT_TIME:
                    near_probes[pair] = misses + 1
            else:
                # 先只窄相确认这一个物体对；未确认时不做全场景接触查询。
                # 密集堆积里这能把每次保守探测的 O(P) 宽相筛选省掉。
                confirmed = bool(detect_contacts(self.bodies, self.ground, [pair]))
                if confirmed:
                    # 即将接触并被确认：这是本子步的新事件。
                    manifolds = self._current_contacts(pairs)
                    if manifolds:
                        total += self.solver.solve(manifolds, self.get_body, h)
                    settled_pairs.add(pair)
                    events += 1
                    near_probes.clear()   # 速度已改变，之前的近邻判断作废
                elif hit.time < _NEAR_CONTACT_TIME:
                    near_probes[pair] = misses + 1
            advances += 1
            self.last_event_count = events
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
        substeps = self.simulation.substeps
        h = self.simulation.physics_dt / substeps

        total = 0
        for _ in range(substeps):
            total += self.substep(h)

        for body in self.bodies:
            body.clear_forces()
        self.step_count += 1
        return total

    # -- 诊断 -------------------------------------------------------------

    def total_kinetic_energy(self) -> float:
        """所有动态物体的动能之和。"""
        return sum(b.kinetic_energy() for b in self.bodies)

    def total_potential_energy(self) -> float:
        """所有动态物体的重力势能之和（以地面高度为零点）。"""
        gz = self.simulation.gravity[2]
        base = self.ground.z if self.ground is not None else 0.0
        energy = 0.0
        for body in self.bodies:
            if body.is_static:
                continue
            # U = -m * g · (x - 地面)，gz 为负时等价于 m·|g|·h
            energy += -body.mass * gz * (body.position[2] - base)
        return energy

    def total_energy(self) -> float:
        """总机械能 = 动能 + 势能。用于验证"能量不得凭空增加"。"""
        return self.total_kinetic_energy() + self.total_potential_energy()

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

    def run(self, duration: float | None = None, fps: int | None = None) -> dict:
        """运行仿真并导出位姿序列。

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

        # 每个渲染帧之间要跑多少个物理步
        steps_per_frame = max(1, int(round(1.0 / (frame_rate * sim.physics_dt))))
        total_steps = int(round(total_duration / sim.physics_dt))

        frames: list[dict] = [
            {"frame": 0, "time": 0.0, "poses": self.snapshot()}
        ]

        for step_index in range(1, total_steps + 1):
            self.step()
            if step_index % steps_per_frame == 0:
                frame_index = step_index // steps_per_frame
                frames.append({
                    "frame": frame_index,
                    "time": step_index * sim.physics_dt,
                    "poses": self.snapshot(),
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
