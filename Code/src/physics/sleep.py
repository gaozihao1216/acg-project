"""可选的整岛静置近似。只冻结有支撑的连通分量，碰撞检测仍能看到睡眠体。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..mathutils import vec3
from .islands import IslandTracker

_ZERO = (0., 0., 0.)


@dataclass(frozen=True)
class SleepSettings:
    """速度单位 m/s、rad/s，比动能 J/kg，稳定时长 s。默认采用全部判据。"""

    linear: float = .005
    angular: float = .01
    specific_energy: float | None = 1.25e-5
    delay: float = .2
    singletons_only: bool = False
    max_drift: float | None = .00002
    max_rotation: float = math.radians(.005)
    wake_all: bool = False

    def __post_init__(self):
        limits = [self.linear, self.angular, self.delay, self.max_rotation]
        if self.specific_energy is not None:
            limits.append(self.specific_energy)
        if self.max_drift is not None:
            limits.append(self.max_drift)
        if any(not math.isfinite(v) or v < 0 for v in limits):
            raise ValueError("sleep thresholds must be finite and nonnegative")

    def quiet(self, body):
        if body.force != _ZERO or body.torque != _ZERO:
            return False
        if not (body.speed() <= self.linear and math.hypot(*body.angular_velocity) <= self.angular):
            return False
        return (self.specific_energy is None
                or body.kinetic_energy() <= body.mass * self.specific_energy)


def _pose(b):
    # 几何对象的尺寸允许原地修改。只保存引用会漏掉缩小支撑物造成的悬空。
    geometry = None if b.geometry is None else b.geometry.to_dict()
    return tuple(b.position), tuple(b.orientation), geometry, b.mass, b.friction, b.restitution


def _drift_exceeded(body, start, settings):
    position, q = start
    dot = sum(x*y for x, y in zip(q, body.orientation))
    # 四元数双覆盖。包围球上任一点的旋转位移不超过 2 R sin(θ/2)。
    sin_half = math.sqrt(max(0., 1-dot*dot))
    drift = math.dist(body.position, position) + 2*body.bounding_radius*sin_half
    return drift > settings.max_drift or 2*math.asin(sin_half) > settings.max_rotation


def _supported_components(world, contacts):
    """只返回每个成员都能沿抗重力接触追溯至固定支撑的岛。"""
    parent = {}
    edges = []
    blocked = set()
    gravity = world.simulation.gravity
    for m in contacts:
        i, j = m.body_a, m.body_b
        for k in (i, j):
            if k >= 0 and not world.bodies[k].is_static:
                parent.setdefault(k, k)
        if i in parent and j in parent:
            IslandTracker._union(parent, i, j)
        if m.deepest.penetration > world.solver.slop + .0001:
            blocked.update((i, j))
        edges.append((i, j, vec3.dot(m.deepest.normal, gravity)))

    groups, supports, links = {}, {}, {}
    supported = set()
    above = {}
    for k in parent:
        root = IslandTracker._find(parent, k)
        groups.setdefault(root, []).append(k)
    for i, j, dot in edges:
        if i not in parent and j not in parent:
            continue
        root = parent[i] if i in parent else parent[j]
        links.setdefault(root, set()).add((i, j))
        for k in (i, j):
            if k not in parent:
                supports.setdefault(root, set()).add(k)
        if dot == 0:
            continue
        low, high = (i, j) if dot < 0 else (j, i)
        if low not in parent:
            supported.add(high)
        else:
            above.setdefault(low, []).append(high)

    todo = list(supported)
    while todo:
        for k in above.get(todo.pop(), ()):
            if k not in supported:
                supported.add(k)
                todo.append(k)
    for root, members in groups.items():
        if blocked.isdisjoint(members) and supported.issuperset(members):
            yield tuple(sorted(members)), frozenset(links[root]), frozenset(supports[root])


class SleepManager:
    def __init__(self, settings):
        self.settings = settings
        self.sleepers = {}        # body index -> tuple of all members
        self.supports = {}        # members -> static supports
        self.poses = {}
        self.quiet_time = {}
        self.rest_pose = {}
        self.layout = None
        self.static_poses = {}
        self.environment = None
        self.awakened = set()
        self.sleep_count = self.wake_count = 0
        self.removed_energy = 0.
        self.last_wake = {}

    def wake(self, index, reason):
        group = self.sleepers.get(index)
        if group is None:
            return
        if self.settings.wake_all:
            for members in list(self.supports):
                self._wake_group(members, reason)
        else:
            self._wake_group(group, reason)

    def _wake_group(self, group, reason):
        self.wake_count += 1
        del self.supports[group]
        for k in group:
            del self.sleepers[k]
            self.poses.pop(k)
            self.awakened.add(k)
            self.last_wake[k] = reason

    def begin(self, world):
        """先检查外力、冲量、位姿及支撑变更，再决定能否跳过整个子步。"""
        self.awakened.clear()
        self.last_wake.clear()
        bodies = world.bodies
        layout = tuple((b, b.is_static) for b in bodies)
        ground = world.ground
        environment = (tuple(world.simulation.gravity), None if ground is None else
                       (ground.z, ground.friction, ground.restitution))
        if self.layout != layout or self.environment != environment:
            if self.layout is not None:
                for group in list(self.supports):
                    self.wake(group[0], "environment")
                world.solver.reset_cache()
                if self.layout != layout:
                    world.island_tracker.reset()
                world._name_to_index = {b.name: i for i, b in enumerate(bodies)}
            self.quiet_time.clear()
            self.rest_pose.clear()
            self.poses.clear()
            self.layout, self.environment = layout, environment

        fixed_now = {k: _pose(b) for k, b in enumerate(bodies) if b.is_static}
        changed = {k for k, pose in fixed_now.items() if self.static_poses.get(k) != pose}
        self.static_poses = fixed_now
        if changed:
            self.quiet_time.clear()
            self.rest_pose.clear()
            # 移入的静态物体可能还不是任何岛的支撑。全场休眠时也要检查新增接触。
            if self.sleepers:
                for m in world._current_contacts():
                    if m.body_a in changed:
                        self.wake(m.body_b, "support")
                    if m.body_b in changed:
                        self.wake(m.body_a, "support")
        if not self.sleepers:
            return False
        for group, fixed in list(self.supports.items()):
            if not self.sleepers:
                break
            if not changed.isdisjoint(fixed):
                self.wake(group[0], "support")
                continue
            for k in group:
                b = bodies[k]
                if b.force != _ZERO or b.torque != _ZERO:
                    self.wake(k, "load")
                    break
                if b.linear_velocity != _ZERO or b.angular_momentum != _ZERO or _pose(b) != self.poses[k]:
                    self.wake(k, "state")
                    break
        return bool(self.sleepers) and all(b.is_static or k in self.sleepers
                                           for k, b in enumerate(bodies))

    def active_contacts(self, world, contacts):
        if not self.sleepers:
            return contacts
        # 先传播唤醒，再筛选，保证原先排在撞击之前的支撑约束也能参与求解。
        for m in contacts:
            i, j = m.body_a, m.body_b
            if i < 0 or j < 0 or world.bodies[i].is_static or world.bodies[j].is_static:
                continue
            if (i in self.sleepers) != (j in self.sleepers):
                self.wake(i if i in self.sleepers else j, "contact")
        return [m for m in contacts
                if m.body_a not in self.sleepers and m.body_b not in self.sleepers]

    def finish(self, world, contacts, h):
        timers = {}
        rest_pose = {}
        ready = []
        for group, edges, fixed in _supported_components(world, contacts):
            if self.settings.singletons_only and len(group) != 1:
                continue
            if not self.awakened.isdisjoint(group):
                continue
            if not all(self.settings.quiet(world.bodies[k]) for k in group):
                continue
            key = group, edges
            if self.settings.max_drift is not None:
                # 接触图不变的慢滚也可能长时间低于速度阈值，检查整个稳定区间的位姿漂移。
                start = self.rest_pose.get(key)
                if start is None:
                    start = [(world.bodies[k].position, world.bodies[k].orientation) for k in group]
                elif any(_drift_exceeded(world.bodies[k], pose, self.settings)
                         for k, pose in zip(group, start)):
                    continue
                rest_pose[key] = start
            timers[key] = self.quiet_time.get(key, 0.) + h
            if timers[key] + 1e-12 >= self.settings.delay:
                ready.append((group, edges, fixed))
        self.quiet_time = timers
        self.rest_pose = rest_pose
        if not ready:
            return
        # 位置修正可能改变支撑，入睡当下按修正后的几何复核。
        actual = set(_supported_components(world, world._current_contacts()))
        newly_asleep = set()
        for group, edges, fixed in ready:
            del timers[group, edges]
            rest_pose.pop((group, edges), None)
            if (group, edges, fixed) not in actual:
                continue
            self.sleep_count += 1
            self.supports[group] = fixed
            for k in group:
                b = world.bodies[k]
                self.removed_energy += b.kinetic_energy()
                b.linear_velocity = b.angular_momentum = _ZERO
                self.sleepers[k] = group
                self.poses[k] = _pose(b)
                newly_asleep.add(k)
        # 清理本岛旧冲量。其他岛的暖启动状态保持原样。
        if newly_asleep:
            entries = world.solver.contacts.entries
            for key in list(entries):
                if key[0] in newly_asleep or key[1] in newly_asleep:
                    del entries[key]
