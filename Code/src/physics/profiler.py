# -*- coding: utf-8 -*-
"""逐子步的分阶段计时与算法工作量采集。

与 ``bench_contact_load.py`` 的 ``Stages`` 共用同一条原则：**独占耗时**。
嵌套调用的时间从父调用里扣除，因此各模块百分比可以直接相加；
``Other`` 是子步总耗时减去所有已埋点模块后的余量，不是"剩余猜测值"。

模块边界（与用户流程图一一对应）
--------------------------------
- ``Integration``   : ``_integrate_velocities`` / ``_integrate_positions``
- ``Broadphase``    : ``candidate_pairs`` / ``_pairs_inside_now``
- ``TOI``           : ``earliest_toi_event``（其内部单对窄相归入 Narrowphase）
- ``Narrowphase``   : ``detect_contacts`` / ``detect_pair`` / ``_collide_points`` /
                      ``_part_ground_points``，以及 TOI 内部的三次单对复核
- ``Solver``        : ``solve`` / ``_build_constraints`` / ``solve_positions`` /
                      ``_position_constraints``（约束准备、冲量迭代、位置修正）
- ``Contact Cache`` : ``ContactManager`` 的 bind/store/begin_* 与暖启动冲量复用
- ``Other``         : 子步管理、事件循环、快照等未单独埋点的开销

分类口径（关键）
----------------
``last_probe_count - last_event_count`` **不是**空探测次数：探测次数还包括
"推进后被窄相确认、但对象早已在接触"的持续接触。这里由 ``world.py`` 的钩子
直接分类，每个探测恰好落入三类之一：

- ``toi_empty_probes``     : 推进后窄相未确认接触（真正的空探测）
- ``toi_new_events``       : 窄相确认，且该对之前不在 active 集合（新碰撞）
- ``toi_persistent_events``: 窄相确认，且该对已在 active 集合（持续接触）

另有 ``persistent_separated`` 统计"推进前发现持续接触已分离"的次数，它是
持续接触的一个子类，不参与上面三类的加和。

用法
----
::

    from src.physics.profiler import StepProfiler
    with StepProfiler(world) as prof:
        world.run(duration=1.0)
    prof.summary()
    prof.to_csv("per_substep.csv")

采集器只在 attach 期间改变函数绑定，detach 后逐项还原；挂上/摘下均不改
物理状态。同一时刻只应有一个世界处于采集状态（wrapper 是模块级的）。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

from . import narrowphase as narrowphase_module
from . import toi as toi_module
from . import world as world_module
from .broadphase import BruteForceBroadphase, SpatialHashBroadphase
from .contact import GROUND_BODY
from .contact_cache import ContactManager
from .solver import SequentialImpulseSolver

MODULES = (
    "Integration",
    "Broadphase",
    "TOI",
    "Narrowphase",
    "Solver",
    "Contact Cache",
    "Other",
)

_CACHE_KEYS = ("cache_binds", "cache_hits", "warm_candidates", "warm_hits")


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def _body_snapshot(bodies) -> list[tuple]:
    """权威可变状态：位姿 + 线速度 + 世界角动量（angular_velocity 是派生量）。"""
    return [
        (b.position, b.orientation, b.linear_velocity, b.angular_momentum)
        for b in bodies
    ]


def _new_workload() -> dict:
    data = {
        "candidate_pairs_generated": 0,
        "candidate_pairs_calls": 0,
        "candidate_pairs_last": 0,
        "candidate_pairs_filtered": 0,
        "candidate_pairs_filtered_last": 0,
        "narrowphase_checks": 0,
        "narrowphase_object_checks": 0,
        "narrowphase_ground_checks": 0,
        "narrowphase_toi_checks": 0,
        "detect_pair_queries": 0,
        "detect_pair_confirmed": 0,
        "global_scan_calls": 0,
        "global_manifolds_total": 0,
        "global_contact_points_total": 0,
        "global_manifolds_last": 0,
        "global_contact_points_last": 0,
        "pair_query_manifolds": 0,
        "pair_query_contact_points": 0,
        "toi_queries": 0,
        "toi_probes": 0,
        "toi_empty_probes": 0,
        "toi_new_events": 0,
        "toi_persistent_events": 0,
        "persistent_contacts": 0,
        "persistent_contact_points": 0,
        "persistent_separated": 0,
        "solver_calls": 0,
        "solver_constraints": 0,
        "position_solve_calls": 0,
        "constraints_built": 0,
        "event_state_changed_bodies": 0,
        "event_velocity_changed_bodies": 0,
        "event_redetected_bodies": 0,
        "event_resolved_bodies": 0,
    }
    data.update({key: 0 for key in _CACHE_KEYS})
    return data


class StepProfiler:
    """采集一个 ``PhysicsWorld`` 的逐子步模块耗时与工作量。"""

    def __init__(self, world) -> None:
        self.world = world
        self.records: list[dict] = []
        self._stack: list[list] = []
        self._current: dict | None = None
        self._pending: dict | None = None
        self._cache_stats = {key: 0 for key in _CACHE_KEYS}
        self._cache_start = dict(self._cache_stats)
        self._restore: list[tuple] = []
        self._attached = False
        self._id_to_index = {id(b): i for i, b in enumerate(world.bodies)}

    # -- 生命周期 ---------------------------------------------------------

    def attach(self) -> "StepProfiler":
        if self._attached:
            return self
        world = self.world
        # PhysicsWorld / broadphase / solver 都用了 __slots__，只能改类方法。
        # 因此同一时刻只允许一个 StepProfiler 处于 attach 状态。
        world_cls = world_module.PhysicsWorld
        self._wrap_instance(world_cls, "substep", None, boundary=True)
        self._wrap_instance(world_cls, "_integrate_velocities", "Integration")
        self._wrap_instance(world_cls, "_integrate_positions", "Integration")
        self._wrap_instance(world_cls, "_pairs_inside_now", "Broadphase",
                            on_result=self._count_filtered_pairs)
        for broadphase_cls in (SpatialHashBroadphase, BruteForceBroadphase):
            self._wrap_instance(broadphase_cls, "candidate_pairs", "Broadphase",
                                on_result=self._count_candidates)
        self._wrap_module(world_module, "earliest_toi_event", "TOI",
                          on_result=self._count_toi_query)
        # world.py 在 import 时绑定了自己的 detect_contacts / detect_pair 引用，
        # 只改 narrowphase 模块属性拦不到世界层调用，两个命名空间都要挂 wrapper。
        for module in (narrowphase_module, world_module):
            self._wrap_module(module, "detect_contacts", "Narrowphase",
                              on_result=self._count_global_manifolds)
            self._wrap_module(module, "detect_pair", "Narrowphase",
                              on_result=self._count_pair_manifold)
        for name, kind in (("_collide_points", "narrowphase_object_checks"),
                           ("_part_ground_points", "narrowphase_ground_checks")):
            self._wrap_module(narrowphase_module, name, "Narrowphase",
                              on_result=lambda _result, _args, k=kind: self._count_narrow_check(k))
        for name in ("collide_sphere_sphere", "collide_sphere_box", "collide_sphere_hull"):
            self._wrap_module(toi_module, name, "Narrowphase",
                              on_result=lambda _result, _args: self._count_narrow_check(
                                  "narrowphase_toi_checks"))
        self._wrap_instance(SequentialImpulseSolver, "solve", "Solver",
                            on_result=self._count_solver)
        self._wrap_instance(SequentialImpulseSolver, "_build_constraints", "Solver",
                            on_result=self._count_constraints)
        self._wrap_instance(SequentialImpulseSolver, "solve_positions", "Solver",
                            on_result=self._count_position_solve)
        self._wrap_instance(SequentialImpulseSolver, "_warm_start_impulses", "Contact Cache")
        for name in ("bind", "store", "begin_query", "begin_substep"):
            self._wrap_instance(ContactManager, name, "Contact Cache")
        world.solver.contacts.stats = self._cache_stats
        world.profiler = self
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
        for target, name, original in reversed(self._restore):
            setattr(target, name, original)
        self.world.solver.contacts.stats = None
        self.world.profiler = None
        self._restore.clear()
        self._attached = False

    def __enter__(self) -> "StepProfiler":
        return self.attach()

    def __exit__(self, *_exc) -> None:
        self.detach()

    # -- 包装器 -----------------------------------------------------------

    def _wrap_instance(self, target, name: str, label: str | None, *,
                       on_result=None, boundary: bool = False) -> None:
        original = getattr(target, name)

        def measured(*args, **kwargs):
            if boundary:
                self._start_substep()
                started = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    self._finish_substep(time.perf_counter() - started)
            if self._current is None:
                return original(*args, **kwargs)
            frame = [time.perf_counter(), 0.0]   # 耗时统一换算成毫秒存入记录
            self._stack.append(frame)
            try:
                result = original(*args, **kwargs)
                if on_result is not None:
                    on_result(result, args)
                return result
            finally:
                elapsed = (time.perf_counter() - frame[0]) * 1000.0
                self._stack.pop()
                if label:
                    self._current["seconds"][label] += elapsed - frame[1]
                if self._stack:
                    self._stack[-1][1] += elapsed

        self._restore.append((target, name, original))
        setattr(target, name, measured)

    def _wrap_module(self, module, name: str, label: str, *, on_result=None) -> None:
        self._wrap_instance(module, name, label, on_result=on_result)

    # -- 工作量计数 -------------------------------------------------------

    def _workload(self) -> dict:
        return self._current["workload"]

    def _count_candidates(self, result, _args) -> None:
        count = len(result)
        workload = self._workload()
        workload["candidate_pairs_generated"] += count
        workload["candidate_pairs_calls"] += 1
        workload["candidate_pairs_last"] = count

    def _count_filtered_pairs(self, result, _args) -> None:
        count = len(result)
        workload = self._workload()
        workload["candidate_pairs_filtered"] += count
        workload["candidate_pairs_filtered_last"] = count

    def _count_narrow_check(self, key: str) -> None:
        workload = self._workload()
        workload["narrowphase_checks"] += 1
        workload[key] += 1

    def _count_toi_query(self, _result, _args) -> None:
        self._workload()["toi_queries"] += 1

    def _count_global_manifolds(self, result, _args) -> None:
        workload = self._workload()
        workload["global_scan_calls"] += 1
        workload["global_manifolds_total"] += len(result)
        workload["global_contact_points_total"] += sum(len(m.points) for m in result)
        workload["global_manifolds_last"] = len(result)
        workload["global_contact_points_last"] = sum(len(m.points) for m in result)

    def _count_pair_manifold(self, result, _args) -> None:
        workload = self._workload()
        workload["detect_pair_queries"] += 1
        if result is not None:
            workload["detect_pair_confirmed"] += 1
            workload["pair_query_manifolds"] += 1
            workload["pair_query_contact_points"] += len(result.points)

    def _count_solver(self, result, _args) -> None:
        workload = self._workload()
        workload["solver_calls"] += 1
        workload["solver_constraints"] += result

    def _count_constraints(self, result, _args) -> None:
        workload = self._workload()
        workload["constraints_built"] += len(result)
        pending = self._pending
        if pending is not None and pending.get("event") is not None:
            bodies = pending.setdefault("constraint_bodies", set())
            for constraint in result:
                for body in (constraint.body_a, constraint.body_b):
                    index = self._id_to_index.get(id(body))
                    if index is not None:
                        bodies.add(index)

    def _count_position_solve(self, _result, _args) -> None:
        self._workload()["position_solve_calls"] += 1

    # -- TOI 事件钩子（由 world.py 调用） ---------------------------------

    def begin_toi_probe(self, pair, predicted_time: float, window: float, label: str) -> None:
        if self._current is None:
            return
        self._workload()["toi_probes"] += 1
        self._pending = {
            "event": None,
            "pair": pair,
            "predicted_time": predicted_time,
            "window": window,
            "label": label,
            "before": _body_snapshot(self.world.bodies),
            "constraint_bodies": set(),
        }

    def record_persistent_contacts(self, manifolds) -> None:
        """子步开始时已经存在的接触（阶段 A / 非 TOI 路径），不是新事件。"""
        if self._current is None:
            return
        workload = self._workload()
        workload["persistent_contacts"] += len(manifolds)
        workload["persistent_contact_points"] += sum(len(m.points) for m in manifolds)

    def record_persistent_separated(self, _pair) -> None:
        if self._current is None:
            return
        self._workload()["persistent_separated"] += 1

    def record_empty_probe(self, _pair) -> None:
        if self._current is None:
            return
        self._workload()["toi_empty_probes"] += 1

    def record_toi_event(self, pair, kind: str, manifolds, predicted_time: float) -> None:
        if self._current is None:
            return
        workload = self._workload()
        workload["toi_new_events" if kind == "new" else "toi_persistent_events"] += 1
        redetected = set()
        for manifold in manifolds:
            for index in (manifold.body_a, manifold.body_b):
                if index != GROUND_BODY:
                    redetected.add(index)
        pending = self._pending or {"event": None, "constraint_bodies": set()}
        pending["event"] = {
            "pair": self._pair_label(pair),
            "kind": kind,
            "predicted_time": predicted_time,
            "label": pending.get("label", ""),
            "redetected": redetected,
        }
        self._pending = pending

    def finish_toi_event(self) -> None:
        if self._current is None or self._pending is None:
            return
        pending = self._pending
        event = pending.get("event")
        if event is None:
            return
        after = _body_snapshot(self.world.bodies)
        changed = velocity_changed = 0
        for before, now in zip(pending["before"], after):
            if before != now:
                changed += 1
            if before[2] != now[2] or before[3] != now[3]:
                velocity_changed += 1
        workload = self._workload()
        workload["event_state_changed_bodies"] += changed
        workload["event_velocity_changed_bodies"] += velocity_changed
        workload["event_redetected_bodies"] += len(event["redetected"])
        resolved = len(pending.get("constraint_bodies", ()))
        workload["event_resolved_bodies"] += resolved
        self._current["events"].append({
            "pair": event["pair"],
            "kind": event["kind"],
            "predicted_time": event["predicted_time"],
            "state_changed_bodies": changed,
            "velocity_changed_bodies": velocity_changed,
            "redetected_bodies": len(event["redetected"]),
            "resolved_bodies": resolved,
        })
        self._pending = None

    def _pair_label(self, pair) -> str:
        names = []
        for index in pair:
            if index == GROUND_BODY:
                names.append("ground")
            elif 0 <= index < len(self.world.bodies):
                names.append(self.world.bodies[index].name)
            else:
                names.append(f"body_{index}")
        return "/".join(names)

    # -- 子步记录 ---------------------------------------------------------

    def _start_substep(self) -> None:
        substeps = max(1, self.world.simulation.substeps)
        index = len(self.records)
        self._current = {
            "step": self.world.step_count,
            "substep": index % substeps,
            "global_substep": index,
            "sim_time": self.world.time,
            "wall_ms": 0.0,
            "seconds": {name: 0.0 for name in MODULES if name != "Other"},
            "percent": {},
            "workload": _new_workload(),
            "events": [],
        }
        self._cache_start = dict(self._cache_stats)
        self._pending = None
        self._stack.clear()

    def _finish_substep(self, wall_seconds: float) -> None:
        record = self._current
        if record is None:
            return
        wall_ms = wall_seconds * 1000.0
        record["wall_ms"] = wall_ms
        measured_ms = sum(record["seconds"].values())
        record["seconds"]["Other"] = max(0.0, wall_ms - measured_ms)
        for name in MODULES:
            seconds_ms = record["seconds"][name]
            record["percent"][name] = seconds_ms / wall_ms * 100.0 if wall_ms > 0 else 0.0
        workload = record["workload"]
        for key in _CACHE_KEYS:
            workload[key] = self._cache_stats[key] - self._cache_start[key]
        workload["cache_hit_rate"] = (
            workload["cache_hits"] / workload["cache_binds"]
            if workload["cache_binds"] else 0.0
        )
        workload["warm_start_hit_rate"] = (
            workload["warm_hits"] / workload["warm_candidates"]
            if workload["warm_candidates"] else 0.0
        )
        self.records.append(record)
        self._current = None
        self._pending = None
        self._stack.clear()

    # -- 输出 -------------------------------------------------------------

    def summary(self) -> dict:
        seconds = {name: 0.0 for name in MODULES}
        counts: dict[str, float] = {}
        events = []
        for record in self.records:
            for name in MODULES:
                seconds[name] += record["seconds"][name]
            for key, value in record["workload"].items():
                if isinstance(value, (int, float)) and not key.endswith("_rate") and not key.endswith("_last"):
                    counts[key] = counts.get(key, 0) + value
            events.extend(record["events"])
        total_ms = sum(seconds.values())
        return {
            "substeps": len(self.records),
            "wall_ms": total_ms,
            "ms_per_substep": total_ms / len(self.records) if self.records else 0.0,
            "seconds_by_module_ms": seconds,
            "percent_by_module": {
                name: value / total_ms * 100.0 if total_ms > 0 else 0.0
                for name, value in seconds.items()
            },
            "workload_total": counts,
            "cache_hit_rate": (
                counts.get("cache_hits", 0) / counts["cache_binds"]
                if counts.get("cache_binds", 0) else 0.0
            ),
            "warm_start_hit_rate": (
                counts.get("warm_hits", 0) / counts["warm_candidates"]
                if counts.get("warm_candidates", 0) else 0.0
            ),
            "events": events,
            "event_kinds": {
                "new": counts.get("toi_new_events", 0),
                "persistent": counts.get("toi_persistent_events", 0),
                "persistent_contacts": counts.get("persistent_contacts", 0),
                "empty_probe": counts.get("toi_empty_probes", 0),
            },
        }

    def to_csv(self, path) -> None:
        rows = []
        for record in self.records:
            row = {
                "step": record["step"],
                "substep": record["substep"],
                "global_substep": record["global_substep"],
                "sim_time_s": record["sim_time"],
                "wall_ms": record["wall_ms"],
            }
            for name in MODULES:
                row[f"ms_{_slug(name)}"] = record["seconds"][name]
                row[f"pct_{_slug(name)}"] = record["percent"][name]
            for key, value in record["workload"].items():
                row[f"wl_{key}"] = value
            row["events_json"] = json.dumps(record["events"], ensure_ascii=False)
            rows.append(row)
        if not rows:
            rows = [{
                "step": 0, "substep": 0, "global_substep": 0,
                "sim_time_s": 0.0, "wall_ms": 0.0, "events_json": "[]",
            }]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def to_json(self, path) -> None:
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": "step_profiler/1",
            "modules": list(MODULES),
            "records": self.records,
            "summary": self.summary(),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
