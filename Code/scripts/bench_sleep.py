"""P4-B3 近似睡眠实验。逐步误差、慢运动反例、平衡配对计时分开采集。"""
import argparse
import copy
import csv
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import math
import pickle
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scripts.bench_event_islands import ratio
from scripts.bench_formal import environment, state_hash
from scripts.make_bench_scenes import BASE_SEED, make_scene
from src.geom.geometry import SphereGeometry
from src.physics.body import RigidBody
from src.physics.narrowphase import GroundPlane
from src.physics.sleep import SleepSettings
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec, SimulationSpec

FULL = SleepSettings()
SETTINGS = {
    "V0": None,
    "instant": replace(FULL, delay=0., specific_energy=None, max_drift=None),
    "delay": replace(FULL, specific_energy=None, max_drift=None),
    "energy": replace(FULL, max_drift=None),
    "single": replace(FULL, singletons_only=True),
    "global": replace(FULL, wake_all=True),
    "loose": replace(FULL, max_drift=.0005, max_rotation=math.pi),
    "B3": FULL,
    "B1": None,
    "B1_B2": None,
    "B1_B3": FULL,
    "B1_B2_B3": FULL,
}
SWEEP = {f"s{i}": replace(FULL, linear=v, angular=w, delay=t)
         for i, (v, w, t) in enumerate(itertools.product((.005, .01), (.01, .05), (.2, .5)))}
IMPULSE = (0., 0., -.5)


def scene(e="E7", n=10):
    return PhysicsWorld.from_scene(SceneSpec.from_dict(make_scene(e, n, BASE_SEED)))


def configure(world, name, settings):
    world.configure_sleep(settings)
    world.islands_enabled = "B1" in name
    if "B2" in name:
        world.configure_event_islands("local")
    return world


def slow_motion(spin=False, speed=.004):
    ball = RigidBody("slow", SphereGeometry(.5), position=(0., 0., .4999),
                     friction=0., restitution=0., inertia_local=(.1,)*3)
    if spin:
        ball.angular_velocity = (0., 0., .03)
    else:
        ball.linear_velocity = (speed, 0., 0.)
        ball.angular_velocity = (0., speed/.5, 0.)
    return PhysicsWorld([ball], GroundPlane(restitution=0.), SimulationSpec(
        use_toi_splitting=False, linear_damping=0., angular_damping=0., substeps=3))


def disturb(w, event):
    if event == "impulse":
        w.bodies[4].apply_impulse(IMPULSE, (0., 0., 0.))
    elif event == "support":
        w.bodies[0].position = (-10., 0., .1)
    elif event == "impact":
        w.simulation.use_toi_splitting = True
        b = w.bodies[4]
        x, y, z = b.position
        b.position = x, y, z + .012
        b.linear_velocity = (0., 0., -1.)
    elif event != "idle":
        raise ValueError(event)


def sleeping(w):
    return len(w.sleep.sleepers) if w.sleep else 0


def angle(a, b):
    if a == b:
        return 0.
    dot = sum(x*y for x, y in zip(a, b)) / (math.hypot(*a)*math.hypot(*b))
    return math.degrees(2*math.acos(min(1., abs(dot))))


def trace(event, configs, factory=scene, length=960, moving=False):
    """以物理步末为采样点。对照组和每个候选都从场景起点运行，包括稳定期。"""
    ref = factory()
    worlds = {k: configure(copy.deepcopy(ref), k, v) for k, v in configs.items()}
    dynamic = [i for i, b in enumerate(ref.bodies) if not b.is_static]
    rows = {k: dict(case=event, variant=k, steps=length, first_sleep=None, awake_sum=0,
                    peak_mm=0., position_mm=0., angle_deg=0., velocity=0., omega=0.,
                    unaffected_mm=0., false_sleep_steps=0, wake_delay_substeps=None)
            for k in worlds}
    ref_peak = 0.
    for i in range(length):
        if i == 480 and event in ("impulse", "support"):
            disturb(ref, event)
            for name, w in worlds.items():
                disturb(w, event)
                if sleeping(w):
                    # 独立副本检查唤醒，不改变正式步的外力清理或步号。
                    probe = copy.deepcopy(w)
                    for sub in range(w.simulation.substeps):
                        probe.substep(w.simulation.physics_dt / w.simulation.substeps)
                        if all(k not in probe.sleep.sleepers for k in range(1, 5)):
                            rows[name]["wake_delay_substeps"] = sub
                            break
                    else:
                        rows[name]["wake_delay_substeps"] = -1
        ref.step()
        ref.check_finite()
        ref_last = ref.max_penetration()*1000
        ref_peak = max(ref_peak, ref_last)
        for name, w in worlds.items():
            w.step()
            w.check_finite()
            r = rows[name]
            count = sleeping(w)
            if count and r["first_sleep"] is None:
                r["first_sleep"] = i+1
            r["awake_sum"] += len(dynamic)-count
            r["final_mm"] = w.max_penetration()*1000
            r["peak_mm"] = max(r["peak_mm"], r["final_mm"])
            false_sleep = False
            for k in dynamic:
                a, b = ref.bodies[k], w.bodies[k]
                if k in w.sleep.sleepers and (moving or a.speed() > w.sleep.settings.linear
                                               or math.hypot(*a.angular_velocity) > w.sleep.settings.angular):
                    false_sleep = True
                d = 1000*math.dist(a.position, b.position)
                r["position_mm"] = max(r["position_mm"], d)
                if k >= 6:
                    r["unaffected_mm"] = max(r["unaffected_mm"], d)
                r["angle_deg"] = max(r["angle_deg"], angle(a.orientation, b.orientation))
                r["velocity"] = max(r["velocity"], math.dist(a.linear_velocity, b.linear_velocity))
                r["omega"] = max(r["omega"], math.dist(a.angular_velocity, b.angular_velocity))
            r["false_sleep_steps"] += int(false_sleep)
    for name, w in worlds.items():
        r = rows[name]
        r.update(active_fraction=r.pop("awake_sum")/(length*len(dynamic)), ref_peak_mm=ref_peak,
                 ref_final_mm=ref_last, peak_delta_mm=r["peak_mm"]-ref_peak,
                 removed_j=w.sleep.removed_energy, sleeps=w.sleep.sleep_count, wakes=w.sleep.wake_count,
                 final_state=state_hash(w), ref_final_state=state_hash(ref))
        r["passed"] = (r["position_mm"] <= 1. and r["angle_deg"] <= .1 and
                       r["peak_delta_mm"] <= .1 and not r["false_sleep_steps"] and
                       r["wake_delay_substeps"] in (None, 0))
    return list(rows.values())


def diagnostics():
    cases = {k: SETTINGS[k] for k in ("instant", "delay", "energy", "single", "global", "B3")}
    rows = trace("impulse", {**cases, **SWEEP})
    for event in ("idle", "support"):
        rows.extend(trace(event, {"B3": FULL}))
    # 已知持续滚动或旋转时，以任何一次冻结为误睡。自旋试验放宽角速度门槛以隔离能量项。
    for spin in (False, True):
        stages = {k: replace(v, angular=.05) if spin else v for k, v in cases.items()}
        rows.extend(trace("spin" if spin else "roll", {**stages, **SWEEP},
                          lambda: slow_motion(spin), 192, moving=True))
    rows.extend(trace("crawl", {k: SETTINGS[k] for k in ("loose", "B3")},
                      lambda: slow_motion(speed=.001), 480, moving=True))
    rows.extend(trace("stack", {"B3": FULL}, lambda: scene("E3", 5), 480))
    return rows


# 名称、场景、规模、预热、计时长度、首步前扰动、候选。full 在第 480 步前注入冲量。
CASES = {
    "active": ("E7", 50, 66, 24, "idle", ["V0", "B3"]),
    "quiet": ("E7", 50, 460, 20, "idle", ["V0", "single", "B3"]),
    "local": ("E7", 50, 480, 20, "impulse", ["V0", "global", "B3"]),
    "impact": ("E7", 50, 480, 12, "impact",
               ["V0", "B1", "B1_B2", "B1_B3", "B1_B2_B3", "B3"]),
    "stack": ("E3", 5, 60, 12, "idle", ["V0", "B3"]),
    "full": ("E7", 10, 0, 960, "idle", ["V0", "B3"]),
}


def digest(w):
    # state_hash 已覆盖物理状态与暖启动缓存，另纳入休眠分组和未满的计时器。
    parts = [state_hash(w)]
    if w.sleep:
        parts.extend([sorted(w.sleep.sleepers.items()),
                      sorted((g, sorted(edges), t) for (g, edges), t in w.sleep.quiet_time.items()),
                      w.sleep.sleep_count, w.sleep.wake_count])
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def measure(key, rounds):
    e, n, start, length, event, names = CASES[key]
    bases, detail = {}, {}
    reference = []
    for name in names:
        w = configure(scene(e, n), name, SETTINGS[name])
        for _ in range(start):
            w.step()
        disturb(w, event)
        bases[name] = copy.deepcopy(w)
        initial = digest(w)
        # 独立记录静置状态对序列化快照的影响，不计入 step 耗时。
        snapshot_bytes = len(pickle.dumps(w, protocol=5))
        awake = []
        times = []
        events = 0
        if key == "impact":
            probe = copy.deepcopy(w)
            for _ in range(length * probe.simulation.substeps):
                probe.substep(probe.simulation.physics_dt / probe.simulation.substeps)
                events += probe.last_event_count
            if not events:
                raise AssertionError("missing TOI impact")
        position_mm = angle_deg = peak = 0.
        dynamic = sum(not b.is_static for b in w.bodies)
        for i in range(length):
            if key == "full" and i == 480:
                disturb(w, "impulse")
            begin = time.perf_counter_ns()
            w.step()
            times.append((time.perf_counter_ns()-begin)/1e6)
            w.check_finite()
            if name == "V0":
                reference.append([(b.position, b.orientation) for b in w.bodies])
            for b, (pos, q) in zip(w.bodies, reference[i]):
                position_mm = max(position_mm, math.dist(b.position, pos)*1000)
                angle_deg = max(angle_deg, angle(b.orientation, q))
            peak = max(peak, w.max_penetration()*1000)
            awake.append(1-sleeping(w)/dynamic)
        detail[name] = dict(initial=initial, snapshot_bytes=snapshot_bytes, final=digest(w), active_fraction=np.mean(awake),
                            p95_ms=np.percentile(times, 95), slowest_step=start+int(np.argmax(times)),
                            step_ms=times, events=events, position_mm=position_mm,
                            angle_deg=angle_deg, peak_mm=peak)
        if key in ("active", "stack") and min(awake) != 1.:
            raise AssertionError("unexpected sleep in active control")
        if key == "quiet" and name == "B3" and max(awake):
            raise AssertionError("quiet control not fully asleep")
    samples = {k: [] for k in names}
    orders = []
    for i in range(rounds):
        offset = (i//2) % len(names)
        order = names[offset:] + names[:offset]
        if i % 2:
            order.reverse()
        orders.append(order)
        for name in order:
            world = copy.deepcopy(bases[name])
            begin = time.perf_counter_ns()
            for j in range(length):
                if key == "full" and j == 480:
                    disturb(world, "impulse")
                world.step()
            ms = (time.perf_counter_ns()-begin)/length/1e6
            if digest(world) != detail[name]["final"]:
                raise AssertionError(f"{key}/{name} run {i}: state mismatch")
            samples[name].append(ms)
    rows = []
    for name in names:
        refs = ["V0"]
        if name == "B3" and key == "local":
            refs.append("global")
        if name == "B1_B2_B3":
            refs.extend(["B1_B3", "B1_B2"])
        for ref in refs:
            rows.append(dict(case=key, variant=name, reference=ref, ms=np.median(samples[name]),
                             p95_ms=detail[name]["p95_ms"], active=detail[name]["active_fraction"],
                             **ratio(samples[ref], samples[name], BASE_SEED)))
    return dict(samples_ms=samples, orders=orders, diagnostic=detail), rows


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("balanced order requires an even number of rounds >= 2")
    args.out.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), ROOT/"Code/scripts/make_bench_scenes.py",
             *sorted((ROOT/"Code/src/physics").glob("*.py"))]
    report = dict(environment=environment(), command=sys.argv, seed=BASE_SEED, rounds=args.rounds,
                  sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in files},
                  scenes={f"{e}-{n}": hashlib.sha256(json.dumps(make_scene(e, n), sort_keys=True,
                          ensure_ascii=False).encode()).hexdigest() for e, n in
                          (("E7", 10), ("E7", 50), ("E3", 5))},
                  configs={k: asdict(v) if v else None for k, v in {**SETTINGS, **SWEEP}.items()},
                  impulse=IMPULSE, cases=CASES, timing={})
    cold = []
    for _ in range(100):
        world = scene()
        start = time.perf_counter_ns()
        world.configure_sleep(FULL)
        cold.append(time.perf_counter_ns()-start)
    report["configure_ns"] = cold
    if not args.timing_only:
        rows = diagnostics()
        save_csv(args.out/"accuracy.csv", rows)
        print("diagnostics", len(rows), "rows", flush=True)
    comparisons = []
    for key in args.cases:
        report["timing"][key], rows = measure(key, args.rounds)
        comparisons.extend(rows)
        if key in ("stack", "active") and rows[-1]["ratio"] < 1/1.05:
            report["timing"][key+"_repeat"], repeat = measure(key, args.rounds)
            for row in repeat:
                row["case"] += "_repeat"
            comparisons.extend(repeat)
        save_csv(args.out/"paired.csv", comparisons)
        (args.out/"raw.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
        print(key, [(r["variant"], round(r["ratio"], 3)) for r in rows], flush=True)


if __name__ == "__main__":
    main()
