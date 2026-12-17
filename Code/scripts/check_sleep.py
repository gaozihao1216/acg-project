"""复核 P4-B3 正式实验的对照顺序、置信区间与正确性门槛，可重跑扩展工况。"""
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_sleep import (CASES, FULL, SWEEP, PhysicsWorld, SceneSpec, configure, make_scene,
                                 ratio, save_csv, scene, trace)


class LargeWorld(PhysicsWorld):
    """只在扩展诊断中加速穿透采样。关键步用穷举交叉检查。"""
    __slots__ = ()

    def max_penetration(self):
        peak = max((m.deepest.penetration for m in self._current_contacts()), default=0.)
        if self.step_count in (67, 90, 140, 480, 481, 960):
            if abs(peak - super().max_penetration()) >= 1e-12:
                raise ValueError(f"penetration mismatch at step {self.step_count}")
        return peak


def world_bytes(world):
    """按对象身份去重，仅估计可达 Python 对象的浅大小之和。"""
    pending, seen, total = [world], set(), 0
    while pending:
        obj = pending.pop()
        if id(obj) in seen or isinstance(obj, (type, types.ModuleType, types.FunctionType)):
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        pending.extend(gc.get_referents(obj))
    return total


def memory(directory):
    rows = []
    for name, settings in (("V0", None), ("B3", FULL)):
        world = configure(scene("E7", 50), name, settings)
        for steps in (0, 66, 120, 460):
            while world.step_count < steps:
                world.step()
            full = world_bytes(world)
            manager = world.sleep
            world.sleep = None
            rest = world_bytes(world)
            world.sleep = manager
            rows.append(dict(variant=name, steps=steps, world_bytes=full,
                             manager_exclusive_bytes=full-rest))
    save_csv(directory/"memory.csv", rows)


def extended(directory):
    rows = trace("impulse", {"B3": FULL}, lambda: scene("E7", 50))
    rows[0]["case"] = "E7-50 impulse"
    rows += trace("E4-25", {"B3": FULL}, lambda: scene("E4", 25), 360)
    rows[-1]["unaffected_mm"] = None
    save_csv(directory/"extended.csv", rows)
    source = make_scene("E7", 500)
    rows = trace("impulse", {"B3": FULL},
                 lambda: LargeWorld.from_scene(SceneSpec.from_dict(source)))
    rows[0]["case"] = "E7-500 impulse"
    payload = json.dumps(make_scene("E7", 500), sort_keys=True, ensure_ascii=False)
    rows[0]["scene_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    save_csv(directory/"large.csv", rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(directory):
    raw = json.loads((directory/"raw.json").read_text(encoding="utf-8"))
    rounds = raw["rounds"]
    if rounds < 10 or rounds % 2 or not CASES.keys() <= raw["timing"].keys():
        raise ValueError("incomplete paired experiment")
    expected = set()
    for case, data in raw["timing"].items():
        orders = data["orders"]
        names = CASES[case.removesuffix("_repeat")][-1]
        if (len(orders) != rounds or any(sorted(o) != sorted(names) for o in orders)
                or any(a != b[::-1] for a, b in zip(orders[::2], orders[1::2]))):
            raise ValueError(f"{case}: unbalanced order")
        for name in names:
            samples = data["samples_ms"][name]
            if len(samples) != rounds or not all(math.isfinite(x) and x > 0 for x in samples):
                raise ValueError(f"{case}/{name}: invalid sample")
            expected.add((case, name, "V0"))
        diagnostics = data["diagnostic"]
        for name, row in diagnostics.items():
            if (row["position_mm"] > 1. or row["angle_deg"] > .1 or
                    row["peak_mm"] > diagnostics["V0"]["peak_mm"] + .1 or
                    row["events"] != diagnostics["V0"]["events"]):
                raise ValueError(f"{case}/{name}: window accuracy failed")
    expected.update({("local", "B3", "global"), ("impact", "B1_B2_B3", "B1_B3"),
                     ("impact", "B1_B2_B3", "B1_B2")})
    for row in read(directory/"paired.csv"):
        case, name, ref = row["case"], row["variant"], row["reference"]
        expected.remove((case, name, ref))
        samples = raw["timing"][case]["samples_ms"]
        ratios = ratio(samples[ref], samples[name], raw["seed"])
        if not all(math.isclose(float(row[k]), v) for k, v in ratios.items()):
            raise ValueError(f"{case}/{name}: inconsistent ratio or interval")
    if expected:
        raise ValueError(f"missing comparisons: {expected}")

    rows = read(directory/"accuracy.csv") + read(directory/"extended.csv") + read(directory/"large.csv")
    required = {(k, "B3") for k in ("impulse", "idle", "support", "roll", "spin", "crawl",
                                    "stack", "E4-25", "E7-50 impulse", "E7-500 impulse")}
    required.update((k, name) for k in ("impulse", "roll", "spin") for name in SWEEP)
    for row in rows:
        case, name = row["case"], row["variant"]
        if (case, name) not in required:
            continue  # 故意去掉保护的对照允许失败
        required.remove((case, name))
        wake = case.endswith("impulse") or case == "support"
        if (row["passed"] != "True" or int(row["false_sleep_steps"]) or
                not float(row["position_mm"]) <= 1. or not float(row["angle_deg"]) <= .1 or
                not float(row["peak_delta_mm"]) <= .1 or
                (wake and (row["wake_delay_substeps"] != "0" or float(row["unaffected_mm"]) > 1.))):
            raise ValueError(f"{case}/{name}: sleep accuracy failed")
    if required:
        raise ValueError(f"missing accuracy rows: {required}")
    print(f"OK: {rounds} rounds, {len(raw['timing'])} windows, {len(rows)} diagnostic rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rerun-extended", action="store_true")
    args = parser.parse_args()
    if args.rerun_extended:
        extended(args.directory)
        memory(args.directory)
    verify(args.directory)
