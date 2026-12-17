"""P4-D 宽阶段消融。先在同一物理轨迹逐次核对全量重建，再独立复制热状态计时。"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scripts.bench_formal import prepare, state_hash, environment
from scripts.bench_event_islands import ratio
from scripts.make_bench_scenes import BASE_SEED
from src.physics.broadphase import SpatialHashBroadphase

MODES = ("V0", "D1", "D2", "D1+grid", "D1+D2")
# (场景、规模、错峰、诊断总步数、计时起点、计时长度)
CASES = {
    "E1-10": ("E1", 10, False, 65, [5], 60),
    "E1-1000": ("E1", 1000, False, 65, [5], 60),
    "E5-50": ("E5", 50, False, 96, [0], 96),
    "E5-50-staggered": ("E5", 50, True, 96, [0], 96),
    "E4-25": ("E4", 25, False, 360, [0, 120, 300], 12),
    "E4-50": ("E4", 50, False, 360, [0, 120, 300], 12),
}
COUNTERS = ("current", "swept", "aabb_requests", "aabb", "rebuilds", "incremental",
            "fallbacks", "changed", "bucket_writes", "bucket_removals", "neighbour_queries",
            "candidates", "filters", "tested", "retained")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Events:
    def __init__(self, world):
        self.world = world
        self.trace = []

    def begin_toi_probe(self, pair, predicted_time, window, label):
        self.probe = [self.world.step_count, self.world.solver.contacts.epoch, list(pair),
                      predicted_time, window]

    def record_empty_probe(self, pair):
        self.trace.append([*self.probe, "empty"])

    def record_toi_event(self, pair, kind, manifolds, predicted_time):
        self.trace.append([*self.probe, kind])

    def finish_toi_event(self):
        pass

    def record_persistent_contacts(self, manifolds):
        pass

    def record_persistent_separated(self, pair):
        pass


class ShadowHash(SpatialHashBroadphase):
    """所有版本只读同一时刻的输入。仅 V0 的返回值参与推进。"""

    def __init__(self, original):
        super().__init__(cell_size=original.cell_size, margin=original.margin)
        self.variants = {}
        for mode in MODES:
            grid = copy.deepcopy(original)
            grid.configure(d1="D1" in mode, d2="D2" in mode or "grid" in mode,
                           reuse_neighbours="grid" not in mode, collect=True)
            self.variants[mode] = grid

    def begin(self, step):
        self.step = step
        self.digest = hashlib.sha256()
        for grid in self.variants.values():
            grid.work.clear()

    def compare(self, kind, method, bodies, args):
        expected = None
        for name, grid in self.variants.items():
            pairs = getattr(grid, method)(bodies, args)
            if expected is None:
                expected = pairs
            elif pairs != expected:
                raise AssertionError(f"step {self.step} {name} {kind}: {pairs} != {expected}")
        self.digest.update(repr((kind, expected)).encode())
        return expected

    def candidate_pairs(self, bodies, inflation=None):
        return self.compare("c" if inflation is None else "s", "candidate_pairs", bodies, inflation)

    def filter_pairs(self, bodies, pairs):
        return self.compare("f", "filter_pairs", bodies, pairs)


def snapshot(world, variants):
    # 保留预热末次查询建立的缓存与桶，各版本从同一物理状态独立开始。
    w = copy.copy(world)
    w.profiler = None
    w.broadphase = variants["V0"]
    w, grids = copy.deepcopy((w, variants))
    for grid in grids.values():
        grid.work = None
    return w, grids


def diagnose(name, directory):
    e, n, staggered, steps, starts, length = CASES[name]
    w, _, _, fp, scene_hash, _ = prepare(e, n, BASE_SEED, staggered, 0, steps)
    w.broadphase = grid = ShadowHash(w.broadphase)
    w.profiler = events = Events(w)
    rows, states, digests, bases = [], [], [], {}
    for step in range(steps):
        if step in starts:
            bases[step] = snapshot(w, grid.variants)
        grid.begin(step)
        w.step()
        w.check_finite()
        digests.append(grid.digest.hexdigest())
        states.append(state_hash(w))
        for mode, variant in grid.variants.items():
            rows.append(dict(step=step, mode=mode, **{k: variant.work[k] for k in COUNTERS}))
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory/"work.csv", rows)
    totals = []
    windows = [(s, s+60 if e == "E4" else s+length) for s in starts]
    if e == "E4":
        windows.append((0, steps))
    for start, end in windows:
        for mode in MODES:
            group = [r for r in rows if start <= r["step"] < end and r["mode"] == mode]
            totals.append(dict(start=start, end=end, mode=mode,
                               **{k: sum(row[k] for row in group) for k in COUNTERS}))
    write_csv(directory/"work_summary.csv", totals)
    trace = dict(candidates=digests, states=states, events=events.trace,
                 scene_sha256=scene_hash, fingerprint=fp)
    (directory/"trace.json").write_text(json.dumps(trace), encoding="utf-8")
    print("verified", name, steps, "steps", len(events.trace), "probes", flush=True)
    return bases, trace


def modes_for(name):
    if name == "E4-50":
        return ["V0", "D1+D2"]
    if name == "E4-25":
        return ["V0", "D1", "D2", "D1+D2"]
    return list(MODES)


def timed_window(name, start, base, trace, rounds):
    length = CASES[name][-1]
    end = start+length
    modes = modes_for(name)
    world, grids = base

    def clone(mode):
        w = copy.copy(world)
        w.broadphase = grids[mode]
        return copy.deepcopy(w)

    # 独立逐步计时，插桩轨迹另跑一次会重复开销。实际确认事件的记录放在独立遍，
    # 不进入配对计时。
    step_ms = {}
    expected = [probe for probe in trace["events"] if start <= probe[0] < end]
    for mode in modes:
        w = clone(mode)
        w.profiler = events = Events(w)
        samples = []
        for step in range(start, end):
            t = time.perf_counter_ns()
            w.step()
            samples.append((time.perf_counter_ns()-t)/1e6)
            if state_hash(w) != trace["states"][step]:
                raise AssertionError(f"{name}/{mode}: state/cache mismatch at {step}")
        if events.trace != expected:
            raise AssertionError(f"{name}/{mode}: TOI trajectory mismatch")
        step_ms[mode] = samples

    samples = {m: [] for m in modes}
    orders = []
    for i in range(rounds):
        offset = (i//2) % len(modes)
        order = modes[offset:] + modes[:offset]
        if i % 2:
            order.reverse()
        orders.append(order)
        for mode in order:
            w = clone(mode)
            t = time.perf_counter_ns()
            for _ in range(length):
                w.step()
            elapsed = (time.perf_counter_ns()-t)/1e6/length
            if state_hash(w) != trace["states"][end-1]:
                raise AssertionError(f"{name}/{mode}: timed mismatch, round {i}")
            samples[mode].append(elapsed)
    rows = []
    for mode in modes:
        refs = ["V0"]
        if mode == "D1+D2":
            refs.extend(m for m in ("D1", "D2", "D1+grid") if m in modes)
        for ref in refs:
            ratios = np.array(samples[ref])/np.array(samples[mode])
            omit = [np.median(np.delete(ratios, i)) for i in range(rounds)]
            rows.append(dict(case=name, start=start, end=end, mode=mode, reference=ref,
                             ms=np.median(samples[mode]), p95_ms=np.percentile(step_ms[mode], 95),
                             slowest_step=start+int(np.argmax(step_ms[mode])),
                             **ratio(samples[ref], samples[mode], BASE_SEED),
                             min_omit=min(omit), max_omit=max(omit)))
    return dict(start=start, end=end, step_ms=step_ms, samples=samples, orders=orders,
                initial=state_hash(world), final=trace["states"][end-1]), rows


def main(before_timing=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--diagnosis-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("balanced rounds must be even and >= 2")
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT/"Code/scripts/make_bench_scenes.py",
               *sorted((ROOT/"Code/src/physics").glob("*.py"))]
    run = dict(seed=BASE_SEED, environment=environment(), command=sys.argv,
               rounds=args.rounds, cases=CASES, selected=args.cases,
               sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sources})
    (args.out/"run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    inputs = {name: diagnose(name, args.out/name) for name in args.cases}
    if args.diagnosis_only:
        return
    if before_timing:
        before_timing()
    comparisons = []
    for name, (bases, trace) in inputs.items():
        for start, base in bases.items():
            payload, rows = timed_window(name, start, base, trace, args.rounds)
            (args.out/name/f"timing_{start}.json").write_text(json.dumps(payload, indent=2),
                                                               encoding="utf-8")
            comparisons.extend(rows)
            write_csv(args.out/"paired.csv", comparisons)
            print(name, start, {r["mode"]: round(r["ratio"], 3) for r in rows
                                if r["reference"] == "V0"}, flush=True)


if __name__ == "__main__":
    main()
