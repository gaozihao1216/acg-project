"""P4-C 等价路径消融。诊断、方向影子实验、逐步 P95 和成对计时相互独立。"""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scripts.bench_event_islands import ratio
from scripts.bench_formal import environment, prepare, state_hash
from scripts.make_bench_scenes import BASE_SEED
from src.physics import gjk

MODES = ("V0", "C1", "C2", "C1+C2")
WINDOWS = {10: [(0, 156), (156, 216), (216, 288)], 100: [(0, 288)]}


def seeded_query(a, b, direction, cold):
    """只做影子对照。首点在当前姿态重新求支撑，方向失效、重复或耗尽迭代则回退。"""
    stats = dict(iterations=0, supports=0, ns=0, exit="invalid")
    length = math.hypot(*direction)
    if not math.isfinite(length) or length <= 1e-12:
        return cold, stats
    start = time.perf_counter_ns()
    trial = gjk._distance(a, b, seed=tuple(v/length for v in direction), metrics=stats)
    stats["ns"] = time.perf_counter_ns() - start
    if stats["exit"] in ("duplicate", "limit") or not math.isfinite(trial[0]):
        return cold, stats
    return trial, stats


class BroadphaseCounts:
    """只在诊断遍记录后续 D 阶段需要的重建次数。"""
    def __init__(self, inner):
        self.inner = inner
        self.counts = Counter()

    def candidate_pairs(self, bodies, inflation=None):
        label = "swept" if inflation is not None else "current"
        self.counts[label] += 1
        pairs = self.inner.candidate_pairs(bodies, inflation=inflation)
        self.counts[label+"_pairs"] += len(pairs)
        return pairs


class Trace:
    """同一条时间线上按物体对、部件对和来源计数。空探测只归给最早的部件对。"""

    def __init__(self, world, n, shadow=False):
        self.world = world
        self.n = n
        self.index = {b: i for i, b in enumerate(world.bodies)}
        self.trace = []
        self.rows = defaultdict(Counter)
        self.minimum = {}
        self.directions = {} if shadow else None
        self.shadow = Counter()
        self.first_difference = None

    def tag(self, a, b):
        pa, i = gjk.component(a)
        pb, j = gjk.component(b)
        return self.index[pa], i or 0, self.index[pb], j or 0

    def row(self, tag, source):
        step = self.world.step_count
        window = next(w for w in WINDOWS[self.n] if w[0] <= step < w[1])
        return self.rows[(*window, *tag, source)]

    def __call__(self, a, b, source, result, metrics):
        tag = self.tag(a, b)
        row = self.row(tag, source)
        row["requests"] += 1
        if metrics is None:
            row["hits"] += 1
            return
        row["calls"] += 1
        for key in ("iterations", "supports", "ns"):
            row[key] += metrics[key]
        row[metrics["exit"]] += 1

        if self.directions is not None:
            previous = self.directions.pop(tag, None)
            if previous is not None:
                trial, stats = seeded_query(a, b, previous, result)
                s = self.shadow
                s["attempts"] += 1
                for key in ("iterations", "supports", "ns"):
                    s["cold_"+key] += metrics[key]
                    s["trial_"+key] += stats[key]
                if stats["exit"] in ("invalid", "duplicate", "limit"):
                    s["fallbacks"] += 1
                s["gap_changed"] += trial[0] != result[0]
                s["classification_changed"] += (trial[0] == 0) != (result[0] == 0)
                s["max_gap_delta"] = max(s["max_gap_delta"], abs(trial[0]-result[0]))
                if trial[:3] != result[:3]:
                    s["changed"] += 1
                    if self.first_difference is None:
                        self.first_difference = dict(step=self.world.step_count, pair=tag,
                                                     cold=result[:3], trial=trial[:3], source=source)
            if result[0] > 0:
                self.directions[tag] = tuple(y-x for x, y in zip(result[1], result[2]))

    def part_minimum(self, a, i, b, j, t):
        self.minimum[self.index[a], self.index[b]] = (i, j, t)

    def begin_toi_probe(self, pair, predicted_time, window, label):
        i, j, t = self.minimum.get(pair, (0, 0, predicted_time))
        if t != predicted_time:
            raise AssertionError("compound prediction mismatch")
        self.part = (pair[0], i, pair[1], j)
        self.probe = (self.world.step_count, self.world.solver.contacts.epoch,
                      pair, predicted_time, window, label, i, j)

    def record_empty_probe(self, pair):
        self.row(self.part, "probe")["empty"] += 1
        self.trace.append((*self.probe, "empty"))

    def record_toi_event(self, pair, kind, manifolds, predicted_time):
        self.row(self.part, "probe")[kind] += 1
        self.trace.append((*self.probe, kind))

    def finish_toi_event(self):
        pass

    def record_persistent_contacts(self, manifolds):
        pass

    def record_persistent_separated(self, pair):
        pass


def variant(base, mode, observer=None):
    w = copy.deepcopy(base)
    w.configure_gjk(c1="C1" in mode, c2="C2" in mode, observer=observer)
    return w


def diagnose(base, n, mode, ref=None, shadow=False):
    w = copy.deepcopy(base)
    tracker = Trace(w, n, shadow)
    w.profiler = tracker
    w.broadphase = BroadphaseCounts(w.broadphase)
    w.configure_gjk(c1="C1" in mode, c2="C2" in mode, observer=tracker)
    hashes = []
    for i in range(288):
        w.step()
        w.check_finite()
        hashes.append(state_hash(w))
        if ref is not None and hashes[-1] != ref["hashes"][i]:
            raise AssertionError(f"E6-{n} {mode}: state/cache mismatch at step {i}")
    if ref is not None and tracker.trace != ref["probes"]:
        raise AssertionError(f"E6-{n} {mode}: TOI trajectory mismatch")
    rows = []
    for (start, end, a, i, b, j, source), count in sorted(tracker.rows.items()):
        rows.append(dict(n=n, mode=mode, start=start, end=end, a=a, part_a=i, b=b,
                         part_b=j, source=source, **{k: count[k] for k in (
                             "requests", "calls", "hits", "iterations", "supports", "ns",
                             "overlap", "converged", "duplicate", "limit", "empty", "new", "persistent")}))
    return dict(hashes=hashes, probes=tracker.trace, shadow=tracker.shadow,
                broadphase=w.broadphase.counts,
                first_difference=tracker.first_difference), rows


def csv_out(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarise(n, mode, rows):
    output = []
    for start, end in ([(0, 288)] + WINDOWS[n] if n == 10 else WINDOWS[n]):
        data = [r for r in rows if start <= r["start"] and r["end"] <= end]
        total = {k: sum(r[k] for r in data) for k in
                 ("requests", "calls", "hits", "iterations", "supports", "ns", "empty", "new", "persistent")}
        if total["calls"] + total["hits"] != total["requests"]:
            raise AssertionError("inconsistent hit counts")
        output.append(dict(n=n, mode=mode, start=start, end=end, **total,
                           us_per_call=total["ns"]/1000/max(1, total["calls"])))
    return output


def run_diagnostics(directory, base, n):
    summary, detail, ref = [], [], None
    for mode in MODES:
        info, rows = diagnose(base, n, mode, ref)
        if ref is None:
            ref = info
        detail.extend(rows)
        summary.extend(summarise(n, mode, rows))
        print("checked", n, mode, "calls", sum(r["calls"] for r in rows), flush=True)
    shadow, _ = diagnose(base, n, "V0", ref, shadow=True)
    csv_out(directory/"queries.csv", detail)
    csv_out(directory/"summary.csv", summary)
    (directory/"trace.json").write_text(json.dumps(shadow, ensure_ascii=False), encoding="utf-8")
    return ref["hashes"]


def run_timing(directory, base, n, rounds, hashes, metadata):
    steps = {}
    samples = {mode: [] for mode in MODES}
    windows = WINDOWS[n]
    for mode in MODES:
        world = variant(base, mode)
        times = []
        for i in range(288):
            t = time.perf_counter_ns()
            world.step()
            times.append((time.perf_counter_ns()-t)/1e6)
            if state_hash(world) != hashes[i]:
                raise AssertionError(f"{mode}: uninstrumented mismatch at {i}")
        steps[mode] = times
    orders = []
    for r in range(rounds):
        shift = (r//2) % len(MODES)
        order = MODES[shift:] + MODES[:shift]
        if r % 2:
            order = order[::-1]
        orders.append(order)
        for mode in order:
            w = variant(base, mode)
            elapsed = []
            for start, end in windows:
                begin = time.perf_counter_ns()
                for _ in range(start, end):
                    w.step()
                elapsed.append((time.perf_counter_ns()-begin)/1e6)
            if state_hash(w) != hashes[-1]:
                raise AssertionError(f"{mode}: timed mismatch at round {r}")
            samples[mode].append(elapsed)
        payload = dict(**metadata, rounds=r+1, orders=orders, samples_ms=samples,
                       windows=windows, step_ms=steps, final_sha256=hashes[-1])
        (directory/"timing.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
        print("paired", n, r+1, {k: round(sum(v[-1])/288, 3) for k, v in samples.items()}, flush=True)
    comparisons = []
    for start, end in ([(0, 288)] + windows if n == 10 else windows):
        values = {k: [sum(dt for dt, (i, j) in zip(row, windows) if start <= i and j <= end)
                      / (end-start) for row in v] for k, v in samples.items()}
        for mode in MODES:
            for ref in (("V0", "C1", "C2") if mode == "C1+C2" else ("V0",)):
                window = steps[mode][start:end]
                comparisons.append(dict(n=n, start=start, end=end, mode=mode, reference=ref,
                                        ms=np.median(values[mode]), p95_ms=np.percentile(window, 95),
                                        slowest_step=start+int(np.argmax(window)),
                                        **ratio(values[ref], values[mode], BASE_SEED)))
    csv_out(directory/"paired.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, choices=WINDOWS, default=[10, 100])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--phase", choices=("all", "diagnose", "time"), default="all")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("balanced rounds must be even and >= 2")
    files = [Path(__file__), ROOT/"Code/scripts/make_bench_scenes.py",
             *sorted((ROOT/"Code/src/physics").glob("*.py"))]
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for n in args.sizes:
        directory = args.out/f"E6-{n}"
        directory.mkdir(parents=True, exist_ok=True)
        base, length, _, fingerprint, scene_hash, _ = prepare("E6", n, BASE_SEED, False, 0, 288)
        metadata = dict(environment=environment(), command=sys.argv, sources=sources, seed=BASE_SEED,
                        scene_sha256=scene_hash, baseline_fingerprint=fingerprint)
        if length != 288:
            raise ValueError("expected 288 steps")
        if args.phase != "time":
            hashes = run_diagnostics(directory, base, n)
            (directory/"diagnostic.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
        else:
            previous = json.loads((directory/"diagnostic.json").read_text(encoding="utf-8"))
            if sources != previous["sources"] or scene_hash != previous["scene_sha256"]:
                raise ValueError("source or scene changed since diagnosis")
            hashes = json.loads((directory/"trace.json").read_text(encoding="utf-8"))["hashes"]
        if args.phase != "diagnose":
            run_timing(directory, base, n, args.rounds, hashes, metadata)


if __name__ == "__main__":
    main()
