"""P4-C 复核。可选在每次空探测前重放获胜部件，分离曲面和轨道保守推进。"""
import argparse
import copy
import time
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_gjk import (BASE_SEED, MODES, Trace, WINDOWS, csv_out, prepare,
                               ratio, state_hash, summarise)
from src.physics import gjk, toi
from src.physics.body import iter_parts


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Replay(Trace):
    def __init__(self, world, n):
        super().__init__(world, n)
        self.sources = Counter()

    def begin_toi_probe(self, pair, predicted_time, window, label):
        super().begin_toi_probe(pair, predicted_time, window, label)
        i, ia, j, ib = self.part
        a, b = self.world.bodies[i], self.world.bodies[j]
        va, vb = iter_parts(a)[ia][1], iter_parts(b)[ib][1]
        # 独立重放，不污染正式查询统计或距离缓存。
        token = gjk.query_scope.set(None)
        try:
            direct = toi._dispatch_toi(va, vb, window, {})
            bound = None
            if pair in self.minimum:
                bound = toi._compound_conservative_toi(
                    va, vb, toi._omega_bound(a, window), toi._omega_bound(b, window), window)
        finally:
            gjk.query_scope.reset(token)
        if bound is not None and (direct is None or bound < direct):
            self.source, t = "compound", bound
        else:
            kinds = toi.capabilities.pair_key(va.geometry.type_name, vb.geometry.type_name)
            self.source = "analytic" if kinds in toi._PAIR_TOI_DISPATCH else "toi"
            t = direct
        check(t == predicted_time, f"replay mismatch: {self.probe}")

    def record_empty_probe(self, pair):
        super().record_empty_probe(pair)
        start, end = next(w for w in WINDOWS[self.n] if w[0] <= self.world.step_count < w[1])
        self.sources[(start, end, *self.part, self.source)] += 1


def replay(folder, n, trace):
    world = prepare("E6", n, BASE_SEED, False, 0, 288, opt=["C1", "C2"])[0]
    observer = Replay(world, n)
    world.profiler = observer
    world.configure_gjk(c1=True, c2=True, observer=observer)
    for i in range(288):
        world.step()
        check(state_hash(world) == trace["hashes"][i], f"replay, step {i}")
    check(json.loads(json.dumps(observer.trace)) == trace["probes"], "probe order changed")
    rows = [dict(start=start, end=end, a=a, part_a=i, b=b, part_b=j, source=source, empty=count)
            for (start, end, a, i, b, j, source), count in sorted(observer.sources.items())]
    csv_out(folder/"empty_sources.csv", rows)



def container_bytes(value, seen):
    """只估算字典、列表和元组本身，排除刚体和数字等被引用对象。"""
    if id(value) in seen or not isinstance(value, (tuple, list, dict)):
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(container_bytes(k, seen) + container_bytes(v, seen)
                          for k, v in value.items())
    return size + sum(container_bytes(x, seen) for x in value)


class MeasuredBatch(gjk.QueryBatch):
    def clear(self):
        self.counts.append((len(self.cache), container_bytes(self.cache, set())))
        super().clear()


def memory(folder, n, trace):
    world = prepare("E6", n, BASE_SEED, False, 0, 288)[0]
    ns = []
    for _ in range(100):
        t = time.perf_counter_ns()
        world.configure_gjk(c1=True, c2=True)
        ns.append(time.perf_counter_ns()-t)
    world.gjk_queries = MeasuredBatch(c1=True, c2=True)
    world.gjk_queries.counts = []
    for i in range(288):
        world.step()
        check(state_hash(world) == trace["hashes"][i], f"memory pass, step {i}")
    counts = world.gjk_queries.counts
    data = dict(configure_ns=ns, cache_entry_peak=max(a for a, b in counts),
                peak_container_bytes=max(b for a, b in counts), entries_and_bytes=counts)
    (folder/"cache.json").write_text(json.dumps(data), encoding="utf-8")


class ControlTrace(Trace):
    """非 GJK 对照仅比较轨迹并断言未调用距离内核。"""

    def __call__(self, *args):
        raise AssertionError("unexpected GJK request in control")

    def record_empty_probe(self, pair):
        self.trace.append((*self.probe, "empty"))

    def record_toi_event(self, pair, kind, manifolds, predicted_time):
        self.trace.append((*self.probe, kind))


def controls(directory):
    out = []
    for e, n, steps, staggered in [("E5", 50, 96, True), ("E4", 25, 360, False)]:
        a, _, _, _, digest, _ = prepare(e, n, BASE_SEED, staggered, 0, steps)
        b = copy.deepcopy(a)
        for world, enable in ((a, False), (b, True)):
            world.profiler = ControlTrace(world, n)
            world.configure_gjk(c1=enable, c2=enable, observer=world.profiler)
        for i in range(steps):
            a.step()
            b.step()
            a.check_finite()
            b.check_finite()
            check(state_hash(a) == state_hash(b), f"control {e}, step {i}")
        check(a.profiler.trace == b.profiler.trace, "control probes")
        trace = a.profiler.trace
        out.append(dict(case=e, n=n, staggered=staggered, steps=steps, scene_sha256=digest,
                        gjk_requests=0, probes=len(trace), kinds=Counter(r[-1] for r in trace),
                        final_sha256=state_hash(b), stepwise_equal=True, probe_trace_equal=True))
    (directory/"controls.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def verify_queries(folder, n, trace):
    detail = load_csv(folder/"queries.csv")
    for row in detail:
        for k in row.keys() - {"mode", "source"}:
            row[k] = int(row[k])
        check(row["requests"] == row["calls"] + row["hits"], "request total")
        check(row["calls"] == sum(row[k] for k in ("converged", "overlap", "duplicate", "limit")),
              "exit total")
        check(row["supports"] == 2*(row["iterations"]+row["calls"]-row["overlap"]), "support total")
    summary = load_csv(folder/"summary.csv")
    check(len(trace["hashes"]) == 288, "trajectory length")
    expected = []
    for mode in MODES:
        rows = [r for r in detail if r["mode"] == mode]
        expected.extend(summarise(n, mode, rows))
        windows = Counter((s, *p, ia, ib, kind) for step, epoch, p, t, win, label, ia, ib, kind in trace["probes"]
                          for s, e in WINDOWS[n] if s <= step < e)
        for row in rows:
            if row["source"] == "probe":
                for k in ("new", "persistent", "empty"):
                    key = (row["start"], row["a"], row["b"], row["part_a"], row["part_b"], k)
                    check(windows.pop(key, 0) == row[k], f"{mode}: probe attribution {key}")
        check(not windows, "missing probe")
    check([{k: str(v) for k, v in r.items()} for r in expected] == summary, "query summary")
    groups = [[r for r in expected if r["mode"] == name] for name in MODES]
    for base, fast, cache, both in zip(*groups):
        for key in ("requests", "empty", "new", "persistent"):
            check(base[key] == fast[key] == cache[key] == both[key], key)
        for key in ("calls", "iterations", "supports"):
            check(base[key] == fast[key] and cache[key] == both[key] <= base[key], key)


def verify_timing(folder, n, trace, sensitivity=False):
    influence = []
    info = json.loads((folder/"timing.json").read_text(encoding="utf-8"))
    diag = json.loads((folder/"diagnostic.json").read_text(encoding="utf-8"))
    check(all(info[k] == diag[k] for k in ("scene_sha256", "sources", "baseline_fingerprint")), "inputs")
    check(info["final_sha256"] == trace["hashes"][-1], "final state")
    rounds = info["rounds"]
    orders = info["orders"]
    check(rounds >= 10 and rounds % 2 == 0 and len(orders) == rounds, "rounds")
    check(all(sorted(o) == sorted(MODES) for o in orders)
          and all(a == b[::-1] for a, b in zip(orders[::2], orders[1::2])), "order")
    windows = WINDOWS[n]
    expected = {(i, j, m, ref) for i, j in set(windows + [(0, 288)]) for m in MODES
                for ref in (("V0", "C1", "C2") if m == "C1+C2" else ("V0",))}
    for row in load_csv(folder/"paired.csv"):
        start, end = int(row["start"]), int(row["end"])
        mode, ref = row["mode"], row["reference"]
        expected.remove((start, end, mode, ref))
        def values(name):
            samples = np.asarray(info["samples_ms"][name])
            check(samples.shape == (rounds, len(windows)) and np.all(np.isfinite(samples))
                  and np.min(samples) > 0, "invalid timing")
            if (start, end) == (0, 288):
                return samples.sum(axis=1)/288
            return samples[:, windows.index((start, end))]/(end-start)
        step = info["step_ms"][mode][start:end]
        baseline, candidate = values(ref), values(mode)
        stats = ratio(baseline, candidate, BASE_SEED)
        if sensitivity and mode != ref:
            # 每次剔除同一轮的两个版本。主报告始终使用完整配对。
            leave_one_out = [np.median(np.delete(baseline / candidate, i)) for i in range(rounds)]
            influence.append(dict(start=start, end=end, mode=mode, reference=ref,
                                  median=stats["ratio"], min_omit_one=min(leave_one_out),
                                  max_omit_one=max(leave_one_out),
                                  **{f"omit_{i+1}": x for i, x in enumerate(leave_one_out)}))
        stats.update(ms=np.median(values(mode)), p95_ms=np.percentile(step, 95),
                     slowest_step=start+np.argmax(step))
        check(all(math.isclose(float(row[k]), v) for k, v in stats.items()), "paired summary")
    check(not expected, "missing comparison")
    if sensitivity:
        csv_out(folder/"sensitivity.csv", influence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", choices=WINDOWS, default=[10, 100])
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--extras", action="store_true", help="复跑内存估算及 E4/E5 对照")
    parser.add_argument("--diagnosis-only", action="store_true")
    parser.add_argument("--sensitivity", action="store_true", help="轮流剔除每组配对，复算中位比率")
    args = parser.parse_args()
    for size in args.sizes:
        path = args.directory/f"E6-{size}"
        data = json.loads((path/"trace.json").read_text(encoding="utf-8"))
        verify_queries(path, size, data)
        if args.replay:
            replay(path, size, data)
        if args.extras:
            memory(path, size, data)
        if (path/"empty_sources.csv").exists():
            check(sum(int(r["empty"]) for r in load_csv(path/"empty_sources.csv")) ==
                  sum(r[-1] == "empty" for r in data["probes"]), "replayed probe count")
        if not args.diagnosis_only:
            verify_timing(path, size, data, args.sensitivity)
        print(f"E6-{size}: OK", flush=True)
    if args.extras:
        controls(args.directory)
