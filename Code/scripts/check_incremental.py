"""复核 D 阶段原始记录，另测跨格比例很高时的回退成本。"""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_formal import state_hash
from scripts.bench_incremental import (BASE_SEED, CASES, COUNTERS, MODES, modes_for,
                                       prepare, ratio, write_csv)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_work(folder, name, trace):
    _, _, _, steps, starts, _ = CASES[name]
    require(len(trace["states"]) == len(trace["candidates"]) == steps, "missing step")
    rows = read(folder/"work.csv")
    require(len(rows) == steps*len(MODES), "missing counters")
    counts = {(r["mode"], int(r["step"])): {k: int(r[k]) for k in COUNTERS} for r in rows}
    probes = 0
    for step in range(steps):
        ref = counts["V0", step]
        probes += ref["swept"] + ref["current"] + ref["filters"]
        for mode in MODES:
            r = counts[mode, step]
            for k in ("swept", "current", "filters", "tested", "retained", "candidates"):
                require(ref[k] == r[k], f"{name}, {step}, {mode}, {k}")
            require(r["swept"]+r["current"] == r["rebuilds"]+r["incremental"], "rebuilds")
            require(r["aabb"] <= r["aabb_requests"] <= ref["aabb"], "bounds")
            if "D1" not in mode:
                require(r["aabb"] == ref["aabb"], "unexpected reuse")
            if "D2" not in mode:
                require(not r["neighbour_queries"], "unexpected neighbour cache")
    summaries = read(folder/"work_summary.csv")
    require(len(summaries) == len(MODES)*(len(starts)+int(name.startswith("E4"))), "windows")
    for row in summaries:
        s, t = int(row["start"]), int(row["end"])
        for k in COUNTERS:
            require(sum(counts[row["mode"], j][k] for j in range(s, t)) == int(row[k]), k)
    return probes


def verify_timing(directory, name, trace, rows, rounds):
    path = directory/name
    _, _, _, _, starts, length = CASES[name]
    modes = modes_for(name)
    for start in starts:
        data = json.loads((path/f"timing_{start}.json").read_text(encoding="utf-8"))
        require(data["end"] == start+length and data["start"] == start, "window")
        require(data["final"] == trace["states"][start+length-1], "final state")
        if start:
            require(data["initial"] == trace["states"][start-1], "warmup state")
        orders = data["orders"]
        require(len(orders) == rounds and all(sorted(r) == sorted(modes) for r in orders)
                and all(a == b[::-1] for a, b in zip(orders[::2], orders[1::2])), "unbalanced order")
        samples = {k: np.asarray(v) for k, v in data["samples"].items()}
        for mode in modes:
            x = samples[mode]
            require(len(x) == rounds and np.isfinite(x).all() and min(x) > 0, "invalid sample")
            step = data["step_ms"][mode]
            require(len(step) == length and all(math.isfinite(t) and t > 0 for t in step), "step times")
            refs = ["V0"]
            if mode == "D1+D2":
                refs += [m for m in modes if m not in ("V0", mode)]
            for ref in refs:
                entry = rows.pop((name, start, mode, ref))
                expected = ratio(samples[ref], x, BASE_SEED)
                leave = [np.median(np.delete(samples[ref]/x, i)) for i in range(rounds)]
                expected.update(ms=np.median(x), p95_ms=np.percentile(step, 95),
                                slowest_step=start+np.argmax(step), end=start+length,
                                min_omit=min(leave), max_omit=max(leave))
                require(all(math.isclose(float(entry[k]), v) for k, v in expected.items()),
                        f"summary {name}/{start}/{mode}/{ref}")


def verify(directory, diagnosis_only=False):
    metadata = json.loads((directory/"run.json").read_text(encoding="utf-8"))
    rounds = metadata["rounds"]
    require(rounds >= 10 and not rounds % 2, "formal verification requires >= 10 balanced rounds")
    if not diagnosis_only:
        paired = read(directory/"paired.csv")
        rows = {(r["case"], int(r["start"]), r["mode"], r["reference"]): r for r in paired}
        require(len(rows) == len(paired), "duplicate comparisons")
    checks = {}
    before = directory/"prechange.json"
    baseline = json.loads(before.read_text(encoding="utf-8")) if before.exists() else {}
    for name in metadata["selected"]:
        folder = directory/name
        trace = json.loads((folder/"trace.json").read_text(encoding="utf-8"))
        checks[name] = verify_work(folder, name, trace)
        if baseline:
            for key, field in (("states", "state_sha256"), ("candidates", "candidate_sha256")):
                digest = hashlib.sha256("".join(trace[key]).encode()).hexdigest()
                require(digest == baseline[name][field], f"{name}: {key} differ from pre-D")
        if not diagnosis_only:
            verify_timing(directory, name, trace, rows, rounds)
    if not diagnosis_only:
        require(not rows, "extra comparisons")
    print("Verified candidate and filter calls:", checks)


def breakdown(directory):
    """从同一预热世界单独估计 E4-25 各阶段占比，不混入配对样本。"""
    from src.physics.profiler import StepProfiler
    trace = json.loads((directory/"E4-25"/"trace.json").read_text(encoding="utf-8"))
    base = prepare("E4", 25, BASE_SEED, False, 0, 360, opt=["D1", "D2"])[0]
    rows = []
    for start in (0, 120, 300):
        while base.step_count < start:
            base.step()
        for mode in ("V0", "D1+D2"):
            w = copy.deepcopy(base)
            if mode == "V0":
                w.configure_broadphase()
            with StepProfiler(w, "timing") as profile:
                for _ in range(12):
                    w.step()
            require(state_hash(w) == trace["states"][start+11], "profile trajectory")
            summary = profile.summary()
            rows.append(dict(start=start, end=start+12, mode=mode,
                             ms_per_step=summary["wall_ms"]/12, **summary["percent_by_module"]))
    write_csv(directory/"E4-25"/"profile_percent.csv", rows)


def memory(directory):
    """E1-1000 热态宽阶段的 Python 对象估算，不包括解释器和原生分配器。"""
    from scripts.check_sleep import world_bytes
    base = prepare("E1", 1000, BASE_SEED, False, 0, 65)[0]
    rows = []
    for mode in MODES:
        world = copy.deepcopy(base)
        start = time.perf_counter_ns()
        world.configure_broadphase(d1="D1" in mode, d2="D2" in mode or "grid" in mode,
                                   reuse_neighbours="grid" not in mode)
        elapsed = time.perf_counter_ns()-start
        for step in (0, 5, 65):
            while world.step_count < step:
                world.step()
            rows.append(dict(mode=mode, step=step, bytes=world_bytes(world.broadphase),
                             setup_ns=elapsed))
    write_csv(directory/"memory.csv", rows)


def churn(directory):
    """E1-1000 初态，沿 x 平移整数个格子。仅计 candidate_pairs，位姿赋值不计时。"""
    base = prepare("E1", 1000, BASE_SEED, False, 0, 1)[0]
    modes = ["V0", "D2", "D1+D2"]
    rows = []
    for percent in (10, 50, 100):
        active = len(base.bodies)*percent//100
        data = {m: [] for m in modes}
        orders = []
        for r in range(10):
            offset = (r//2) % len(modes)
            order = modes[offset:]+modes[:offset]
            if r % 2:
                order.reverse()
            orders.append(order)
            reference = None
            for m in order:
                world = copy.deepcopy(base)
                world.configure_broadphase(d1="D1" in m, d2="D2" in m)
                g = world.broadphase
                g.candidate_pairs(world.bodies)
                total = 0
                results = []
                for j in range(6):
                    for b in world.bodies[:active]:
                        x, y, z = b.position
                        b.position = (x + 4*g.cell_size, y, z)
                    start = time.perf_counter_ns()
                    pairs = g.candidate_pairs(world.bodies)
                    total += time.perf_counter_ns()-start
                    results.append(pairs)
                if reference is None:
                    reference = results
                require(reference == results, f"churn {m}")
                data[m].append(total/6e6)
        for m in modes:
            rows.append(dict(percent=percent, mode=m, ms=np.median(data[m]),
                             **ratio(data["V0"], data[m], BASE_SEED)))
        (directory/f"churn_{percent}.json").write_text(
            json.dumps(dict(orders=orders, samples_ms=data), indent=2), encoding="utf-8")
    write_csv(directory/"churn.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--diagnosis-only", action="store_true")
    parser.add_argument("--churn", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    verify(args.directory, args.diagnosis_only)
    if args.memory:
        memory(args.directory)
    if args.profile:
        breakdown(args.directory)
    if args.churn:
        churn(args.directory)
