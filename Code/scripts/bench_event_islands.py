"""事件级接触岛对照。预热一次，独立复制，先逐步校验，再平衡顺序计时。"""
import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scripts.bench_formal import environment, prepare, state_hash
from scripts.make_bench_scenes import BASE_SEED

# (场景、规模、预热步数、采样步数)，窗口编号从零开始。
CASES = {
    "chain": ("E5", 50, 0, 48),
    "perturb": ("E7", 50, 180, 12),
    "stack": ("E3", 10, 60, 12),
    "pile_mid": ("E4", 25, 120, 12),
    "pile_late": ("E4", 25, 300, 12),
}
MODES = {"V0": "off", "build": "build", "shadow": "shadow",
         "local": "local", "A": "off", "A_local": "local"}


def base_for(key):
    e, n, start, length = CASES[key]
    world, steps, _, _, scene_hash, _ = prepare(e, n, BASE_SEED, key == "chain", start, length)
    assert steps == length
    if key == "perturb":
        # 先按原场景稳定堆叠，再开启 TOI 并让第一座岛的顶球撞回球柱。
        world.simulation.use_toi_splitting = True
        b = world.bodies[4]
        b.position = (b.position[0], b.position[1], b.position[2] + .012)
        b.linear_velocity = (0., 0., -1.)
    return world, steps, scene_hash


def variant(base, name, collect=False):
    world = copy.deepcopy(base)
    world.configure_event_islands(MODES[name], collect=collect)
    a = name in ("A", "A_local")
    world.solver.opt_a1 = world.solver.opt_a2 = world.solver.opt_a3 = a
    return world


def check(base, steps, names):
    worlds = {name: variant(base, name, True) for name in names}
    digests = []
    peak = 0.
    for step in range(steps):
        for name, world in worlds.items():
            world.step()
            world.check_finite()
            digest = state_hash(world)
            if name == "V0":
                digests.append(digest)
                peak = max(peak, world.max_penetration() * 1000)
            elif digest != digests[-1]:
                raise AssertionError(f"{name} step {step}: state/cache mismatch")
    stats = {name: w.event_island_stats for name, w in worlds.items()}
    if "local" in names and stats["shadow"]["safe_to_skip"] != stats["local"]["skipped"]:
        raise AssertionError("shadow and actual skip counts differ")
    return dict(checked_steps=steps, step_hashes=digests, peak_mm=peak, work=stats)


def ratio(ref, sample, seed):
    values = np.asarray(ref) / np.asarray(sample)
    index = np.random.default_rng(seed).integers(len(values), size=(10000, len(values)))
    lo, hi = np.percentile(np.median(values[index], axis=1), [2.5, 97.5])
    return dict(ratio=float(np.median(values)), low=float(lo), high=float(hi))


def run(key, rounds, shadow_only):
    base, steps, scene_hash = base_for(key)
    names = ["V0", "build", "shadow"] if shadow_only else list(MODES)
    validation = check(base, steps, names)
    work = validation["work"]["shadow"]
    if (key != "stack") != bool(work["events"]):
        raise AssertionError(f"unexpected event load: {key}")
    info = dict(case=CASES[key], original_scene_sha256=scene_hash,
                start_state_sha256=state_hash(base), validation=validation)
    if shadow_only:
        return info, []
    samples = {k: [] for k in names}
    orders = []
    for i in range(rounds):
        # 连续两轮正序、反序，下一对轮换首个版本。每对候选的先后各占一半。
        offset = (i // 2) % len(names)
        order = names[offset:] + names[:offset]
        if i % 2:
            order.reverse()
        orders.append(order)
        for name in order:
            world = variant(base, name)
            start = time.perf_counter()
            for _ in range(steps):
                world.step()
            elapsed = time.perf_counter() - start
            if state_hash(world) != validation["step_hashes"][-1]:
                raise AssertionError(f"{name} round {i}: final state mismatch")
            samples[name].append(1000 * elapsed / steps)
    rows = []
    for name in names:
        for ref in (["V0", "A"] if name == "A_local" else ["V0"]):
            rows.append(dict(case=key, variant=name, reference=ref,
                             ms=float(np.median(samples[name])),
                             **ratio(samples[ref], samples[name], BASE_SEED)))
    info.update(samples_ms=samples, orders=orders, comparisons=rows)
    return info, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--shadow-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("use an even number of rounds >= 2")
    args.out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), *sorted((ROOT / "Code/src/physics").glob("*.py"))]
    payload = dict(environment=environment(), seed=BASE_SEED, cases={},
                   sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    rows = []
    for key in args.cases:
        result, comparisons = run(key, args.rounds, args.shadow_only)
        payload["cases"][key] = result
        rows.extend(comparisons)
        (args.out / "measurements.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if rows:
            with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(key, result["validation"]["work"]["shadow"], flush=True)


if __name__ == "__main__":
    main()
