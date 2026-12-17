# -*- coding: utf-8 -*-
"""P4-A 配对测量：V0 与候选版本交替重复、置信区间与逐步一致性。

与 ``bench_formal.py`` 的分工
----------------------------
- ``bench_formal``：单版本 5 轮筛选，记录吞吐中位数/P95、模块占比与工作量。
- 本脚本：V0 与候选的 10 轮**交替配对**；额外做逐步 P95 和逐步状态/缓存比对。
  所有 pass 彼此独立：吞吐、逐步计时、状态比对都不共享计时区间。

口径
----
1. 每轮重新构造同一场景并独立预热；偶数轮先 V0 后候选，奇数轮反过来。
2. 配对比 ``ratio_i = V0_i / candidate_i``（同一轮的两次测量），正式比率为
   ``median(ratio_i)``；95% 区间用逐轮比率的 bootstrap 百分位法。
3. 逐步 P95 来自只给 ``world.step()`` 计时的单独一遍，报告最慢步号；
   它不是吞吐 P95，也不来自插桩遍。
4. 逐步一致性在两个世界从相同预热快照锁步推进时逐物理步比较
   位姿、线速度、世界角动量和接触缓存摘要，记录首个分歧。

运行::

    python Code/scripts/bench_paired.py --experiment E7 --size 500 \
        --opts A1 A2 A3 --rounds 10 --out results/performance/p4/paired/E7_ALL
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "Code"))

from scripts.bench_contact_load import state_hash
from scripts.bench_formal import environment, prepare, raw_trial, summarize
from scripts.make_bench_scenes import BASE_SEED, DEFAULT_SIZES


FIELDS = ("position", "orientation", "linear_velocity", "angular_momentum")


def cache_snapshot(world) -> tuple:
    return tuple(sorted(
        (key, e.anchor_a, e.anchor_b, e.normal, e.normal_impulse, e.h,
         e.seen_epoch, e.warm_epoch)
        for key, e in world.solver.contacts.entries.items()
    ))


def first_difference(reference, candidate, step: int) -> dict | None:
    for index, (a, b) in enumerate(zip(reference.bodies, candidate.bodies)):
        for field in FIELDS:
            left, right = getattr(a, field), getattr(b, field)
            if left != right:
                return {
                    "step": step, "kind": "body", "body_index": index,
                    "body": a.name, "field": field,
                    "v0": list(left), "candidate": list(right),
                }
    if len(reference.bodies) != len(candidate.bodies):
        return {"step": step, "kind": "body_count",
                "v0": len(reference.bodies), "candidate": len(candidate.bodies)}
    left_cache, right_cache = cache_snapshot(reference), cache_snapshot(candidate)
    if left_cache != right_cache:
        for index, (a, b) in enumerate(zip(left_cache, right_cache)):
            if a != b:
                return {"step": step, "kind": "contact_cache", "index": index,
                        "v0": repr(a), "candidate": repr(b)}
        return {"step": step, "kind": "contact_cache_length",
                "v0": len(left_cache), "candidate": len(right_cache)}
    return None


def run_pairs(args) -> dict:
    v0_samples, candidate_samples = [], []
    rounds = []
    expected_scene_hash = expected_warmup_digest = expected_final_digest = None
    for index in range(args.rounds):
        order = ("v0", "candidate") if index % 2 == 0 else ("candidate", "v0")
        values = {}
        for version in order:
            opts = [] if version == "v0" else args.opts
            world, steps, warmup, _fp, scene_hash, _scene = prepare(
                args.experiment, args.size, args.seed, args.staggered,
                args.warmup_steps, args.steps, opt=opts,
            )
            warmup_digest = state_hash(world)
            ms_per_step, digest = raw_trial(world, steps)
            values[version] = {
                "ms_per_step": ms_per_step,
                "scene_sha256": scene_hash,
                "warmup_state_sha256": warmup_digest,
                "final_state_sha256": digest,
                "warmup_steps": warmup,
                "steps": steps,
            }
            expected_scene_hash = expected_scene_hash or scene_hash
            expected_warmup_digest = expected_warmup_digest or warmup_digest
            expected_final_digest = expected_final_digest or digest
            if scene_hash != expected_scene_hash:
                raise AssertionError(f"round {index}: scene hash changed")
            if warmup_digest != expected_warmup_digest or digest != expected_final_digest:
                raise AssertionError(f"round {index}: {version} state diverged")
        v0_samples.append(values["v0"]["ms_per_step"])
        candidate_samples.append(values["candidate"]["ms_per_step"])
        rounds.append({"round": index, "order": order, **values})

    ratios = [v / c for v, c in zip(v0_samples, candidate_samples)]
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(ratios), size=(args.bootstrap, len(ratios)))
    boot = np.median(np.asarray(ratios)[draws], axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    stats = {
        "rounds": args.rounds,
        "v0_ms_per_step": summarize(v0_samples),
        "candidate_ms_per_step": summarize(candidate_samples),
        "paired_ratios": ratios,
        "median_ratio": float(np.median(ratios)),
        "geometric_mean_ratio": float(np.exp(np.mean(np.log(ratios)))),
        "ratio_ci95_low": float(ci_low),
        "ratio_ci95_high": float(ci_high),
        "bootstrap_samples": args.bootstrap,
        "scene_sha256": expected_scene_hash,
        "warmup_state_sha256": expected_warmup_digest,
        "final_state_sha256": expected_final_digest,
    }
    return {"statistics": stats, "rounds": rounds}


def step_time_pass(base, steps: int, digest: str) -> dict:
    world = copy.deepcopy(base)
    samples = []
    for step in range(steps):
        started = time.perf_counter()
        world.step()
        samples.append((time.perf_counter() - started) * 1000.0)
    if state_hash(world) != digest:
        raise AssertionError("step-time pass changed physics state")
    array = np.asarray(samples)
    return {
        "samples_ms": [float(v) for v in samples],
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(np.max(array)),
        "slowest_step": int(np.argmax(array)),
    }


def stepwise_compare(args, v0_base, candidate_base, steps: int) -> dict:
    reference = copy.deepcopy(v0_base)
    candidate = copy.deepcopy(candidate_base)
    warmup_equal = state_hash(reference) == state_hash(candidate)
    divergence = None if warmup_equal else {
        "step": -1, "kind": "warmup_state",
        "v0": state_hash(reference), "candidate": state_hash(candidate),
    }
    checked = 0
    if warmup_equal:
        for step in range(steps):
            reference.step()
            candidate.step()
            checked = step + 1
            if state_hash(reference) != state_hash(candidate):
                divergence = first_difference(reference, candidate, step) or {
                    "step": step, "kind": "state_hash",
                    "v0": state_hash(reference), "candidate": state_hash(candidate),
                }
                break
    return {
        "warmup_state_equal": warmup_equal,
        "steps_checked": checked,
        "divergence": divergence,
    }


def write_outputs(directory: Path, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "paired_measurements.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    s = payload["statistics"]
    st = payload["step_times"]
    sw = payload["stepwise"]
    row = {
        "experiment": payload["arguments"]["experiment"],
        "size": payload["arguments"]["size"],
        "optimization": ",".join(payload["arguments"]["opts"]),
        "rounds": s["rounds"],
        "v0_median_ms": s["v0_ms_per_step"]["median_ms"],
        "candidate_median_ms": s["candidate_ms_per_step"]["median_ms"],
        "median_ratio": s["median_ratio"],
        "ci95_low": s["ratio_ci95_low"],
        "ci95_high": s["ratio_ci95_high"],
        "v0_step_p95_ms": st["v0"]["p95_ms"],
        "candidate_step_p95_ms": st["candidate"]["p95_ms"],
        "v0_slowest_step": st["v0"]["slowest_step"],
        "candidate_slowest_step": st["candidate"]["slowest_step"],
        "scene_sha256": s["scene_sha256"],
        "final_state_sha256": s["final_state_sha256"],
        "stepwise_checked": sw["steps_checked"],
        "stepwise_divergence": "" if sw["divergence"] is None else json.dumps(
            sw["divergence"], ensure_ascii=False),
    }
    with (directory / "paired_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    lines = [
        "P4-A paired measurement",
        "",
        f"case: {row['experiment']} N={row['size']} opts={row['optimization']}",
        f"rounds: {row['rounds']} (alternating V0/candidate order)",
        f"V0 median: {row['v0_median_ms']:.3f} ms/step",
        f"candidate median: {row['candidate_median_ms']:.3f} ms/step",
        f"paired ratio: {row['median_ratio']:.4f} "
        f"[95% CI {row['ci95_low']:.4f}, {row['ci95_high']:.4f}]",
        f"step P95: V0 {row['v0_step_p95_ms']:.3f} ms "
        f"(step {row['v0_slowest_step']}), candidate {row['candidate_step_p95_ms']:.3f} ms "
        f"(step {row['candidate_slowest_step']})",
        f"stepwise: checked {row['stepwise_checked']} steps, "
        f"divergence={row['stepwise_divergence'] or 'none'}",
        f"scene sha256: {row['scene_sha256']}",
    ]
    (directory / "paired_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=sorted(DEFAULT_SIZES), default="E7")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--opts", nargs="+", choices=["A1", "A2", "A3", "B1", "B2-build", "B2-shadow", "B2-local", "C1", "C2", "D1", "D2"], default=[])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--staggered", action="store_true")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.rounds < 2 or args.bootstrap < 100:
        parser.error("--rounds 至少 2，--bootstrap 至少 100")

    paired = run_pairs(args)
    v0_base, steps, _warmup, _fp, _hash, _scene = prepare(
        args.experiment, args.size, args.seed, args.staggered,
        args.warmup_steps, args.steps, opt=[],
    )
    candidate_base, cand_steps, _warmup2, _fp2, _hash2, _scene2 = prepare(
        args.experiment, args.size, args.seed, args.staggered,
        args.warmup_steps, args.steps, opt=args.opts,
    )
    if cand_steps != steps:
        raise AssertionError("candidate window differs from V0")
    digest = paired["statistics"]["final_state_sha256"]
    payload = {
        "method": "bench_paired/1",
        "environment": environment(),
        "arguments": vars(args),
        "control_variables": {
            "alternating_order": True,
            "independent_warmup": True,
            "rounds": args.rounds,
            "bootstrap_samples": args.bootstrap,
            "separate_passes": ["throughput", "step_time", "stepwise_state"],
        },
        **paired,
        "step_times": {
            "v0": step_time_pass(v0_base, steps, digest),
            "candidate": step_time_pass(candidate_base, steps, digest),
        },
        "stepwise": stepwise_compare(args, v0_base, candidate_base, steps),
    }
    write_outputs(Path(args.out), payload)
    s = payload["statistics"]
    divergence = payload["stepwise"]["divergence"]
    print(
        f"{args.experiment} N={args.size} opts={','.join(args.opts) or 'V0'} "
        f"ratio={s['median_ratio']:.4f} "
        f"CI=[{s['ratio_ci95_low']:.4f}, {s['ratio_ci95_high']:.4f}] "
        f"stepwise={'DIVERGED' if divergence else 'ok'}",
        flush=True,
    )
    if divergence is not None:
        print(f"逐步状态分歧已写入 {args.out}: {divergence}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
