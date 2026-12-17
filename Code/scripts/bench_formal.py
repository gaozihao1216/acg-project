# -*- coding: utf-8 -*-
"""正式性能测量：控制变量、重复统计、分遍采样与四类图表。

统计口径（2.3）
--------------
- 每个试验都从**同一场景 + 同一随机种子**重新构造世界，并独立预热；
  同一 case 的每次重复使用相同预热步数、采样步数、物理/求解/TOI/暖启动/容差配置。
- 纯运行计时（无插桩）重复 ``--trials`` 次（默认 5），记录中位数、P95、最小/最大与极差。
- 模块独占耗时与工作量由现有三遍采样器的 timing/workload 两遍单独产生；
  cProfile 另起一遍，只写 .prof 与函数摘要，不参与任何墙钟统计。
- 诊断遍（峰值穿透）也在计时之外，单独从同一预热快照推进。
- 加速比默认以 ``broadphase=brute`` 为基线；基线只改宽阶段，其余配置逐字相同，
  末态与优化路径比对后才计入。默认仅对 N ≤ 50 跑基线，避免 O(N²) 把实验拖到不可行。

四类图表
--------
1. ``01_steps_vs_N.png``      刚体数量 vs 中位数步耗时（含 P95 与波动范围）
2. ``02_module_stacked.png``  各场景模块耗时占比堆叠图
3. ``03_toi_vs_cost.png``     TOI 新事件频率 vs 步耗时
4. ``04_error_vs_efficiency.png`` 峰值穿透 vs 步耗时

运行::

    python Code/scripts/bench_formal.py --trials 5 --out results/performance/formal
"""
from __future__ import annotations

import argparse
import copy
import csv
import cProfile
import hashlib
import io
import json
import math
import platform
import pstats
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from scripts.bench_contact_load import stage_passes, state_hash
from scripts.bench_pipeline import (
    environment, measurement_window, validate_load,
)
from scripts.make_bench_scenes import BASE_SEED, DEFAULT_SIZES, make_scene
from src.physics.profiler import MODULES, _slug
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec


def config_fingerprint(scene: dict, seed: int, staggered: bool,
                       warmup: int, steps: int, scene_sha256: str,
                       opt: list[str] | None = None) -> str:
    """冻结输入指纹：仿真参数 + 种子 + 完整场景 + 窗口 + 优化开关。"""
    payload = {
        "simulation": scene["simulation"],
        "seed": seed,
        "staggered": staggered,
        "object_count": len(scene["objects"]),
        "scene_sha256": scene_sha256,
        "warmup_steps": warmup,
        "steps": steps,
        "optimization_flags": sorted(opt or ()),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def prepare(experiment: str, size: int, seed: int, staggered: bool,
            warmup_steps, steps, *, broadphase: str | None = None,
            opt: list[str] | None = None):
    """构造世界、独立预热，返回预热快照与实际采样窗口。"""
    scene = make_scene(experiment, size, seed, staggered=staggered)
    if broadphase is not None:
        scene["simulation"]["broadphase"] = broadphase
    scene_sha256 = hashlib.sha256(
        json.dumps(scene, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    world = PhysicsWorld.from_scene(SceneSpec.from_dict(scene))
    if sum(flag.startswith("B2-") for flag in opt or ()) > 1:
        raise ValueError("B2 modes are mutually exclusive")
    if opt and ("D1" in opt or "D2" in opt):
        world.configure_broadphase(d1="D1" in opt, d2="D2" in opt)
    if opt and ("C1" in opt or "C2" in opt):
        world.configure_gjk(c1="C1" in opt, c2="C2" in opt)
    for flag in opt or ():
        if flag.startswith("A"):
            setattr(world.solver, f"opt_{flag.lower()}", True)
        elif flag in ("B2-build", "B2-shadow", "B2-local"):
            world.configure_event_islands(flag.split("-")[1])
        elif flag == "B1":
            world.islands_enabled = True
            world.island_tracker.reset()
    total = round(world.simulation.duration / world.simulation.physics_dt)
    warmup, length = measurement_window(experiment, total, warmup_steps, steps)
    for _ in range(warmup):
        world.step()
    if world.step_count != warmup:
        raise AssertionError(f"{experiment}: warmup step_count mismatch")
    world.check_finite()
    fingerprint = config_fingerprint(
        scene, seed, staggered, warmup, length, scene_sha256, opt,
    )
    return world, length, warmup, fingerprint, scene_sha256, scene


def raw_trial(base, steps: int) -> tuple[float, str]:
    """无插桩纯运行：深拷贝预热快照后只计时 world.step()。"""
    world = copy.deepcopy(base)
    started = time.perf_counter()
    for _ in range(steps):
        world.step()
    elapsed = time.perf_counter() - started
    world.check_finite()
    return elapsed * 1000.0 / steps, state_hash(world)


def diagnose(base, steps: int, digest: str) -> dict:
    """独立诊断遍：峰值穿透与终态速度，不进入任何计时。"""
    world = copy.deepcopy(base)
    peak_mm = 0.0
    for _ in range(steps):
        world.step()
        peak_mm = max(peak_mm, world.max_penetration() * 1000.0)
    if state_hash(world) != digest:
        raise AssertionError("diagnostic pass changed physics state")
    return {
        "peak_penetration_mm": peak_mm,
        "final_penetration_mm": world.max_penetration() * 1000.0,
        "final_max_speed": world.max_speed(),
    }


def profile_pass(base, steps: int, path: Path) -> dict:
    """独立 cProfile 遍；结果不参与墙钟统计。"""
    world = copy.deepcopy(base)
    profiler = cProfile.Profile()
    started = time.perf_counter()
    profiler.enable()
    for _ in range(steps):
        world.step()
    profiler.disable()
    wall_ms = (time.perf_counter() - started) * 1000.0
    path.parent.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(str(path))
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats("cumulative").print_stats(12)
    return {
        "profile_file": str(path.relative_to(ROOT)).replace("\\", "/"),
        "wall_ms": wall_ms,
        "top_cumulative": stream.getvalue(),
    }


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "samples": len(values),
        "values": [float(v) for v in values],
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
        "range_ms": float(np.max(array) - np.min(array)),
    }


ISLAND_FIELDS = (
    "island_count", "largest_island_size", "mean_island_size", "isolated_body_count",
    "island_build_ms", "island_build_total_ms", "island_build_p95_ms",
    "island_build_median_ms", "island_build_calls", "island_merge_count",
    "island_split_count", "island_count_mean", "island_count_min", "island_count_max",
)


def island_window(records):
    """拓扑字段保留末子步快照。计时按物理步求和后汇总，合并和拆分累计。"""
    if not records or "islands" not in records[0]:
        return None
    by_step = {}
    snapshots = []
    for record in records:
        stats = record["islands"]
        snapshots.append(stats)
        step = record["step"]
        by_step[step] = by_step.get(step, 0.0) + stats["island_build_ms"]
    costs = list(by_step.values())
    counts = [s["island_count"] for s in snapshots]
    return {
        **snapshots[-1],
        "island_build_ms": sum(costs) / len(costs),
        "island_build_total_ms": sum(costs),
        "island_build_median_ms": float(np.median(costs)),
        "island_build_p95_ms": float(np.percentile(costs, 95)),
        "island_build_calls": len(snapshots),
        "island_merge_count": sum(s["island_merge_count"] for s in snapshots),
        "island_split_count": sum(s["island_split_count"] for s in snapshots),
        "island_count_mean": sum(counts) / len(counts),
        "island_count_min": min(counts),
        "island_count_max": max(counts),
    }


def run_formal_case(experiment: str, size: int, args) -> dict:
    key = f"{experiment}_n{size:04d}"
    override = args.window_map.get(experiment, {})
    warmup_steps = override.get("warmup_steps", args.warmup_steps)
    steps = override.get("steps", args.steps)
    base, length, warmup, fingerprint, scene_sha256, scene = prepare(
        experiment, size, args.seed, args.staggered,
        warmup_steps, steps, opt=args.opt,
    )
    samples = []
    digests = []
    for _ in range(args.trials):
        ms_per_step, digest = raw_trial(base, length)
        samples.append(ms_per_step)
        digests.append(digest)
    if len(set(digests)) != 1:
        raise AssertionError(f"{key}: repeated trials diverged")
    digest = digests[0]
    raw_stats = summarize(samples)

    timing, _timing_ms, _workload_ms = stage_passes(base, length, digest, key)
    summary = timing.summary()
    summary["islands"] = island_window(timing.records)
    try:
        validate_load(experiment, summary["workload_total"])
        load_validation = {"status": "ok", "error": None}
    except ValueError as error:
        load_validation = {"status": "failed", "error": str(error)}
        if args.load_validation == "strict":
            raise
    counts = summary["workload_total"]
    summary.update({
        "load_validation": load_validation,
        "experiment": experiment,
        "size": size,
        "bodies": len(base.bodies),
        "staggered": args.staggered,
        "warmup_steps": warmup,
        "steps": length,
        "config_fingerprint": fingerprint,
        "scene_sha256": scene_sha256,
        "optimization": sorted(args.opt),
        "final_state_sha256": digest,
        "raw": raw_stats,
        "diagnostics": diagnose(base, length, digest),
        "toi_new_events_per_step": counts.get("toi_new_events", 0) / length,
    })

    if args.profile:
        profile_dir = ROOT / args.out / "profiles"
        summary["cprofile"] = profile_pass(base, length, profile_dir / f"{key}.prof")

    if args.baseline == "brute":
        if size > args.baseline_max_size:
            summary["speedup"] = {
                "baseline": "brute", "status": "skipped",
                "reason": f"N={size} exceeds --baseline-max-size={args.baseline_max_size}",
            }
        else:
            baseline_world, baseline_length, _, _, _, _ = prepare(
                experiment, size, args.seed, args.staggered,
                warmup_steps, steps, broadphase="brute", opt=args.opt,
            )
            if baseline_length != length:
                raise AssertionError(f"{key}: baseline window differs")
            baseline_samples = []
            baseline_digests = []
            for _ in range(args.trials):
                ms, state = raw_trial(baseline_world, length)
                baseline_samples.append(ms)
                baseline_digests.append(state)
            baseline_stats = summarize(baseline_samples)
            summary["baseline"] = baseline_stats
            summary["speedup"] = {
                "baseline": "brute",
                "status": "ok" if set(baseline_digests) == {digest} else "state_mismatch",
                "baseline_median_ms": baseline_stats["median_ms"],
                "optimized_median_ms": raw_stats["median_ms"],
                "ratio": (
                    baseline_stats["median_ms"] / raw_stats["median_ms"]
                    if raw_stats["median_ms"] > 0 else None
                ),
            }
    else:
        summary["speedup"] = {"baseline": "none", "status": "not_requested"}

    return {"summary": summary, "records": timing.records}


FORMAL_FIELDS = [
    "experiment", "size", "bodies", "staggered", "steps", "config_fingerprint", "scene_sha256", "optimization", "final_state_sha256",
    *ISLAND_FIELDS,
    "median_ms", "p95_ms", "min_ms", "max_ms", "range_ms", "samples",
    "peak_penetration_mm", "final_penetration_mm", "final_max_speed",
    "toi_new_events_per_step", "toi_new_events", "toi_empty_probes",
    "candidate_pairs_generated", "narrowphase_checks", "cache_hit_rate",
    "speedup_ratio", "speedup_status",
] + [f"pct_{_slug(name)}" for name in MODULES]


def _row(summary: dict) -> dict:
    raw = summary["raw"]
    counts = summary["workload_total"]
    speedup = summary["speedup"]
    row = {
        "experiment": summary["experiment"],
        "size": summary["size"],
        "bodies": summary["bodies"],
        "staggered": summary["staggered"],
        "steps": summary["steps"],
        "config_fingerprint": summary["config_fingerprint"],
        "scene_sha256": summary["scene_sha256"],
        "optimization": ",".join(summary["optimization"]),
        "final_state_sha256": summary["final_state_sha256"],
        "median_ms": raw["median_ms"],
        "p95_ms": raw["p95_ms"],
        "min_ms": raw["min_ms"],
        "max_ms": raw["max_ms"],
        "range_ms": raw["range_ms"],
        "samples": raw["samples"],
        "peak_penetration_mm": summary["diagnostics"]["peak_penetration_mm"],
        "final_penetration_mm": summary["diagnostics"]["final_penetration_mm"],
        "final_max_speed": summary["diagnostics"]["final_max_speed"],
        "toi_new_events_per_step": summary["toi_new_events_per_step"],
        "toi_new_events": counts.get("toi_new_events", 0),
        "toi_empty_probes": counts.get("toi_empty_probes", 0),
        "candidate_pairs_generated": counts.get("candidate_pairs_generated", 0),
        "narrowphase_checks": counts.get("narrowphase_checks", 0),
        "cache_hit_rate": summary["cache_hit_rate"],
        "speedup_ratio": speedup.get("ratio"),
        "speedup_status": speedup.get("status", ""),
    }
    islands = summary.get("islands") or {}
    for key in ISLAND_FIELDS:
        row[key] = islands.get(key, "")
    for name in MODULES:
        row[f"pct_{_slug(name)}"] = summary["percent_by_module"][name]
    return row


def make_plots(results: list[dict], directory: Path) -> None:
    rows = [_row(result["summary"]) for result in results]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    experiments = sorted({row["experiment"] for row in rows})
    color = {code: colors[i % len(colors)] for i, code in enumerate(experiments)}

    # 1. 规模 vs 步耗时（含波动范围）
    fig, ax = plt.subplots(figsize=(9, 6))
    for code in experiments:
        group = sorted((r for r in rows if r["experiment"] == code), key=lambda r: r["size"])
        xs = [r["size"] for r in group]
        ax.errorbar(xs, [r["median_ms"] for r in group],
                    yerr=[[r["median_ms"] - r["min_ms"] for r in group],
                          [r["max_ms"] - r["median_ms"] for r in group]],
                    marker="o", capsize=3, label=code, color=color[code])
        ax.plot(xs, [r["p95_ms"] for r in group], linestyle="--", alpha=.5, color=color[code])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("刚体数量 N")
    ax.set_ylabel("步耗时 ms（点=中位数，须=P95，棒=波动范围）")
    ax.set_title("刚体数量与物理步耗时")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "01_steps_vs_N.png", dpi=160)
    plt.close(fig)

    # 2. 模块耗时堆叠
    fig, ax = plt.subplots(figsize=(max(11, len(rows) * .45), 6))
    labels = [f"{r['experiment']}-{r['size']}" for r in rows]
    bottom = np.zeros(len(rows))
    for name in MODULES:
        values = np.array([r[f"pct_{_slug(name)}"] for r in rows])
        ax.bar(labels, values, bottom=bottom, label=name)
        bottom += values
    ax.set_ylabel("独占耗时占比 %")
    ax.set_title("各场景的模块耗时堆叠")
    ax.tick_params(axis="x", rotation=60)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.35), ncol=4)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(directory / "02_module_stacked.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. TOI 事件 vs 计算成本
    fig, ax = plt.subplots(figsize=(9, 6))
    for code in experiments:
        group = [r for r in rows if r["experiment"] == code and r["toi_new_events"] > 0]
        if not group:
            continue
        ax.scatter([r["toi_new_events_per_step"] for r in group],
                   [r["median_ms"] for r in group],
                   label=code, color=color[code], s=70)
        for r in group:
            ax.annotate(f"{r['experiment']}-{r['size']}",
                        (r["toi_new_events_per_step"], r["median_ms"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("每步 TOI 新事件数")
    ax.set_ylabel("步耗时中位数 ms")
    ax.set_title("TOI 事件数量与计算耗时")
    ax.grid(alpha=.25)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "03_toi_vs_cost.png", dpi=160)
    plt.close(fig)

    # 4. 误差 vs 效率
    fig, ax = plt.subplots(figsize=(9, 6))
    for code in experiments:
        group = [r for r in rows if r["experiment"] == code]
        ax.scatter([r["peak_penetration_mm"] for r in group],
                   [r["median_ms"] for r in group],
                   label=code, color=color[code], s=70)
        for r in group:
            ax.annotate(f"{r['experiment']}-{r['size']}",
                        (r["peak_penetration_mm"], r["median_ms"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("峰值穿透 mm（物理误差）")
    ax.set_ylabel("步耗时中位数 ms")
    ax.set_yscale("log")
    ax.set_title("物理误差与计算效率")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "04_error_vs_efficiency.png", dpi=160)
    plt.close(fig)


def write_outputs(directory: Path, payload: dict, results: list[dict], plots: bool) -> None:
    rows = [_row(result["summary"]) for result in results]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "formal_measurements.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (directory / "formal_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FORMAL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [
        "正式性能测量（控制变量：场景/种子/步长/子步/迭代/TOI/暖启动/容差/环境）",
        "",
        "纯运行计时、模块计时、cProfile 与诊断分开执行；每组独立预热并重复多次。",
        "中位数与 P95 来自无插桩运行；模块占比来自单独 timing/workload 两遍。",
        "加速比 = brute 宽阶段中位数 / spatial_hash 中位数；>1 表示哈希更快。",
        "",
        f"{'case':<11}{'N':>5}{'median':>10}{'P95':>10}{'range':>10}"
        f"{'peak_mm':>10}{'TOI/步':>9}{'speedup':>9}",
    ]
    for row in rows:
        lines.append(
            f"{row['experiment'] + '-' + str(row['size']):<11}{row['size']:>5}"
            f"{row['median_ms']:>10.3f}{row['p95_ms']:>10.3f}{row['range_ms']:>10.3f}"
            f"{row['peak_penetration_mm']:>10.3f}{row['toi_new_events_per_step']:>9.2f}"
            f"{('-' if row['speedup_ratio'] is None else format(row['speedup_ratio'], '.2f')):>9}"
        )
    (directory / "formal_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if plots:
        make_plots(results, directory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=sorted(DEFAULT_SIZES),
                        default=sorted(DEFAULT_SIZES))
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--windows", help='按实验覆盖窗口，例如 \'{"E4":{"warmup_steps":0,"steps":60}}\'')
    parser.add_argument("--staggered", action="store_true")
    parser.add_argument("--opt", nargs="+", choices=["A1", "A2", "A3", "B1", "B2-build", "B2-shadow", "B2-local", "C1", "C2", "D1", "D2"], default=[],
                        help="P4 优化开关；省略为 V0")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--baseline", choices=["none", "brute"], default="brute")
    parser.add_argument("--baseline-max-size", type=int, default=50)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--load-validation", choices=["strict", "record"], default="strict",
                        help="目标负载缺失时中止或仅记录（E4 后期窗口用 record）")
    parser.add_argument("--out", default="results/performance/formal")
    args = parser.parse_args()
    if args.trials < 5:
        parser.error("正式实验要求 --trials >= 5")
    if args.staggered and args.experiments != ["E5"]:
        parser.error("--staggered 仅用于 --experiments E5")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps 必须非负")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps 必须为正")
    try:
        args.window_map = json.loads(args.windows) if args.windows else {}
    except json.JSONDecodeError as error:
        parser.error(f"--windows 不是合法 JSON: {error}")
    if not isinstance(args.window_map, dict) or any(
        key not in DEFAULT_SIZES for key in args.window_map
    ):
        parser.error("--windows 的键必须是 E1–E7")
    for code, override in args.window_map.items():
        if not isinstance(override, dict):
            parser.error(f"--windows.{code} 必须是对象")
        if "warmup_steps" in override and override["warmup_steps"] < 0:
            parser.error(f"--windows.{code}.warmup_steps 必须非负")
        if "steps" in override and override["steps"] < 1:
            parser.error(f"--windows.{code}.steps 必须为正")

    directory = ROOT / args.out
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "bench_formal/2",
        "environment": environment(),
        "arguments": vars(args),
        "control_variables": {
            "scene_seed": args.seed,
            "independent_warmup": True,
            "trials": args.trials,
            "passes": ["raw", "timing", "workload", "diagnostics"]
                      + (["cprofile"] if args.profile else []),
            "statistics": ["median", "p95", "min", "max", "range"],
        },
        "results": [],
    }
    results = []
    for experiment in args.experiments:
        sizes = args.sizes or DEFAULT_SIZES[experiment]
        for size in sizes:
            result = run_formal_case(experiment, size, args)
            results.append(result)
            payload["results"].append(result)
            summary = result["summary"]
            print(
                f"{experiment} N={size:<4} median={summary['raw']['median_ms']:8.3f} ms "
                f"P95={summary['raw']['p95_ms']:8.3f} "
                f"range={summary['raw']['range_ms']:7.3f} "
                f"speedup={summary['speedup'].get('ratio')}",
                flush=True,
            )
            write_outputs(directory, payload, results, not args.no_plots)
    print(f"已写出 {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
