# -*- coding: utf-8 -*-
"""按流程图拆分每个子步的分阶段耗时与工作量（E1–E7 场景）。

设计要点
--------
1. **三遍运行**：从相同的预热状态分别测原始 ms/步、独占耗时和详细工作量。
   三遍的末态逐位比对，不一致直接报错——采集器绝不能改变物理。
2. **独占耗时**：嵌套调用从父调用扣除，七个模块百分比可直接相加。
3. **计数口径**：空探测、持续接触、新事件由 ``world.py`` 的钩子分别记录；
   ``toi_probes - toi_events`` 不作为空探测估计值。

运行::

    python Code/scripts/bench_pipeline.py --experiments E2 E5 E7 --sizes 10 --out results/performance/pipeline_20261216

产物：``per_substep.csv``（逐子步）、``summary.csv``、``measurements.json``、``summary.txt``。
"""
from __future__ import annotations

import argparse
import csv
import copy
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))

from src.physics.profiler import MODULES, _slug
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec
from scripts.make_bench_scenes import BASE_SEED, DEFAULT_SIZES, make_scene
from scripts.bench_contact_load import stage_passes, state_hash as state_digest


def environment() -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
        except Exception:
            return ""
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_head": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
    }


def flatten(record: dict, experiment: str, size: int) -> dict:
    row = {
        "experiment": experiment,
        "size": size,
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
    return row


# 预运行步数、采样步数。None 表示一直采到场景末尾。
WINDOWS = {
    "E1": (5, 60), "E2": (130, 30), "E3": (60, 60),
    "E4": (0, None), "E5": (0, None), "E6": (0, None), "E7": (60, 120),
}


def measurement_window(experiment, total, warmup_steps=None, steps=None):
    warmup, length = WINDOWS[experiment]
    if warmup_steps is not None:
        warmup = warmup_steps
    if steps is not None:
        length = steps
    if warmup < 0 or warmup >= total or (length is not None and length <= 0):
        raise ValueError(f"{experiment}: invalid window ({warmup}, {length}) for {total} steps")
    remaining = total - warmup
    return warmup, min(length, remaining) if length is not None else remaining


def validate_load(experiment, counts):
    """拒绝把未出现目标负载的采样当作正式结果。"""
    if experiment == "E1":
        if counts["global_manifolds_total"] or counts["solver_calls"]:
            raise ValueError("E1: unexpected free-flight contact")
        return
    required = {
        "E2": ("new_ground_pairs",),
        "E3": ("persistent_contacts", "dynamic_pair_manifolds"),
        "E4": ("toi_new_events", "dynamic_pair_manifolds"),
        "E5": ("toi_new_events", "dynamic_pair_manifolds"),
        "E6": ("toi_new_events", "dynamic_pair_manifolds"),
        "E7": ("dynamic_pair_manifolds",),
    }
    missing = [k for k in ("solver_calls", *required[experiment]) if not counts[k]]
    if missing:
        raise ValueError(f"{experiment}: target load missing {missing}. "
                         "Check --sizes, --warmup-steps and --steps.")


def run_case(experiment: str, size: int, steps: int | None = None, seed: int = BASE_SEED,
             *, warmup_steps: int | None = None, staggered: bool = False) -> dict:
    scene = make_scene(experiment, size, seed, staggered=staggered)
    base = PhysicsWorld.from_scene(SceneSpec.from_dict(scene))
    total = round(base.simulation.duration / base.simulation.physics_dt)
    warmup, length = measurement_window(experiment, total, warmup_steps, steps)
    for _ in range(warmup):
        base.step()

    # 同一份预热状态包含接触缓存。深拷贝、末态检查和序列化均不计入计时。
    raw = copy.deepcopy(base)
    started = time.perf_counter()
    for _ in range(length):
        raw.step()
    raw_ms = (time.perf_counter() - started) * 1000.0
    raw.check_finite()
    digest = state_digest(raw)

    timing, timing_ms, workload_ms = stage_passes(base, length, digest, f"{experiment} N={size}")
    summary = timing.summary()
    validate_load(experiment, summary["workload_total"])
    summary.update({
        "mode": "separate",
        "experiment": experiment, "size": size, "staggered": staggered,
        "warmup_steps": warmup, "steps": length, "available_steps": total,
        "raw_ms_per_step": raw_ms / length,
        "instrumentation_overhead_ratio": timing_ms / raw_ms if raw_ms else None,
        "workload_overhead_ratio": workload_ms / raw_ms if raw_ms else None,
        "final_state_sha256": digest,
        "bodies": len(base.bodies),
    })
    return {"summary": summary, "records": timing.records}


def write_outputs(directory: Path, payload: dict, rows: list[dict]) -> None:
    (directory / "measurements.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (directory / "per_substep.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fields = [
        "experiment", "size", "bodies", "staggered", "warmup_steps", "steps", "raw_ms_per_step", "ms_per_substep",
        "instrumentation_overhead_ratio", "workload_overhead_ratio", "candidate_pairs_generated", "narrowphase_checks",
        "toi_queries", "toi_probes", "toi_empty_probes", "toi_new_events",
        "toi_persistent_events", "persistent_contacts", "cache_hit_rate",
        "new_contact_pairs", "new_ground_pairs", "ground_manifolds", "dynamic_pair_manifolds",
        "event_state_changed_bodies", "event_velocity_changed_bodies", "event_redetected_bodies",
        "event_contacting_bodies", "event_resolved_bodies",
    ] + [f"pct_{_slug(name)}" for name in MODULES]
    with (directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in payload["results"]:
            summary = result["summary"]
            row = dict(summary)
            row.update(summary["workload_total"])
            row.update({f"pct_{_slug(name)}": pct
                        for name, pct in summary["percent_by_module"].items()})
            writer.writerow({field: row[field] for field in fields})

    lines = [
        "Pipeline stage measurements (exclusive module times)",
        "",
        "Three passes from one warmed snapshot: raw, timing, workload.",
        "Final states are compared bit-for-bit; a mismatch aborts the experiment.",
        "toi_probes - toi_events is NOT an empty-probe count: persistent contacts also consume probes.",
        "state_changed_bodies includes pose advance; velocity_changed_bodies isolates solver response.",
        "",
        f"{'case':<8}{'N':>5}{'raw ms/step':>13}{'prof ms/sub':>13}  "
        + " ".join(f"{_slug(name)[:10]:>10}" for name in MODULES),
    ]
    for result in payload["results"]:
        s = result["summary"]
        modules = " ".join(
            f"{s['percent_by_module'][name]:9.1f}%" for name in MODULES
        )
        lines.append(
            f"{s['experiment']:<8}{s['size']:>5}{s['raw_ms_per_step']:>13.3f}"
            f"{s['ms_per_substep']:>13.3f}  {modules}"
        )
        counts = s["workload_total"]
        lines.append(
            f"         cand={counts.get('candidate_pairs_generated', 0)} "
            f"narrow={counts.get('narrowphase_checks', 0)} "
            f"toi_q={counts.get('toi_queries', 0)} "
            f"probes={counts.get('toi_probes', 0)} "
            f"empty={counts.get('toi_empty_probes', 0)} "
            f"new={counts.get('toi_new_events', 0)} "
            f"persistent={counts.get('toi_persistent_events', 0)} "
            f"persistent_contacts={counts.get('persistent_contacts', 0)} "
            f"cache_hit={s['cache_hit_rate']:.3f}"
        )
    (directory / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=sorted(DEFAULT_SIZES),
                        default=sorted(DEFAULT_SIZES))
    parser.add_argument("--sizes", nargs="+", type=int,
                        help="覆盖默认规模档（对所有选中实验生效）")
    parser.add_argument("--warmup-steps", type=int, help="覆盖场景的默认预运行步数")
    parser.add_argument("--steps", type=int, help="覆盖采样步数，最多到场景结束")
    parser.add_argument("--staggered", action="store_true", help="E5 多条球链错峰入射")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--out", default="results/performance/pipeline")
    args = parser.parse_args()
    if args.staggered and args.experiments != ["E5"]:
        parser.error("--staggered 仅用于 --experiments E5")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps 必须非负")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps 必须为正")

    directory = ROOT / args.out
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "pipeline/2",
        "environment": environment(),
        "arguments": vars(args),
        "modules": list(MODULES),
        "results": [],
    }
    rows: list[dict] = []
    for experiment in args.experiments:
        sizes = args.sizes or DEFAULT_SIZES[experiment]
        for size in sizes:
            try:
                result = run_case(experiment, size, args.steps, args.seed,
                                  warmup_steps=args.warmup_steps, staggered=args.staggered)
            except ValueError as error:
                parser.error(f"N={size}: {error}")
            payload["results"].append(result)
            rows.extend(
                flatten(record, experiment, size) for record in result["records"]
            )
            s = result["summary"]
            print(f"{experiment} N={size:<4} raw={s['raw_ms_per_step']:8.3f} ms/step "
                  f"prof={s['ms_per_substep']:7.3f} ms/substep "
                  f"empty={s['event_kinds']['empty_probe']} new={s['event_kinds']['new']}",
                  flush=True)
            write_outputs(directory, payload, rows)
    print(f"已写出 {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
