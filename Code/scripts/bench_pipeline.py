# -*- coding: utf-8 -*-
"""按流程图拆分每个子步的分阶段耗时与工作量（E1–E7 场景）。

设计要点
--------
1. **两遍运行**：先不插桩测原始 ms/步，再用 ``StepProfiler`` 测模块耗时。
   两遍的末态逐位比对，不一致直接报错——采集器绝不能改变物理。
2. **独占耗时**：嵌套调用从父调用扣除，七个模块百分比可直接相加。
3. **计数口径**：空探测、持续接触、新事件由 ``world.py`` 的钩子分别记录；
   ``toi_probes - toi_events`` 不作为空探测估计值。

运行::

    python Code/scripts/bench_pipeline.py --steps 12 --out results/performance/pipeline_20261216

产物：``per_substep.csv``（逐子步）、``summary.csv``、``measurements.json``、``summary.txt``。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))

from src.physics.profiler import MODULES, StepProfiler, _slug
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec
from scripts.make_bench_scenes import DEFAULT_SIZES, make_scene


def state_digest(world) -> str:
    payload = [
        [b.name, b.position, b.orientation, b.linear_velocity, b.angular_momentum]
        for b in world.bodies
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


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


def run_case(experiment: str, size: int, steps: int, seed: int) -> dict:
    scene = make_scene(experiment, size, seed)
    total_steps = int(round(scene["simulation"]["duration"] / scene["simulation"]["physics_dt"]))
    used_steps = max(1, min(steps, total_steps))

    raw_world = PhysicsWorld.from_scene(SceneSpec.from_dict(scene))
    started = time.perf_counter()
    for _ in range(used_steps):
        raw_world.step()
    raw_ms_per_step = (time.perf_counter() - started) / used_steps * 1000.0
    raw_digest = state_digest(raw_world)

    profiled = PhysicsWorld.from_scene(SceneSpec.from_dict(scene))
    with StepProfiler(profiled) as profiler:
        for _ in range(used_steps):
            profiled.step()
    if state_digest(profiled) != raw_digest:
        raise AssertionError(f"{experiment} N={size}: profiled run changed physics state")

    summary = profiler.summary()
    summary.update({
        "experiment": experiment,
        "size": size,
        "steps": used_steps,
        "available_steps": total_steps,
        "raw_ms_per_step": raw_ms_per_step,
        "instrumentation_overhead_ratio": (
            summary["wall_ms"] / used_steps / raw_ms_per_step if raw_ms_per_step > 0 else 0.0
        ),
        "final_state_sha256": raw_digest,
        "bodies": len(scene["objects"]),
    })
    return {"summary": summary, "records": profiler.records}


def write_outputs(directory: Path, payload: dict, rows: list[dict]) -> None:
    (directory / "measurements.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (directory / "per_substep.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fields = [
        "experiment", "size", "bodies", "steps", "raw_ms_per_step", "ms_per_substep",
        "instrumentation_overhead_ratio", "candidate_pairs_generated", "narrowphase_checks",
        "toi_queries", "toi_probes", "toi_empty_probes", "toi_new_events",
        "toi_persistent_events", "persistent_contacts", "cache_hit_rate",
        "event_state_changed_bodies", "event_redetected_bodies", "event_resolved_bodies",
    ] + [f"pct_{_slug(name)}" for name in MODULES]
    with (directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for result in payload["results"]:
            summary = result["summary"]
            row = dict(summary)
            row.update(summary["workload_total"])
            row.update(summary["percent_by_module"])
            writer.writerow(row)

    lines = [
        "Pipeline stage measurements (exclusive module times)",
        "",
        "Two passes per case: raw timing without wrappers, then a profiled pass.",
        "Final states are compared bit-for-bit; a mismatch aborts the experiment.",
        "toi_probes - toi_events is NOT an empty-probe count: persistent contacts also consume probes.",
        "state_changed_bodies includes pose advance; velocity_changed_bodies isolates solver response.",
        "",
        f"{'case':<8}{'N':>5}{'raw ms/step':>13}{'prof ms/sub':>13}  "
        + " ".join(f"{_slug(name)[:10]:>10}" for name in MODULES[:-1]),
    ]
    for result in payload["results"]:
        s = result["summary"]
        modules = " ".join(
            f"{s['percent_by_module'][name]:9.1f}%" for name in MODULES[:-1]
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
    parser.add_argument("--steps", type=int, default=12, help="每个场景运行的物理步数")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--out", default="results/performance/pipeline")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须为正")

    directory = ROOT / args.out
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "pipeline/1",
        "environment": environment(),
        "arguments": vars(args),
        "modules": list(MODULES),
        "results": [],
    }
    rows: list[dict] = []
    for experiment in args.experiments:
        sizes = args.sizes or DEFAULT_SIZES[experiment]
        for size in sizes:
            result = run_case(experiment, size, args.steps, args.seed)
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
