"""分阶段计时与工作量采集的正确性（含空探测 / 持续接触 / 新事件分类）。"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_bench_scenes import make_scene
from src.physics.profiler import MODULES, StepProfiler
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec


def make_world(code, count):
    return PhysicsWorld.from_scene(SceneSpec.from_dict(make_scene(code, count)))


def state(world):
    return [
        (b.position, b.orientation, b.linear_velocity, b.angular_momentum)
        for b in world.bodies
    ]


def collect(code, count, steps):
    world = make_world(code, count)
    with StepProfiler(world) as profiler:
        for _ in range(steps):
            world.step()
    return profiler


class StageProfilerTests(unittest.TestCase):
    def test_profiler_does_not_change_physics(self):
        reference = make_world("E5", 20)
        profiled = make_world("E5", 20)
        with StepProfiler(profiled) as profiler:
            for _ in range(48):
                profiled.step()
        for _ in range(48):
            reference.step()
        self.assertEqual(state(reference), state(profiled))
        self.assertFalse(profiler._attached)

    def test_exclusive_stage_seconds_partition(self):
        profiler = collect("E5", 20, 48)
        summary = profiler.summary()
        self.assertEqual(set(summary["seconds_by_module_ms"]), set(MODULES))
        self.assertGreater(summary["seconds_by_module_ms"]["Integration"], 0)
        self.assertGreaterEqual(summary["seconds_by_module_ms"]["Other"], 0)
        self.assertAlmostEqual(sum(summary["percent_by_module"].values()), 100.0, places=6)
        for record in profiler.records:
            self.assertAlmostEqual(sum(record["percent"].values()), 100.0, places=6)

    def test_candidate_and_narrowphase_workload(self):
        profiler = collect("E3", 10, 24)
        counts = profiler.summary()["workload_total"]
        self.assertGreater(counts["candidate_pairs_generated"], 0)
        self.assertGreater(counts["narrowphase_checks"], 0)
        self.assertGreater(counts["global_manifolds_total"], 0)
        self.assertGreater(counts["persistent_contacts"], 0)

    def test_probe_classification_separates_empty_and_persistent(self):
        profiler = collect("E4", 25, 120)
        counts = profiler.summary()["workload_total"]
        self.assertGreater(counts["toi_probes"], 0)
        self.assertEqual(
            counts["toi_probes"],
            counts["toi_empty_probes"] + counts["toi_new_events"] + counts["toi_persistent_events"],
        )
        self.assertGreater(counts["toi_empty_probes"], 0)
        self.assertGreater(counts["toi_new_events"], 0)
        self.assertGreater(counts["persistent_contacts"], 0)

    def test_event_body_counts(self):
        events = collect("E5", 20, 48).summary()["events"]
        self.assertGreater(len(events), 0)
        for event in events:
            self.assertGreaterEqual(event["state_changed_bodies"], 1)
            self.assertGreaterEqual(event["redetected_bodies"], 1)
            self.assertGreaterEqual(event["resolved_bodies"], 1)
            self.assertGreaterEqual(
                event["state_changed_bodies"], event["velocity_changed_bodies"]
            )

    def test_cache_hit_rate_is_bounded(self):
        summary = collect("E3", 10, 24).summary()
        self.assertGreater(summary["workload_total"]["cache_hits"], 0)
        self.assertGreaterEqual(summary["cache_hit_rate"], 0.0)
        self.assertLessEqual(summary["cache_hit_rate"], 1.0)

    def test_csv_and_json_outputs(self):
        profiler = collect("E5", 5, 6)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "per_substep.csv"
            json_path = Path(directory) / "measurements.json"
            profiler.to_csv(csv_path)
            profiler.to_json(json_path)
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(profiler.records))
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["method"], "step_profiler/1")
            self.assertEqual(payload["summary"]["substeps"], len(profiler.records))


if __name__ == "__main__":
    unittest.main(verbosity=2)
