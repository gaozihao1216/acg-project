"""分阶段计时与工作量采集的正确性（含空探测 / 持续接触 / 新事件分类）。"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_bench_scenes import make_scene
from scripts.bench_pipeline import flatten, run_case, write_outputs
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

    def test_summary_csv_percentages(self):
        result = run_case("E5", 5, steps=6)
        rows = [flatten(r, "E5", 5) for r in result["records"]]
        with tempfile.TemporaryDirectory() as directory:
            write_outputs(Path(directory), {"results": [result]}, rows)
            with (Path(directory) / "summary.csv").open(encoding="utf-8-sig") as handle:
                row = next(csv.DictReader(handle))
            pct = [float(v) for k, v in row.items() if k.startswith("pct_")]
            self.assertEqual(len(pct), len(MODULES))
            self.assertAlmostEqual(sum(pct), 100)
            self.assertEqual(int(row["new_contact_pairs"]), 4)
            self.assertGreater(int(row["event_velocity_changed_bodies"]), 0)
            self.assertEqual(result["summary"]["mode"], "separate")

    def test_redetected_body_count_includes_misses(self):
        # 首次触地时，全部 25 个动态体都做地面检测，只有 1 个命中。
        event = collect("E4", 25, 36).summary()["events"][0]
        self.assertEqual(event["redetected_bodies"], 25)
        self.assertEqual(event["contacting_bodies"], 1)
        self.assertEqual(event["resolved_bodies"], 1)
        self.assertEqual(event["velocity_changed_bodies"], 1)

    def test_redetected_without_ground(self):
        world = make_world("E5", 20)
        world.ground = None
        with StepProfiler(world, "workload") as profiler:
            world.step()
        event = profiler.summary()["events"][0]
        self.assertEqual(event["redetected_bodies"], 2)
        self.assertEqual(event["contacting_bodies"], 2)

    def test_measurement_window(self):
        result = run_case("E2", 4)
        self.assertEqual(result["records"][0]["step"], 130)
        self.assertEqual(len(result["records"]), 30 * 3)
        self.assertGreaterEqual(result["summary"]["workload_total"]["new_ground_pairs"], 4)
        with self.assertRaisesRegex(ValueError, "new_ground_pairs"):
            run_case("E2", 4, warmup_steps=0, steps=12)
        with self.assertRaisesRegex(ValueError, "target load"):
            run_case("E6", 10, steps=12)
        with self.assertRaisesRegex(ValueError, "invalid window"):
            run_case("E1", 10, warmup_steps=120)

    def test_e2_initial_overlap(self):
        world = make_world("E2", 10)
        self.assertEqual(world.max_penetration(), 0.0)
        self.assertEqual(world._current_contacts(), [])
        for _ in range(12):
            self.assertEqual(world.step(), 0)

    def test_e7_exact_body_count(self):
        for count in range(1, 16):
            with self.subTest(count=count):
                self.assertEqual(len(make_scene("E7", count)["objects"]), count)

    def test_e7_contact_components(self):
        world = make_world("E7", 10)
        for _ in range(180):
            world.step()
        edges = {(m.body_a, m.body_b) for m in world._current_contacts()
                 if not world.get_body(m.body_a).is_static and not world.get_body(m.body_b).is_static}
        self.assertEqual(edges, {(1, 2), (2, 3), (3, 4), (6, 7), (7, 8), (8, 9)})
        # 只扰动第一组，第二组的状态应与无扰动对照逐位一致。
        import copy
        reference = copy.deepcopy(world)
        world.bodies[4].linear_velocity = (1.0, 0.0, 0.0)
        for _ in range(5):
            world.step()
            reference.step()
        self.assertNotEqual(state(world)[:5], state(reference)[:5])
        self.assertEqual(state(world)[5:], state(reference)[5:])

    def test_world_isolation_and_attachment_guard(self):
        world, other = make_world("E1", 10), make_world("E3", 10)
        with StepProfiler(world) as profiler:
            other.step()
            self.assertFalse(profiler.records)
            with self.assertRaises(RuntimeError):
                StepProfiler(other).attach()
            with self.assertRaises(RuntimeError):
                with profiler:
                    self.fail("nested profiler was accepted")
            world.step()
            self.assertEqual(len(profiler.records), 1)
        with StepProfiler(other) as profiler:
            other.step()
        self.assertEqual(len(profiler.records), 3)

    def test_simultaneous_collisions(self):
        for staggered, expected in ((False, 19), (True, 47)):
            world = PhysicsWorld.from_scene(SceneSpec.from_dict(
                make_scene("E5", 50, staggered=staggered)))
            with StepProfiler(world, "workload") as profiler:
                world.run()
            counts = profiler.summary()["workload_total"]
            self.assertEqual(counts["new_contact_pairs"], 47)
            self.assertEqual(counts["toi_new_events"], expected)

    def test_legacy_snapshot(self):
        import pickle
        from scripts.bench_contact_load import build, measure
        world = build("stack", 10)
        del world.profiler, world.last_probe_count, world.solver.contacts.stats
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            snapshot = base / "stack_10.pickle"
            data = pickle.dumps(world)
            snapshot.write_bytes(data)
            result = measure("stack", 10, 1, base, False, inputs=base, stage_profile=True)
            self.assertTrue(result["deterministic"])
            self.assertEqual(result["stage_profile"]["mode"], "separate")
            self.assertEqual(snapshot.read_bytes(), data)

    def test_exception_restores_bindings(self):
        from unittest.mock import patch
        from src.physics import narrowphase
        world = make_world("E1", 10)
        original = PhysicsWorld.substep, narrowphase.detect_pair
        with patch.object(PhysicsWorld, "_integrate_positions", side_effect=RuntimeError("test")):
            with self.assertRaisesRegex(RuntimeError, "test"):
                with StepProfiler(world) as profiler:
                    world.step()
        self.assertEqual((PhysicsWorld.substep, narrowphase.detect_pair), original)
        self.assertFalse(profiler.records)
        self.assertIsNone(world.profiler)
        self.assertIsNone(world.solver.contacts.stats)

    def test_separate_modes(self):
        from unittest.mock import patch
        world = make_world("E5", 5)
        with patch("src.physics.profiler._body_snapshot", side_effect=AssertionError):
            with StepProfiler(world, "timing") as timing:
                self.assertIsNone(world.profiler)
                world.step()
        self.assertFalse(timing.summary()["workload_total"])
        self.assertTrue(timing.records[0]["percent"])
        with StepProfiler(make_world("E5", 5), "workload") as workload:
            workload.world.step()
        self.assertFalse(workload.summary()["percent_by_module"])
        self.assertTrue(workload.summary()["events"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
