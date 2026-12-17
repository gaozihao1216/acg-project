"""接触岛划分、静态支撑隔离与合并/拆分统计。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_bench_scenes import make_scene
from src.physics.islands import IslandTracker
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec


class IslandTests(unittest.TestCase):
    def test_static_support_does_not_connect_islands(self):
        bodies = [SimpleNamespace(is_static=False) for _ in range(5)]
        bodies.append(SimpleNamespace(is_static=True))
        manifolds = [
            SimpleNamespace(body_a=0, body_b=1),
            SimpleNamespace(body_a=3, body_b=4),
            SimpleNamespace(body_a=1, body_b=5),
        ]
        stats = IslandTracker().update(manifolds, bodies)
        self.assertEqual(stats["island_count"], 3)
        self.assertEqual(stats["largest_island_size"], 2)
        self.assertEqual(stats["isolated_body_count"], 1)
        self.assertEqual(stats["island_size_distribution"], {1: 1, 2: 2})
        self.assertEqual(stats["dynamic_body_count"], 5)

    def test_ground_does_not_connect_bodies(self):
        bodies = [SimpleNamespace(is_static=False) for _ in range(3)]
        manifolds = [
            SimpleNamespace(body_a=-1, body_b=0),
            SimpleNamespace(body_a=-1, body_b=1),
            SimpleNamespace(body_a=1, body_b=2),
        ]
        stats = IslandTracker().update(manifolds, bodies)
        self.assertEqual(stats["island_count"], 2)
        self.assertEqual(stats["island_size_distribution"], {1: 1, 2: 1})

    def test_merge_count(self):
        bodies = [SimpleNamespace(is_static=False) for _ in range(4)]
        tracker = IslandTracker()
        tracker.update([SimpleNamespace(body_a=0, body_b=1)], bodies)
        stats = tracker.update([
            SimpleNamespace(body_a=0, body_b=1),
            SimpleNamespace(body_a=1, body_b=2),
            SimpleNamespace(body_a=2, body_b=3),
        ], bodies)
        self.assertEqual(stats["island_count"], 1)
        self.assertEqual(stats["island_merge_count"], 2)
        self.assertEqual(stats["island_split_count"], 0)

    def test_split_count(self):
        bodies = [SimpleNamespace(is_static=False) for _ in range(4)]
        tracker = IslandTracker()
        tracker.update([
            SimpleNamespace(body_a=0, body_b=1),
            SimpleNamespace(body_a=1, body_b=2),
            SimpleNamespace(body_a=2, body_b=3),
        ], bodies)
        stats = tracker.update([
            SimpleNamespace(body_a=0, body_b=1),
            SimpleNamespace(body_a=2, body_b=3),
        ], bodies)
        self.assertEqual(stats["island_count"], 2)
        self.assertEqual(stats["island_merge_count"], 0)
        self.assertEqual(stats["island_split_count"], 1)

    def test_deterministic_distribution(self):
        bodies = [SimpleNamespace(is_static=False) for _ in range(6)]
        manifolds = [
            SimpleNamespace(body_a=5, body_b=0),
            SimpleNamespace(body_a=3, body_b=4),
            SimpleNamespace(body_a=0, body_b=1),
        ]
        first = IslandTracker().update(manifolds, bodies)
        second = IslandTracker().update(manifolds, bodies)
        for stats in (first, second):
            stats.pop("island_build_ms")
        self.assertEqual(first, second)

    def test_world_default_off_and_island_state(self):
        def world(enabled):
            result = PhysicsWorld.from_scene(SceneSpec.from_dict(make_scene("E7", 10)))
            result.islands_enabled = enabled
            return result
        plain, tracked = world(False), world(True)
        for _ in range(180):
            plain.step()
            tracked.step()
        self.assertIsNone(plain.last_island_stats)
        self.assertEqual(tracked.last_island_stats["island_count"], 2)
        self.assertEqual(tracked.last_island_stats["largest_island_size"], 4)
        state = lambda w: [
            (b.position, b.orientation, b.linear_velocity, b.angular_momentum)
            for b in w.bodies
        ]
        self.assertEqual(state(plain), state(tracked))

    def test_window_aggregates_every_substep(self):
        from scripts.bench_formal import island_window
        rows = [{"step": 10 + i // 3, "islands": {
            "island_build_ms": i + 1, "island_count": i + 2,
            "island_merge_count": int(i == 1), "island_split_count": int(i == 3),
        }} for i in range(6)]
        result = island_window(rows)
        self.assertEqual(result["island_build_total_ms"], 21)
        self.assertEqual(result["island_build_ms"], 10.5)
        self.assertAlmostEqual(result["island_build_p95_ms"], 14.55)
        self.assertEqual(result["island_count"], 7)
        self.assertEqual(result["island_count_mean"], 4.5)
        self.assertEqual((result["island_merge_count"], result["island_split_count"]), (1, 1))
        self.assertIsNone(island_window([{"step": 0}]))

    def test_window_excludes_warmup(self):
        from scripts.bench_formal import prepare, island_window
        from src.physics.profiler import StepProfiler
        world, *_ = prepare("E7", 10, 20261216, False, 95, 2, opt=["B1"])
        with StepProfiler(world, "timing") as prof:
            world.step()
            world.step()
        summary = island_window(prof.records)
        self.assertEqual(summary["island_build_calls"], 6)
        self.assertEqual([r["step"] for r in prof.records], [95]*3 + [96]*3)
        self.assertEqual(summary["island_size_distribution"], {4: 2})
        self.assertEqual(summary["island_build_ms"], summary["island_build_total_ms"] / 2)

    def test_historical_slots_and_current_roundtrip(self):
        import pickle
        from scripts.bench_contact_load import build, state_hash
        world = build("stack", 5)
        reference = pickle.loads(pickle.dumps(world))
        for name in ("islands_enabled", "island_tracker", "last_island_stats",
                     "_island_manifolds", "profiler", "last_probe_count"):
            delattr(world, name)
        del world.solver.opt_a1, world.solver.opt_a2, world.solver.opt_a3
        del world.solver.contacts.stats
        restored = pickle.loads(pickle.dumps(world))
        self.assertFalse(restored.islands_enabled)
        reference.step()
        restored.step()
        self.assertEqual(state_hash(reference), state_hash(restored))
        restored.islands_enabled = restored.solver.opt_a1 = True
        restored.step()
        current = pickle.loads(pickle.dumps(restored))
        self.assertTrue(current.islands_enabled and current.solver.opt_a1)
        self.assertEqual(current.last_island_stats, restored.last_island_stats)


if __name__ == "__main__":
    unittest.main(verbosity=2)
