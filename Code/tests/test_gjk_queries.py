"""P4-C 内核等价、距离缓存边界与实际 TOI 轨迹。"""
import copy
import pickle
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_formal import prepare, state_hash
from scripts.bench_gjk import BASE_SEED, MODES, Trace, seeded_query, variant
from src.physics import gjk, toi
from src.physics.body import iter_parts
from src.physics.profiler import StepProfiler


def make_world(**kwargs):
    return prepare("E6", 10, BASE_SEED, False, 0, 288, **kwargs)[0]


class GJKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = make_world()

    def setUp(self):
        self.w = copy.deepcopy(self.base)
        self.a, self.b = self.w.bodies[5:7]

    def test_linear_solver_pivots_and_singularities(self):
        rng = random.Random(17)
        for _ in range(500):
            matrix = [[rng.choice((0., -1., 1., rng.uniform(-1., 1.))) for _ in range(3)]
                      for _ in range(3)]
            rhs = [rng.random() for _ in range(3)]
            self.assertEqual(gjk._solve_three(matrix, rhs), gjk._solve_linear(matrix, rhs))

    def test_degenerate_simplex_and_zero_barycentric_weights(self):
        points = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., 1., 1e-16)]
        rng = random.Random(1234)
        for n in range(1, 5):
            for _ in range(80):
                vertices = rng.choices(points, k=n)
                self.assertEqual(gjk.closest_point_on_simplex(vertices),
                                 gjk.closest_point_on_simplex(vertices, fast=True))

    def test_all_shape_pairs_rotated_and_overlapping(self):
        views = [view for b in self.w.bodies for _, view in iter_parts(b)]
        for i, a in enumerate(views):
            for b in views[i+1:]:
                for p in ((.01, .02, -.01), (2., 1., -1.)):
                    b.position = p
                    b.orientation = (.5, .5, .5, .5)
                    a.position = (0., 0., 0.)
                    self.assertEqual(gjk._distance(a, b), gjk._distance(a, b, fast=True))

    def test_capped_query_recomputes_final_simplex(self):
        with patch.object(gjk, "_MAX_GJK_ITERATIONS", 1):
            for fast in (False, True):
                metrics = {}
                got = gjk._distance(self.a, self.b, fast, metrics=metrics)
                self.assertEqual(metrics["exit"], "limit")
                self.assertEqual((metrics["iterations"], metrics["supports"]), (1, 4))
                self.assertEqual(got, gjk.distance(self.a, self.b))

    def test_support_and_exit_counts(self):
        for p in (self.a.position, (2., 1., 0.)):
            self.b.position = p
            metric = {}
            with patch.object(gjk, "support_world", wraps=gjk.support_world) as calls:
                gjk._distance(self.a, self.b, metrics=metric)
            self.assertEqual(metric["supports"], calls.call_count)
            self.assertIn(metric["exit"], ("overlap", "converged", "limit", "duplicate"))

    def test_cache_hit_and_simplex_isolation(self):
        batch = gjk.QueryBatch(c2=True)
        ref = gjk.distance(self.a, self.b)
        batch.query(self.a, self.b, "toi")[3].clear()
        batch.query(self.a, self.b, "narrow")[3].clear()
        self.assertEqual(batch.query(self.a, self.b, "compound"), ref)
        self.assertIsNot(batch.query(self.a, self.b, "toi")[3], ref[3])

    def test_identity_order_orientation_size_and_tolerance(self):
        batch = gjk.QueryBatch(c2=True)
        a, b = self.w.bodies[0], self.a
        with patch.object(gjk, "_distance", wraps=gjk._distance) as calls:
            for x, y in ((a, b), (a, b), (b, a), (copy.deepcopy(a), b)):
                batch.query(x, y, "narrow")
            self.assertEqual(calls.call_count, 3)
            b.orientation = (.5, .5, .5, .5)
            batch.query(a, b, "toi")
            a.position = (0., 0., 0.)
            batch.query(a, b, "toi")
            a.geometry.radius *= 2
            batch.query(a, b, "toi")
            with patch.object(gjk, "_GJK_TOL", 1e-6):
                batch.query(a, b, "toi")
            self.assertEqual(calls.call_count, 7)

    def test_part_views_rebuilt_without_aliasing_parent_or_siblings(self):
        parent = self.w.bodies[9]
        other = copy.deepcopy(parent)
        batch = gjk.QueryBatch(c2=True)
        with patch.object(gjk, "_distance", wraps=gjk._distance) as calls:
            for b, k in ((parent, 0), (parent, 0), (parent, 1), (other, 0)):
                batch.query(self.a, iter_parts(b)[k][1], "compound")
            self.assertEqual(calls.call_count, 3)
            parent.orientation = (0., 0., 0., 1.)
            batch.query(self.a, iter_parts(parent)[0][1], "toi")
            self.assertEqual(calls.call_count, 4)

    def test_same_pose_new_velocity_and_window_recompute_toi(self):
        a, b = self.a, self.b
        a.position, b.position = (0., 0., 0.), (1., 0., 0.)
        a.linear_velocity = (1., 0., 0.)
        b.linear_velocity = (0., 0., 0.)
        a.angular_velocity = b.angular_velocity = (0., 0., 0.)
        token = gjk.query_scope.set(gjk.QueryBatch(c2=True))
        try:
            with patch.object(gjk, "_distance", wraps=gjk._distance) as calls:
                t = toi.curved_pair_toi(a, b, 2.)
                self.assertGreater(t, 0.)
                self.assertIsNone(toi.curved_pair_toi(a, b, t*.5))
                a.linear_velocity = (-1., 0., 0.)
                self.assertIsNone(toi.curved_pair_toi(a, b, 2.))
                self.assertEqual(calls.call_count, 1)
        finally:
            gjk.query_scope.reset(token)

    def test_shadow_fallback_invalid_and_iteration_cap(self):
        ref = gjk.distance(self.a, self.b)
        for direction in ((0., 0., 0.), (float("nan"), 0., 0.)):
            result, metrics = seeded_query(self.a, self.b, direction, ref)
            self.assertIs(result, ref)
            self.assertEqual(metrics["exit"], "invalid")
        with patch.object(gjk, "_MAX_GJK_ITERATIONS", 1):
            result, metrics = seeded_query(self.a, self.b, (1., 1., 1.), ref)
            self.assertEqual(metrics["exit"], "limit")
            self.assertIs(result, ref)

    def test_scope_restores_on_failure_and_nested_default(self):
        outer = gjk.QueryBatch(c2=True)
        token = gjk.query_scope.set(outer)
        try:
            def fail(w, h):
                self.assertIsNot(gjk.query_scope.get(), outer)
                gjk.distance(self.a, self.b)
                raise RuntimeError("sentinel")
            with patch.object(type(self.w), "_substep", fail):
                for enabled in (False, True):
                    self.w.configure_gjk(c2=enabled)
                    with self.assertRaisesRegex(RuntimeError, "sentinel"):
                        self.w.step()
                    self.assertIs(gjk.query_scope.get(), outer)
                    if enabled:
                        self.assertFalse(self.w.gjk_queries.cache)
            self.assertFalse(outer.cache)
        finally:
            gjk.query_scope.reset(token)

    def test_shares_only_across_substeps_of_one_step(self):
        self.w.configure_gjk(c2=True)
        def sample(w, h):
            gjk.distance(self.a, self.b)
            return 0
        with patch.object(type(self.w), "_substep", sample), patch.object(
                gjk, "_distance", wraps=gjk._distance) as calls:
            self.w.step()
            self.assertEqual(calls.call_count, 1)
            self.w.step()
            self.w.substep(.001)
            self.w.substep(.001)
            self.assertEqual(calls.call_count, 4)
        self.assertFalse(self.w.gjk_queries.cache)

    def test_legacy_pickle_and_formal_flags(self):
        del self.w.gjk_queries
        self.assertIsNone(pickle.loads(pickle.dumps(self.w)).gjk_queries)
        for mode in MODES[1:]:
            w = make_world(opt=mode.split("+"))
            config = copy.deepcopy(w).gjk_queries
            self.assertEqual((config.c1, config.c2), ("C1" in mode, "C2" in mode))

    def test_real_empty_probes_and_cache_trajectory(self):
        w = self.w
        for _ in range(156):
            w.step()
        expected = None
        for mode in MODES:
            world = variant(w, mode)
            trace = Trace(world, 10)
            world.profiler = trace
            world.configure_gjk(c1="C1" in mode, c2="C2" in mode, observer=trace)
            hashes = []
            for _ in range(6):
                world.step()
                hashes.append(state_hash(world))
                self.assertFalse(world.gjk_queries.cache)
            self.assertTrue(any(r[-1] == "empty" for r in trace.trace))
            self.assertEqual(any(r["hits"] for r in trace.rows.values()), "C2" in mode)
            if expected is None:
                expected = hashes, trace.trace
            self.assertEqual((hashes, trace.trace), expected)

    def test_profiler_compatibility(self):
        a = variant(self.w, "C1+C2")
        with StepProfiler(a):
            a.step()
        self.w.step()
        self.assertEqual(state_hash(a), state_hash(self.w))


if __name__ == "__main__":
    unittest.main()
