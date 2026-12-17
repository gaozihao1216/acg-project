"""D1 / D2：逐次与全量网格及穷举对照。"""
import copy
import pickle
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_formal import prepare, state_hash
from scripts.make_bench_scenes import BASE_SEED
from src.geom.geometry import BoxGeometry, SphereGeometry
from src.physics.body import RigidBody
from src.physics.broadphase import AABB, SpatialHashBroadphase, world_aabb
from src.physics.profiler import StepProfiler


def ball(x, r=.1):
    return RigidBody("b", SphereGeometry(r), position=(x, 0., 0.))


def build(cell=1., margin=0., **kwargs):
    grid = SpatialHashBroadphase(cell_size=cell, margin=margin)
    grid.configure(d1=True, d2=True, collect=True, **kwargs)
    return grid


def make(code, n, **kwargs):
    return prepare(code, n, BASE_SEED, False, 0, 1, **kwargs)[0]


class IncrementalTests(unittest.TestCase):
    def check(self, grid, bodies, inflation=None):
        reference = SpatialHashBroadphase(cell_size=grid.cell_size, margin=grid.margin)
        pairs = grid.candidate_pairs(bodies, inflation)
        self.assertEqual(pairs, reference.candidate_pairs(bodies, inflation))
        self.assertEqual(grid.stats, reference.stats)
        self.assertEqual(sorted(grid._large), sorted(reference._large))
        self.assertEqual({k: sorted(v) for k, v in grid._grid.items()}, reference._grid)
        self.assertEqual(grid.filter_pairs(bodies, pairs),
                         [(i, j) for i, j in pairs if world_aabb(bodies[i]).overlaps(world_aabb(bodies[j]))])
        return pairs

    def test_same_bucket_starts_and_ends_contact(self):
        bodies = [ball(.25), ball(.75)]
        g = build()
        self.check(g, bodies)
        self.assertFalse(self.check(g, bodies))
        writes = g.work["bucket_writes"]
        bodies[1].position = (.375, 0., 0.)
        self.assertEqual(self.check(g, bodies), [(0, 1)])
        bodies[1].position = (.875, 0., 0.)
        self.assertFalse(self.check(g, bodies))
        self.assertEqual(g.work["bucket_writes"], writes)
        self.assertGreater(g.work["neighbour_queries"], 0)

    def test_negative_cells_tangent_and_zero_boundary(self):
        bodies = [ball(x, .5) for x in (-2.5, -1.5, -.5, .5)]
        g = build()
        for offset in (0., -1e-12, 1e-12, -.5, 1., -50.):
            for i, b in enumerate(bodies):
                b.position = i - 2.5 + offset, 0., 0.
            self.assertEqual(self.check(g, bodies), [(0, 1), (1, 2), (2, 3)])

    def test_fast_crossing_and_reordering(self):
        bodies = [ball(i) for i in range(8)]
        g = build(.4)
        self.check(g, bodies)
        bodies[0].position = (7., 0., 0.)
        self.assertIn((0, 7), self.check(g, bodies))
        self.assertGreater(g.work["bucket_removals"], 0)
        self.check(g, bodies[::-1])
        self.check(g, bodies[:1])
        self.check(g, [])
        self.check(g, bodies)

    def test_large_wall_and_transitions_in_both_directions(self):
        wall = RigidBody("wall", BoxGeometry((100., 1., 1.)), is_static=True)
        bodies = [wall]+[ball(i) for i in range(6)]
        g = build(.5)
        self.check(g, bodies)
        self.assertEqual(g.stats["large"], 1)
        wall.geometry.size = (.1, .1, .1)
        self.check(g, bodies)
        self.assertFalse(g._large)
        self.check(g, bodies, [100., 0., 0., 0., 0., 0., 0.])
        self.assertIn(0, g._large)
        self.check(g, bodies)
        wall.position = (1., 2., 3.)
        self.check(g, bodies)

    def test_inflation_margin_and_raw_filter_are_independent(self):
        g = build()
        bodies = [ball(0.), ball(2.)]
        self.assertEqual(self.check(g, bodies, [2., 0.]), [(0, 1)])
        self.assertFalse(g.filter_pairs(bodies, [(0, 1)]))
        self.assertFalse(self.check(g, bodies, [.1, 0.]))
        g.margin = 1.
        self.assertTrue(self.check(g, bodies))
        self.assertEqual(g.work["aabb"], 2)
        g.cell_size = .25
        self.check(g, bodies)
        with self.assertRaises(ValueError):
            g.candidate_pairs(bodies, [.1])

    def test_new_velocity_spin_and_remaining_time(self):
        w = make("E1", 10)
        w.configure_broadphase(d1=True, d2=True, collect=True)
        self.assertFalse(w._swept_pairs(.1))
        w.bodies[0].linear_velocity = (8., 0., 0.)
        self.assertTrue(w._swept_pairs(.1))
        self.assertFalse(w._swept_pairs(1e-6))
        w.bodies[0].linear_velocity = (0.,)*3
        w.bodies[0].angular_velocity = (0., 0., 40.)
        self.assertTrue(w._swept_pairs(.1))
        self.assertEqual(w.broadphase.work["aabb"], 10)

    def test_compound_rotation_part_mutation_and_hull(self):
        bodies = make("E6", 10).bodies
        g = build(.45)
        self.check(g, bodies)
        compound = bodies[9]
        for q in ((.5, .5, .5, .5), (0., 1., 0., 0.)):
            compound.orientation = q
            self.check(g, bodies)
            self.assertEqual(g._bounds.boxes[9], world_aabb(compound))
        compound.geometry.parts[0].position = (3., 0., 0.)
        bodies[8].geometry.vertices[0] = (-5., 0., 0.)
        self.check(g, bodies)
        self.assertEqual(g._bounds.boxes, list(map(world_aabb, bodies)))

    def test_orientation_resize_and_position_correction(self):
        b = RigidBody("box", BoxGeometry((3., .1, .1)))
        g = build()
        bodies = [b, ball(1.)]
        self.assertTrue(self.check(g, bodies))
        b.orientation = (.5, .5, .5, .5)
        self.assertFalse(self.check(g, bodies))
        b.geometry.size = (3., 3., 3.)
        self.assertTrue(self.check(g, bodies))
        b.position = (4., 0., 0.)
        self.assertFalse(g.filter_pairs(bodies, [(0, 1)]))
        self.assertEqual(g.work["aabb"], 5)

    def test_sparse_filter_refreshes_only_referenced_indices(self):
        g = build()
        bodies = [ball(i) for i in range(12)]
        g.filter_pairs(bodies, [(0, 2), (0, 4)])
        self.assertEqual(g.work["aabb"], 3)
        self.check(g, bodies)
        self.assertEqual(g.work["aabb"], 12)

    def test_dense_grid_limits_neighbour_cache(self):
        g = build(10.)
        bodies = [ball(.3) for _ in range(70)]
        self.check(g, bodies)
        self.assertEqual(len(self.check(g, bodies)), 70*69//2)
        self.assertIs(g._occupancy.neighbours, False)

    def test_full_rebuild_threshold(self):
        bodies = [ball(i) for i in range(6)]
        g = build()
        self.check(g, bodies)
        for b in bodies[:3]:
            b.position = (100., 0., 0.)
        self.check(g, bodies)
        self.assertEqual(g.work["fallbacks"], 1)
        self.assertEqual(g.work["rebuilds"], 2)

    def test_fuzz_each_mode_against_exhaustive(self):
        rng = random.Random(32)
        bodies = [ball(rng.uniform(-3., 3.)) for _ in range(20)]
        modes = []
        for d1, d2, reuse in [(1, 0, True), (0, 1, True), (1, 1, False), (1, 1, True)]:
            g = SpatialHashBroadphase(cell_size=.6)
            g.configure(d1=d1, d2=d2, reuse_neighbours=reuse)
            modes.append(g)
        for step in range(80):
            for b in rng.sample(bodies, 1+step%5):
                b.position = tuple(rng.uniform(-2., 2.) for _ in range(3))
                b.geometry.radius = rng.choice((.05, .3, .6, 1.2))
            inflation = [rng.choice((0., 0., .1, .2)) for b in bodies]
            boxes = []
            for b, x in zip(bodies, inflation):
                raw = world_aabb(b)
                boxes.append(AABB(tuple(v-x for v in raw.lower), tuple(v+x for v in raw.upper)))
            exact = [(i, j) for i, a in enumerate(boxes) for j in range(i+1, len(boxes))
                     if a.overlaps(boxes[j])]
            for grid in modes:
                self.assertEqual(self.check(grid, bodies, inflation), exact)

    def test_legacy_and_active_snapshots(self):
        w = make("E1", 10)
        for k in ("_bounds", "_occupancy", "work"):
            delattr(w.broadphase, k)
        w = pickle.loads(pickle.dumps(w))
        self.assertIsNone(w.broadphase._bounds)
        w.configure_broadphase(d1=True, d2=True)
        w.step()
        b = copy.deepcopy(w)
        a = pickle.loads(pickle.dumps(w))
        for world in (a, b, w):
            world.step()
        self.assertEqual(state_hash(w), state_hash(a))
        self.assertEqual(state_hash(w), state_hash(b))
        self.assertIsNot(b.broadphase._grid, w.broadphase._grid)

    def test_flags_and_brute_control(self):
        w = make("E5", 10, opt=["D1", "D2"])
        self.assertIsNotNone(w.broadphase._bounds)
        self.assertIsNotNone(w.broadphase._occupancy)
        w.configure_broadphase()
        self.assertIsNone(w.broadphase._occupancy)
        b = make("E5", 10, broadphase="brute", opt=["D1", "D2"])
        self.assertEqual(len(b.broadphase.candidate_pairs(b.bodies)), 45)

    def test_toi_and_profiler_lockstep(self):
        a, b = make("E5", 10), make("E5", 10, opt=["D1", "D2"])
        with StepProfiler(b):
            for _ in range(12):
                a.step()
                b.step()
                self.assertEqual(state_hash(a), state_hash(b))


if __name__ == "__main__":
    unittest.main()
