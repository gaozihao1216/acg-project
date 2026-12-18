"""影子 TOI 的失效条件及实际事件顺序。"""
import copy
import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_toi_shadow import Diagnostic, state_hash, world_module
from src.geom.geometry import BoxGeometry, CompoundGeometry, CompoundPart, SphereGeometry
from src.physics.narrowphase import GroundPlane
from src.physics.toi import _dispatch_toi, earliest_toi_event
from src.physics.toi_shadow import TOIShadow
from test_collision_reliability import body, world


def sphere(name, x, vx=0, r=.1, z=0, static=False):
    return body(name, SphereGeometry(r), (x, 0, z), (vx, 0, 0), static=static)


class ShadowTests(unittest.TestCase):
    def compare(self, bodies, cache, window, pairs=None, ground=None, **kwargs):
        expected = earliest_toi_event(bodies, ground, window, pairs, **kwargs)
        actual = earliest_toi_event(bodies, ground, window, pairs, prediction_cache=cache, **kwargs)
        self.assertEqual(expected, actual)
        return actual

    def test_reuse_and_expand_or_shrink_sphere_window(self):
        a, b = [sphere("a", 0, 1), sphere("b", 1)]
        cache = TOIShadow()
        self.assertIsNone(cache.pair(0, 1, a, b, .7, {}, _dispatch_toi))
        hit = self.compare([a, b], cache, 1.)
        self.assertIsNotNone(hit)
        self.assertIsNone(cache.pair(0, 1, a, b, .7, {}, _dispatch_toi))
        # 全局包围球筛在恰好等于根时也可能受舍入影响，独立对照该边界。
        self.compare([a, b], cache, hit.time)
        self.assertEqual(self.compare([a, b], cache, .9), hit)
        self.assertGreaterEqual(cache.work['pair_hits'], 2)
        self.assertEqual(cache.work['pair_window_changed'], 1)
        cache.reset_substep()
        self.compare([a, b], cache, 1.)
        self.assertEqual(cache.work['pair_uncached'], 2)

    def test_ground_prefilter_near_rounding_threshold(self):
        rng = random.Random(25)
        cache = TOIShadow()
        a = sphere("a", 0, z=.1)
        ground = GroundPlane()
        for _ in range(200):
            a.position = (0., 0., .1 + rng.random())
            a.linear_velocity = (0., 0., -rng.uniform(.001, 100.))
            hit = self.compare([a], cache, 1000., ground=ground)
            self.assertIsNotNone(hit)
            for k in (hit.time, math.nextafter(hit.time, 0.), math.nextafter(hit.time, math.inf)):
                self.compare([a], cache, k, ground=ground)

    def test_pose_velocity_and_new_candidates_are_validated(self):
        a, b, c = [sphere("a", 0, 1), sphere("b", 2), sphere("c", .3)]
        cache = TOIShadow()
        first = self.compare([a, b, c], cache, 2., [(0, 1)])
        self.assertEqual(first.body_b, 1)
        a.linear_velocity = (2., 0., 0.)
        self.assertEqual(self.compare([a, b, c], cache, 2., [(0, 1), (0, 2)]).body_b, 2)
        a.position = (0.25, 0., 0.)
        self.assertEqual(self.compare([a, b, c], cache, 2., [(0, 2), (0, 1)]).body_b, 1)
        self.assertGreater(cache.work["pair_state_changed"], 0)

    def test_restitution_and_previous_contacts_are_recomputed(self):
        a, b = sphere("a", 0, 1), sphere("b", .20001, static=True)
        cache = TOIShadow()
        before = self.compare([a, b], cache, .001).time
        after = self.compare([a, b], cache, .001, previous_contacts={(0, 1)}, slop=.002).time
        self.assertGreater(after, before)
        b.restitution = 1.
        self.assertEqual(self.compare([a, b], cache, .001, previous_contacts={(0, 1)},
                                      slop=.002).time, before)
        self.assertEqual(cache.work["pair_hits"], 2)

    def test_box_window_rotation_and_size_invalidate(self):
        a = sphere("a", 0, 1)
        b = body("box", BoxGeometry((1., .5, .3)), (.62, 0., 0.), static=True)
        cache = TOIShadow()
        for length in (.5, .5, .4):
            self.compare([a, b], cache, length)
        self.assertEqual(cache.work["pair_hits"], 1)
        self.assertEqual(cache.work["pair_window_changed"], 1)
        b.orientation = (.5, .5, .5, .5)
        self.compare([a, b], cache, .4)
        b.geometry.size = (1., 1., 1.)
        self.compare([a, b], cache, .4)
        self.assertEqual(cache.work["pair_state_changed"], 2)

    def run_shadow(self, reference):
        candidate = copy.deepcopy(reference)
        d = Diagnostic(candidate)
        candidate.profiler = d
        original = world_module.earliest_toi_event
        reference.step()
        with patch.object(world_module, "earliest_toi_event",
                          lambda *a, **k: d.predict(original, *a, **k)):
            candidate.step()
        self.assertIsNone(d.first_difference)
        self.assertEqual(state_hash(candidate), state_hash(reference))
        self.assertEqual(candidate.last_event_count, reference.last_event_count)
        return d

    def test_repeated_impact_on_two_stops(self):
        moving = body("ball", SphereGeometry(.1), (0, 0, 0), (10, 0, 0), restitution=1.)
        barriers = [body(str(x), SphereGeometry(.1), (x, 0, 0), static=True, restitution=1.)
                    for x in (-.3, .3)]
        sim = world([moving, *barriers])
        sim.simulation.physics_dt = .08
        d = self.run_shadow(sim)
        self.assertEqual(len(d.events), 4)
        self.assertTrue(all(e["changed"] == [0] for e in d.events))

    def test_newton_cradle_propagates_through_new_pairs(self):
        sim = world([sphere(str(i), i*.22, vx=12 if i==0 else 0) for i in range(5)], budget=16)
        sim.simulation.physics_dt = .02
        d = self.run_shadow(sim)
        self.assertIn((3, 4), [tuple(e["pair"]) for e in d.events if e["kind"] == "new"])

    def test_rotating_compound_fallback(self):
        geom = CompoundGeometry([CompoundPart(SphereGeometry(.03), (x, 0., 0.)) for x in (-1., 1.)])
        spinner = body("spinner", geom, (0., 0., 0.), restitution=.25)
        spinner.angular_velocity = (0., 0., 10.)
        target = body("target", SphereGeometry(.03), (math.cos(.5), math.sin(.5), 0.), static=True)
        sim = world([spinner, target])
        sim.simulation.physics_dt = .1
        d = self.run_shadow(sim)
        self.assertGreater(sim.last_event_count, 0)
        self.assertGreater(d.shadow.work["pair_unsupported"], 0)


if __name__ == "__main__":
    unittest.main()
