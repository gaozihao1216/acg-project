"""B2：事件连通性、非零冲量保护、锁步等价与工作量。"""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.bench_event_islands import base_for, variant
from scripts.bench_formal import prepare, state_hash
from src.physics.islands import EventIslands
from src.physics.profiler import StepProfiler


def plan(edges, hit, previous=None, mode="local"):
    bodies = [SimpleNamespace(is_static=(i == 8)) for i in range(9)]
    contacts = [SimpleNamespace(body_a=i, body_b=j) for i, j in edges]
    return EventIslands(contacts, bodies, hit, set(edges) if previous is None else previous,
                        mode, None)


def constraint(i, j, vn=0.0):
    return SimpleNamespace(key=(i, j, 0), vn=vn, target_normal_velocity=0.,
                           accumulated_normal=0., accumulated_t1=0., accumulated_t2=0.)


class EventIslandTests(unittest.TestCase):
    def test_shared_endpoint_preserves_entire_chain(self):
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (6, 7)]
        for order in (edges, edges[::-1], [edges[i] for i in (2, 0, 3, 4, 1)]):
            graph = plan(order, (3, 4))
            self.assertEqual([graph.roots[i] for i in range(5)], [0]*5)
            self.assertEqual(graph.affected, {0})
            cs = [constraint(*edge) for edge in order]
            self.assertEqual(graph.select(cs, lambda c: c.vn),
                             [c for c in cs if c.key[0] != 6])

    def test_ground_and_static_do_not_join_dynamic_bodies(self):
        g = plan([(-1, 0), (-1, 1), (8, 2), (8, 3)], (8, 2))
        self.assertEqual(len(set(g.roots.values())), 4)
        self.assertEqual(g.affected, {2})

    def test_simultaneous_hits_and_separation(self):
        edges = [(0, 1), (2, 3), (4, 5), (6, 7)]
        graph = plan(edges, (0, 1), {(2, 3), (4, 5), (3, 4)})
        # 同时新增 6–7，原有 3–4 分离，要保留分离的两侧。
        self.assertEqual(graph.affected, {0, 2, 4, 6})

    def test_whole_island_kept_for_any_pending_impulse(self):
        edges = [(0, 1), (2, 3), (3, 4)]
        for attr, value in (("vn", -1e-14), ("target_normal_velocity", .01),
                            ("accumulated_t1", .1), ("accumulated_t2", -.1),
                            ("accumulated_normal", 1.0), ("vn", float("nan"))):
            with self.subTest(field=attr):
                cs = [constraint(*edge) for edge in edges]
                setattr(cs[-1], attr, value)
                graph = plan(edges, (0, 1))
                self.assertEqual(graph.select(cs, lambda c: c.vn), cs)

    def test_unknown_constraint_falls_back_to_global(self):
        cs = [constraint(0, 1), constraint(6, 7)]
        graph = plan([(0, 1)], (0, 1))
        self.assertIs(graph.select(cs, lambda c: c.vn), cs)

    def test_perturbed_stack_matches_every_substep(self):
        base, steps = base_for("perturb")[:2]
        worlds = [variant(base, mode, True) for mode in
                  ("V0", "build", "shadow", "local", "A_local")]
        h = base.simulation.physics_dt / base.simulation.substeps
        for _ in range(steps * base.simulation.substeps):
            for w in worlds:
                w.substep(h)
            self.assertEqual(len({state_hash(w) for w in worlds}), 1)
        _, build, shadow, local, combined = [w.event_island_stats for w in worlds]
        self.assertEqual(build["constraints"], local["constraints"])
        self.assertEqual(shadow["skipped"], 0)
        self.assertGreater(local["skipped"], 0)
        self.assertLess(local["skipped"], local["outside_affected"])
        self.assertEqual(local["skipped"], shadow["safe_to_skip"])
        self.assertEqual(local, combined)

    def test_non_toi_path_keeps_all_constraints(self):
        world, *_ = prepare("E7", 10, 20261216, False, 84, 3)
        reference = copy.deepcopy(world)
        world.configure_event_islands("local", collect=True)
        for _ in range(3):
            world.step()
            reference.step()
            self.assertEqual(state_hash(world), state_hash(reference))
        self.assertEqual(world.event_island_stats["events"], 0)

    def test_profiler_and_toi_chains_without_warm_start(self):
        for staggered in (False, True):
            base, *_ = prepare("E5", 40, 20261216, staggered, 0, 24)
            base.solver.warm_start = False
            local = variant(base, "local", True)
            with StepProfiler(local, "workload") as prof:
                for _ in range(24):
                    local.step()
                    base.step()
                    self.assertEqual(state_hash(base), state_hash(local))
            counts = prof.summary()["workload_total"]
            self.assertEqual(counts["new_contact_pairs"], 38)
            self.assertEqual(local.event_island_stats["events"], counts["toi_new_events"])

    def test_modes_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            prepare("E5", 5, 20261216, False, 0, 5, opt=["B2-build", "B2-local"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
