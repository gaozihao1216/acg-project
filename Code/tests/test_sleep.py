"""P4-B3 整岛睡眠、唤醒时序、慢运动反例与快照兼容性。"""
import copy
from dataclasses import replace
import pickle
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_sleep import (FULL, SETTINGS, SWEEP, angle, configure, disturb, scene,
                                 slow_motion, state_hash, trace)
from src.physics.sleep import SleepSettings

FIRST = {1, 2, 3, 4}
SECOND = {6, 7, 8, 9}


def advance(w, count):
    for _ in range(count):
        w.step()


def tick(w):
    w.substep(w.simulation.physics_dt / w.simulation.substeps)


class SleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = configure(scene(), "B3", FULL)
        advance(cls.base, 160)

    def setUp(self):
        self.w = copy.deepcopy(self.base)

    def test_default_off_and_legacy_snapshot(self):
        a = scene()
        self.assertIsNone(a.sleep)
        del a.sleep
        b = pickle.loads(pickle.dumps(a))
        self.assertIsNone(b.sleep)
        b.step()
        ref = scene()
        ref.step()
        self.assertEqual(state_hash(ref), state_hash(b))

    def test_threshold_validation(self):
        for key in ("linear", "angular", "specific_energy", "delay", "max_drift", "max_rotation"):
            for value in (-1., float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    SleepSettings(**{key: value})
        with self.assertRaises(TypeError):
            self.w.configure_sleep(True)

    def test_whole_components_frozen_queries_and_clock_alive(self):
        w = self.w
        self.assertEqual(set(w.sleep.sleepers), FIRST | SECOND)
        self.assertEqual(w.sleep.sleep_count, 2)
        self.assertFalse(w.solver.contacts.entries)
        self.assertGreater(w.max_penetration(), 0.)
        initial = [b.position for b in w.bodies]
        epoch, t = w.solver.contacts.epoch, w.time
        self.assertEqual(w.step(), 0)
        self.assertAlmostEqual(w.time, t + w.simulation.physics_dt)
        self.assertEqual(w.solver.contacts.epoch, epoch + w.simulation.substeps)
        self.assertEqual([b.position for b in w.bodies], initial)
        self.assertEqual(w.total_kinetic_energy(), 0.)

    def test_load_impulse_and_pose_wake_entire_island_before_integration(self):
        for change, reason in (("force", "load"), ("torque", "load"),
                               ("impulse", "state"), ("teleport", "state")):
            with self.subTest(change=change):
                w = copy.deepcopy(self.base)
                b = w.bodies[4]
                if change == "force":
                    b.add_force((100., 0., 0.))
                elif change == "torque":
                    b.add_torque((0., 0., 1.))
                elif change == "impulse":
                    disturb(w, "impulse")
                else:
                    b.position = (0., 0., 2.)
                tick(w)
                self.assertEqual(w.sleep.last_wake, dict.fromkeys(FIRST, reason))
                self.assertEqual(set(w.sleep.sleepers), SECOND)
                if change == "force":
                    self.assertGreater(b.linear_velocity[0], 0.)
                if change == "torque":
                    self.assertGreater(b.angular_momentum[2], 0.)
                if change == "teleport":
                    self.assertLess(b.linear_velocity[2], 0.)

    def test_moved_support_falls_and_other_column_stays_asleep(self):
        w = self.w
        z = w.bodies[1].position[2]
        disturb(w, "support")
        tick(w)
        self.assertEqual(w.sleep.last_wake, dict.fromkeys(FIRST, "support"))
        self.assertLess(w.bodies[1].position[2], z)
        self.assertEqual(set(w.sleep.sleepers), SECOND)

    def test_in_place_support_resize(self):
        w = self.w
        w.bodies[0].geometry.size = (1., 1., .05)
        tick(w)
        self.assertEqual(set(w.sleep.sleepers), SECOND)
        self.assertLess(w.bodies[1].linear_velocity[2], 0.)

    def test_creeping_motion_and_small_rotations(self):
        for speed in (.001, .0003):
            w = slow_motion(speed=speed)
            # 单测旋转时，关闭线性漂移限制以隔离角度判据。
            if speed == .0003:
                w.bodies[0].linear_velocity = (0., 0., 0.)
                w.configure_sleep(replace(FULL, max_drift=1.))
            else:
                w.configure_sleep(FULL)
            advance(w, 100)
            self.assertFalse(w.sleep.sleepers)

    def test_static_can_enter_another_sleeping_column(self):
        self.w.bodies[0].position = self.w.bodies[5].position
        tick(self.w)
        self.assertEqual(set(self.w.sleep.last_wake), FIRST | SECOND)

    def test_deleted_support_invalidates_indices(self):
        w = self.w
        w.bodies.pop(0)
        tick(w)
        self.assertFalse(w.sleep.sleepers)
        self.assertEqual(w._name_to_index[w.bodies[0].name], 0)
        self.assertLess(w.bodies[0].linear_velocity[2], 0.)

    def test_gravity_change_and_ground_removal(self):
        w = self.w
        w.simulation.gravity = (0., 0., 1.)
        tick(w)
        self.assertFalse(w.sleep.sleepers)
        self.assertGreater(w.bodies[4].linear_velocity[2], 0.)
        w = slow_motion()
        w.configure_sleep(SETTINGS["instant"])
        tick(w)
        self.assertIn(0, w.sleep.sleepers)
        w.ground = None
        tick(w)
        self.assertFalse(w.sleep.sleepers)
        self.assertLess(w.bodies[0].linear_velocity[2], 0.)

    def test_fast_toi_hit_wakes_chain_in_event_substep(self):
        w = self.w
        w.simulation.use_toi_splitting = True
        w.configure_event_islands("local", collect=True)
        b = w.bodies[9]
        x, y, z = w.bodies[4].position
        b.position = x, y, z + 2*b.bounding_radius + .03
        b.linear_velocity = (0., 0., -50.)
        tick(w)
        self.assertGreater(w.last_event_count, 0)
        self.assertGreater(b.linear_velocity[2], -50.)
        self.assertTrue(all(w.sleep.last_wake[i] == "contact" for i in FIRST))
        self.assertFalse(w.sleep.sleepers)

    def test_discrete_hit_wakes_before_velocity_solve(self):
        w = self.w
        b = w.bodies[9]
        x, y, z = w.bodies[4].position
        b.position = x, y, z + 2*b.bounding_radius - .0001
        b.linear_velocity = (0., 0., -1.)
        tick(w)
        self.assertEqual(w.sleep.last_wake[1], "contact")
        self.assertGreater(b.linear_velocity[2], -1.)

    def test_airborne_never_sleeps_at_zero_velocity(self):
        w = slow_motion()
        w.ground = None
        w.simulation.gravity = (0., 0., 0.)
        w.bodies[0].linear_velocity = w.bodies[0].angular_momentum = (0.,)*3
        w.configure_sleep(SETTINGS["instant"])
        tick(w)
        self.assertFalse(w.sleep.sleepers)

    def test_continuous_time_resets_under_load(self):
        w = slow_motion()
        w.configure_sleep(replace(SETTINGS["delay"], delay=.05))
        advance(w, 10)
        self.assertTrue(w.sleep.quiet_time)
        w.bodies[0].add_force((0., 0., -.001))
        w.step()
        self.assertFalse(w.sleep.quiet_time)
        advance(w, 10)
        self.assertFalse(w.sleep.sleepers)
        advance(w, 2)
        self.assertTrue(w.sleep.sleepers)

    def test_drift_and_energy_avoid_slow_roll_and_spin_freeze(self):
        for spin, stage in ((False, "energy"), (True, "delay")):
            w = slow_motion(spin)
            a = copy.deepcopy(w)
            w.configure_sleep(replace(FULL, angular=.05))
            a.configure_sleep(replace(SETTINGS[stage], angular=.05))
            advance(w, 65)
            advance(a, 65)
            self.assertFalse(w.sleep.sleepers)
            self.assertTrue(a.sleep.sleepers)

    def test_pickled_sleepers_and_disable_are_instance_local(self):
        w = pickle.loads(pickle.dumps(self.w))
        w.step()
        self.assertEqual(set(w.sleep.sleepers), FIRST | SECOND)
        w.configure_sleep()
        self.assertGreater(w.step(), 0)
        self.assertEqual(self.w.step(), 0)

    def test_sweep_and_error_reporting(self):
        self.assertEqual(len(set(SWEEP.values())), 8)
        self.assertIn(FULL, SWEEP.values())
        self.assertEqual(angle((1., 0., 0., 0.), (-1., 0., 0., 0.)), 0.)
        unsafe, safe = trace("roll", {"instant": SETTINGS["instant"], "B3": FULL},
                             slow_motion, 55, moving=True)
        self.assertGreater(unsafe["false_sleep_steps"], 0)
        self.assertFalse(unsafe["passed"])
        self.assertTrue(safe["passed"])
        self.assertEqual(safe["active_fraction"], 1.)

    def test_singletons_only_never_freezes_subset_of_stack(self):
        w = self.w
        w.configure_sleep(replace(FULL, delay=0., singletons_only=True))
        advance(w, 5)
        self.assertFalse(w.sleep.sleepers)

    def test_returns_to_sleep_after_impulse_while_neighbour_is_untouched(self):
        w = self.w
        original = [w.bodies[k].position for k in sorted(SECOND)]
        disturb(w, "impulse")
        advance(w, 100)
        self.assertEqual([w.bodies[k].position for k in sorted(SECOND)], original)
        self.assertEqual((w.sleep.sleep_count, w.sleep.wake_count), (3, 1))
        self.assertEqual(set(w.sleep.sleepers), FIRST | SECOND)

    def test_island_statistics_survive_partial_wake(self):
        w = self.w
        w.islands_enabled = True
        w.step()
        self.assertEqual(w.last_island_stats["island_size_distribution"], {4: 2})
        disturb(w, "impulse")
        w.step()
        self.assertEqual(w.last_island_stats["island_size_distribution"], {4: 2})
        self.assertTrue(w.solver.contacts.entries)
        self.assertTrue(all(SECOND.isdisjoint(key[:2]) for key in w.solver.contacts.entries))


if __name__ == "__main__":
    unittest.main()
