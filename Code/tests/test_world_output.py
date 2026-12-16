"""帧时间、位姿重采样和任意方向重力下的能量诊断。"""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.geom.geometry import SphereGeometry
from src.mathutils import quaternion as quat
from src.physics.body import RigidBody
from src.physics.narrowphase import GroundPlane
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SimulationSpec


def make_world(dt=1 / 240, gravity=(0, 0, 0), ground=None):
    ball = RigidBody("ball", SphereGeometry(.1), mass=2, position=(0, 0, 3))
    ball.linear_velocity = (1, 0, 0)
    sim = SimulationSpec(enabled=True, physics_dt=dt, substeps=1, gravity=gravity,
                         linear_damping=0, angular_damping=0)
    return PhysicsWorld([ball], ground, sim)


class PoseSamplingTests(unittest.TestCase):
    def test_240_hz_to_25_fps(self):
        world = make_world()
        sequence = world.run(duration=10, fps=25)
        self.assertEqual(world.step_count, 2400)
        self.assertEqual(len(sequence["frames"]), 251)
        self.assertAlmostEqual(sequence["steps_per_frame"], 9.6)
        for i, frame in enumerate(sequence["frames"]):
            self.assertEqual(frame["frame"], i)
            self.assertEqual(frame["time"], i / 25)
            self.assertAlmostEqual(frame["poses"][0]["position"][0], i / 25, places=11)
        self.assertEqual(sequence["frames"][-1]["poses"], world.snapshot())

    def test_aligned_frames_keep_exact_snapshots(self):
        world = make_world(gravity=(0, 0, -9.81))
        reference = make_world(gravity=(0, 0, -9.81))
        sequence = world.run(.125, 24)
        self.assertEqual(sequence["steps_per_frame"], 10)
        self.assertEqual(len(sequence["frames"]), 4)
        for frame in sequence["frames"]:
            while reference.step_count < 10 * frame["frame"]:
                reference.step()
            self.assertEqual(frame["poses"], reference.snapshot())

    def test_multiple_frames_in_one_step(self):
        world = make_world(dt=.1)
        world.bodies[0].angular_velocity = (0, 0, 10)
        frames = world.run(.1, 40)["frames"]
        self.assertEqual(world.step_count, 1)
        self.assertEqual(len(frames), 5)
        angle = 2 * math.atan2(world.bodies[0].orientation[3], world.bodies[0].orientation[0])
        for i, frame in enumerate(frames):
            pose = frame["poses"][0]
            self.assertAlmostEqual(pose["position"][0], i / 40)
            q = pose["orientation"]
            self.assertAlmostEqual(math.hypot(*q), 1)
            self.assertAlmostEqual(2 * math.atan2(q[3], q[0]), angle * i / 4, places=10)

    def test_slerp_uses_short_arc_and_handles_opposite_signs(self):
        start = quat.quat_identity()
        end = quat.quat_from_axis_angle((0, 0, 1), 1.5 * math.pi)
        middle = quat.quat_slerp(start, end, .5)
        self.assertAlmostEqual(middle[3], -math.sin(math.pi / 8))
        self.assertEqual(quat.quat_slerp(start, (-1, 0, 0, 0), .5), start)
        near = quat.quat_from_axis_angle((1, 0, 0), 1e-9)
        self.assertAlmostEqual(quat.quat_slerp(start, near, .5)[1], 2.5e-10, places=14)

    def test_partial_physics_step_and_decimal_endpoint(self):
        world = make_world(dt=.06)
        frames = world.run(.29, 100)["frames"]
        self.assertEqual(len(frames), 30)
        self.assertEqual(world.step_count, 5)
        self.assertAlmostEqual(world.time, .29)
        self.assertAlmostEqual(frames[-1]["poses"][0]["position"][0], .29)
        self.assertEqual(frames[-1]["poses"], world.snapshot())
        self.assertEqual(world.simulation.physics_dt, .06)

    def test_no_extra_frame_or_physics_change_with_fps(self):
        worlds = [make_world(.01, (0, 0, -2)) for _ in range(2)]
        for world, fps in zip(worlds, (24, 133)):
            frames = world.run(.31, fps)["frames"]
            self.assertEqual(len(frames), math.floor(.31 * fps) + 1)
            self.assertLessEqual(frames[-1]["time"], .31)
            self.assertEqual(world.step_count, 31)
        self.assertEqual(worlds[0].snapshot(), worlds[1].snapshot())

    def test_short_and_repeated_runs_use_local_time(self):
        world = make_world(.1)
        self.assertEqual(len(world.run(.02, 25)["frames"]), 1)
        second = world.run(.08, 25)["frames"]
        self.assertEqual([f["time"] for f in second], [0, .04, .08])
        for i, frame in enumerate(second):
            self.assertAlmostEqual(frame["poses"][0]["position"][0], .02 + i / 25)
        self.assertAlmostEqual(world.time, .1)

    def test_invalid_overrides_do_not_advance(self):
        world = make_world()
        for duration, fps in ((-1, 25), (float("inf"), 25), (1, 0), (1, -5)):
            with self.subTest(duration=duration, fps=fps), self.assertRaises(ValueError):
                world.run(duration, fps)
        self.assertEqual(world.step_count, 0)


class GravityEnergyTests(unittest.TestCase):
    def test_horizontal_gravity(self):
        world = make_world(gravity=(3, 0, 0))
        world.bodies[0].position = (4, 1, 2)
        self.assertAlmostEqual(world.total_potential_energy(), -24)
        self.assertAlmostEqual(world.total_energy(), -23)
        world.bodies[0].position = (5, 2, 20)
        self.assertAlmostEqual(world.total_potential_energy(), -30)

    def test_oblique_gravity_and_reference_point(self):
        world = make_world(gravity=(2, -3, -4), ground=GroundPlane(z=2))
        world.bodies[0].position = (4, 2, 5)
        world.bodies.append(RigidBody("static", SphereGeometry(.1), is_static=True))
        self.assertAlmostEqual(world.total_potential_energy(), 20)
        # 相对位移 (3, 1, 1)，点积为 -1，质量 2 kg。
        self.assertAlmostEqual(world.total_potential_energy(reference_position=(1, 1, 4)), 2)
        self.assertAlmostEqual(world.total_energy(reference_position=(1, 1, 4)), 3)

    def test_vertical_gravity_and_zero_gravity(self):
        world = make_world(gravity=(0, 0, -9.81), ground=GroundPlane(z=1))
        self.assertAlmostEqual(world.total_potential_energy(), 2 * 9.81 * 2)
        world.simulation.gravity = (0, 0, 0)
        self.assertEqual(world.total_potential_energy(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
