"""从资产和生成器到物理世界的场景回归。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from scripts import make_hull_scene
from src.geom.asset import asset_to_object_spec, build_asset, save_asset
from src.geom.meshio import load_mesh
from src.geom.scene_asset import build_scene_asset, load_scene_asset, save_scene_asset, scene_asset_to_objects
from src.mathutils import quaternion as quat
from src.physics.toi import sphere_sphere_toi
from src.physics.world import PhysicsWorld
from src.scene.scene_spec import SceneSpec, load_scene


class ScenePipelineTests(unittest.TestCase):
    def test_shell_round_trip(self):
        shell = build_asset(name="shell", mesh=load_mesh(str(CODE / "assets/shell.obj")), mass=2.4)
        scene = SceneSpec.from_dict({
            "simulation": {"enabled": True, "substeps": 5, "physics_dt": .003,
                           "warm_start": False, "gravity": [1, 2, -3], "broadphase": "brute"},
            "objects": [asset_to_object_spec(shell),
                        {"name": "ball", "geometry": {"type": "sphere", "radius": .1},
                         "transform": {"position": [2, 0, 1]}}],
        })
        payload = json.loads(json.dumps(scene.to_dict(), allow_nan=False))
        self.assertNotIn("inertia", payload["objects"][1])
        restored = SceneSpec.from_dict(payload)
        self.assertEqual(restored.simulation.to_dict(), scene.simulation.to_dict())
        before = PhysicsWorld.from_scene(scene)
        after = PhysicsWorld.from_scene(restored)
        self.assertEqual(after.bodies[0].inertia_local, tuple(shell["principal"]["moments"]))
        self.assertNotEqual(after.bodies[0].inertia_local,
                            restored.objects[0].geometry.principal_moments(2.4))
        before.step()
        after.step()
        self.assertEqual(before.snapshot(), after.snapshot())

    def test_asset_orientation_defaults_and_explicit_rotation(self):
        prism = build_asset(name="prism", mesh=load_mesh(str(CODE / "assets/prism.obj")), mass=3)
        identity = [1, 0, 0, 0]
        half_turn = [0, 0, 0, 1]
        self.assertEqual(asset_to_object_spec(prism)["transform"]["orientation"], identity)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "prism.asset.json")
            save_asset(path, prism)
            transforms = [{}, {"orientation": half_turn}, {"orientation_euler_deg": [0, 0, 90]}]
            scene = build_scene_asset(name="test", path_base=tmp, objects=[
                {"name": str(i), "asset": path, "transform": tr} for i, tr in enumerate(transforms)
            ])
            self.assertEqual(scene["objects"][0]["transform"]["orientation"], identity)
            # 兼容直接省略朝向的手写场景，以及旧版写出的显式 Z 轴半周旋转。
            del scene["objects"][0]["transform"]["orientation"]
            scene_path = str(Path(tmp) / "test.scene.json")
            save_scene_asset(scene_path, scene)
            specs = scene_asset_to_objects(load_scene_asset(scene_path))
        parsed = SceneSpec.from_dict({"objects": specs})
        self.assertEqual(parsed.objects[0].transform.orientation, tuple(identity))
        self.assertEqual(parsed.objects[1].transform.orientation, tuple(half_turn))
        self.assertAlmostEqual(parsed.objects[2].transform.transform_direction((1, 0, 0))[1], 1)

    def test_static_velocity_does_not_change_toi(self):
        shape = {"type": "sphere", "radius": .1}
        for mode in ("brute", "spatial_hash"):
            with self.subTest(mode=mode):
                scene = SceneSpec.from_dict({
                    "simulation": {"enabled": True, "gravity": [0, 0, 0], "broadphase": mode,
                                   "substeps": 1, "physics_dt": .02, "linear_damping": 0},
                    "objects": [
                        {"geometry": shape, "transform": {"position": [0, 0, 1]},
                         "physics": {"linear_velocity": [100, 0, 0], "restitution": 1}},
                        {"geometry": shape, "transform": {"position": [1, 0, 1]},
                         "physics": {"static": True, "linear_velocity": [100, 0, 0],
                                     "angular_velocity": [1, 2, 3]}}],
                })
                world = PhysicsWorld.from_scene(scene)
                moving, stop = world.bodies
                self.assertEqual(stop.linear_velocity, (0, 0, 0))
                self.assertEqual(stop.angular_velocity, (0, 0, 0))
                self.assertAlmostEqual(sphere_sphere_toi(moving, stop, .02), .008)
                world.step()
                self.assertEqual(world.last_event_count, 1)
                self.assertAlmostEqual(moving.linear_velocity[0], -100)
                self.assertEqual(stop.position, (1, 0, 1))

    def test_generated_hull_initial_poses(self):
        path = CODE / "scenes/demo_hull.json"
        self.assertEqual(json.loads(json.dumps(make_hull_scene.build())),
                         json.loads(path.read_text(encoding="utf-8")))
        world = PhysicsWorld.from_scene(load_scene(str(path)))
        angles = {"tetra": (18, 12, 25), "octa": (30, -20, 10), "prism": (-15, 35, -8)}
        for name, xyz in angles.items():
            body = world.body_by_name(name)
            expected = quat.quat_multiply(quat.quat_from_euler_degrees(*xyz),
                                          body.geometry.inertia_frame())
            self.assertAlmostEqual(abs(sum(a * b for a, b in zip(expected, body.orientation))), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
