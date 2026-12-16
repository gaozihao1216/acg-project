"""在 Blender 后台核对组合网格的世界坐标与参数化图元的形状。"""

import itertools
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


def check_meshes():
    import bpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from render.blender_builder import create_object
    from render.render_anim import _apply_pose_map
    from src.geom.geometry import BoxGeometry, CompoundGeometry, CompoundPart, SphereGeometry
    from src.geom.transform import TransformSpec
    from src.mathutils import quaternion as quat, vec3
    from src.physics.body import RigidBody, iter_parts
    from src.scene.scene_spec import MaterialSpec, ObjectSpec

    sphere = SphereGeometry(.1)
    box = BoxGeometry((.2, .3, .4))
    rotated = quat.quat_from_axis_angle((1, 2, 3), .61)
    cases = {
        "spheres": [CompoundPart(sphere, (x, 0, 0)) for x in (-.5, .5)],
        "boxes": [CompoundPart(box, (x, 0, 0)) for x in (-.5, .5)],
        "mixed": [CompoundPart(box, (-.5, 0, 0), rotated),
                  CompoundPart(sphere, (.5, .2, 0))],
    }
    for name, parts in cases.items():
        transform = TransformSpec((1, 2, 3), rotated) if name == "mixed" else TransformSpec()
        spec = ObjectSpec(name, CompoundGeometry(parts), transform, MaterialSpec())
        body = RigidBody.from_object_spec(spec)
        obj = create_object(spec)
        _apply_pose_map({name: body.to_pose()}, 1)
        bpy.context.view_layer.update()
        vertices = [tuple(obj.matrix_world @ v.co) for v in obj.data.vertices]
        errors = []
        for _, view in iter_parts(body):
            # 部件间距大于任一部件直径，可直接按球心距离匹配球面顶点。
            if isinstance(view.geometry, SphereGeometry):
                radii = [math.dist(p, view.position) for p in vertices]
                surface = [r for r in radii if r < .3]
                assert len(surface) > 100
                errors.extend(abs(r - view.geometry.radius) for r in surface)
            else:
                for signs in itertools.product((-1, 1), repeat=3):
                    corner = tuple(.5 * s * d for s, d in zip(signs, view.geometry.size))
                    expected = vec3.add(view.position, quat.quat_rotate_vector(view.orientation, corner))
                    errors.append(min(math.dist(expected, p) for p in vertices))
        print(f"{name}: max error = {max(errors):.3g} m", flush=True)
        assert max(errors) < 2e-6, name


def check_primitives():
    import bmesh
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from render.blender_builder import _create_mesh
    from src.geom.geometry import (
        CompoundGeometry, CompoundPart, ConeGeometry, EllipsoidGeometry,
        FrustumGeometry, SphericalCapGeometry,
    )
    from src.mathutils import quaternion as quat

    shapes = [
        ConeGeometry(.24, .8), FrustumGeometry(.38, .12, .7),
        EllipsoidGeometry((.14, .25, .44)), SphericalCapGeometry(.4, .19),
        FrustumGeometry(0, .32, .5), FrustumGeometry(.32, 0, .5),
        SphericalCapGeometry(.4, .62), SphericalCapGeometry(.4, .8),
    ]
    for shape in shapes:
        obj = _create_mesh(shape)
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        assert all(edge.is_manifold and edge.is_contiguous for edge in mesh.edges)
        assert mesh.calc_volume(signed=True) > 0
        mesh.free()
        points = [v.co * obj.scale for v in obj.data.vertices]
        for axis, sign in itertools.product(range(3), (-1, 1)):
            direction = tuple(sign if i == axis else 0 for i in range(3))
            target = shape.support(direction)[axis] * sign
            actual = max(p[axis] * sign for p in points)
            assert abs(actual - target) < 2e-6, (shape.type_name, direction, actual, target)
        print(f"{shape.type_name}: closed mesh, bounds OK", flush=True)

    rotation = quat.quat_from_axis_angle((1, 2, 3), .7)
    compound = CompoundGeometry([CompoundPart(shape, (2 * i, 0, 0), rotation)
                                 for i, shape in enumerate(shapes[:4])])
    obj = _create_mesh(compound)
    for part in compound.parts:
        for sign in (-1, 1):
            axis = quat.quat_rotate_vector(part.orientation, (0, 0, sign))
            points = [v.co for v in obj.data.vertices if math.dist(v.co, part.position) < .7]
            extent = max(sum((p[i] - part.position[i]) * axis[i] for i in range(3))
                         for p in points)
            assert abs(extent - sign * part.geometry.support((0, 0, sign))[2]) < 2e-6


class BlenderChecks(unittest.TestCase):
    def run_check(self, case):
        blender = os.environ.get("BLENDER_EXE") or shutil.which("blender")
        if not blender and os.name == "nt":
            base = Path(os.environ["ProgramFiles"]) / "Blender Foundation"
            blender = next(base.glob("Blender */blender.exe"), None)
        if not blender:
            self.skipTest("需要 Blender，可设置 BLENDER_EXE")
        subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code",
                        "1", "--python", str(Path(__file__).resolve()), "--", case], check=True)

    def test_compound(self):
        self.run_check("compound")

    def test_primitives(self):
        self.run_check("primitives")


if __name__ == "__main__":
    if "bpy" in sys.modules:
        if sys.argv[-1] == "primitives":
            check_primitives()
        else:
            check_meshes()
    else:
        unittest.main()
