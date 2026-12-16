# -*- coding: utf-8 -*-
"""仓库自带的 56 体堆积场景回归。

为什么单独测它
--------------
``demo_pile`` 是期末展示素材，也是 CCD 压力测试：密集接触里同时存在
“持续接触”“即将接触”“擦边近邻”三类状态。修复前它在 0.72 s 处因
保守推进反复给出几十纳秒的假事件而抛出 ``CollisionStepError``。

这里跑两段：

1. 保留 TOI，穿过原失败点（1.1 s），验证近邻状态机与自适应推进；
2. 关闭 TOI 跑完整 2.4 s，验证场景本身可稳定出片。

运行::

    python Code/tests/test_demo_pile.py
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_HERE)
_PROJECT_ROOT = os.path.dirname(_CODE_ROOT)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from src.physics.world import PhysicsWorld
from src.scene.scene_spec import load_scene

SCENE_PATH = os.path.join(_PROJECT_ROOT, "Code", "scenes", "demo_pile.json")


def _world(toi_enabled: bool) -> PhysicsWorld:
    scene = load_scene(SCENE_PATH)
    scene.simulation.use_toi_splitting = toi_enabled
    return PhysicsWorld.from_scene(scene)


def test_toi_crosses_failure_point() -> tuple[bool, str]:
    """TOI 路径必须走过 0.72 / 1.03 s 两个原失败点。"""
    world = _world(True)
    sequence = world.run(duration=1.1)
    world.check_finite()
    depth = world.max_penetration()
    frames = len(sequence["frames"])
    ok = frames == 27 and depth < 0.01 and world.time > 1.099
    return ok, (
        f"TOI 跑到 t={world.time:.4f}s（原失败 0.7208/1.0292s），"
        f"{frames} 帧，最大穿透={depth * 1000:.2f} mm，状态有限"
    )


def test_full_scene_is_finite() -> tuple[bool, str]:
    """完整场景（非 TOI 路径）跑完 2.4 s，作为展示素材的底线。"""
    world = _world(False)
    sequence = world.run()
    world.check_finite()
    max_speed = max(body.speed() for body in world.bodies)
    frames = len(sequence["frames"])
    ok = frames == 58 and world.step_count == 576 and max_speed < 1.0
    return ok, (
        f"完整 {world.time:.1f}s / {world.step_count} 步 / {frames} 帧，"
        f"终态最大速度={max_speed:.4f} m/s，状态有限"
    )


CHECKS = [
    ("1. TOI 路径穿过原失败点", test_toi_crosses_failure_point),
    ("2. 完整堆积场景可出片", test_full_scene_is_finite),
]


def main() -> int:
    print("=" * 88)
    print("demo_pile：仓库自带堆积场景回归")
    print("=" * 88)

    passed = 0
    for title, func in CHECKS:
        try:
            ok, message = func()
        except Exception as exc:  # noqa: BLE001
            ok, message = False, f"抛出异常：{type(exc).__name__}: {exc}"
        print(f"[{'PASS' if ok else 'FAIL'}] {title}")
        print(f"       {message}")
        if ok:
            passed += 1

    print("-" * 88)
    print(f"结果：{passed}/{len(CHECKS)} 通过")
    print("=" * 88)
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
