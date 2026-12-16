# -*- coding: utf-8 -*-
"""仓库自带的 56 体堆积场景回归。

为什么单独测它
--------------
``demo_pile`` 是期末展示素材，也是 CCD 压力测试：密集接触里同时存在
“持续接触”“即将接触”“擦边近邻”三类状态。修复前它在 0.72 s 处因
保守推进反复给出几十纳秒的假事件而抛出 ``CollisionStepError``。

这里跑两段：

1. 保留默认 TOI 跑完 2.4 s，检查原失败点和每个子步末的状态；
2. 关闭 TOI 跑完整 2.4 s，验证场景本身可稳定出片。

运行::

    python Code/tests/test_demo_pile.py
"""

from __future__ import annotations

import os
import sys
import time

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


class PileWorld(PhysicsWorld):
    """仅在压力测试里统计子步末穿透，避免生产路径多跑一次窄相。"""

    peak = 0.0
    peak_pair = ""
    peak_time = 0.0
    probes = events = 0

    checkpoint_depth = float("inf")

    def step(self):
        count = super().step()
        if abs(self.time - 1.1) < 1e-8:
            self.checkpoint_depth = self.max_penetration()
        return count

    def substep(self, h):
        count = super().substep(h)
        self.check_finite()
        self.probes += self.last_probe_count
        self.events += self.last_event_count
        for m in self._current_contacts():
            depth = m.deepest.penetration
            if depth > self.peak:
                self.peak, self.peak_time = depth, self.time
                self.peak_pair = f"{self.get_body(m.body_a).name}/{self.get_body(m.body_b).name}"
        return count


def test_toi_crosses_failure_point() -> tuple[bool, str]:
    """默认 TOI 路径先检查 1.1 s，再继续同一条轨迹到 2.4 s。"""
    world = PileWorld.from_scene(load_scene(SCENE_PATH))
    start = time.perf_counter()
    sequence = world.run()
    frames = len(sequence["frames"])
    early_frames = sum(frame["time"] <= 1.1 for frame in sequence["frames"])
    ok = early_frames == 27 and world.checkpoint_depth < .01
    elapsed = time.perf_counter() - start
    speed = world.max_speed()
    ok = (ok and world.simulation.use_toi_splitting and world.step_count == 576
          and abs(world.time - 2.4) < 1e-8 and frames == 58 and speed < 1.0)
    return ok, (
        f"TOI {world.time:.1f}s / {world.step_count} 步 / {frames} 帧，"
        f"子步末峰值穿透={world.peak * 1000:.3f} mm "
        f"({world.peak_pair} @ {world.peak_time:.6f}s)，"
        f"终态穿透={world.max_penetration() * 1000:.3f} mm，最大速度={speed:.4f} m/s，"
        f"探测={world.probes}，事件={world.events}，耗时={elapsed:.2f}s"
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
