"""P4-E 影子诊断。只复用能按原始输入和查询窗口验证的 TOI 结果。"""
from collections import Counter

from ..geom.geometry import BoxGeometry, SphereGeometry


def _body_signature(body):
    geometry = body.geometry
    if type(geometry) is SphereGeometry:
        dimensions = geometry.radius
    elif type(geometry) is BoxGeometry:
        dimensions = tuple(geometry.size)
    else:
        # 旋转凸包、曲面与组合体继续走完整预测，包含内部的部件最早事件比较。
        return None
    return (type(geometry), dimensions, tuple(body.position), tuple(body.orientation),
            tuple(body.linear_velocity), tuple(body.angular_momentum),
            tuple(body.inertia_local), tuple(body.inv_inertia_local), body.is_static)


class TOIShadow:
    """仅在同一子步内记住各候选最近的原始预测。

    球的解析根与窗口无关，窗口只截断根。球对和球-地面因此允许缩短
    窗口。盒参与的查询按完整状态和同一窗口复用。回撞余量在查表后按
    本次 previous_contacts、slop 和时间窗口计算。
    """

    def __init__(self):
        self.entries = {}
        self.work = Counter()

    def reset_substep(self):
        self.entries.clear()

    def _query(self, pair, signature, window, can_shrink, evaluate, *args):
        group = "ground" if pair[0] < 0 else "pair"
        self.work[group+"_queries"] += 1
        if signature is None:
            self.work[group+"_unsupported"] += 1
            return evaluate(*args)

        previous = self.entries.get(pair)
        if previous is not None:
            old_signature, old_window, result = previous
            if signature != old_signature:
                self.work[group+"_state_changed"] += 1
            elif window == old_window or (can_shrink and window <= old_window):
                self.work[group+"_hits"] += 1
                return result if result is None or result <= window else None
            else:
                self.work[group+"_window_changed"] += 1
        else:
            self.work[group+"_uncached"] += 1
        result = evaluate(*args)
        self.entries[pair] = signature, window, result
        return result

    def ground(self, index, body, ground, window, cache, evaluate):
        sphere = type(body.geometry) is SphereGeometry
        if sphere:
            # ground_toi 有单独依赖窗口的包围球预筛，不能从旧的解析根推断舍入结果。
            lowest = body.position[2] - body.bounding_radius
            fall = max(0.0, -body.linear_velocity[2]) * window
            if lowest > ground.z + fall:
                self.work["ground_queries"] += 1
                self.work["ground_prefilter"] += 1
                return None
            signature = (SphereGeometry, body.geometry.radius, body.position[2],
                         body.linear_velocity[2], ground.z)
        else:
            signature = _body_signature(body)
            if signature is not None:
                signature = signature, ground.z
        return self._query((-1, index), signature, window, sphere, evaluate,
                           body, ground, window, cache)

    def pair(self, i, j, a, b, window, cache, evaluate):
        sphere = type(a.geometry) is SphereGeometry and type(b.geometry) is SphereGeometry
        if sphere:
            # This pair's quadratic and present-contact check use the same relative
            # position, relative velocity and radii as the original kernel.
            signature = (SphereGeometry, a.geometry.radius, b.geometry.radius,
                         tuple(y-x for x, y in zip(a.position, b.position)),
                         tuple(y-x for x, y in zip(a.linear_velocity, b.linear_velocity)))
        else:
            signature_a, signature_b = _body_signature(a), _body_signature(b)
            signature = ((signature_a, signature_b)
                         if signature_a is not None and signature_b is not None else None)
        return self._query((i, j), signature, window, sphere, evaluate, a, b, window, cache)
