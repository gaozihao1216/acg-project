# -*- coding: utf-8 -*-
"""接触岛划分与维护统计（P4-B1）。

只把**动态刚体之间的有效接触**当作边。地面和静态物体提供约束，但不连接不同岛，
否则整座场景会被地面并成一个岛。并查集按刚体索引和接触流形的给定顺序构建，
结果逐位确定；当前版本只统计，不改变求解顺序，也不启用局部求解或睡眠。
"""
from __future__ import annotations

import time


class IslandTracker:
    """按子步收集接触流形并统计接触岛。"""

    def __init__(self) -> None:
        self._previous: dict[int, int] = {}
        self.last_stats: dict | None = None

    @staticmethod
    def _find(parent: dict[int, int], item: int) -> int:
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return root

    @staticmethod
    def _union(parent: dict[int, int], left: int, right: int) -> None:
        root_a, root_b = IslandTracker._find(parent, left), IslandTracker._find(parent, right)
        if root_a == root_b:
            return
        # 按索引固定合并方向，保证并查集形状与遍历顺序无关
        if root_a < root_b:
            parent[root_b] = root_a
        else:
            parent[root_a] = root_b

    def update(self, manifolds, bodies) -> dict:
        """用本子步接触流形重建岛，返回统计字典。"""
        started = time.perf_counter()
        dynamic = [index for index, body in enumerate(bodies) if not body.is_static]
        parent = {index: index for index in dynamic}
        for manifold in manifolds:
            left, right = manifold.body_a, manifold.body_b
            if left < 0 or right < 0:
                continue
            if bodies[left].is_static or bodies[right].is_static:
                continue
            self._union(parent, left, right)

        groups: dict[int, list[int]] = {}
        for index in dynamic:
            groups.setdefault(self._find(parent, index), []).append(index)
        components = [tuple(group) for group in groups.values()]
        sizes = sorted(len(component) for component in components)

        merge_count = split_count = 0
        if self._previous:
            new_to_old = []
            for component in components:
                old_ids = {self._previous[index] for index in component if index in self._previous}
                if len(old_ids) > 1:
                    merge_count += len(old_ids) - 1
                new_to_old.append(old_ids)
            old_to_new: dict[int, set[int]] = {}
            for new_id, old_ids in enumerate(new_to_old):
                for old_id in old_ids:
                    old_to_new.setdefault(old_id, set()).add(new_id)
            split_count = sum(len(targets) - 1 for targets in old_to_new.values())

        self._previous = {
            index: new_id
            for new_id, component in enumerate(components)
            for index in component
        }
        distribution: dict[int, int] = {}
        for size in sizes:
            distribution[size] = distribution.get(size, 0) + 1

        self.last_stats = {
            "island_count": len(components),
            "largest_island_size": sizes[-1] if sizes else 0,
            "mean_island_size": sum(sizes) / len(sizes) if sizes else 0.0,
            "isolated_body_count": distribution.get(1, 0),
            "island_build_ms": (time.perf_counter() - started) * 1000.0,
            "island_merge_count": merge_count,
            "island_split_count": split_count,
            "island_size_distribution": dict(sorted(distribution.items())),
            "dynamic_body_count": len(dynamic),
        }
        return self.last_stats

    def reset(self) -> None:
        self._previous.clear()
        self.last_stats = None
