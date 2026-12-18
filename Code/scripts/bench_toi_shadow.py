"""测量事件影响范围并逐次核对 P4-E 的影子预测。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scripts.bench_formal import environment, prepare, state_hash
from scripts.make_bench_scenes import BASE_SEED
from src.physics import world as world_module
from src.physics.toi_shadow import TOIShadow
from src.scene.scene_spec import load_scene

CASES = {
    "E5-50-staggered": ("E5", 50, True, 96, [(0, 96)]),
    "E4-25": ("E4", 25, False, 360, [(0, 360), (120, 180), (300, 360)]),
    "E6-10": ("E6", 10, False, 288, [(0, 288), (156, 216), (216, 288)]),
    "demo_pile": (None, None, False, 576, [(0, 576)]),
}


class Diagnostic:
    def __init__(self, world):
        self.world = world
        self.epoch = None
        self.shadow = TOIShadow()
        self.samples = []
        self.events = []
        self.trace = hashlib.sha256()
        self.first_difference = None

    def predict(self, reference, bodies, ground, remaining, pairs, **kwargs):
        epoch = self.world.solver.contacts.epoch
        if epoch != self.epoch:
            self.shadow.reset_substep()
            self.epoch, self.remaining = epoch, remaining
        event = reference(bodies, ground, remaining, pairs, **kwargs)
        before = self.shadow.work.copy()
        candidate = reference(bodies, ground, remaining, pairs, prediction_cache=self.shadow,
                              **kwargs)
        step = self.world.step_count
        row = dict(step=step, epoch=epoch, candidates=len(pairs),
                   **(self.shadow.work - before))
        self.samples.append(row)
        self.candidate_bodies = {i for pair in pairs for i in pair if not bodies[i].is_static}
        self.candidate_bodies_count = len(self.candidate_bodies)
        local_clock = self.remaining - remaining
        self.trace.update(repr((step, epoch, local_clock, remaining, event)).encode())
        if event != candidate and self.first_difference is None:
            self.first_difference = dict(step=step, epoch=epoch, elapsed=local_clock,
                                         remaining=remaining, reference=event, shadow=candidate,
                                         candidates=pairs)
        return event

    def begin_toi_probe(self, pair, predicted_time, window, label):
        self.motion = self.velocities()
        self.probe = dict(step=self.world.step_count, epoch=self.epoch, pair=pair, t=predicted_time,
                          window=window, candidates=self.candidate_bodies_count)

    def velocities(self):
        return [(b.linear_velocity, b.angular_momentum) for b in self.world.bodies]

    def record_empty_probe(self, pair):
        self.events.append(dict(self.probe, kind="empty", changed=[], changed_in_candidates=0))

    def record_toi_event(self, pair, kind, manifolds, predicted_time):
        self.kind = kind

    def finish_toi_event(self):
        changed = [i for i, (x, y) in enumerate(zip(self.motion, self.velocities())) if x != y]
        self.events.append(dict(self.probe, kind=self.kind, changed=changed,
                                changed_in_candidates=len(self.candidate_bodies.intersection(changed))))

    def record_persistent_contacts(self, manifolds):
        pass

    def record_persistent_separated(self, pair):
        pass


def summarize(diagnostic, windows):
    result = []
    for start, end in windows:
        group = [e for e in diagnostic.events if start <= e["step"] < end]
        confirmed = [e for e in group if e["kind"] != "empty"]
        queries = [r for r in diagnostic.samples if start <= r["step"] < end]
        work = Counter()
        for row in queries:
            work.update({k: v for k, v in row.items() if k not in ("step", "epoch", "candidates")})
        ratios = [e["changed_in_candidates"]/e["candidates"] for e in confirmed if e["candidates"]]
        result.append(dict(start=start, end=end, searches=len(queries), empty=len(group)-len(confirmed),
                           confirmed=len(confirmed), changed_median=statistics.median(
                               [len(e["changed"]) for e in confirmed]) if confirmed else None,
                           candidate_bodies_median=statistics.median(
                               [e["candidates"] for e in confirmed]) if confirmed else None,
                           affected_fraction_median=statistics.median(ratios) if ratios else None,
                           **work))
    return result


def run(name, folder):
    e, n, staggered, steps, windows = CASES[name]
    if e is None:
        scene_file = ROOT/"Code/scenes/demo_pile.json"
        world = world_module.PhysicsWorld.from_scene(load_scene(scene_file))
        scene_sha = hashlib.sha256(scene_file.read_bytes()).hexdigest()
    else:
        world, _, _, _, scene_sha, _ = prepare(e, n, BASE_SEED, staggered, 0, steps)
    diagnostic = Diagnostic(world)
    world.profiler = diagnostic
    reference = world_module.earliest_toi_event
    step_hashes = []
    with patch.object(world_module, "earliest_toi_event",
                      lambda *a, **kw: diagnostic.predict(reference, *a, **kw)):
        for _ in range(steps):
            world.step()
            world.check_finite()
            step_hashes.append(state_hash(world))
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(scene_sha256=scene_sha, summary=summarize(diagnostic, windows), steps=steps,
                first_difference=diagnostic.first_difference, searches_sha256=diagnostic.trace.hexdigest(),
                states=step_hashes, events=diagnostic.events, queries=diagnostic.samples)
    (folder/"diagnostic.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    if diagnostic.first_difference:
        raise AssertionError(diagnostic.first_difference)
    print(name, data["summary"], flush=True)
    return data["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT/"Code/src/physics/toi.py", ROOT/"Code/src/physics/toi_shadow.py"]
    metadata = dict(environment=environment(), seed=BASE_SEED, command=sys.argv, results={},
                    sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sources})
    for name in args.cases:
        metadata["results"][name] = run(name, args.out/name)
        (args.out/"summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
