"""P4 §5 的同窗配对、组合消融与 B3 独立验收。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import ctypes
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"Code"))
from scripts.bench_formal import prepare, state_hash, environment
from scripts.bench_incremental import Events
from scripts.bench_sleep import FULL, IMPULSE, angle, digest, disturb, sleeping
from scripts.bench_event_islands import ratio
from scripts.make_bench_scenes import BASE_SEED, DEFAULT_SIZES
from src.physics.profiler import StepProfiler

FLAGS = ("A1", "A2", "A3", "C1", "C2", "D1", "D2")
CONFIGS = {"V0": (), "F": FLAGS, "F+B3": FLAGS, "A": FLAGS[:3], "AC": FLAGS[:5],
           "F+B1": (*FLAGS, "B1"), "F+B2": (*FLAGS, "B2-local"),
           "F+B1+B2": (*FLAGS, "B1", "B2-local")}
CONFIGS.update({f"F-{flag}": tuple(x for x in FLAGS if x != flag) for flag in FLAGS})
WINDOWS = {"E1": (5, 60), "E2": (130, 30), "E3": (60, 60), "E4": (0, 60),
           "E5": (0, 96), "E6": (0, 288), "E7": (60, 120)}
PANEL = {"E1": 1000, "E2": 50, "E3": 50, "E4": 25, "E5": 100, "E6": 10, "E7": 50}


@dataclass(frozen=True)
class Case:
    name: str
    scene: str
    size: int
    start: int
    steps: int
    modes: tuple
    original: bool = False
    staggered: bool = False
    disturbance: str = "idle"
    event_step: int = 480

    @property
    def end(self):
        return self.start+self.steps


def cases():
    result = []
    for scene, sizes in DEFAULT_SIZES.items():
        for size in sizes:
            modes = ("V0", "F")
            if PANEL[scene] == size:
                modes += ("A", "AC", *(f"F-{x}" for x in FLAGS), "F+B3")
            result.append(Case(f"{scene}-{size}", scene, size, *WINDOWS[scene], modes, True))
    addback = ("V0", "F", "F+B1", "F+B2", "F+B1+B2")
    result += [Case("E5-50-staggered", "E5", 50, 0, 96, addback, staggered=True),
               Case("E4-25-mid", "E4", 25, 120, 12, addback),
               Case("E4-25-late", "E4", 25, 300, 12, ("V0", "F"))]
    sleep = ("V0", "F", "F+B3")
    result += [Case("E7-10-impulse", "E7", 10, 0, 960, sleep, disturbance="impulse"),
               Case("E7-10-support", "E7", 10, 0, 960, sleep, disturbance="support"),
               Case("E7-50-quiet", "E7", 50, 460, 20, sleep),
               Case("E7-50-local-wake", "E7", 50, 480, 20, sleep, disturbance="impulse"),
               Case("E7-50-toi-wake", "E7", 50, 480, 12, sleep, disturbance="impact")]
    return result


def configure(world, mode):
    opts = CONFIGS[mode]
    for flag in FLAGS[:3]:
        setattr(world.solver, f"opt_{flag.lower()}", flag in opts)
    world.configure_gjk(c1="C1" in opts, c2="C2" in opts)
    world.configure_broadphase(d1="D1" in opts, d2="D2" in opts)
    world.islands_enabled = "B1" in opts
    world.configure_event_islands("local" if "B2-local" in opts else "off")
    world.configure_sleep(FULL if mode == "F+B3" else None)


def json_write(path, obj):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def advance(world, case):
    if world.step_count == case.event_step and case.disturbance != "idle":
        disturb(world, case.disturbance)
    world.step()


def prepare_case(task):
    case, scratch = task
    world, _, _, _, scene_hash, scene = prepare(case.scene, case.size, BASE_SEED, case.staggered, 0, 1)
    # 等价路径共享前缀，最后两个预热步在各自设置下推进。B3 需要完整静置历史。
    shared = copy.deepcopy(world)
    while shared.step_count < max(0, case.start-2):
        advance(shared, case)
    bases = {}
    for mode in case.modes:
        base = copy.deepcopy(world if mode == "F+B3" else shared)
        configure(base, mode)
        while base.step_count < case.start:
            advance(base, case)
        if mode not in ("V0", "F+B3") and state_hash(base) != state_hash(bases["V0"]):
            raise ValueError(f"{case.name} {mode}: warmup mismatch")
        bases[mode] = base
    with (scratch/f"{case.name}.pickle").open("wb") as f:
        pickle.dump(bases, f)
    scene_input = dict(scene_sha256=scene_hash, physics_dt=world.simulation.physics_dt,
                       bodies=len(world.bodies), simulation=scene["simulation"],
                       disturbance=case.disturbance, event_step=case.event_step)
    print("prepared", case.name, flush=True)
    return case.name, scene_input


def bases_for(case, scratch):
    with (scratch/f"{case.name}.pickle").open("rb") as f:
        return pickle.load(f)


def timing(task):
    case, scratch, output, indices = task
    bases = bases_for(case, scratch)
    records = []
    for i in indices:
        start = (i//2) % len(case.modes)
        order = case.modes[start:]+case.modes[:start]
        if i % 2:
            order = order[::-1]
        results = {}
        for mode in order:
            world = copy.deepcopy(bases[mode])
            begin = time.perf_counter_ns()
            for _ in range(case.steps):
                advance(world, case)
            elapsed = (time.perf_counter_ns()-begin)/1e6
            world.check_finite()
            results[mode] = dict(ms=elapsed/case.steps, state=state_hash(world),
                                 digest=digest(world) if mode == "F+B3" else None)
        if any(r["state"] != results["V0"]["state"] for m,r in results.items() if m != "F+B3"):
            raise ValueError(f"{case.name} round {i+1}: timed result differs")
        records.append(dict(round=i+1, order=order, values=results,
                            worker=multiprocessing.current_process().name,
                            core=WORKER_CORE))
    path = output/case.name/f"rounds_{indices[0]+1:02}.json"
    json_write(path, records)
    print("timed", case.name, [r["round"] for r in records], flush=True)


def sleep_errors(case, bases):
    ref = copy.deepcopy(bases["F"])
    candidate = copy.deepcopy(bases["F+B3"])
    max_position = max_angle = max_velocity = max_omega = max_unaffected = 0.
    false_sleep = sleeping_steps = 0
    peak_ref = peak_candidate = final_ref = final_candidate = 0.
    wake_delay = None
    awake = 0.
    dynamic = [i for i,b in enumerate(ref.bodies) if not b.is_static]
    for step in range(case.start,case.end):
        if step == case.event_step and case.disturbance != "idle" and sleeping(candidate):
            probe = copy.deepcopy(candidate)
            disturb(probe, case.disturbance)
            targets = {1,2,3,4}.intersection(probe.sleep.sleepers)
            for substep in range(probe.simulation.substeps):
                probe.substep(probe.simulation.physics_dt/probe.simulation.substeps)
                if targets and not targets.intersection(probe.sleep.sleepers):
                    wake_delay = substep
                    break
            else:
                wake_delay = -1
        advance(ref, case)
        advance(candidate, case)
        ref.check_finite()
        candidate.check_finite()
        final_ref = ref.max_penetration()*1000.
        final_candidate = candidate.max_penetration()*1000.
        peak_ref, peak_candidate = max(peak_ref,final_ref), max(peak_candidate,final_candidate)
        asleep = candidate.sleep.sleepers
        sleeping_steps += bool(asleep)
        awake += 1-len(asleep)/len(dynamic)
        false_step = False
        for i in dynamic:
            a,b = ref.bodies[i],candidate.bodies[i]
            dist = math.dist(a.position,b.position)*1000.
            max_position = max(max_position,dist)
            max_angle = max(max_angle,angle(a.orientation,b.orientation))
            max_velocity = max(max_velocity,math.dist(a.linear_velocity,b.linear_velocity))
            max_omega = max(max_omega,math.dist(a.angular_velocity,b.angular_velocity))
            if case.disturbance != "idle" and i>=6:
                max_unaffected = max(max_unaffected,dist)
            if i in asleep and (a.speed()>FULL.linear or math.hypot(*a.angular_velocity)>FULL.angular):
                false_step = True
        false_sleep += false_step
    delta = peak_candidate-peak_ref
    passed = (max_position<=1 and max_angle<=.1 and delta<=.1 and false_sleep==0
              and (case.disturbance=="idle" or wake_delay==0))
    return dict(case=case.name, position_mm=max_position, angle_deg=max_angle,
                velocity_m_s=max_velocity, omega_rad_s=max_omega, unaffected_mm=max_unaffected,
                peak_ref_mm=peak_ref, peak_sleep_mm=peak_candidate, peak_delta_mm=delta,
                final_ref_mm=final_ref, final_sleep_mm=final_candidate, false_sleep_steps=false_sleep,
                sleeping_steps=sleeping_steps, active_fraction=awake/case.steps, wake_delay=wake_delay,
                sleeps=candidate.sleep.sleep_count-bases["F+B3"].sleep.sleep_count,
                wakes=candidate.sleep.wake_count-bases["F+B3"].sleep.wake_count,
                passed=passed, digest=digest(candidate))


def diagnose(task):
    case, scratch, output = task
    bases = bases_for(case, scratch)
    modes = {}
    for mode in case.modes:
        if mode == "F+B3":
            continue
        w = copy.deepcopy(bases[mode])
        w.profiler = events = Events(w)
        hashes = []
        for _ in range(case.steps):
            advance(w, case)
            hashes.append(state_hash(w))
        traj = hashlib.sha256(json.dumps(events.trace).encode()).hexdigest()
        row = dict(states=hashes, events_sha256=traj, events=len(events.trace))
        if mode != "V0" and row != modes["V0"]:
            first = next((case.start+i for i,(a,b) in enumerate(zip(hashes,modes["V0"]["states"])) if a!=b),None)
            json_write(output/case.name/"divergence.json",dict(mode=mode, first_step=first,
                                                               reference=modes["V0"], candidate=row))
            raise ValueError(f"{case.name} {mode} diagnostic mismatch")
        modes[mode] = row
    sleep = sleep_errors(case, bases) if "F+B3" in case.modes else None
    # 与锁步和插桩分开记录逐步耗时，结束时仍核对对应版本末态。
    step_ms = {}
    for mode in ("V0", "F", "F+B3"):
        if mode not in bases:
            continue
        w = copy.deepcopy(bases[mode])
        times = []
        for _ in range(case.steps):
            begin = time.perf_counter_ns()
            advance(w, case)
            times.append((time.perf_counter_ns()-begin)/1e6)
        expected = sleep["digest"] if mode=="F+B3" else modes[mode]["states"][-1]
        got = digest(w) if mode=="F+B3" else state_hash(w)
        if expected!=got:
            raise ValueError(f"{case.name} {mode} P95 mismatch")
        step_ms[mode] = times
    breakdown = {}
    if case.original and PANEL[case.scene]==case.size:
        for mode in ("V0", "F"):
            w = copy.deepcopy(bases[mode])
            with StepProfiler(w, "timing") as profiler:
                for _ in range(case.steps):
                    advance(w, case)
            if state_hash(w) != modes[mode]["states"][-1]:
                raise ValueError(f"{case.name} {mode} profiling mismatch")
            breakdown[mode] = profiler.summary()["seconds_by_module_ms"]
    json_write(output/case.name/"diagnosis.json",dict(equivalent=modes, sleep=sleep,
                                                      step_ms=step_ms, breakdown_ms=breakdown))
    print("diagnosed", case.name, flush=True)


WORKER_CORE = None


def pin_worker(assignment):
    global WORKER_CORE
    WORKER_CORE = assignment.get()
    if WORKER_CORE is None:
        return
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if not kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()),
                                             ctypes.c_size_t(1 << WORKER_CORE)):
            raise OSError("SetProcessAffinityMask failed")
    else:
        os.sched_setaffinity(0,{WORKER_CORE})


def run_jobs(pool, worker, tasks):
    jobs = [pool.submit(worker, task) for task in tasks]
    return [task.result() for task in as_completed(jobs)]


def write_csv(path, rows):
    if rows:
        with path.open("w",encoding="utf-8",newline="") as f:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def stats(output, suite, rounds):
    rows, sleeps, modules = [], [], []
    records = {}
    for case in suite:
        directory=output/case.name
        raw=[r for p in sorted(directory.glob("rounds_*.json"))
             for r in json.loads(p.read_text(encoding="utf-8"))]
        if [r["round"] for r in raw] != list(range(1,rounds+1)):
            raise ValueError(f"{case.name}: missing rounds")
        for a,b in zip(raw[::2],raw[1::2]):
            if a["order"]!=b["order"][::-1] or a["core"]!=b["core"] or a["worker"]!=b["worker"]:
                raise ValueError(f"{case.name}: pair order/core")
        diag=json.loads((directory/"diagnosis.json").read_text(encoding="utf-8"))
        if diag["sleep"]:
            sleeps.append(diag["sleep"])
        values = {m:np.array([r["values"][m]["ms"] for r in raw]) for m in case.modes}
        records[case.name]=values
        for mode,x in values.items():
            approx=mode=="F+B3"
            expected=diag["sleep"]["digest"] if approx else diag["equivalent"][mode]["states"][-1]
            field="digest" if approx else "state"
            if any(r["values"][mode][field]!=expected for r in raw):
                raise ValueError(f"{case.name} {mode}: inconsistent end")
            refs = ["V0"]
            if mode=="AC":
                refs.append("A")
            if mode=="F" and "AC" in values:
                refs.append("AC")
            if mode.startswith("F-") or mode.startswith("F+"):
                refs.append("F")
            for ref in refs:
                y=values[ref]
                result=ratio(y,x,BASE_SEED)
                penalty=100*(x/y-1)
                draws=np.random.default_rng(BASE_SEED).integers(rounds,size=(10000,rounds))
                pl,ph=np.percentile(np.median(penalty[draws],axis=1),[2.5,97.5])
                steps=diag["step_ms"].get(mode)
                rows.append(dict(case=case.name,scene=case.scene,size=case.size,original=case.original,
                                 start=case.start,end=case.end,mode=mode,reference=ref,
                                 median_ms=np.median(x),reference_ms=np.median(y),
                                 p95_ms=np.percentile(steps,95) if steps else None,
                                 min_ms=np.min(x),max_ms=np.max(x),**result,
                                 penalty_pct=np.median(penalty),penalty_low=pl,penalty_high=ph))
        for mode, sums in diag["breakdown_ms"].items():
            modules.extend(dict(case=case.name,mode=mode,module=k,ms_per_step=v/case.steps)
                           for k,v in sums.items())
    write_csv(output/"paired.csv",rows)
    write_csv(output/"sleep.csv",sleeps)
    write_csv(output/"modules.csv",modules)
    original=[c for c in suite if c.original]
    if original:
        baseline=sum(c.steps*np.median(records[c.name]["V0"]) for c in original)
        candidate=sum(c.steps*np.median(records[c.name]["F"]) for c in original)
        by_scene={}
        for e in WINDOWS:
            r=[np.median(records[c.name]["V0"]/records[c.name]["F"]) for c in original if c.scene==e]
            if r:
                by_scene[e]=math.exp(sum(map(math.log,r))/len(r))
        json_write(output/"overall.json",dict(cases=len(original),weighted_ratio=baseline/candidate,
                                               baseline_seconds=baseline/1000,
                                               candidate_seconds=candidate/1000,scene_geomean=by_scene,
                                               equal_scene_geomean=math.exp(sum(map(math.log,by_scene.values()))/len(by_scene))))


def weights():
    with (ROOT/"results/performance/formal/formal_summary.csv").open(encoding="utf-8-sig") as f:
        return {(r["experiment"],int(r["size"])):float(r["median_ms"]) for r in csv.DictReader(f)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=10)
    parser.add_argument("--cores",type=int,nargs="+")
    parser.add_argument("--cases",nargs="+")
    args=parser.parse_args()
    if args.rounds<2 or args.rounds%2:
        parser.error("even number of rounds >= 2 required")
    suite=[c for c in cases() if not args.cases or c.name in args.cases]
    if not suite or args.cases and set(args.cases)!={c.name for c in suite}:
        parser.error("unknown cases")
    output=args.out.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/"run.json").exists():
        parser.error("use a fresh output directory")
    for c in suite:
        (output/c.name).mkdir()
    cores=args.cores or [None]
    if len(cores)!=len(set(cores)) or any(i is not None and i<0 for i in cores):
        parser.error("provide unique nonnegative cores")
    source_files=[Path(__file__),*sorted((ROOT/"Code/src/physics").glob("*.py"))]
    metadata=dict(configs=CONFIGS,cases=[asdict(c) for c in suite],environment=environment(),
                  seed=BASE_SEED,rounds=args.rounds,cores=cores,argv=sys.argv,
                  sleep_settings=asdict(FULL),impulse=IMPULSE,
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in source_files})
    json_write(output/"run.json",metadata)
    original_ms=weights()
    costs=lambda c: original_ms.get((c.scene,c.size),20)*c.steps
    # 只在同一 worker 内跑成对正反顺序。多个 worker 分核执行独立对照块。
    with tempfile.TemporaryDirectory(prefix="acg-final-") as temp:
        scratch=Path(temp)
        ctx=multiprocessing.get_context("spawn")
        assignment=ctx.Queue()
        for core in cores:
            assignment.put(core)
        with ProcessPoolExecutor(max_workers=len(cores),mp_context=ctx,
                                 initializer=pin_worker,initargs=(assignment,)) as pool:
            prep=sorted(suite,key=lambda c:costs(c)*(1+c.start/max(c.steps,1)),reverse=True)
            metadata["inputs"]=dict(run_jobs(pool,prepare_case,[(c,scratch) for c in prep]))
            json_write(output/"run.json",metadata)
            pairs=[]
            for c in suite:
                block=2 if costs(c)*len(c.modes)>18000 else args.rounds
                for i in range(0,args.rounds,block):
                    pairs.append((c,scratch,output,list(range(i,min(i+block,args.rounds)))))
            pairs.sort(key=lambda t:costs(t[0])*len(t[0].modes)*len(t[3]),reverse=True)
            run_jobs(pool,timing,pairs)
            order=sorted(suite,key=lambda c:costs(c)*(len(c.modes)+2),reverse=True)
            run_jobs(pool,diagnose,[(c,scratch,output) for c in order])
    stats(output,suite,args.rounds)


if __name__=="__main__":
    main()
