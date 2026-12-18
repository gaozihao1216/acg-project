"""从 P4 最终实验原始记录复核统计并生成汇报。"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_final import BASE_SEED, FLAGS, PANEL, ROOT, WINDOWS, ratio
from scripts.bench_formal import plt

COLOURS = {"V0": "#64748b", "F": "#167468", "B3": "#ab521d"}
PALETTE = ["#93c5fd", "#2563eb", "#d97706", "#7c3aed", "#059669", "#899b38", "#cbd5e1"]


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, meta, table, total, sleep_rows):
    originals = [c for c in meta["cases"] if c["original"]]
    if len(originals) != 29 or meta["rounds"] != 10:
        raise ValueError("report requires 29 original windows with 10 rounds")
    for path, sha in meta["sources"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:
            raise ValueError(f"changed source: {path}")
    sums = {"V0": 0., "F": 0.}
    expected_keys = set()
    expected_sleep = {r["case"]: r for r in sleep_rows}
    draws = np.random.default_rng(BASE_SEED).integers(10, size=(10000, 10))
    for case in meta["cases"]:
        name=case["name"]
        raw=[r for f in sorted((folder/name).glob("rounds_*.json")) for r in load(f)]
        diag=load(folder/name/"diagnosis.json")
        if [r["round"] for r in raw]!=list(range(1,11)):
            raise ValueError(f"{name}: incomplete rounds")
        base=diag["equivalent"]["V0"]
        if "F+B3" in case["modes"]:
            row = expected_sleep.pop(name)
            for key, value in diag["sleep"].items():
                if row[key] != ("" if value is None else str(value)):
                    raise ValueError(f"{name}: B3 table mismatch in {key}")
            s = diag["sleep"]
            passed = (s["position_mm"] <= 1 and s["angle_deg"] <= .1
                      and s["peak_delta_mm"] <= .1 and not s["false_sleep_steps"]
                      and (case["disturbance"] == "idle" or s["wake_delay"] == 0))
            if s["passed"] != passed:
                raise ValueError(f"{name}: B3 gate")
        if len(base["states"])!=case["steps"] or any(t!=base for t in diag["equivalent"].values()):
            raise ValueError(f"{name}: inconsistent step-wise diagnostics")
        for l,r in zip(raw[::2],raw[1::2]):
            if l["order"]!=r["order"][::-1] or l["core"]!=r["core"] or l["worker"]!=r["worker"]:
                raise ValueError(f"{name}: unbalanced block")
        samples={m:np.array([r["values"][m]["ms"] for r in raw]) for m in case["modes"]}
        for mode,x in samples.items():
            field="digest" if mode=="F+B3" else "state"
            digest=diag["sleep"]["digest"] if mode=="F+B3" else base["states"][-1]
            if any(r["values"][mode][field]!=digest for r in raw) or not np.isfinite(x).all() or min(x)<=0:
                raise ValueError(f"{name}/{mode}: invalid measurement")
            if mode in sums and case["original"]:
                sums[mode]+=case["steps"]*np.median(x)
            refs=["V0"]
            if mode.startswith(("F-","F+")):
                refs.append("F")
            if mode=="AC":
                refs.append("A")
            if mode=="F" and "AC" in samples:
                refs.append("AC")
            for ref in refs:
                k=(name,mode,ref)
                expected_keys.add(k)
                r=table[k]
                stats=ratio(samples[ref],x,BASE_SEED)
                stats["median_ms"]=np.median(x)
                if r["p95_ms"]:
                    stats["p95_ms"]=np.percentile(diag["step_ms"][mode],95)
                change = 100*(x/samples[ref]-1)
                low, high = np.percentile(np.median(change[draws], axis=1), [2.5, 97.5])
                stats.update(penalty_pct=np.median(change), penalty_low=low, penalty_high=high)
                if not all(math.isclose(float(r[field]),value) for field,value in stats.items()):
                    raise ValueError(f"summary {k}")
    if expected_sleep or expected_keys!=table.keys() or not math.isclose(sums["V0"]/sums["F"],total["weighted_ratio"]):
        raise ValueError("overall mismatch")


def setup():
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","axes.edgecolor":"#bdc9d5",
                         "grid.color":"#d7e0eb","figure.facecolor":"white"})


def save(fig, path, title):
    fig.suptitle(title,fontsize=17,fontweight="bold")
    fig.savefig(path,dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def figures(folder, meta, pair, modules, sleeps):
    setup()
    fig, axes=plt.subplots(2,4,figsize=(14.4,7.3),layout="constrained")
    for e,ax in zip(WINDOWS,axes.flat):
        group=sorted((c for c in meta["cases"] if c["original"] and c["scene"]==e),key=lambda c:c["size"])
        for mode in ("V0","F"):
            rows=[pair[c["name"],mode,"V0"] for c in group]
            ax.plot([c["size"] for c in group],[float(r["median_ms"]) for r in rows],marker="o",
                    color=COLOURS[mode],label=mode,lw=2)
        ax.set(xscale="log",yscale="log",title=e,xlabel="场景规模 N",ylabel="中位耗时 ms/步")
        ax.grid(alpha=.55,axis="y")
    axes.flat[7].axis("off")
    axes.flat[7].legend(*axes.flat[0].get_legend_handles_labels(),loc="center",frameon=False)
    save(fig,folder/"01_steps_by_size.png","原始 29 档 · 每步耗时随规模变化")

    fig, axes=plt.subplots(2,4,figsize=(15,6.6),layout="constrained")
    order=list(dict.fromkeys(r["module"] for r in modules))
    for (scene,size),ax in zip(PANEL.items(),axes.flat):
        for index,mode in enumerate(("V0","F")):
            group={r["module"]:float(r["ms_per_step"]) for r in modules
                   if r["case"]==f"{scene}-{size}" and r["mode"]==mode}
            left=0.
            for j,key in enumerate(order):
                val=group.get(key,0.)
                ax.barh(index,val,left=left,color=PALETTE[j],height=.54,label=key if index==0 else None)
                left+=val
        ax.set(title=f"{scene}-{size}",xlabel="模块独占耗时 ms/步")
        ax.set_yticks([0,1],["V0","F"])
        ax.invert_yaxis()
        ax.grid(alpha=.4,axis="x")
        ax.set_axisbelow(True)
    axes.flat[7].axis("off")
    axes.flat[7].legend(*axes.flat[0].get_legend_handles_labels(),loc="center",frameon=False)
    save(fig,folder/"02_module_ms.png","七类代表档 · 独立插桩的模块耗时")

    fig, axes=plt.subplots(2,4,figsize=(14.5,8.1),layout="constrained")
    for (scene,size),ax in zip(PANEL.items(),axes.flat):
        for y,flag in enumerate(FLAGS):
            r=pair[f"{scene}-{size}",f"F-{flag}","F"]
            m,lo,hi=(float(r[k]) for k in ("penalty_pct","penalty_low","penalty_high"))
            ax.errorbar(m,y,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt="o",capsize=3,
                        color=COLOURS["F"] if lo>0 else "#64748b",markersize=5)
        ax.axvline(0,color="#94a3b8",lw=1)
        ax.grid(alpha=.45,axis="x")
        ax.set(title=f"{scene}-{size}",xlabel="关闭一项后耗时变化 %")
        ax.set_yticks(range(len(FLAGS)), FLAGS)
        ax.invert_yaxis()
    axes.flat[7].axis("off")
    save(fig,folder/"03_remove_one.png","逐项移除 · 配对耗时变化中位数及 95% 区间")

    fig, (ax,small)=plt.subplots(1,2,figsize=(13.8,5.5),layout="constrained",
                                gridspec_kw={"width_ratios":[2,1]})
    short={"E7-10-impulse":"全程冲量","E7-10-support":"全程移除支撑","E7-50-quiet":"静置",
           "E7-50-local-wake":"局部唤醒","E7-50-toi-wake":"TOI 撞击"}
    offsets=[(8,-14),(8,5),(-36,7),(7,7),(7,-10)]
    for r in sleeps:
        name=r["case"]
        x=float(pair[name,"F+B3","F"]["ratio"])
        y=float(r["position_mm"])
        if name in short:
            ax.scatter(x,y,color=COLOURS["B3"] if r["passed"]=="True" else "#ba2d36",s=48,zorder=3)
            ax.annotate(short[name],(x,y),xytext=offsets[list(short).index(name)],
                        textcoords="offset points",fontsize=9)
        else:
            small.scatter(x,y,label=name,s=38)
    for sub,title in [(ax,"扩展睡眠工况"),(small,"原始窗口代表档")]:
        sub.set(xlabel="F / (F+B3) 配对加速比",ylabel="最大位置差 mm",title=title)
        sub.set_yscale("symlog", linthresh=.001)
        sub.axvline(1,linestyle=":",color="#94a3b8")
        sub.grid(alpha=.43)
    ax.axhline(1,linestyle="--",color="#ba2d36",alpha=.75)
    ax.text(.018, 1.1, "1 mm 验收上限", transform=ax.get_yaxis_transform(),
            fontsize=9, color="#9b2833")
    ax.set(xscale="log",ylim=(-.00005,1.8))
    small.set_ylim(-.00008,max(.001,max(float(r["position_mm"]) for r in sleeps)*1.2))
    small.legend(loc="best",ncol=2,frameon=False,fontsize=8)
    save(fig,folder/"04_sleep_tradeoff.png","B3 的额外收益与位置误差")

def interval(r):
    return f"{float(r['ratio']):.3f}× [{float(r['low']):.3f}, {float(r['high']):.3f}]"


def gate(r):
    if float(r["ratio"])>=1.05 and float(r["low"])>1:
        return "通过"
    if float(r["ratio"])<1/1.05:
        return "耗时增幅超过 5%"
    return "未达门槛"


def make_report(folder,target):
    meta,total=load(folder/"run.json"),load(folder/"overall.json")
    rows=read(folder/"paired.csv")
    sleeps,modules=read(folder/"sleep.csv"),read(folder/"modules.csv")
    pair={(r["case"],r["mode"],r["reference"]):r for r in rows}
    if len(pair)!=len(rows):
        raise ValueError("duplicate comparison")
    verify(folder,meta,pair,total,sleeps)
    originals=[c for c in meta["cases"] if c["original"]]
    figures(folder,meta,pair,modules,sleeps)

    def link(path,label=None):
        return f"[{label or path.name}]({Path(os.path.relpath(path,target.parent)).as_posix()})"

    def image(name,alt):
        return "!"+link(folder/name,alt)

    base_rows=[pair[c["name"],"F","V0"] for c in originals]
    passed=sum(gate(r)=="通过" for r in base_rows)
    regress=[r["case"] for r in base_rows if gate(r)=="耗时增幅超过 5%"]
    failed=[r["case"] for r in sleeps if r["passed"]!="True"]
    parts=[
        "# 刚体物理引擎性能优化最终汇报",
        "## 结论",
        f"最终等价组合 **F = A1–A3 + C1–C2 + D1–D2**。原始 **29 档**按窗口步数加权的"
        f"总体加速为 **{total['weighted_ratio']:.3f}×**，七个场景类别等权几何平均为 "
        f"**{total['equal_scene_geomean']:.3f}×**。有 **{passed}/29** 档达到 1.05× 且 95% 区间下界大于 1 的门槛。"
        "F 与各等价消融版本的逐步物理状态、接触缓存和 TOI 探测序列均通过对照。",
        ("耗时增幅超过 5% 的原始窗口包括 "+", ".join(regress)+"。") if regress else
        "本批次的原始窗口未出现配对中位耗时增幅超过 5% 的结果。",
        "## 组合选择与实验口径",
        """- A 减少求解器内层重复计算，C 优化 GJK 内核与同姿态查询，D 复用真实 AABB 并增量维护空间哈希。
- B1 提供接触岛统计，B2 在独立配对中整体未达到提速门槛。本轮在 E4 中段和 E5 错峰回加 B1、B2。E 的物体对缓存首轮零命中，正式推进仍使用全局预测。B3 为近似优化，单独与 F 比较。
- 种子固定为 20261216，原始 29 档均使用方案第 2.1 节的实际采样窗口。七个代表档完成累加和逐项移除。E4 中后期、错峰球链和长时睡眠补测单列，原始汇总采用原窗口权重。
- 所有窗口均配对十轮，每两轮顺序反转并轮换起始版本。同一对正反轮由同一进程在同一逻辑核执行。不同场景或独立配对块分配在逻辑核 4–11，均为同机同一效率等级的核心。频率和并发负载会影响绝对耗时。
- 计时从各版本的预热快照复制后开始。等价路径共享预热前缀，最后两个预热步按各版本设置执行。B3 从初态独立累计稳定时间。状态检查、TOI 记录、逐步 P95 与模块插桩均在独立遍采集。
- 每档报告每轮基准/候选之比的中位数，95% 区间用种子 20261216 做 10,000 次配对 bootstrap。总体比率取两版各档步数乘以单步耗时中位数的加权总和之比。七类等权值先对各类内规模取几何平均，再对七类取几何平均。""",
        "## 1. 原始 29 档配对结果",
        "| 场景 | 实际窗口 | V0 → F（ms/步） | 逐步 P95（ms） | 加速比 [95% CI] | 门槛 |\n"
        "|---|---:|---:|---:|---:|---|",
    ]
    for c,b in zip(originals,base_rows):
        a=pair[c["name"],"V0","V0"]
        parts[-1]+=f"\n| {c['name']} | [{b['start']},{b['end']}) | {float(a['median_ms']):.3f} → {float(b['median_ms']):.3f} | {float(a['p95_ms']):.3f} → {float(b['p95_ms']):.3f} | {interval(b)} | {gate(b)} |"
    parts.extend([
        f"按窗口步数折算，V0 的各档中位耗时合计 {total['baseline_seconds']:.2f} s，F 为 {total['candidate_seconds']:.2f} s。",
        "| 场景类别 | 按规模的几何平均加速比 |\n|---|---:|\n"+
        "\n".join(f"| {name} | {x:.3f}× |" for name,x in total["scene_geomean"].items()),
        f"E3-500 占 V0 加权总耗时的 {100*float(pair['E3-500','V0','V0']['median_ms'])*60/(1000*total['baseline_seconds']):.1f}%，本档加速比为 "
        f"{interval(pair['E3-500','F','V0'])}。其区间覆盖 1，大规模堆叠的收益在本批次仍不确定。",
        image("01_steps_by_size.png","V0 与 F 各场景整步耗时"),
        "## 2. 累加对照与逐项移除",
        "代表档在相同窗口中比较 V0 → A → AC → F。表中为每次合入的边际加速比。",
        "| 场景 | 加 A | 在 A 上加 C | 在 AC 上加 D |\n|---|---:|---:|---:|",
    ])
    for e,n in PANEL.items():
        name=f"{e}-{n}"
        parts[-1]+="\n| "+name+" | "+" | ".join(interval(pair[name,m,r]) for m,r in
                                                          [("A","V0"),("AC","A"),("F","AC")])+" |"
    parts.extend([
        image("02_module_ms.png","V0 与 F 的模块独占耗时"),
        "移除代价按每轮「移除后耗时 / F 耗时 − 1」计算，正值表示关闭后变慢。下表为配对变化的中位数。"
        "完整置信区间见图及配对表。",
        "| 代表档 | 移除 A1 | 移除 A2 | 移除 A3 | 移除 C1 | 移除 C2 | 移除 D1 | 移除 D2 |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    strongest=[]
    for e,n in PANEL.items():
        name=f"{e}-{n}"
        group=[pair[name,"F-"+flag,"F"] for flag in FLAGS]
        parts[-1]+="\n| "+name+" | "+" | ".join(f"{float(r['penalty_pct']):+.1f}%" for r in group)+" |"
        top=max(group,key=lambda r:float(r["penalty_pct"]))
        if float(top["penalty_low"])>0:
            strongest.append(f"{name} 关闭 {top['mode'][2:]} 后增加 {float(top['penalty_pct']):.1f}%"
                             f" [{float(top['penalty_low']):.1f}%, {float(top['penalty_high']):.1f}%]")
    if strongest:
        parts.append("各代表档代价最大的移除中，区间下界高于零的有 "+ "、".join(strongest)+"。")
    parts.extend([
        image("03_remove_one.png","逐项关闭后的耗时影响和置信区间"),
        "## 3. 补充窗口与 B1/B2 回加",
        "E4 补充计时沿用 B2 的 12 步短窗。",
        "| 场景 | 窗口 | F 相对 V0 | F+B1 相对 F | F+B2 相对 F | F+B1+B2 相对 F |\n"
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name in ("E5-50-staggered","E4-25-mid","E4-25-late"):
        r=pair[name,"F","V0"]
        parts[-1]+=f"\n| {name} | [{r['start']},{r['end']}) | {interval(r)} | "+" | ".join(
            interval(pair[name,m,"F"]) if (name,m,"F") in pair else "—"
            for m in ("F+B1","F+B2","F+B1+B2"))+" |"
    parts.extend([
        f"E5 错峰回加 B1 的配对比率为 {interval(pair['E5-50-staggered','F+B1','F'])}。"
        "这组结果记录了开启岛统计的额外工作。E4 两个补充窗口仅覆盖各自的 12 步。",
        "## 4. F 叠加 B3 的收益与误差",
        "误差在相同物理步末将 F+B3 与 F 对比。门槛为最大位置差 1 mm、姿态差 0.1°、峰值穿透增量 "
        "0.1 mm、误睡为零。扰动工况另要求首个子步唤醒。0 子步表示受扰当子步唤醒，— 表示无预定唤醒事件。",
        "| 场景 | F / (F+B3) [95% CI] | 最大位置差 mm | 最大角度差 ° | 峰值穿透增量 mm | 活跃比例 | 误睡步数 | 唤醒子步 | 验收 |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in sleeps:
        name=r["case"]
        k=pair[name,"F+B3","F"]
        parts[-1]+=f"\n| {name} | {interval(k)} | {float(r['position_mm']):.5f} | {float(r['angle_deg']):.5f} | {float(r['peak_delta_mm']):.5f} | {100*float(r['active_fraction']):.1f}% | {r['false_sleep_steps']} | {r['wake_delay'] or '—'} | {'通过' if r['passed']=='True' else '未通过'} |"
    whole=pair["E7-10-impulse","F+B3","F"]
    repeat_table = folder/"repeat_e4_25"/"paired.csv"
    if repeat_table.exists():
        repeat = next(r for r in read(repeat_table) if (r["mode"],r["reference"])==("F+B3","F"))
        meta_repeat = load(repeat_table.parent/"run.json")
        samples = [r for j in sorted((repeat_table.parent/"E4-25").glob("rounds_*.json")) for r in load(j)]
        if len(samples) != 10 or meta_repeat["inputs"]["E4-25"] != meta["inputs"]["E4-25"]:
            raise ValueError("E4-25 repeat inputs")
        expected = ratio([r["values"]["F"]["ms"] for r in samples],
                         [r["values"]["F+B3"]["ms"] for r in samples], BASE_SEED)
        if not all(math.isclose(float(repeat[k]),v) for k,v in expected.items()):
            raise ValueError("E4-25 repeat statistics")
        parts.append(
            f"E4-25 在 [0,60) 内无刚体入睡。主批次叠加 B3 的配对比率为 {interval(pair['E4-25','F+B3','F'])}，"
            f"触发超过 5% 的耗时增幅复测。同窗单独再跑十轮，比率为 {interval(repeat)}。"
            f"复测区间跨过 1，本批复测未确认退化。该窗口的 B3 仍需检查静置条件。 {link(repeat_table,'E4-25 复测')}"
        )
    parts.extend([
        f"E7-10 完整 4 秒冲量工况的额外加速为 **{interval(whole)}**。"+
        ("误差未通过的工况为 "+", ".join(failed)+"，归档保留这些结果。" if failed else "表内各工况均通过误差门槛。"),
        "全静置短窗省去大量重复工作，实际使用的收益取决于休眠时长和扰动频率。",
        image("04_sleep_tradeoff.png","叠加 B3 后的加速比和位置误差"),
        "## 5. 复核与复现",
        "归档包含场景 SHA-256、实际窗口和开关、计时顺序与逻辑核、十轮原始耗时、逐步状态及 TOI 探测摘要。"
        "B3 另保留末态穿透、线速度与角速度误差、未扰动岛误差和休眠计数。当前验收覆盖表内窗口和指定种子。",
        "- "+link(folder/"run.json","运行配置及场景指纹")+" · "+link(folder/"paired.csv","全部配对与移除代价")+" · "+link(folder/"overall.json","总体汇总"),
        "- "+link(folder/"sleep.csv","B3 原始误差汇总")+" · "+link(folder/"modules.csv","模块独占毫秒数")+" · "+link(folder,"原始试次目录"),
        "~~~powershell\n$env:OPENBLAS_NUM_THREADS = '1'\n"
        "python Code/scripts/bench_final.py --out results/performance/p4/final_recheck --rounds 10 --cores 4 5 6 7 8 9 10 11\n"
        "python Code/scripts/report_final.py --results results/performance/p4/final_recheck --out docs/experiments/06_final_report_recheck.md\n~~~",
        "逻辑核编号可按机器配置调整。省略核列表可顺序执行配对。各阶段方案和原始对照见 "+
        link(ROOT/"docs/experiments/05_optimization_plan.md","P4 实验方案及阶段记录")+"。",
    ])
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text("\n\n".join(parts).rstrip()+"\n",encoding="utf-8")
    print(f"Verified {len(rows)} comparisons, {len(sleeps)} B3 diagnostics. Wrote {target}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    make_report(args.results.resolve(),args.out.resolve())
