# E1–E7 性能测试接口与验收

2026-12-16 · 基线 `18fb95e` · 2.1 场景与 2.2 逐子步采集

## 复现方法

在仓库根目录执行。前两条分别检查场景能否启动和接口是否符合预期。后三条在不同目录生成采样文件。

```powershell
python Code/scripts/make_bench_scenes.py --validate
python Code/tests/test_profiler.py
python Code/scripts/bench_pipeline.py --experiments E2 E5 E7 --sizes 10 --out results/performance/check
python Code/scripts/bench_pipeline.py --experiments E5 --sizes 50 --out results/performance/sync
python Code/scripts/bench_pipeline.py --experiments E5 --sizes 50 --staggered --out results/performance/staggered
```

无参数运行会遍历全部 29 档，密集场景耗时较长。接口直接调用[场景生成器](../../Code/scripts/make_bench_scenes.py)，默认种子为 20261216。修改归档 JSON 不会改变生成器。原始 `demo_pile.json` 仍由 `test_demo_pile.py` 独立验收。

## 采样窗口

[运行脚本](../../Code/scripts/bench_pipeline.py)以物理步为单位，先推进预运行步数，再从相同的世界快照执行三遍采样。默认物理频率为 240 Hz。

| 场景 | 预运行 | 采样 | 目标负载 |
|---|---:|---:|---|
| E1 自由落体 | 5 | 60 | 无接触和速度约束求解 |
| E2 同时落地 | 130 | 30 | 出现新的地面接触，调用求解器 |
| E3 持续堆叠 | 60 | 60 | 存在持续接触与动态刚体间的接触 |
| E4 混合堆积 | 0 | 360 | TOI 新事件与动态刚体间的接触 |
| E5 高速球链 | 0 | 96 | TOI 新事件与动态刚体间的接触 |
| E6 混合几何 | 0 | 288 | TOI 新事件与动态刚体间的接触 |
| E7 独立接触岛 | 60 | 120 | 动态刚体间存在约束 |

`--warmup-steps` 和 `--steps` 可分别覆盖预运行和采样长度。超出场景末尾时截短采样，预运行耗尽场景或未出现目标负载时返回错误。每组完成后更新输出，若后续组失败，文件只包含已完成的组。比较结果时核对场景、种子、物体数、初始条件与实际采样窗口。

E2 相邻盒子留 0.5 mm 正间隙。E5 默认同步启动，每 20 个球一条链，`--staggered` 将后续各链首球沿反方向依次多移 12 mm，对应每条链约 1 ms 的名义延迟。E7 每组由静态托盘与一列 4 个动态球组成，末组按余数截断。数量不足以形成动态接触时可以构造场景，正式采样会拒绝缺少目标负载的窗口。E4 的规模只计动态刚体，另有 4 面静态墙。

## 如何读取输出

1. 用 `summary.csv` 的 `raw_ms_per_step` 比较无插桩性能。计时排除构建、预运行、深拷贝、校验和写文件。
2. 用 `pct_*` 分析七个模块的独占耗时。模块百分比来自专门的计时遍，保留包装器自身开销。计时遍和工作量遍相对无插桩运行的耗时比分别是 `instrumentation_overhead_ratio` 与 `workload_overhead_ratio`。
3. 用 `per_substep.csv` 查看变化过程。`step` 从场景起点按零编号，`global_substep` 从采样窗口起点按零编号，`sim_time_s` 是子步开始时刻。每条记录按物理步、子步及时间对齐两遍采集结果。
4. `measurements.json`（`pipeline/2`）保留参数、环境、末态摘要和逐子步明细。`summary.txt` 便于快速检查。三遍运行比对刚体位姿、线速度、角动量、时间、步数及接触缓存摘要，不一致即终止。

[StepProfiler](../../Code/src/physics/profiler.py) 的 `timing` 模式关闭事件快照及工作量回调，`workload` 只统计工作量和子步总耗时。默认 `full` 同时采集两者，供调试使用，详细统计开销会进入计时。每次只允许一个采集器挂载，只采集指定世界在挂载线程中的子步。

### 事件与接触对

- `toi_probes` 等于空探测、持续接触探测和新事件三者之和。一次 TOI 推进可能触发多个接触。
- `new_contact_pairs` 统计相邻全局扫描之间新增的接触对，包含地面。进入采样窗口前已有的接触不计入新增。分离后重新出现会再次计数。两次扫描之间出现又消失的接触无法由这个差分指标识别。
- 每个确认事件的 `redetected_bodies` 统计进入单对确认和随后全局窄相复核的刚体，包含未命中的刚体。`contacting_bodies` 只统计全局复核命中者，`resolved_bodies` 统计参与速度约束者。三个字段均在事件内去重，不计地面代理。汇总表中的 `event_*` 为逐事件累加。
- `state_changed_bodies` 包含时间推进引起的位姿变化。`velocity_changed_bodies` 比较线速度与世界角动量，适合检查冲量影响范围。

## 本次验收

| 检查项 | 结果 |
|---|---|
| 全量回归 | 34 个模块、327 项检查通过，含 19 个性能接口测试，本次新增 12 个 |
| 29 个默认场景 | 加载、初始穿透校验、两步试跑均通过，重新生成的 JSON 与磁盘逐字节一致 |
| E1–E7 三遍采样 | E4 使用 25 个动态体，其余各 10 个刚体。各场景达到目标负载，七列占比之和为 100% |
| E4 首次触地 | 检测 25 个动态刚体，实际接触、求解和速度变化各 1 个 |
| E5 50 球 | 同步和错峰均新增 47 个接触对，TOI 新事件分别为 19 和 47 |
| E7 10 刚体 | 两条独立的四球接触链。扰动第一组后，第二组连续推进 5 步的末态与无扰动对照一致 |
| 历史基准 | 13 份冻结输入均可重放，快照文件保持原样 |
| 原始堆积场景 | 576 步、17,321 次探测、13,795 次确认事件，子步末峰值穿透 2.299 mm，终态最大穿透 0.098 mm，与 P2 一致 |

本次检查用于验证采样与计数。完整 29 档的重复计时、分位数与优化对照见下节。

## 2.3 正式统计与图表

正式实验入口为 [bench_formal.py](../../Code/scripts/bench_formal.py)，依赖 `numpy` 与 `matplotlib`：

```powershell
python Code/scripts/bench_formal.py --trials 5 --profile `
  --windows '{"E4":{"warmup_steps":0,"steps":60}}' `
  --out results/performance/formal
```

控制变量：每个试次都重新构造同一场景（固定种子 20261216），独立预热，物理步长、
子步数、迭代次数、TOI、暖启动和碰撞容差均取自场景 JSON，不在实验脚本里覆盖。
`config_fingerprint` 记录实际生效的 `simulation` 段，试次间必须一致。
环境（Python、解释器、平台、CPU、Git HEAD）写入 `formal_measurements.json`。

统计与分遍：

- 纯运行计时：无插桩，重复 `--trials` 次（默认 5，脚本拒绝少于 5）；
  记录中位数、P95、最小/最大、极差与原始样本。
- 模块计时：只取单独 timing 遍的七个独占耗时，workload 遍只提供计数；两者按子步对齐。
- `cProfile`：只在 `--profile` 时另起一遍，写 `profiles/*.prof` 与函数摘要，不参与墙钟统计。
- 诊断遍：另算峰值穿透与终态速度，作为物理误差指标，不参与计时。
- 加速比：默认以 `broadphase=brute` 为基线，只改宽阶段、物理配置逐字相同；
  基线末态与优化路径比对后才计入。默认 `N ≤ 50` 才跑基线，更大档位记为 skipped。
  `ratio = brute 中位数 / spatial_hash 中位数`，大于 1 表示哈希更快。

`--windows` 可按实验覆盖默认窗口。E4 的 TOI 密集堆积代价极高，正式运行把它从
360 步缩短为 60 步；该窗口仍需通过 `validate_load` 的 TOI 新事件与动态接触检查，
缩短后的实际步数写在 `steps` 列中，所有 E4 档位保持一致。

产物：

| 文件 | 内容 |
|---|---|
| `formal_summary.csv` / `.txt` | 每档的中位数、P95、极差、峰值穿透、TOI 频率、加速比、模块占比 |
| `formal_measurements.json` | 控制变量、环境、逐试次样本、模块汇总、诊断与 cProfile 摘要 |
| `per_substep.csv`（来自 `bench_pipeline`） | 逐子步模块耗时与工作量明细 |
| `01_steps_vs_N.png` | 刚体数量 vs 步耗时（点=中位数，棒=波动范围，虚线=P95） |
| `02_module_stacked.png` | 各场景七个模块耗时占比堆叠 |
| `03_toi_vs_cost.png` | 每步 TOI 新事件数 vs 步耗时 |
| `04_error_vs_efficiency.png` | 峰值穿透 vs 步耗时 |
