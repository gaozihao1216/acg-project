# 刚体仿真 P1 修复验收记录

2026-12-16 · 基线 `218123c` · Windows · Python 3.10.9 · Blender 3.6.1

## 审计范围与复测

| P1 条目 | 修复与实测 |
|---|---|
| 场景导出 | [SceneSpec.to_dict](../../Code/src/scene/scene_spec.py) 写回完整仿真参数和显式主惯量。空心盒经 JSON 往返，惯量与资产一致，单步位姿与往返前一致。另检查了仓库 17 个场景的仿真参数和惯量。 |
| 资产朝向 | [物体资产](../../Code/src/geom/asset.py)和[场景资产](../../Code/src/geom/scene_asset.py)的默认朝向统一为 WXYZ 的 `[1,0,0,0]`。保留旧文件中显式指定的旋转，支持 `orientation_euler_deg`。 |
| 静态速度 | [创建物理刚体时](../../Code/src/physics/body.py)忽略静态物体输入的初始线速度和角速度。原始场景参数保留。两种宽阶段均在 0.008 s 预测命中，移动球速度由 +100 变为 −100 m/s，静态球位置不变。 |
| 凸包演示 | [生成器](../../Code/scripts/make_hull_scene.py)改用 `orientation_euler_deg`，重新生成 [demo_hull.json](../../Code/scenes/demo_hull.json)。三个凸体的物理首帧均符合指定欧拉角与主轴旋转的组合。正确旋转后四面体与球原本重叠 14.487 mm，球心 X 从 −1.18 m 移到 −1.20 m。保留初始穿透校验，1.9 s 共 456 步、46 帧，终态最大穿透 0.237 mm。 |
| Blender 几何 | [网格构建器](../../Code/render/blender_builder.py)补齐圆锥、圆台、椭球、球冠。8 组尺寸及退化情形的网格均闭合，面方向一致，六个轴向极值与碰撞几何的偏差均小于 2 µm。另检查了带旋转的混合组合体。 |
| 渲染失败 | [run_sim.py](../../Code/scripts/run_sim.py)在脚本执行前设置 `--python-exit-code 1`。每次在独立目录渲染，确认全部预期文件及 PNG、MP4 文件头后再逐个替换。真实 Blender 生成两张 PNG 和一个 MP4，缺失位姿、请求越界帧均返回失败，未覆盖旧视频。文件头校验不包含完整解码。 |

## 既有资产与重放

旧版装配程序写入的 `[0,0,0,1]` 在 WXYZ 下表示绕 Z 轴旋转 180°。历史提交 `abb3be7` 在显式惯量分支又叠加同一旋转，旧位姿首帧为 `[-1,0,0,0]`，等价于单位旋转。基线 `218123c` 已移除第二次旋转，故旧场景与旧位姿首帧不一致。

加载器继续尊重显式四元数。更新前已核对旧场景内容、资产指纹和两份展开快照。随后按原装配配方更新 `results/w3/stack/output` 的场景、引擎快照、展开快照和位姿 JSON。三个物体资产、原始输入卡及历史视频均未改写。新旧 49 帧的最大位置差约 1.071 mm，最大姿态角差约 0.388°。历史视频仅供原有演示参考。

新生成的场景、展开快照与物理首帧一致。独立重放结果为 4/4，物体资产及装配场景、引擎快照、位姿序列均逐字节一致。

## 完整回归

32 个模块、297 项检查全部通过，无跳过。原有 287 项全部保留，新增 4 项场景链路检查、1 项 Blender 几何检查和 5 项渲染输出检查。默认 TOI 堆积场景完成 2.4 s、576 步、58 帧。子步末峰值穿透 2.299 mm，终态最大穿透 0.098 mm，终态最大线速度 0.0939 m/s，与 P0 验收一致。

在仓库根目录下运行以下命令。Blender 未被自动找到时，可设置 `BLENDER_EXE` 指向可执行文件。缺少 Blender 时两项后台测试会跳过。

```powershell
$env:PYTHONUTF8 = "1"
python Code/tests/run_all.py
python Code/scripts/reproduce.py --root results/w3
python Code/scripts/sync_docs.py --check
```

定向测试见[场景链路](../../Code/tests/test_scene_pipeline.py)、[Blender 网格](../../Code/tests/test_blender_compound.py)和[渲染输出](../../Code/tests/test_render_output.py)。本次未涉及 P2 的位姿重采样与势能诊断。
