# 场景 JSON 规范

> 对应实现：`Code/src/scene/scene_spec.py`、`Code/src/geom/geometry.py`
> 最后更新：2026-12-15

场景文件是纯 JSON，UTF-8 编码。**改这个文件就能换画面，不需要改代码**——
这是评分表里「自定义场景配置」那一项的落点，也是做参数对比实验的基础。

---

## 1. 完整骨架

```json
{
  "name": "场景名（仅用于日志）",

  "camera": {
    "position": [x, y, z],
    "target":   [x, y, z],
    "fov":      45.0
  },

  "lights": [
    { "name": "...", "type": "area|sun|point",
      "position": [x, y, z], "target": [x, y, z],
      "energy": 340.0, "size": 2.6, "color": [1, 1, 1] }
  ],

  "ground": {
    "enabled": true, "size": 40.0,
    "color": [0.62, 0.62, 0.64], "roughness": 0.55
  },

  "objects": [
    { "name": "...",
      "geometry":  { "type": "box", "size": [1, 1, 1] },
      "transform": { "position": [0, 0, 0.5] },
      "material":  { "base_color": [0.72, 0.055, 0.03],
                     "roughness": 0.4, "metallic": 0.0 },
      "mass": 100.0 }
  ],

  "render": {
    "resolution": [960, 540], "samples": 64, "engine": "CYCLES",
    "denoise": true, "world_color": [0.055, 0.058, 0.07],
    "world_strength": 0.3, "exposure": 0.0, "film_transparent": false
  }
}
```

除 `objects[].geometry` 外，**所有字段都有默认值**，可以只写关心的部分。

---

## 2. `camera`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `position` | `[3]` | `[4,4,6]` | 相机位置（米） |
| `target` | `[3]` | `[0,0,0.5]` | 注视点；相机 -Z 轴指向这里 |
| `fov` | `number` | `45` | **水平**视场角（度）。小=长焦压缩，大=广角畸变 |

> 视场角作用在长边。分辨率改成竖屏时，`fov` 会自动变成垂直视场角。

**常用取值**：`35–45` 接近人眼；`28–32` 长焦、适合特写；`50+` 广角、空间感强但有畸变。

---

## 3. `lights[]`

最多建议 3–4 盏（主光 / 补光 / 轮廓光）。

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `name` | string | `light_i` | 光源名，便于在 Blender 里辨认 |
| `type` | string | `area` | `area` / `sun` / `point` |
| `position` | `[3]` | `[3,3,5]` | 位置。`sun` 只用方向，位置无意义 |
| `target` | `[3]` | `[0,0,0]` | 照射目标，决定朝向 |
| `energy` | number | `500` | 见下方说明 |
| `size` | number | `2.0` | 见下方说明 |
| `color` | `[3]` | `[1,1,1]` | RGB，0–1 |

**`energy` / `size` 在不同 type 下语义不同**

| type | `energy` 单位 | `size` 含义 | 用途 |
|---|---|---|---|
| `area` | 瓦特 | 正方形发光面边长（米） | 产品级布光首选；`size` 越大阴影越软 |
| `sun` | 辐照度 W/m² | 角直径（度），限制在 0.01–30 | 模拟日光，方向平行 |
| `point` | 瓦特 | 光源半径（越大越软） | 装饰性小光源 |

**曝光经验值**（5 米距离、普通浅色地面）

- 主光 `area`：**250–450 W / size 2–3** 比较稳
- 补光：主光的 1/4 左右，颜色略偏冷
- 轮廓光：主光的 1/2 左右，从背后打
- 超过 900 W 基本一定过曝（地面被打成纯白、颜色被洗掉）

---

## 4. `ground`

地面只提供视觉参考与阴影承托，**当前不参与物理**。

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `enabled` | bool | `true` | 是否创建 |
| `size` | number | `40` | 平面边长（米） |
| `color` | `[3]` | `[0.78,0.78,0.80]` | 基础色 |
| `roughness` | number | `0.6` | 0=镜面，1=完全漫反射 |

> 地面不要用接近 1.0 的白：会吃掉所有层次。**0.5–0.7 之间**的浅灰更耐看。

---

## 5. `objects[]`

### 5.1 `geometry`（必填）

| `type` | 参数 | 说明 |
|---|---|---|
| `box` | `size: [sx, sy, sz]` | 三轴**全长**（不是半长） |
| `sphere` | `radius` | 半径 |
| `cylinder` | `radius`, `height` | 轴线沿局部 **Z**，底面在 -h/2（碰撞走 GJK/EPA） |
| `capsule` | `radius`, `height` | `height` 只算**中间圆柱段**，总高 = height + 2r（同上） |
| `cone` | `radius`, `height` | 实心圆锥，顶点朝 **+Z**（同上） |
| `frustum` | `bottom_radius`, `top_radius`, `height` | 实心圆台；任一端的半径可写 0（退化成圆锥） |
| `ellipsoid` | `radii: [a, b, c]` | 三个半轴 |
| `spherical_cap` | `radius`, `height` | 球冠；`height = radius` 即半球，`= 2*radius` 退化为整球 |
| `hull` | `points: [[x,y,z], ...]`，可选 `max_faces`（默认 64） | **任意凸多面体**：由点集求凸包 |
| `compound` | `overlap`（必填）+ `parts: [...]` | 若干部件的并集，见下文 |

尺寸单位是**米**，且**就是最终物理尺寸**。质量、惯量都直接用它算，
不读取 `transform.scale`。

> **质心在局部原点。** 圆锥、圆台、球冠的质心并不在底面中心，构造时形状会被整体
> 平移，让质心落在原点（凸包、组合体也这么做）。所以圆锥的顶点在 `z = +3h/4`、
> 底面在 `z = -h/4`；球冠的底面在 `z = -3r/8`（半球时）。
> 这不是约定俗成的小事：`RigidBody.inertia_local` 是关于局部原点的惯量，若质心
> 不在原点，物体会绕一个偏心的点旋转——不报错，表现为甩尾。

#### `hull` 的两条约定

```json
{"type": "hull", "points": [[0,0,0], [1,0,0], [0.4,1.1,0], [0.3,0.4,0.6]]}
```

1. **点的顺序无所谓**，内部点会被自动剔除，无需先转成面表或三角网格。
2. **`transform.position` 指的是质心**，不是原始点集的坐标原点。构造时会把顶点
   平移到质心、并旋转到惯量主轴系（姿态里自动并入这个旋转，用户不需要处理）。
   所以把一个 `hull` 放在 `[0,0,2]`，它悬在空中的位置由**质心**决定。

`max_faces` 是规模保护：广义 SAT 的棱-棱轴数是 `E²`，超过 64 面（约 96 条棱 =
9216 条轴）会在**加载阶段**报错。碰撞代理应当用粗网格，通常 8–32 面足够。凹体
有两条路：用 `compound` 把若干凸块拼起来，或者用凸包外近似（会填平凹槽）。

#### `compound` 的三条约定

```json
{"type": "compound",
 "overlap": "disjoint",
 "parts": [
   {"geometry": {"type": "box", "size": [0.6, 0.2, 0.2]},
    "position": [-0.3, 0.0, 0.0], "orientation": [1, 0, 0, 0]},
   {"geometry": {"type": "sphere", "radius": 0.15}, "position": [0.3, 0.0, 0.0]}
 ]}
```

1. **`overlap` 是必填字段**，只能取 `"disjoint"` 或 `"overlap"`，填错或漏填都会在
   加载阶段报错。它声明的是部件的重叠性，只有建模的人知道，程序不去猜：
   - `"disjoint"`：部件互不重叠。质量属性走解析求和（部件张量旋转 + 平行轴定理），
     精确、零开销。适合哑铃、T 形支架这类由离散件拼起来的物体。
   - `"overlap"`：部件可能有重叠（薄壳贴配重、球冠拼胶囊、圆柱插底座）。走并集采样：
     在包围盒内用 Halton 低差异序列撒点，落在任一部件内的点才算材料，体积/质心/惯量
     都由这些点估计。**体积因此是并集体积**，比各部件之和小；漏选这个模式会把重叠区
     算两遍，惯量偏大而不报错。
   - 采样只在**加载期**做一次，之后固定下来，与帧率无关；序列是确定性的，
     同一份 JSON 每次得到逐位相同的结果。默认 10 万点（体积误差约 0.3%），
     可用 `samples` 调大换精度。
2. **`position` 是相对组合体坐标原点的位姿**，与 `hull` 一样，构造时会按体积质心
   平移、并旋到惯量主轴系，用户不需要处理。
3. **部件不要嵌套 `compound`**：复合体在窄相里是"展开成部件对"的，部件再是复合体
   会让展开失去意义，碰撞时会抛 `TypeError`。


### 5.2 `transform`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `position` | `[3]` | `[0,0,0]` | 世界坐标位置（指几何中心） |
| `orientation` | `[4]` | `[1,0,0,0]` | 四元数 `[w,x,y,z]` |
| `orientation_euler_deg` | `[3]` | — | XYZ 欧拉角（**度**），写起来更直观，优先于 `orientation` |
| `scale` | `[3]` | `[1,1,1]` | **仅视觉**缩放，物理计算忽略 |

> 手写场景建议用 `orientation_euler_deg`。例如"绕 Y 轴转 90° 让胶囊躺下"：
> `"orientation_euler_deg": [0, 90, 0]`。

### 5.3 `material`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `name` | string | `mat_i` | 材质名 |
| `base_color` | `[3]` | `[0.8,0.8,0.8]` | **线性空间** RGB，0–1 |
| `roughness` | number | `0.5` | 0=镜面，1=哑光 |
| `metallic` | number | `0` | 0=电介质，1=金属 |
| `transmission` | number | `0` | >0 表现为玻璃 |
| `emissive` | number | `0` | 自发光强度 |

**`base_color` 是线性空间，不是屏幕 sRGB**
直接把取色器里的 0–255 除以 255 会明显偏亮、偏灰。
想要饱和的红，写 `[0.72, 0.055, 0.03]` 而不是 `[0.8, 0.3, 0.3]`。

**三组典型搭配**

| 效果 | 参数 |
|---|---|
| 哑光塑料 | `metallic=0`, `roughness=0.5–0.7` |
| 抛光金属 | `metallic=1`, `roughness=0.05–0.2` |
| 拉丝/磨砂金属 | `metallic=1`, `roughness=0.4–0.6` |
| 玻璃 | `transmission=1`, `roughness=0.05` |

### 5.4 `mass` 与 `inertia`

可选。不给时按 `体积 × 1000 kg/m³` 估算（约等于水的密度），保证 W2 直接可用。
可选的 `inertia` 是三个正数，表示物体主轴系中的主惯量（kg·m²）。提供该字段时，
几何和姿态应已对齐主轴，物理引擎不会再次叠加几何主轴旋转。空心壳等物体应保留
真实主惯量。省略时，物理引擎按碰撞几何和质量计算。

`SceneSpec.to_dict()` 会写回完整的 `simulation` 和显式提供的 `inertia`。
自动计算惯量的物体继续省略该字段。

---

## 6. `render`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `resolution` | `[2]` | `[960,540]` | 输出分辨率 |
| `samples` | int | `64` | Cycles 路径采样数（EEVEE 下是 TAA 采样） |
| `engine` | string | `CYCLES` | `CYCLES` / `BLENDER_EEVEE` |
| `denoise` | bool | `true` | Cycles 用 OIDN 降噪 |
| `world_color` | `[3]` | `[0.05,0.05,0.06]` | 环境光颜色（示例场景显式写成 `[0.055,0.058,0.07]`） |
| `world_strength` | number | `0.35` | 环境光强度（"底光"；示例场景显式写成 `0.3`） |
| `exposure` | number | `0` | 曝光补偿（EV） |
| `film_transparent` | bool | `false` | 透明背景 |

**采样与噪声的关系**：噪声大致与 `1/sqrt(samples)` 成正比。
64 → 256 只把噪声减半，代价是 4 倍时间。**靠降噪比堆采样划算得多**。

---

## 7. 物理仿真段（`simulation` / `physics`）

静态渲染可以完全忽略这一段。要跑物理，必须在顶层加 `"simulation": {"enabled": true, ...}`。

### 7.1 `simulation` 字段

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `enabled` | bool | `false` | 关闭时 `run_sim.py` 会直接报错 |
| `physics_dt` | number | `1/240` | 每个物理步的时长（秒） |
| `substeps` | int | `3` | 每步内部再切分的子步数（缺省由 `docs/design/04_solver.md` 的实测确定） |
| `iterations` | int | `8` | 顺序冲量迭代次数。6–8 之后饱和，余量转给子步 |
| `warm_start` | bool | `true` | 跨帧复用上一子步的法向累积冲量。低迭代时显著减小下沉；对照实验见 `docs/experiments/03_warm_start.md` |
| `baumgarte` | number | `0.25` | 位置修正强度 0–1 |
| `slop` | number | `0.002` | 允许的穿透容差（米） |
| `restitution_threshold` | number | `1.0` | 低于此接近速度忽略恢复系数（m/s） |
| `gravity` | `[3]` | `[0,0,-9.81]` | 重力加速度 |
| `ground_z` | number | `0` | 物理地面高度（与视觉地面无关） |
| `ground_friction` | number | `0.55` | 地面摩擦系数 |
| `ground_restitution` | number | `0.12` | 地面恢复系数 |
| `linear_damping` | number | `0.05` | 线速度指数衰减率（1/s） |
| `angular_damping` | number | `1.0` | 角速度指数衰减率（1/s），模拟滚动阻力 |
| `allow_initial_overlap` | bool | `false` | 允许初始互相嵌入（默认**拒绝**，见 7.3） |
| `overlap_tolerance` | number | `0.001` | 初始穿透的容许上限（米） |
| `use_toi_splitting` | bool | `true` | 按预测接触时刻切分子步（见 7.4） |
| `max_events_per_substep` | int | `8` | 每子步新事件的基础预算。密集堆积时按初始接触对数调整，探测另有上限 |
| `broadphase` | string | `"spatial_hash"` | `"spatial_hash"` 或 `"brute"`（后者仅供加速比对照） |
| `broadphase_cell_size` | number | `0` | 空间哈希格子边长（米）；`0` 表示按物体尺寸自动估算 |
| `render_fps` | int | `24` | 位姿导出帧率 |
| `duration` | number | `3.5` | 仿真总时长（秒） |

#### 位姿时间与插值

`PhysicsWorld.run()` 以本次调用开始时的状态为第 0 帧。第 k 帧的时间为
`k / render_fps` 秒。命令行的 `--fps` 和 `--duration` 可以分别覆盖帧率与时长。
固定帧率下共输出 `floor(duration × fps) + 1` 帧。终点恰好在帧时刻时保留该帧，
否则在最后一个不超过总时长的帧时刻停止采样。物理世界继续积分到指定时长，
末尾不足一个物理步的区间按剩余时长积分，计入 `step_count`。

例如 10 秒仿真按 25 FPS 导出时，含首尾共 251 帧。Blender 编码的末帧
从第 10.00 秒开始显示，持续 0.04 秒，因此视频总时长为 10.04 秒。

位姿 JSON 中的 `steps_per_frame` 是物理频率与导出帧率之比，可为小数。
例如 240 Hz 导出 25 FPS 时该值为 9.6。读取时使用 `frames[].time`，
不要把步数比取整后累加。帧时刻与物理步端点重合时直接导出原始位姿；
其余时刻在相邻端点之间对位置做线性插值，对姿态做最短弧四元数球面插值。
插值仅用于导出。若单个物理步内出现多次碰撞或旋转超过半周，仅靠端点无法还原
完整运动轨迹，需要减小 `physics_dt` 才能提高这类运动的时间分辨率。

#### 重力势能诊断

对于均匀重力 `g`，`world.total_potential_energy()` 计算所有动态刚体的
`-m × dot(g, position - reference_position)` 之和，单位为焦耳。
默认参考点取世界 Z 轴与地面的交点，无地面时取原点。水平重力下，
同一高度的物体也可能有不同势能。`world.total_energy()` 在此基础上加上动能。
两个方法均接受 `reference_position=(x, y, z)`，比较能量变化时应保持参考点一致。

### 7.2 `objects[].physics` 字段

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `static` | bool | `false` | 物理刚体创建时忽略输入的初始线速度和角速度，两者均为零。原场景参数保留 |
| `linear_velocity` | `[3]` | `[0,0,0]` | 初始线速度（m/s） |
| `angular_velocity` | `[3]` | `[0,0,0]` | 初始角速度（rad/s，世界坐标） |
| `restitution` | number | `0.25` | 恢复系数 0–1（接触时取两侧较大值） |
| `friction` | number | `0.5` | 摩擦系数（接触时取两侧几何平均） |

质量不写时按"体积 × 1000 kg/m³"反推。

### 7.3 初始互相嵌入会被拒绝

仿真开始前就互相嵌入的物体，会在第一个子步**同时**产生接触，求解器只能给出
"整体同时变形"的解——那是软材料的物理。对硬物，正确行为是接触按时间先后逐个传递。

实测（`tests/test_multicontact.py` 第 8 项）：三球对撞，仅把初始间距从"恰好相切"
改成一微米重叠，结果就从 `[0,0,3]`（只飞一个球，正确）跳到 `[-1,2,2]`。
**一微米的差别，结果完全不同。**

所以 `PhysicsWorld.from_scene()` 会主动检查，发现超过 `overlap_tolerance`
的穿透就抛异常，并列出所有违规的物体对。摆位置时记得留缝。

要临时放行（例如从存档恢复一个已经贴合的堆叠），显式写 `"allow_initial_overlap": true`。

### 7.4 TOI 分段求解

窄相只看得到"此刻已穿透"的物体。如果一个子步内先后发生多次碰撞（A 撞 B、
B 再撞 C），一次性检测会把它们当成"同时接触"。开启 `use_toi_splitting` 后，
求解器会在推进位置之前解析地算出**下一次接触的时刻**，把子步切开，每段只解算
此刻真正发生的接触。

**覆盖范围**（下表由 `src/physics/capabilities.py` **生成**，不要手改；
改能力表后跑 `python Code/scripts/sync_docs.py`）：

<!-- capabilities:begin -->
| 几何 A | 几何 B | 窄相 | TOI | TOI 性质 |
|---|---|---|---|---|
| 球 | 球 | ✅ `collide_sphere_sphere` | ✅ `sphere_sphere_toi` | 精确（一元二次方程取首次接触根） |
| 球 | 盒 | ✅ `collide_sphere_box` | ✅ `sphere_hull_toi` | 保守（球心到多面体最近点 + 该处法向） |
| 球 | 凸包 | ✅ `collide_sphere_hull` | ✅ `sphere_hull_toi` | 保守（球心到多面体最近点 + 该处法向） |
| 球 | 柱 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球 | 胶囊 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球 | 圆锥 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 盒 | 盒 | ✅ `collide_box_box` | ✅ `hull_hull_toi` | 保守（SAT 候选轴逐条推进） |
| 盒 | 凸包 | ✅ `collide_polytopes` | ✅ `hull_hull_toi` | 保守（SAT 候选轴逐条推进） |
| 盒 | 柱 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 盒 | 胶囊 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 盒 | 圆锥 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 盒 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 盒 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 盒 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 盒 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 凸包 | 凸包 | ✅ `collide_polytopes` | ✅ `hull_hull_toi` | 保守（SAT 候选轴逐条推进） |
| 凸包 | 柱 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 凸包 | 胶囊 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 凸包 | 圆锥 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 凸包 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 凸包 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 凸包 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 凸包 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 柱 | 柱 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 柱 | 胶囊 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 柱 | 圆锥 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 柱 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 柱 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 柱 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 柱 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 胶囊 | 胶囊 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 胶囊 | 圆锥 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 胶囊 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 胶囊 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 胶囊 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 胶囊 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 圆锥 | 圆锥 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆锥 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆锥 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆锥 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆锥 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 圆台 | 圆台 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆台 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆台 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 圆台 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 椭球 | 椭球 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 椭球 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 椭球 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 球冠 | 球冠 | ✅ `collide_gjk` | ✅ `curved_pair_toi` | 保守（GJK 距离 + 保守推进） |
| 球冠 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |
| 组合体 | 组合体 | ✅ `collide_compound` | ✅ `compound_pair_toi` | 保守（逐部件取最早） |

| 几何 | 窄相 | TOI | TOI 性质 |
|---|---|---|---|
| 球 - 地面 | ✅ `collide_sphere_ground` | ✅ `sphere_ground_toi` | 精确（一元一次方程） |
| 盒 - 地面 | ✅ `collide_box_ground` | ✅ `hull_ground_toi` | 保守（纯平移顶点解；自转支撑高度 + 角动量速度上界，含 200 µm 余量） |
| 凸包 - 地面 | ✅ `collide_hull_ground` | ✅ `hull_ground_toi` | 保守（纯平移顶点解；自转支撑高度 + 角动量速度上界，含 200 µm 余量） |
| 柱 - 地面 | ✅ `collide_cylinder_ground` | ✅ `curved_ground_toi` | 保守（端面圆周最低点 + 自转上界） |
| 胶囊 - 地面 | ✅ `collide_capsule_ground` | ✅ `curved_ground_toi` | 保守（端球最低点 + 自转上界） |
| 圆锥 - 地面 | ✅ `collide_convex_ground` | ✅ `curved_ground_toi` | 保守（支撑特征最低点 + 自转上界） |
| 圆台 - 地面 | ✅ `collide_convex_ground` | ✅ `curved_ground_toi` | 保守（支撑特征最低点 + 自转上界） |
| 椭球 - 地面 | ✅ `collide_convex_ground` | ✅ `curved_ground_toi` | 保守（支撑特征最低点 + 自转上界） |
| 球冠 - 地面 | ✅ `collide_convex_ground` | ✅ `curved_ground_toi` | 保守（支撑特征最低点 + 自转上界） |
| 组合体 - 地面 | ✅ `collide_compound_ground` | ✅ `compound_ground_toi` | 保守（逐部件取最早） |
<!-- capabilities:end -->

"精确"= 在匀速直线 / 定轴旋转假设下与解析解一致（可能带固定余量，见下面第 1 条）；
"保守"= 可能偏早、绝不偏晚——偏早只多切一刀，偏晚才会漏切分。
当前生成表只有"精确 / 保守"两档：盒/凸包落地自转已改用支撑高度与 `|L|/min(I)`
速度上界，与 GJK 路径同属"保守"；旧文档里的"一阶顶点外推"已不代表当前实现
（见 `docs/00_INDEX.md` §3 的裁决）。

柱与胶囊的侧面/端帽是**曲面**，没有有限 SAT 轴集合可用，因此它们（以及将来
新增的几何）统一走 **支撑映射 + GJK/EPA**：宽阶段照旧，窄相用 GJK 求分离距离、
EPA 求穿透，TOI 用"GJK 距离 + 保守推进"。要新增一种几何，只需要在
`src/physics/support.py` 里写它的 `support(direction)`（几行），**不必碰任何
碰撞代码**。

实现约定（改场景时会影响你读到的数字）：

1. **多面体额外推进 200 µm**。两盒恰好相切时裁剪多边形退化成单点，单点流形只解掉
   约 1/3 的法向速度（实测 -7.22 → -4.95 m/s），所以 `_CONTACT_OVERLAP` 故意多
   推进 200 µm 把流形撑开。副作用：TOI 返回的时刻不是接触时刻
   （解析 `0.375000` → 读到 `0.375100`），**不要按解析解逐位比对**。
   球与球、球与地面的首次相切使用解析解。非完全弹性回撞、球与旋转多面体的探测
   另有受半径限制的余量，详见[碰撞设计](../design/02_collision_pipeline.md)第 15 节。
2. **事件和探测分别计数**。子步事件预算为
   `max(max_events_per_substep, min(64, 初始接触对数))`，探测预算为
   `max(64, 16 × 事件预算)`。`last_probe_count` 记录最近子步的预测推进次数，包含空探测。
   `last_event_count` 只记录目标对经窄相确认的新事件，同一对分离后再次命中会重新计数。
   超出任一预算会抛出 `CollisionStepError`。子步可能已部分推进，请检查报错中的物体对，
   从原场景重新加载，可尝试减小 `physics_dt` 或增加 `substeps`。
3. **TOI 已接入扫掠宽阶段**。候选按当前速度和角速度膨胀，持续接触求解和每次
   事件求解之后都重新计算。直接调用 `earliest_toi(..., pairs=None)` 才全枚举物体对；
   暴力宽阶段也支持同一个扫掠接口，便于与哈希路径比较。
4. **SAT 推进要等待全部分离轴**。`hull_hull_toi` 取各分离轴闭合时间下界的最大值，
   不再取最小值；若某条正间隙在窗口内不能闭合，直接排除。自转速度上界仍可能
   让预测偏早，需要推进后重查。接触余量也使返回值不等同于严格的首次接触时刻。
5. **相切且闭合不是“无事件”**。解析路径允许返回零时刻，世界层略微推进以激活
   窄相约束。微小正间隙也不能按“已有接触”跳过；GJK 的零距离需进一步区分真实
   穿透与容差内的分离。已经真实穿透的接触继续由持续接触求解处理。

效果（`tests/test_toi_split.py`、`tests/test_toi_convex.py`）：

| 场景 | 不分段 | 分段 |
|---|---:|---:|
| 单子步内链式碰撞的终态（球） | 错误 | `[0, 0, 60]` 正确 |
| 球的链式穿透深度 | 150 mm | **0.000 mm** |
| 棱柱落地穿透 | 10.533 mm | **0.148 mm** |
| 盒砸盒穿透 | 5.439 mm | **0.856 mm** |
| `sim_spheres` 480 步耗时 | 0.230 s | 0.266 s（+16%） |

上表穿透数字是当时的实验存档；当前 `test_toi_convex` 的棱柱落地为 10.533 → 1.475 mm（纠正前），
位置纠正后峰值 0.840 mm，以该测试的输出为准。

静置物体不会触发事件（实测平均 0.000 次/步），所以没有持续的额外开销。
代价是轴枚举：凸包-凸包的 TOI 是每对物体 $O(K^2)$，盒砸盒场景 +35%、单体盒落地
+463%（绝对值只有 0.8 ms/步，属于固定开销主导）。

**稠密堆叠是诚实的边界**：8 层棱柱整体自由落体时，峰值穿透在 10–30 mm 之间跳动，
开关 TOI 都可能变好或变差。那种场景的瓶颈是"没有暖启动"（一帧内速度被改了 8 次），
继续加密 TOI 不解决问题。所以 TOI 主要服务于**高速撞击与翻倒落地**，堆叠稳定性
要靠暖启动 + 子步（`docs/design/02_collision_pipeline.md` §15、`docs/design/04_solver.md`）。

---

## 8. 约定与坑

1. **坐标系**：与 Blender 一致，**Z 轴向上**。`position` 指几何中心，
   所以一个 `size=[1,1,1]` 的盒子要落地，`position[2]` 应该写 `0.5`。
2. **旋转顺序**：`orientation_euler_deg` 是 **XYZ**（先 X，再 Y，最后 Z）。
3. **胶囊高度**：`height` 不含两端半球。半径 0.2、`height` 0.62 的胶囊，
   总高是 `0.62 + 0.4 = 1.02`，躺下时中心离地 `0.2`。
4. **物体名必须唯一**：W2 导出位姿序列时用它作稳定 ID，重名会在加载阶段直接报错。
5. **颜色别照抄屏幕值**：见 5.3。
6. **地面别用纯白**：见第 4 节。


## 动力学与接触模型更新（2026-11-27）

- 四元数顺序始终为 `(w,x,y,z)`。显式主惯量不再引入额外姿态偏移。
- `RigidBody.angular_momentum` 是世界角动量真值；读取/设置 `angular_velocity` 会
  按当前姿态转换。自由旋转使用中点积分；角阻尼作用于世界角动量。
- Python 接口 `body.add_force(F, point=None)`、`body.add_torque(tau)` 累加世界载荷。
  `point` 为世界作用点；载荷作用于完整 `world.step()`，成功后清空。直接推进
  `substep()` 时由调用者负责清空。它们目前是编程接口，不是新增 JSON 字段。
- 地面与物体接触也合成双方材质：恢复系数取较大值，摩擦系数取几何平均。这是
  当前统一的工程规则，不是普遍材料定律。摩擦改为二维圆盘约束，仍使用单一摩擦系数。
- 暖启动只缓存法向真实冲量；局部锚点、法向、分离距离与连续子步必须有效。
  同一子步只施加一次；空过子步后不复用旧冲量。
- `baumgarte` 现在控制独立 split-impulse 位置纠正，不再叠加到真实反弹速度。
  每个子步结束后纠正一次，虚拟冲量不进入动量或缓存。角度纠正有能量回溯限制：
  若找不到不增动能的角修正，仅保留平移纠正。这是数值修补，不是碰撞力矩。
- 默认 `slop=0.002` 保持宽松的 2 mm 容差。要求 1 mm 精度的专项测试显式使用
  `slop=0.0002, baumgarte=0.5`；不把“默认允许 2 mm”与“必须小于 1 mm”混用。
  CCD 穿透在位置纠正之前测量，纠正后的最终几何精度另行检查。
