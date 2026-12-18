# -*- coding: utf-8 -*-
"""期末口头报告辅助 PPT 的可复现排版脚本。

用法（仓库根目录）：
    python report/make_slides.py
输出：
    report/高子豪_期末口头报告.pptx

数据口径：docs/experiments/06_final_report.md、05_optimization_plan.md、
results/performance/p4/final/ 与 report/make_report.py。所有数字均直接引自归档，
不在此脚本中重新计算。
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "高子豪_期末口头报告.pptx"
FINAL = ROOT / "results" / "performance" / "p4" / "final"

W, H = 13.333, 7.5
M = 0.6

NAVY = "0C2230"
DEEP = "153544"
INK = "122C38"
TEAL = "167468"
TEAL_D = "0E554C"
TEAL_L = "E5F1EE"
TEAL_M = "9CC9C0"
SLATE = "64748B"
SLATE_L = "EDF1F3"
AMBER = "B4670C"
AMBER_L = "FBF0DF"
PAPER = "F5F8F8"
WHITE = "FFFFFF"
MUTED = "526A75"
LINE = "D9E3E5"

CN = "微软雅黑"
NUM = "Arial"


def rgb(c: str) -> RGBColor:
    return RGBColor.from_string(c)


def _font(run, name=CN, size=13, color=INK, bold=False, italic=False):
    f = run.font
    f.name = name
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = rgb(color)
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    # 数字/公式用 Arial 只影响拉丁字符，东亚字符必须始终落到中文字体，
    # 否则「15 分」「2026 秋」「# 单侧约束」里的汉字在 PowerPoint 里会变豆腐块。
    ea.set("typeface", CN if name == NUM else name)


def text(slide, x, y, w, h, content, size=13, color=INK, bold=False,
         align="left", valign="top", font=CN, line_spacing=1.12,
         space_after=3, margin=0, italic=False):
    """content: str（\n 分段）或 [(str, {opts}), ...]（同一段内的富文本）。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE,
                          "bottom": MSO_ANCHOR.BOTTOM}[valign]
    chunks = content.split("\n") if isinstance(content, str) else [content]
    for i, chunk in enumerate(chunks):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                       "right": PP_ALIGN.RIGHT}[align]
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        runs = [(chunk, {})] if isinstance(chunk, str) else chunk
        for s, opt in runs:
            _font(p.add_run(), name=opt.get("font", font), size=opt.get("size", size),
                  color=opt.get("color", color), bold=opt.get("bold", bold),
                  italic=opt.get("italic", italic))
            p.runs[-1].text = s
    return box


def rect(slide, x, y, w, h, fill=WHITE, line=None, line_w=0.8, radius=False):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
    else:
        shp.line.fill.background()
    return shp


def circle(slide, x, y, d, fill=TEAL, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    return shp


def card(slide, x, y, w, h, bar=TEAL, fill=WHITE, line=LINE):
    rect(slide, x, y, w, h, fill=fill, line=line)
    if bar:
        rect(slide, x, y, 0.055, h, fill=bar)


def image(slide, path, x, y, w=None, h=None, cover=False):
    from PIL import Image
    with Image.open(path) as im:
        ar = im.size[0] / im.size[1]
    if w is None:
        w = h * ar
    if h is None:
        h = w / ar
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                  width=Inches(w), height=Inches(h))
    if cover:
        target = w / h
        if ar > target:
            keep = target / ar
            pic.crop_left = pic.crop_right = (1 - keep) / 2
        else:
            keep = ar / target
            pic.crop_top = pic.crop_bottom = (1 - keep) / 2
    return pic


def new_slide(prs, dark=False, section=None, title=None, kicker=None,
              source=None, number=None, notes_text=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY if dark else PAPER)
    if section:
        rect(slide, M, 0.40, 0.11, 0.11, fill=TEAL_M if dark else TEAL)
        text(slide, M + 0.23, 0.33, 8.0, 0.28, section, size=11,
             color=TEAL_M if dark else TEAL_D, bold=True, font=CN)
    if title:
        text(slide, M, 0.66, 11.6, 0.72, title, size=29, bold=True,
             color=WHITE if dark else INK, line_spacing=1.0)
    if kicker:
        text(slide, 9.2, 0.40, 3.53, 0.30, kicker, size=10.5, color=MUTED,
             align="right", valign="middle")
    if source or number is not None:
        rect(slide, M, 6.98, W - 2 * M, 0.012, fill=LINE if not dark else DEEP)
        if source:
            text(slide, M, 7.06, 11.0, 0.30, source, size=9,
                 color=MUTED if not dark else TEAL_M)
        if number is not None:
            text(slide, 12.15, 7.06, 0.58, 0.30, f"{number:02d}", size=9.5,
                 color=MUTED if not dark else TEAL_M, align="right", font=NUM)
    if notes_text:
        slide.notes_slide.notes_text_frame.text = notes_text
    return slide


def stat(slide, x, y, w, h, value, label, note=None, color=TEAL, bg=WHITE,
         value_size=29):
    card(slide, x, y, w, h, bar=color, fill=bg)
    text(slide, x + 0.22, y + 0.16, w - 0.38, 0.52, value, size=value_size,
         bold=True, color=color, font=NUM, line_spacing=1.0)
    text(slide, x + 0.22, y + 0.72, w - 0.38, 0.34, label, size=11.5,
         bold=True, color=INK, line_spacing=1.0)
    if note:
        text(slide, x + 0.22, y + 1.06, w - 0.38, h - 1.14, note, size=10,
             color=MUTED, line_spacing=1.12)


def bullet_rows(slide, x, y, w, items, size=12.5, gap=0.86, dot=TEAL,
                color=INK, label_size=13, head_color=INK, desc_color=MUTED):
    """items: [(标题, 说明), ...]；每项一行标题 + 一行说明，左侧圆点。"""
    for i, (head, desc) in enumerate(items):
        yy = y + i * gap
        circle(slide, x, yy + 0.07, 0.17, fill=dot)
        text(slide, x + 0.32, yy, w - 0.32, 0.32, head, size=label_size,
             bold=True, color=head_color, line_spacing=1.0)
        text(slide, x + 0.32, yy + 0.33, w - 0.32, gap - 0.38, desc,
             size=size, color=desc_color, line_spacing=1.12)


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "从零实现的刚体仿真器与性能优化"
    prs.core_properties.author = "高子豪"
    prs.core_properties.subject = "高等计算机图形学 2026 秋 · Project Oral Report"

    # ---------------------------------------------------------------- 01 封面
    s = new_slide(prs, dark=True,
                  notes_text="开场只说一句：这是一个不调用任何现成物理引擎、自写刚体内核并接 Blender 出片的项目；"
                             "今天按四个部分讲，重点放在后两部分的实测数据与后续方向。")
    image(s, ROOT / "results" / "phase0" / "08_hero.png", 6.75, 0, 6.583, 7.5, cover=True)
    rect(s, 6.75, 0, 0.07, 7.5, fill=TEAL)
    text(s, 0.65, 0.78, 5.8, 0.32, "PROJECT ORAL REPORT · 2026 秋", size=12,
         bold=True, color=TEAL_M, font=NUM, line_spacing=1.0)
    text(s, 0.65, 1.55, 5.85, 2.0, "从零实现的\n刚体仿真器与性能优化",
         size=39, bold=True, color=WHITE, line_spacing=1.12)
    rect(s, 0.65, 3.75, 1.3, 0.045, fill=TEAL)
    text(s, 0.65, 4.02, 5.7, 0.9,
         "物理仿真 · 题目三\n自写动力学 / 碰撞 / 接触求解 + Blender 出片",
         size=15, color="C9DADD", line_spacing=1.35)
    text(s, 0.65, 5.18, 5.7, 0.34, "高子豪　|　清华大学 · 高等计算机图形学",
         size=12.5, color=TEAL_M)
    text(s, 0.65, 5.98, 5.8, 0.26, "汇报路线", size=11, bold=True, color=TEAL_M)
    route = ["这个项目做了什么", "实现路线与理论", "初步成果展示", "后续性能优化"]
    for i, r in enumerate(route):
        xx = 0.65 + i * 1.47
        rect(s, xx, 6.38, 1.36, 0.48, fill=None, line=DEEP, line_w=1)
        text(s, xx + 0.08, 6.46, 0.22, 0.25, str(i + 1), size=10.5, bold=True,
             color="5FC2AF", font=NUM, line_spacing=1.0)
        text(s, xx + 0.30, 6.46, 1.02, 0.32, r, size=9, color="C9DADD",
             line_spacing=1.0, valign="middle")

    # ---------------------------------------------------------------- 02 路线
    s = new_slide(prs, section="ROADMAP", title="汇报路线", kicker="5 分钟讲解 + 3 分钟问答",
                  source="讲解节奏：概览 30s · 路线与理论 90s · 成果 130s · 后续 50s（合计 5 分钟）", number=2,
                  notes_text="先给听众一张地图：四段严格按题目路线走，成果与后续占大部分时间。")
    agenda = [
        ("01", "这个项目做了什么？", "目标、边界与交付清单\n自写内核 + 工业级出片 + 证据链", "30s"),
        ("02", "实现路线与理论细节", "分阶段路线；碰撞管线、顺序冲量、\n配对测量口径", "90s"),
        ("03", "初步成果展示", "渲染与正确性；29 档加速结果；\n模块归因与睡眠的速度–误差", "130s"),
        ("04", "后续性能优化", "仍未解决的瓶颈、不确定的结论\n与 P5 的优先级", "50s"),
    ]
    for i, (n, head, desc, tm) in enumerate(agenda):
        x = M + (i % 2) * 6.15
        y = 1.62 + (i // 2) * 2.52
        card(s, x, y, 5.92, 2.26, bar=TEAL if i < 3 else AMBER)
        text(s, x + 0.28, y + 0.22, 0.8, 0.62, n, size=30, bold=True,
             color=TEAL_D if i < 3 else AMBER, font=NUM, line_spacing=1.0)
        text(s, x + 1.2, y + 0.28, 4.4, 0.42, head, size=18, bold=True, color=INK,
             line_spacing=1.0)
        text(s, x + 1.2, y + 0.86, 4.35, 0.9, desc, size=12, color=MUTED,
             line_spacing=1.25)
        rect(s, x + 0.28, y + 1.72, 0.82, 0.34, fill=TEAL_L if i < 3 else AMBER_L)
        text(s, x + 0.28, y + 1.78, 0.82, 0.24, tm, size=10.5, bold=True,
             color=TEAL_D if i < 3 else AMBER, align="center", font=NUM,
             line_spacing=1.0)

    # ---------------------------------------------------------------- 03 做了什么
    s = new_slide(prs, section="01 · 这个项目做了什么？",
                  title="一句话：自写物理内核 + 工业级出片",
                  kicker="目标 / 边界 / 交付", number=3,
                  source="report/make_report.py · docs/00_INDEX.md · 项目实现规划.md",
                  notes_text="强调取舍：不引入第三方物理库，所有结果可解释、可复现，加速比才有真实基线。")
    bullet_rows(s, M, 1.62, 7.15, [
        ("不调用任何现成物理引擎", "MuJoCo / Bullet / PhysX / Unity / UE 零依赖；积分器、窄相、接触求解、摩擦与时间步进全部自写，物理层只用 Python 标准库。"),
        ("场景 JSON → SceneSpec → bpy 出片", "改 JSON 就能换画面；静态帧、位姿序列动画（mp4）、资产 QA 预览共用同一套构建代码，Blender 3.6 是唯一外部运行时。"),
        ("从「能跑」到「能验」", "能力矩阵与基准数字由源码/results 生成后写入文档，测试逐字比对；40 个模块、403 项检查，不需要 Blender 即可一键回归。"),
    ], gap=1.63, size=12, label_size=14)
    card(s, 8.1, 1.62, 4.63, 4.63, bar=None, fill=WHITE)
    text(s, 8.34, 1.82, 4.1, 0.3, "当前交付", size=13, bold=True, color=TEAL_D)
    stats = [("10", "种几何有窄相 / TOI / 地面"), ("40 / 403", "模块 / 自动化检查"),
             ("29", "档基准场景（E1–E7 × 规模）"), ("15 分", "稳妥路径技术项全部到位")]
    for i, (v, lb) in enumerate(stats):
        xx = 8.34 + (i % 2) * 2.08
        yy = 2.30 + (i // 2) * 1.32
        text(s, xx, yy, 2.0, 0.52, v, size=25 if len(v) < 6 else 20, bold=True,
             color=TEAL, font=NUM, line_spacing=1.0)
        text(s, xx, yy + 0.55, 2.0, 0.5, lb, size=10.5, color=MUTED,
             line_spacing=1.1)
        if i % 2 == 0:
            rect(s, xx + 2.02, yy + 0.06, 0.012, 1.0, fill=LINE)
    rect(s, 8.34, 5.02, 4.14, 0.012, fill=LINE)
    text(s, 8.34, 5.18, 4.14, 0.85,
         "核心三项（刚体 / 简单几何 / 精良出片）与稳妥路径 15 分技术项已全部完成，进度较计划提前约两周。",
         size=11.5, color=INK, line_spacing=1.2)
    rect(s, M, 6.42, W - 2 * M, 0.42, fill=TEAL_L)
    text(s, M + 0.2, 6.50, W - 2 * M - 0.4, 0.28,
         "边界：不做流体、布料/薄壳、GPU 并行与渲染质量加分；可变形固体作为不影响下限的冲刺项。",
         size=11.5, color=TEAL_D, bold=True, line_spacing=1.0)

    # ---------------------------------------------------------------- 04 架构
    s = new_slide(prs, section="01 · 这个项目做了什么？",
                  title="四层架构与一步仿真的数据流",
                  kicker="依赖只允许往右", number=4,
                  source="docs/design/01_architecture.md · report/_pipeline.png（重绘）",
                  notes_text="这一页讲清代码分层与一步仿真的顺序；指出宽相只排除不可能相碰、TOI 与流形是两件事。")
    layers = [("mathutils", "四元数 / 向量\n二维凸多边形", SLATE),
              ("geom / scene", "参数化几何、惯量\nJSON → SceneSpec", TEAL_D),
              ("physics", "刚体、宽相、窄相\nTOI、求解器、世界", TEAL),
              ("evidence / render", "基准存档 → 文档\nbpy / Cycles 出片", AMBER)]
    for i, (name, desc, col) in enumerate(layers):
        x = M + i * 3.15
        card(s, x, 1.58, 2.92, 1.13, bar=col)
        text(s, x + 0.2, 1.72, 2.6, 0.3, name, size=13.5, bold=True, color=col,
             font=NUM if i == 0 else CN, line_spacing=1.0)
        text(s, x + 0.2, 2.06, 2.6, 0.55, desc, size=10.5, color=MUTED,
             line_spacing=1.12)
        if i < 3:
            text(s, x + 2.94, 1.93, 0.22, 0.3, "›", size=19, bold=True,
                 color=TEAL_M, align="center", font=NUM, line_spacing=1.0)
    text(s, M, 2.94, 8.0, 0.3, "每个子步的数据流", size=14, bold=True, color=INK)
    pipe = [("场景 JSON", "SceneSpec"), ("宽相", "AABB + 空间哈希"),
            ("窄相 / 流形", "解析 · SAT · GJK/EPA"),
            ("TOI", "切到首次接触"), ("求解", "顺序冲量 + 暖启动"),
            ("积分", "半隐式欧拉")]
    for i, (name, desc) in enumerate(pipe):
        x = M + i * 2.02
        card(s, x, 3.38, 1.83, 1.10, bar=TEAL if i < 5 else SLATE,
             fill=WHITE if i < 5 else TEAL_L)
        text(s, x + 0.16, 3.52, 1.6, 0.3, name, size=12.5, bold=True, color=INK,
             line_spacing=1.0)
        text(s, x + 0.16, 3.86, 1.6, 0.5, desc, size=9.5, color=MUTED,
             line_spacing=1.1)
        if i < 5:
            text(s, x + 1.84, 3.72, 0.2, 0.28, "›", size=17, bold=True,
                 color=TEAL_M, align="center", font=NUM, line_spacing=1.0)
    text(s, M, 4.70, 12.1, 0.32,
         "积分后交给渲染层：SceneSpec → bpy 场景 → 静态帧 / 位姿序列动画 → mp4",
         size=12, color=INK, bold=True)
    card(s, M, 5.18, 12.13, 1.45, bar=TEAL)
    text(s, M + 0.24, 5.34, 11.7, 0.32, "三处容易搞错的边界",
         size=13, bold=True, color=TEAL_D)
    text(s, M + 0.24, 5.72, 11.7, 0.8,
         "① 宽相只负责「不可能相碰」的排除，判据是按朝向计算的世界 AABB；包围球用于加载闸门与 TOI 剪枝。\n"
         "② 窄相有三条并行路径，谁负责哪一种由 capabilities.py 的能力表决定，不写在 if 里。\n"
         "③ TOI 决定切到哪一刻，流形决定这一刻有哪些接触点；feature_id 把跨帧冲量连起来做暖启动。",
         size=11.5, color=INK, line_spacing=1.22)

    # ---------------------------------------------------------------- 05 实现路线
    s = new_slide(prs, section="02 · 实现路线和一些理论细节",
                  title="实现路线：从渲染先行到性能闭环",
                  kicker="W1 → W4 → P0/P1/P2 → P4", number=5,
                  source="项目实现规划.md · git log（阶段提交）· docs/experiments/05_optimization_plan.md",
                  notes_text="按阶段讲故事：W1 零物理先打通渲染，P4 先建基线与配对测量再谈优化。"
                             "后两页展开理论细节，本页只给路线与取舍。")
    rect(s, M + 0.4, 2.10, 11.5, 0.03, fill=TEAL_M)
    phases = [
        ("W1", "渲染先行", "参数化 JSON → bpy/Cycles\n8 组参数对比图", "零物理"),
        ("W2", "球 + 冲量求解", "半隐式欧拉、四元数姿态\n法向冲量 + 摩擦", "核心 10 分"),
        ("W3", "盒与任意凸体", "15 轴 SAT + 流形裁剪\n凸包 / GJK / EPA", "同类型交互"),
        ("W4", "加速与参数化", "空间哈希、暖启动\n能力表与文档守卫", "稳妥 15 分"),
        ("P0–P2", "审计与修复", "接触身份、支撑 patch\n场景/资产/渲染链路", "403 项检查"),
        ("P4 A–E", "性能闭环", "V0 基线 → 分方向优化\n29 档配对 + 消融", "最终组合 F"),
    ]
    for i, (tag, head, desc, foot) in enumerate(phases):
        x = M + i * 2.03
        circle(s, x + 0.84, 1.96, 0.28, fill=TEAL if i < 5 else AMBER)
        text(s, x, 1.60, 1.95, 0.3, tag, size=11.5, bold=True, color=TEAL_D,
             align="center", font=NUM, line_spacing=1.0)
        card(s, x, 2.42, 1.88, 2.66, bar=TEAL if i < 5 else AMBER)
        text(s, x + 0.16, 2.60, 1.6, 0.36, head, size=12.5, bold=True, color=INK,
             line_spacing=1.0)
        text(s, x + 0.16, 3.04, 1.6, 0.95, desc, size=10, color=MUTED,
             line_spacing=1.2)
        rect(s, x + 0.16, 4.22, 1.55, 0.012, fill=LINE)
        text(s, x + 0.16, 4.38, 1.6, 0.55, foot, size=10.5, bold=True,
             color=TEAL_D if i < 5 else AMBER, line_spacing=1.1)
    card(s, M, 5.36, 12.13, 1.28, bar=None, fill=TEAL_L)
    text(s, M + 0.26, 5.52, 11.6, 0.32, "两个决定顺序的取舍", size=13, bold=True,
         color=TEAL_D)
    text(s, M + 0.26, 5.90, 11.6, 0.62,
         "① 渲染是核心要求且坑最多，W1 完全不碰物理先把它打通；"
         "② P4 先冻结 V0、窗口与配对测量口径，再按 A/B/C/D/E 分方向实验，"
         "每项优化都能单独关闭，先证等价再谈加速。",
         size=11.5, color=INK, line_spacing=1.2)

    # ---------------------------------------------------------------- 06 理论 ①
    s = new_slide(prs, section="02 · 实现路线和一些理论细节",
                  title="碰撞管线：三条窄相路径 + 分档 TOI",
                  kicker="解析 → SAT → GJK/EPA", number=6,
                  source="docs/design/02_collision_pipeline.md · 03_contact_manifold.md",
                  notes_text="重点讲两个反直觉点：TOI 算得越准不一定越好（200 µm 余量），"
                             "以及偏早只是多切一刀、偏晚会漏检。")
    narrow = [
        ("解析路径", "球 / 盒 / 地面：球心夹紧到盒局部范围得到最近点，精确解；盒-地面取最深的 4 个顶点作多点流形，约束住翻转。"),
        ("SAT 路径", "盒-盒 15 轴（3+3 面法向 + 9 条棱叉积），取最接近 0 的分离轴为法向；参考面/入射面裁剪出 1–4 点流形。"),
        ("GJK / EPA + patch 求交", "任意凸体、曲面体与组合体共用支撑映射；两侧高密度支撑 patch 投影到切平面求交，再按真实表面逐点算间隙。"),
    ]
    for i, (head, desc) in enumerate(narrow):
        y = 1.60 + i * 1.62
        card(s, M, y, 6.45, 1.45, bar=TEAL)
        text(s, M + 0.22, y + 0.16, 6.0, 0.32, head, size=13.5, bold=True, color=TEAL_D)
        text(s, M + 0.22, y + 0.55, 6.0, 0.8, desc, size=11, color=INK,
             line_spacing=1.18)
    card(s, 7.35, 1.60, 5.38, 4.70, bar=AMBER, fill=WHITE)
    text(s, 7.58, 1.80, 4.9, 0.34, "TOI 三档与 200 µm 余量", size=14, bold=True, color=AMBER)
    text(s, 7.58, 2.22, 4.9, 1.15,
         "球-球 / 球-地面：解析根，逐位精确；\n"
         "盒/凸包落地：纯平移顶点精确解，自转用 |L|/min(I) 速度上界；\n"
         "盒-盒：SAT 轴保守推进，取所有轴下界的最大值。",
         size=11, color=INK, line_spacing=1.28)
    rect(s, 7.58, 3.48, 4.9, 0.012, fill=LINE)
    text(s, 7.58, 3.62, 4.9, 0.3, "峰值穿透（不切分 → 0 余量 → 200 µm）",
         size=11, bold=True, color=INK)
    for i, (name, vals) in enumerate([
            ("盒子落地", "3.483 → 1.328 → 0.470 mm"),
            ("盒砸静止盒", "5.439 → 8.532 → 0.856 mm"),
            ("棱柱落地", "10.533 → 1.028 → 0.148 mm")]):
        yy = 4.02 + i * 0.44
        text(s, 7.58, yy, 1.6, 0.3, name, size=11, color=MUTED)
        text(s, 9.15, yy, 3.3, 0.3, vals, size=11, bold=True, color=TEAL_D, font=NUM)
    text(s, 7.58, 5.40, 4.9, 0.9,
         "恰好相切时裁剪多边形退化成单点，流形撑不开；余量是「解析 TOI」与「离散窄相」之间的接口适配，不是精度让步。球保持解析精确，不吃余量。",
         size=10.5, color=INK, line_spacing=1.2)
    rect(s, M, 6.54, 12.13, 0.34, fill=TEAL_L)
    text(s, M + 0.18, 6.59, 11.8, 0.26,
         "偏早只是多切一刀（推进 → 检测 → 继续），偏晚会漏掉切分甚至深穿透；所以宁可偏早。",
         size=11.5, bold=True, color=TEAL_D, line_spacing=1.0)

    # ---------------------------------------------------------------- 07 理论 ②
    s = new_slide(prs, section="02 · 实现路线和一些理论细节",
                  title="求解器：顺序冲量、暖启动与子步优先",
                  kicker="substeps=3 · iterations=8", number=7,
                  source="docs/design/04_solver.md · docs/experiments/03_warm_start.md · report/make_report.py",
                  notes_text="公式只讲三行：有效质量 K、单侧约束 max(0,·)、摩擦圆盘投影。"
                             "两个数字（0.741→0.016 mm 与 285→8.5 mm）是最容易被追问的结论。")
    card(s, M, 1.60, 6.6, 4.95, bar=None, fill=NAVY)
    text(s, M + 0.28, 1.82, 6.0, 0.32, "逐接触点的速度约束", size=13.5, bold=True,
         color=TEAL_M)
    formula = [
        "vn = (v_b + ω_b×r_b − v_a − ω_a×r_a) · n",
        "K  = 1/m_a + 1/m_b + n·((I_a^-1(r_a×n))×r_a) + …",
        "ΔP = (vn_target − vn) / K",
        "P  ← max(0, P + ΔP)      # 单侧约束：只能推",
    ]
    for i, line in enumerate(formula):
        text(s, M + 0.28, 2.30 + i * 0.48, 6.05, 0.38, line, size=12.5,
             color=WHITE if i != 3 else "7FE0C6", font=NUM, line_spacing=1.0)
    rect(s, M + 0.28, 4.32, 6.0, 0.012, fill=DEEP)
    bullet_rows(s, M + 0.28, 4.52, 6.0, [
        ("恢复系数按碰撞前 vn0 固定", "迭代中只用固定目标速度收敛，否则每轮注入能量，物体越弹越高。"),
        ("摩擦 + 几何纠正分开", "切向冲量走二维圆盘投影；每子步末用 split impulse 独立纠正几何，虚拟冲量不缓存。"),
        ("姿态真值是世界角动量", "角速度为派生量；世界逆惯量 I^-1 = R diag(1/I) R^T。"),
    ], gap=0.68, size=10.3, label_size=11.5, dot=TEAL_M,
       head_color=WHITE, desc_color="B7CCD1")
    # 右侧数字
    stat(s, 7.5, 1.60, 5.23, 1.55, "0.741 → 0.016 mm", "子步优先于迭代（约 46×）",
         "同样 12 次遍历：12 迭代/1 子步 vs 12 子步/1 迭代，代价 0.43 → 1.42 ms/步。",
         value_size=22)
    stat(s, 7.5, 3.30, 5.23, 1.55, "285 → 8.5 mm", "暖启动补低迭代时的下限",
         "6 层盒塔静置 1.5 s、1 次迭代的顶层漂移；8 次迭代时 2.76 → 0.87 mm，不能抵掉迭代次数。",
         value_size=25)
    card(s, 7.5, 5.00, 5.23, 1.55, bar=AMBER, fill=AMBER_L)
    text(s, 7.72, 5.16, 4.8, 0.32, "接触点身份 = 暖启动的键", size=12.5, bold=True,
         color=AMBER)
    text(s, 7.72, 5.54, 4.8, 0.9,
         "feature_id 保证批内唯一（不能用数组下标）；跨帧还要由 ContactManager 校验两侧局部锚点、法向、分离距离与子步年龄，允许特征切换重配。",
         size=10.8, color=INK, line_spacing=1.18)

    # ---------------------------------------------------------------- 08 理论 ③
    s = new_slide(prs, section="02 · 实现路线和一些理论细节",
                  title="怎样才算「优化有效」：V0 基线与配对验收",
                  kicker="先建测量闭环，再谈加速", number=8,
                  source="docs/experiments/04_bench_pipeline.md · 05_optimization_plan.md §2/§4 · 06_final_report.md",
                  notes_text="这页是答辩防守点：所有加速比都是同场景、同窗口、十轮正反配对的比值，"
                             "不是两次单独运行相除；状态与事件轨迹另有独立遍核验。")
    rect(s, M + 0.5, 1.92, 11.4, 0.03, fill=TEAL_M)
    steps = [
        ("01", "冻结输入", "种子 20261216；29 档固定窗口；场景 SHA-256、开关、计时顺序与逻辑核 4–11 全部归档。"),
        ("02", "十轮正反配对", "每两轮反转 V0→候选 / 候选→V0 并轮换起始版本；同一对由同一进程在同一逻辑核执行。"),
        ("03", "分遍采集", "吞吐、逐步 P95、模块插桩、状态与 TOI 轨迹互不共享计时区间；诊断不计入耗时。"),
        ("04", "统计与门槛", "每轮基准/候选中位数 + 10,000 次配对 bootstrap 95% 区间；门槛 1.05× 且区间下界 > 1。"),
    ]
    for i, (n, head, desc) in enumerate(steps):
        x = M + i * 3.08
        circle(s, x + 1.20, 1.78, 0.32, fill=TEAL)
        text(s, x + 1.20, 1.84, 0.32, 0.22, n, size=10, bold=True, color=WHITE,
             align="center", font=NUM, line_spacing=1.0)
        card(s, x, 2.30, 2.86, 2.30, bar=TEAL)
        text(s, x + 0.2, 2.48, 2.5, 0.34, head, size=13.5, bold=True, color=TEAL_D)
        text(s, x + 0.2, 2.94, 2.5, 1.5, desc, size=10.8, color=INK,
             line_spacing=1.2)
    card(s, M, 4.82, 6.05, 1.73, bar=TEAL, fill=TEAL_L)
    text(s, M + 0.24, 5.00, 5.6, 0.32, "等价优化：逐位 / 逐步一致", size=13,
         bold=True, color=TEAL_D)
    text(s, M + 0.24, 5.40, 5.6, 1.0,
         "A / C / D 与 F 的逐步刚体状态、接触缓存摘要和 TOI 探测序列均通过对照；"
         "场景 SHA-256 与末态摘要可跨版本核对。浮点顺序一变就另列数值差异实验。",
         size=11, color=INK, line_spacing=1.2)
    card(s, 6.88, 4.82, 5.85, 1.73, bar=AMBER, fill=AMBER_L)
    text(s, 7.12, 5.00, 5.4, 0.32, "近似优化（B3）：误差门槛先固定", size=13,
         bold=True, color=AMBER)
    text(s, 7.12, 5.40, 5.4, 1.0,
         "最大位置差 ≤ 1 mm、姿态差 ≤ 0.1°、峰值穿透增量 ≤ 0.1 mm、误睡为零；"
         "受扰工况要求首个子步唤醒。B3 默认关闭，收益单独报告，不混入等价组合 F。",
         size=11, color=INK, line_spacing=1.2)
    text(s, M, 6.66, 12.1, 0.28,
         "总体口径：按窗口步数加权的中位耗时之比；另报七类场景等权几何平均，避免单一大场景主导。",
         size=11, color=MUTED, line_spacing=1.0)

    # ---------------------------------------------------------------- 09 成果 ①
    s = new_slide(prs, section="03 · 初步成果展示",
                  title="初步成果：可运行、可出片、可复现",
                  kicker="功能正确性与可视化", number=9,
                  source="results/phase0/08_hero.png · report/make_report.py · docs/design/02_collision_pipeline.md",
                  notes_text="先用主视觉确认渲染这条核心要求，再用四个早期数字说明功能与正确性已经站稳，"
                             "后面几页才进入 P4 的性能结果。")
    image(s, ROOT / "results" / "phase0" / "08_hero.png", M, 1.60, 6.6, 3.71)
    rect(s, M, 5.31, 6.6, 0.012, fill=LINE)
    text(s, M, 5.44, 6.6, 0.95,
         "Phase 0 主视觉（Cycles）：参数化 JSON → bpy 场景，材质区分、阴影与三点布光；"
         "资产管道产出的棱柱 QA 预览走同一条 SceneSpec → bpy 管线。",
         size=11, color=MUTED, line_spacing=1.2)
    metrics = [
        ("19.5×", "端到端加速", "200 球 spread 布局：16.998 → 0.871 ms/步（空间哈希 vs 暴力枚举）"),
        ("19 900 → 0", "窄相候选对", "按朝向 AABB + 空间哈希后，同批场景无需进入窄相的物体对"),
        ("285 → 8.5 mm", "盒塔顶层漂移", "6 层盒塔静置 1.5 s、1 次迭代；暖启动只补低迭代下限"),
        ("8.532 → 0.856 mm", "盒砸盒峰值穿透", "0 余量 vs 200 µm 余量；不切分为 5.439 mm"),
    ]
    for i, (v, lb, note) in enumerate(metrics):
        y = 1.60 + i * 1.22
        card(s, 7.5, y, 5.23, 1.08, bar=TEAL)
        text(s, 7.72, y + 0.12, 2.45, 0.38, v, size=18, bold=True, color=TEAL,
             font=NUM, line_spacing=1.0)
        text(s, 10.1, y + 0.16, 2.4, 0.3, lb, size=11.5, bold=True, color=INK,
             align="right", line_spacing=1.0)
        text(s, 7.72, y + 0.56, 4.8, 0.46, note, size=10.2, color=MUTED,
             line_spacing=1.1)
    rect(s, 7.5, 6.50, 5.23, 0.34, fill=TEAL_L)
    text(s, 7.66, 6.55, 4.95, 0.26,
         "回归：40 模块 / 403 项检查，约 45 s，无需 Blender",
         size=10.8, bold=True, color=TEAL_D, line_spacing=1.0)

    # ---------------------------------------------------------------- 10 成果 ②
    s = new_slide(prs, section="03 · 初步成果展示",
                  title="29 档配对结果：整体 1.153×，七类等权 1.465×",
                  kicker="最终等价组合 F = A1–A3 + C1–C2 + D1–D2", number=10,
                  source="docs/experiments/06_final_report.md · results/performance/p4/final/01_steps_by_size.png",
                  notes_text="先报三个总数字，再解释加权 1.153× 与等权 1.465× 的差别："
                             "E3-500 一档占 V0 加权总耗时 39.3%，且区间覆盖 1。")
    top = [("1.153×", "原始窗口步数加权加速比"),
           ("1.465×", "七类场景等权几何平均"),
           ("25 / 29", "达到 1.05× 且 95% 区间下界 > 1"),
           ("330.26 → 286.35 s", "V0 → F 的各档中位耗时合计")]
    for i, (v, lb) in enumerate(top):
        x = M + i * 3.08
        card(s, x, 1.50, 2.86, 0.86, bar=TEAL if i < 2 else SLATE)
        text(s, x + 0.18, 1.58, 2.6, 0.38, v, size=18 if i < 3 else 15,
             bold=True, color=TEAL_D if i < 2 else INK, font=NUM,
             line_spacing=1.0)
        text(s, x + 0.18, 2.00, 2.6, 0.3, lb, size=9.8, color=MUTED,
             line_spacing=1.0)
    image(s, FINAL / "01_steps_by_size.png", M, 2.54, 8.40, 4.29)
    card(s, 9.20, 2.54, 3.53, 4.29, bar=None, fill=WHITE)
    text(s, 9.42, 2.72, 3.1, 0.32, "按场景类别的几何平均", size=11.5,
         bold=True, color=TEAL_D)
    cats = [("E1 自由落体", "2.428×"), ("E2 同时落地", "1.084×"),
            ("E3 持续堆叠", "1.019×"), ("E4 密集堆积", "1.320×"),
            ("E5 高速球链", "1.868×"), ("E6 混合几何", "1.680×"),
            ("E7 独立接触岛", "1.306×")]
    for i, (k, v) in enumerate(cats):
        yy = 3.14 + i * 0.36
        text(s, 9.42, yy, 2.0, 0.28, k, size=10.2, color=INK, line_spacing=1.0)
        text(s, 11.42, yy, 1.1, 0.28, v, size=10.5, bold=True, color=TEAL_D,
             align="right", font=NUM, line_spacing=1.0)
    rect(s, 9.42, 5.76, 3.1, 0.012, fill=LINE)
    text(s, 9.42, 5.88, 3.1, 0.88,
         "E3-500 占 V0 加权总耗时 39.3%，本档 0.980× [0.752, 1.200]，区间覆盖 1："
         "大规模堆叠收益仍不确定。",
         size=9.8, color=AMBER, line_spacing=1.16)

    # ---------------------------------------------------------------- 11 成果 ③
    s = new_slide(prs, section="03 · 初步成果展示",
                  title="瓶颈在哪：求解器与窄相占去七成耗时",
                  kicker="V0 的模块独占耗时", number=11,
                  source="docs/experiments/05_optimization_plan.md §1.1 · results/performance/p4/final/02_module_ms.png",
                  notes_text="先解释为什么按这个顺序投入：按窗口步数加权后求解器 47.23%、窄相 23.39%；"
                             "但 E3-500 一档占估算总时间 41.67%，结论对大场景权重敏感。")
    image(s, FINAL / "02_module_ms.png", M, 1.62, 8.15, 3.62)
    text(s, M, 5.34, 8.15, 0.72,
         "七类代表档：V0 / F 的模块独占毫秒数。E1-1000 与 E5-100 的宽阶段显著缩短，"
         "E6-10 的 TOI 与窄相同时下降，E3-50 的求解器仍占绝对主导。",
         size=10.8, color=MUTED, line_spacing=1.2)
    card(s, 9.05, 1.62, 3.68, 5.05, bar=None, fill=WHITE)
    text(s, 9.27, 1.80, 3.25, 0.32, "V0 加权耗时构成", size=12.5, bold=True,
         color=TEAL_D)
    mods = [("接触求解 Solver", 47.23), ("窄相 Narrowphase", 23.39),
            ("宽阶段 Broadphase", 11.46), ("TOI", 7.82),
            ("接触缓存", 7.13), ("积分及其他", 2.96)]
    for i, (k, pct) in enumerate(mods):
        yy = 2.28 + i * 0.66
        text(s, 9.27, yy, 2.3, 0.26, k, size=10.2, color=INK, line_spacing=1.0)
        text(s, 11.55, yy, 0.95, 0.26, f"{pct:.2f}%", size=10.5, bold=True,
             color=TEAL_D if i < 2 else MUTED, align="right", font=NUM,
             line_spacing=1.0)
        rect(s, 9.27, yy + 0.30, 3.23, 0.11, fill=SLATE_L)
        rect(s, 9.27, yy + 0.30, 3.23 * pct / 50, 0.11,
             fill=TEAL if i < 2 else TEAL_M)
    rect(s, 9.27, 6.18, 3.23, 0.012, fill=LINE)
    text(s, 9.27, 6.28, 3.23, 0.34, "去掉 E3-500 后：求解器 34.36%、窄相 25.27%",
         size=9.6, color=MUTED, line_spacing=1.1)

    # ---------------------------------------------------------------- 12 成果 ④
    s = new_slide(prs, section="03 · 初步成果展示",
                  title="逐项移除：D2 与 C2 是收益的主要来源",
                  kicker="从 F 中关闭一项后的耗时变化", number=12,
                  source="docs/experiments/06_final_report.md §2 · results/performance/p4/final/03_remove_one.png",
                  notes_text="正值表示关闭后变慢。三个最显眼的移除代价：E1-1000 关 D2 +149.1%、"
                             "E5-100 关 D2 +88.9%、E6-10 关 C2 +67.3%；A 类多为小量。")
    image(s, FINAL / "03_remove_one.png", M, 1.60, 8.40, 4.72)
    card(s, 9.30, 1.60, 3.43, 4.72, bar=None, fill=WHITE)
    text(s, 9.50, 1.78, 3.0, 0.32, "关闭后变慢最多的项", size=11.8, bold=True,
         color=TEAL_D)
    remove = [("E1-1000", "关 D2", "+149.1%", "[129.9, 154.3]"),
              ("E5-100", "关 D2", "+88.9%", "[73.1, 104.7]"),
              ("E6-10", "关 C2", "+67.3%", "[58.6, 89.2]"),
              ("E4-25", "关 D2", "+23.2%", "[17.8, 30.5]"),
              ("E7-50", "关 D2", "+12.2%", "[6.3, 14.6]")]
    for i, (case, flag, val, ci) in enumerate(remove):
        yy = 2.24 + i * 0.72
        text(s, 9.50, yy, 1.35, 0.26, case, size=10.3, color=INK, font=NUM,
             line_spacing=1.0)
        text(s, 10.98, yy, 1.55, 0.26, flag, size=10.3, color=MUTED,
             align="right", line_spacing=1.0)
        text(s, 9.50, yy + 0.28, 1.45, 0.32, val, size=15, bold=True, color=TEAL,
             font=NUM, line_spacing=1.0)
        text(s, 10.88, yy + 0.32, 1.65, 0.26, ci, size=8.8, color=MUTED,
             align="right", font=NUM, line_spacing=1.0)
    rect(s, 9.50, 5.92, 3.0, 0.012, fill=LINE)
    text(s, 9.50, 6.00, 3.0, 0.24, "括号内为 95% 置信区间", size=9.2,
         color=MUTED, line_spacing=1.0)
    text(s, M, 6.48, 8.40, 0.30,
         "累加对照 V0 → A → AC → F 显示：D 在 E1-1000 / E4-25 / E5-100 贡献最大，C 在 E6-10 贡献 1.906×。",
         size=10.6, color=INK, line_spacing=1.0)

    # ---------------------------------------------------------------- 13 成果 ⑤
    s = new_slide(prs, section="03 · 初步成果展示",
                  title="近似路径 B3：速度–误差曲线与它的适用边界",
                  kicker="整岛睡眠与唤醒 · 默认关闭", number=13,
                  source="docs/experiments/06_final_report.md §4 · results/performance/p4/final/04_sleep_tradeoff.png",
                  notes_text="B3 是近似优化，单独报告：长期静置时收益极大，但收益取决于休眠时长与扰动频率，"
                             "全部工况通过误差门槛，E4-25 的退化复测未确认。")
    image(s, FINAL / "04_sleep_tradeoff.png", M, 1.60, 9.2, 3.71)
    text(s, M, 5.42, 9.2, 0.5,
         "左：加速比 vs 最大位置差（红虚线 1 mm 验收上限）；右：原始窗口代表档。全部工况误睡为零、受扰 0 子步唤醒。",
         size=10.5, color=MUTED, line_spacing=1.15)
    stat(s, 10.03, 1.60, 2.7, 1.55, "6.827×", "E7-10 完整冲量工况",
         "[6.573, 6.969]，4 s 窗口，活跃比例 17.0%", value_size=24)
    stat(s, 10.03, 3.28, 2.7, 1.55, "96.833×", "E7-50 全静置短窗",
         "[95.305, 110.734]，活跃比例 0%", value_size=22, color=AMBER)
    card(s, M, 6.02, 12.13, 0.82, bar=AMBER, fill=AMBER_L)
    text(s, M + 0.22, 6.14, 11.7, 0.6,
         "边界：最大位置差 ≤ 0.02118 mm、姿态差与穿透增量均为 0；但全活跃窗口有约 5% 额外开销（复测 0.984× [0.943, 1.024]），"
         "E4-25 的 0.945× 触发复测后未确认退化（1.003× [0.888, 1.060]）。建议只在长期静置、局部受扰的场景显式启用。",
         size=10.8, color=INK, line_spacing=1.2)

    # ---------------------------------------------------------------- 14 后续 ①
    s = new_slide(prs, section="04 · 后续性能优化",
                  title="仍未解决：持续堆叠、密集堆积与未达门槛的尝试",
                  kicker="先讲不确定的结论", number=14,
                  source="docs/experiments/06_final_report.md · 05_optimization_plan.md §10/§12/§13/§14",
                  notes_text="诚实交代四个没有解决的问题，避免把 1.465× 讲成普适结论："
                             "E3 持续堆叠、E4 中后期、B2 局部求解、P4-E 增量 TOI 都还没拿到收益。")
    issues = [
        ("E3 持续堆叠仍是硬骨头", "E3 类别仅 1.019×，E3-500 为 0.980× [0.752, 1.200] 且占 V0 加权总耗时 39.3%；求解器占 65.01%，A 层微优化解决不了。", TEAL),
        ("E4 中后期瓶颈已转移", "组合开启后宽阶段占比降到中段 3.83% / 后段 3.63%，求解器占 50.90% / 43.08%，TOI 占 19.95% / 30.39%；继续减少桶写入收益有限。", TEAL),
        ("B2 局部求解未过门槛", "E4 中段 1.033× [1.003, 1.053]；4,327 个受影响岛之外的约束只有 270 个满足严格零冲量跳过条件，整岛仍要重解。", AMBER),
        ("P4-E 增量 TOI 暂缓接线", "25,488 次全局查询影子结果零分歧，但物体对缓存命中 0 / 1,703,343；E4 中后段受影响动态体中位数 80%–88%，增量前提不成立。", AMBER),
    ]
    for i, (head, desc, col) in enumerate(issues):
        x = M + (i % 2) * 6.15
        y = 1.62 + (i // 2) * 2.42
        card(s, x, y, 5.92, 2.20, bar=col)
        text(s, x + 0.24, y + 0.20, 5.45, 0.36, head, size=13.5, bold=True,
             color=TEAL_D if col == TEAL else AMBER)
        text(s, x + 0.24, y + 0.66, 5.45, 1.35, desc, size=11.2, color=INK,
             line_spacing=1.24)
    rect(s, M, 6.55, 12.13, 0.34, fill=TEAL_L)
    text(s, M + 0.18, 6.60, 11.8, 0.26,
         "所有入选优化仍为实例级开关、默认关闭，V0 保持全局默认路径；F 与各等价消融版本的逐步物理状态一致。",
         size=11.2, bold=True, color=TEAL_D, line_spacing=1.0)

    # ---------------------------------------------------------------- 15 后续 ②
    s = new_slide(prs, section="04 · 后续性能优化",
                  title="下一步 P5：按证据排优先级",
                  kicker="先剖析，再选择实现层级", number=15,
                  source="docs/experiments/05_optimization_plan.md §6 · 06_final_report.md §5",
                  notes_text="收尾给三条承诺：先重新剖析 F 再决定数组化/JIT/原生扩展；"
                             "按场景启用已验证的开关；补齐多种子与内存/冷启动口径。最后留问答。")
    plans = [
        ("P0", "重新剖析入选版本 F", "若 Python 标量循环仍占主要时间，再选一个热点对比数组化、JIT 或原生扩展；单独报告编译、数据转换、冷启动与稳态成本，保留纯 Python 参考实现。"),
        ("P1", "按场景启用已验证开关", "格子归属稳定用 D2 / D1+D2；曲面与组合体重复查询用 C1+C2；只有长期静置、局部受扰才开 B3。50% 全量重建切换点尚未证明最优。"),
        ("P2", "接触生成与 TOI", "先核对组合体轨道速度上界能否减少 E6 的 2,605 次空探测；增量 TOI 只有在影子缓存真正命中、事件影响范围收窄后才接线。"),
        ("P3", "把不确定项测实", "E3-500 多种子复测、E4-25 的 B3 静置条件、长时堆积穿透分布与能量漂移；内存与冷启动成本另列口径。"),
    ]
    for i, (tag, head, desc) in enumerate(plans):
        y = 1.58 + i * 1.20
        card(s, M, y, 8.15, 1.08, bar=TEAL if i < 2 else AMBER)
        rect(s, M + 0.20, y + 0.18, 0.62, 0.32, fill=TEAL_L if i < 2 else AMBER_L)
        text(s, M + 0.20, y + 0.23, 0.62, 0.24, tag, size=10.5, bold=True,
             color=TEAL_D if i < 2 else AMBER, align="center", font=NUM,
             line_spacing=1.0)
        text(s, M + 0.98, y + 0.14, 6.95, 0.32, head, size=12.8, bold=True,
             color=INK, line_spacing=1.0)
        text(s, M + 0.98, y + 0.50, 6.95, 0.52, desc, size=10.4, color=MUTED,
             line_spacing=1.14)
    card(s, 9.05, 1.58, 3.68, 4.68, bar=None, fill=NAVY)
    text(s, 9.28, 1.80, 3.2, 0.34, "三条带走的信息", size=13.5, bold=True,
         color=TEAL_M)
    take = [
        ("自写可核验", "物理内核零依赖；40 模块 / 403 项检查"),
        ("等价 + 近似分开", "F 逐步等价；29 档加权 1.153×、等权 1.465×，B3 单列"),
        ("结论有边界", "E3 持续堆叠与增量 TOI 尚未突破，是 P5 的第一优先级。"),
    ]
    for i, (h, d) in enumerate(take):
        yy = 2.26 + i * 1.05
        text(s, 9.28, yy, 3.2, 0.30, f"{i+1}. {h}", size=12, bold=True, color=WHITE,
             line_spacing=1.0)
        text(s, 9.28, yy + 0.34, 3.2, 0.66, d, size=10, color="B7CCD1",
             line_spacing=1.16)
    rect(s, 9.28, 5.30, 3.2, 0.012, fill=DEEP)
    text(s, 9.28, 5.42, 3.2, 0.26, "复现入口", size=10.5, bold=True, color=TEAL_M)
    # 复现命令（两行，等宽字体）
    text(s, 9.28, 5.72, 3.2, 0.48, "python Code/tests/run_all.py\npython Code/scripts/report_final.py …",
         size=8.6, color="B7CCD1", font=NUM, line_spacing=1.25)
    rect(s, M, 6.44, 8.15, 0.40, fill=TEAL_L)
    text(s, M + 0.18, 6.51, 7.8, 0.26,
         "完整口径与原始试次：docs/experiments/06_final_report.md · results/performance/p4/final/",
         size=10.2, color=TEAL_D, line_spacing=1.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"wrote {OUT} with {len(prs.slides)} slides")


if __name__ == "__main__":
    build()
