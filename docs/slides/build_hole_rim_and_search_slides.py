"""Build a 2-slide 16:9 Japanese PPTX explaining:
  Slide 1: 穴の縁（位置・高さ・姿勢）の検出アルゴリズム（ゼロオラクル RGB-D）
  Slide 2: 穴挿入時の縁接触検出＆力覚スパイラル探索プログラム（insert_peg_r1）
"""

from __future__ import annotations

import math
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path("/home/ikeuchi/LFO")
OUT_PPTX = REPO / "docs/slides/hole_rim_and_spiral_search_ja.pptx"

FONT_JA = "Noto Sans CJK JP"

# Palette
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BG_LIGHT = RGBColor(0xF6, 0xF8, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)

BLUE = RGBColor(0x1E, 0x5A, 0xA8)
BLUE_LIGHT = RGBColor(0xE8, 0xF1, 0xFC)
TEAL = RGBColor(0x0E, 0x7C, 0x7B)
TEAL_LIGHT = RGBColor(0xE6, 0xF5, 0xF5)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
GREEN_LIGHT = RGBColor(0xE8, 0xF5, 0xE9)
AMBER = RGBColor(0xC2, 0x6A, 0x0A)
AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xE2)
RED = RGBColor(0xB9, 0x1C, 0x1C)
RED_LIGHT = RGBColor(0xFD, 0xEC, 0xEC)
PURPLE = RGBColor(0x5B, 0x4B, 0x8A)
BOX_GRAY = RGBColor(0x94, 0xA3, 0xB8)
HOLE_DARK = RGBColor(0x33, 0x41, 0x55)


def _font(run, size: float, bold: bool = False, color: RGBColor = TEXT_DARK) -> None:
    run.font.name = FONT_JA
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def _add_header(slide, title: str, subtitle: str) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG_LIGHT
    bg.line.fill.background()

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.92))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.38), Inches(0.08), Inches(12.55), Inches(0.78))
    tf = tb.text_frame
    tf.word_wrap = True
    r0 = tf.paragraphs[0].add_run()
    r0.text = title
    _font(r0, 20.5, bold=True, color=WHITE)

    p1 = tf.add_paragraph()
    p1.space_before = Pt(2)
    r1 = p1.add_run()
    r1.text = subtitle
    _font(r1, 10.6, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1))


def _add_card(slide, x: float, y: float, w: float, h: float, title: str, accent: RGBColor) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = accent
    card.line.width = Pt(1.8)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.015), Inches(y + 0.015), Inches(w - 0.03), Inches(0.42))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tf = bar.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    r = tf.paragraphs[0].add_run()
    r.text = title
    _font(r, 12.5, bold=True, color=WHITE)


def _add_bullets(slide, x: float, y: float, w: float, h: float, items: list[tuple[str, str]], size: float = 10.3) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        r1 = p.add_run()
        r1.text = f"• {lead}"
        _font(r1, size, bold=True, color=NAVY)
        if body:
            r2 = p.add_run()
            r2.text = body
            _font(r2, size, bold=False, color=TEXT_DARK)


def _add_pill(slide, x: float, y: float, w: float, h: float, text: str, bg: RGBColor, fg: RGBColor, border: RGBColor | None = None, size: float = 9.8, bold: bool = True) -> None:
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.12
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(1.4)
    else:
        shp.line.fill.background()
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    _font(r, size, bold=bold, color=fg)


def _build_slide1_hole_detection(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(
        slide,
        "1. 穴の縁（高さ・中心・姿勢）の検出アルゴリズム（ゼロオラクル RGB-D）",
        "俯瞰カメラによる粗検出（perceive_hole）と、直交2カメラによる精密面フィット（align_peg_camera）の2段階構成",
    )

    # Left card: Step 1 (wide_top OBB)
    lx, ly, lw, lh = 0.34, 1.12, 6.18, 5.88
    _add_card(slide, lx, ly, lw, lh, "Step 1：俯瞰カメラ（wide_top）による穴上面・縁の検出", BLUE)

    _add_bullets(
        slide,
        lx + 0.16,
        ly + 0.54,
        lw - 0.32,
        2.45,
        [
            ("RGB-D 3D 点群逆投影：", "深度画像とカメラ内部・外部パラメータから全画素をワールド座標 3D 点群へ変換"),
            ("穴上面（縁）の高さ抽出：", "左デスク周辺（半径 30 cm）から箱上面の高さ帯 z ∈ [0.565, 0.585] m を抽出し、中央値で box_top_z（0.570 m）を決定"),
            ("2D 回転最小外接矩形（OBB）：", "上面点群を -45°〜+45°（0.25°刻み・361通り）回転させ、外周和 (Δx + Δy) 最小となる角度・中心 (hx, hy) を算出"),
            ("外れ値耐性：", "各軸 1.5%〜98.5% パーセンタイル幅を使うことで深度ノイズや欠損に頑健な中心推定を実現"),
        ],
        size=10.2,
    )

    # Diagram inside Left card: Side-view height band + Top-view OBB
    diag_y = ly + 3.12
    # Sub-box A: Height slice
    sub_a = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx + 0.18), Inches(diag_y), Inches(2.78), Inches(2.54))
    sub_a.adjustments[0] = 0.04
    sub_a.fill.solid()
    sub_a.fill.fore_color.rgb = BLUE_LIGHT
    sub_a.line.color.rgb = BORDER_GRAY
    sub_a.line.width = Pt(1.0)

    tb_a = slide.shapes.add_textbox(Inches(lx + 0.24), Inches(diag_y + 0.06), Inches(2.66), Inches(0.28))
    ra = tb_a.text_frame.paragraphs[0].add_run()
    ra.text = "高さスライスによる縁高さ抽出"
    _font(ra, 9.6, bold=True, color=BLUE)

    # Desk surface
    desk = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 0.38), Inches(diag_y + 1.85), Inches(2.38), Inches(0.18))
    desk.fill.solid()
    desk.fill.fore_color.rgb = RGBColor(0xD6, 0xD3, 0xCD)
    desk.line.color.rgb = TEXT_MUTED

    # Box cross-section (left wall, right wall, floor)
    bw_l = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 0.85), Inches(diag_y + 1.05), Inches(0.45), Inches(0.80))
    bw_r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 1.84), Inches(diag_y + 1.05), Inches(0.45), Inches(0.80))
    bw_f = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 1.30), Inches(diag_y + 1.70), Inches(0.54), Inches(0.15))
    for wpart in (bw_l, bw_r, bw_f):
        wpart.fill.solid()
        wpart.fill.fore_color.rgb = BOX_GRAY
        wpart.line.color.rgb = HOLE_DARK
        wpart.line.width = Pt(1.0)

    # Highlight top rim band
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 0.65), Inches(diag_y + 0.94), Inches(1.84), Inches(0.22))
    band.fill.solid()
    band.fill.fore_color.rgb = AMBER_LIGHT
    band.line.color.rgb = AMBER
    band.line.width = Pt(1.4)
    tf_bd = band.text_frame
    tf_bd.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_bd = tf_bd.paragraphs[0]
    p_bd.alignment = PP_ALIGN.CENTER
    r_bd = p_bd.add_run()
    r_bd.text = "z ∈ [0.565, 0.585]"
    _font(r_bd, 8.2, bold=True, color=AMBER)

    tb_a2 = slide.shapes.add_textbox(Inches(lx + 0.30), Inches(diag_y + 2.10), Inches(2.55), Inches(0.36))
    tf_a2 = tb_a2.text_frame
    tf_a2.paragraphs[0].alignment = PP_ALIGN.CENTER
    ra2 = tf_a2.paragraphs[0].add_run()
    ra2.text = "中央値 → box_top_z = 0.570 m"
    _font(ra2, 9.0, bold=True, color=NAVY)

    # Sub-box B: Top-down OBB
    sub_b = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx + 3.12), Inches(diag_y), Inches(2.88), Inches(2.54))
    sub_b.adjustments[0] = 0.04
    sub_b.fill.solid()
    sub_b.fill.fore_color.rgb = BLUE_LIGHT
    sub_b.line.color.rgb = BORDER_GRAY
    sub_b.line.width = Pt(1.0)

    tb_b = slide.shapes.add_textbox(Inches(lx + 3.18), Inches(diag_y + 0.06), Inches(2.76), Inches(0.28))
    rb = tb_b.text_frame.paragraphs[0].add_run()
    rb.text = "最小外接矩形（OBB）で中心推定"
    _font(rb, 9.6, bold=True, color=BLUE)

    # Top-down square box + hole
    box_top = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 3.88), Inches(diag_y + 0.56), Inches(1.36), Inches(1.36))
    box_top.fill.solid()
    box_top.fill.fore_color.rgb = BOX_GRAY
    box_top.line.color.rgb = BLUE
    box_top.line.width = Pt(2.0)

    hole_top = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx + 4.34), Inches(diag_y + 1.02), Inches(0.44), Inches(0.44))
    hole_top.fill.solid()
    hole_top.fill.fore_color.rgb = HOLE_DARK
    hole_top.line.color.rgb = WHITE
    hole_top.line.width = Pt(1.0)

    # Center dot
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(lx + 4.51), Inches(diag_y + 1.19), Inches(0.10), Inches(0.10))
    dot.fill.solid()
    dot.fill.fore_color.rgb = RED
    dot.line.fill.background()

    tb_b2 = slide.shapes.add_textbox(Inches(lx + 3.20), Inches(diag_y + 2.04), Inches(2.72), Inches(0.44))
    tf_b2 = tb_b2.text_frame
    tf_b2.word_wrap = True
    tf_b2.paragraphs[0].alignment = PP_ALIGN.CENTER
    rb2 = tf_b2.paragraphs[0].add_run()
    rb2.text = "min(Δx + Δy) → 中心 (hx, hy) 誤差 < 2 mm"
    _font(rb2, 8.8, bold=True, color=NAVY)

    # Right card: Step 2 (orthogonal cameras)
    rx, ry, rw, rh = 6.80, 1.12, 6.19, 5.88
    _add_card(slide, rx, ry, rw, rh, "Step 2：直交2カメラによる精密面フィット＆視覚サーボ", TEAL)

    _add_bullets(
        slide,
        rx + 0.16,
        ry + 0.54,
        rw - 0.32,
        2.45,
        [
            ("直交2視点の点群抽出：", "left_front（+X面）と left_side（+Y面）から青ペグ点群と灰色箱側面点群を分離抽出"),
            ("2面直線フィット＆中心復元：", "直交2側面のインライア直線から面中点 M_f, M_s と交点角 P_corner を求め、C = M_f + M_s − P_corner で中心とヨー角を厳密計算"),
            ("ペグ軸・先端の推定：", "青ペグ点群の主成分から軸方向（傾き tilt）と先端位置 tip_xyz を取得し、穴中心との誤差 (err_x, err_y) を算出"),
            ("減衰視覚サーボ制御：", "傾き 1.5° 未満はゲイン 0.35 に落として臨界減衰させ、縁上 +15 mm へ誤差 ±0.5 mm・傾き 0.21° で精密整列"),
        ],
        size=10.2,
    )

    # Orthogonal face diagram inside Right card
    sub_c = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(rx + 0.18), Inches(diag_y), Inches(rw - 0.36), Inches(2.54))
    sub_c.adjustments[0] = 0.04
    sub_c.fill.solid()
    sub_c.fill.fore_color.rgb = TEAL_LIGHT
    sub_c.line.color.rgb = BORDER_GRAY
    sub_c.line.width = Pt(1.0)

    tb_c = slide.shapes.add_textbox(Inches(rx + 0.28), Inches(diag_y + 0.06), Inches(5.6), Inches(0.28))
    rc = tb_c.text_frame.paragraphs[0].add_run()
    rc.text = "直交2面フィットによるゼロオラクル中心復元（C = M_f + M_s − P_corner）"
    _font(rc, 9.6, bold=True, color=TEAL)

    # Box in top-down view
    bx, by, bs = rx + 2.15, diag_y + 0.56, 1.48
    sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx), Inches(by), Inches(bs), Inches(bs))
    sq.fill.solid()
    sq.fill.fore_color.rgb = WHITE
    sq.line.color.rgb = HOLE_DARK
    sq.line.width = Pt(1.5)

    # Highlight +X face (right edge -> left_front) and +Y face (top edge -> left_side)
    f_edge = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx + bs - 0.04), Inches(by), Inches(0.08), Inches(bs))
    f_edge.fill.solid()
    f_edge.fill.fore_color.rgb = BLUE
    f_edge.line.fill.background()

    s_edge = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx), Inches(by - 0.04), Inches(bs), Inches(0.08))
    s_edge.fill.solid()
    s_edge.fill.fore_color.rgb = TEAL
    s_edge.line.fill.background()

    # Points: M_f, M_s, P_corner, C
    for px, py, col in [
        (bx + bs - 0.06, by + bs / 2 - 0.06, BLUE),       # M_f
        (bx + bs / 2 - 0.06, by - 0.06, TEAL),            # M_s
        (bx + bs - 0.06, by - 0.06, AMBER),               # P_corner
        (bx + bs / 2 - 0.07, by + bs / 2 - 0.07, RED),    # C
    ]:
        d = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(px), Inches(py), Inches(0.13), Inches(0.13))
        d.fill.solid()
        d.fill.fore_color.rgb = col
        d.line.color.rgb = WHITE
        d.line.width = Pt(1.0)

    # Labels around diagram
    _add_pill(slide, rx + 3.92, diag_y + 1.05, 1.80, 0.44, "left_front カメラ\n(+X面 → M_f)", BLUE_LIGHT, BLUE, BLUE, size=8.6)
    _add_pill(slide, rx + 0.32, diag_y + 0.56, 1.65, 0.44, "left_side カメラ\n(+Y面 → M_s)", WHITE, TEAL, TEAL, size=8.6)
    _add_pill(slide, rx + 3.92, diag_y + 0.48, 1.80, 0.38, "交点角 P_corner", AMBER_LIGHT, AMBER, AMBER, size=8.6)
    _add_pill(slide, rx + 0.32, diag_y + 1.38, 1.65, 0.52, "復元中心 C\n誤差 < 0.5 mm", RED_LIGHT, RED, RED, size=8.8)

    tb_c2 = slide.shapes.add_textbox(Inches(rx + 0.28), Inches(diag_y + 2.12), Inches(5.6), Inches(0.34))
    tf_c2 = tb_c2.text_frame
    tf_c2.paragraphs[0].alignment = PP_ALIGN.CENTER
    rc2 = tf_c2.paragraphs[0].add_run()
    rc2.text = "穴中心とペグ先端を同一カメラ座標系で直接比較 → キャリブレーション誤差を相殺"
    _font(rc2, 8.9, bold=True, color=NAVY)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.34), Inches(7.08), Inches(12.65), Inches(0.32))
    pft = ft.text_frame.paragraphs[0]
    pft.alignment = PP_ALIGN.RIGHT
    rft = pft.add_run()
    rft.text = "実装：perceive_hole（run_dual_hx5_handover_peg_in_hole.py） ／ align_peg_camera.py（lfo-align-peg-camera スキル）"
    _font(rft, 8.8, bold=False, color=TEXT_MUTED)


def _build_slide2_spiral_insertion(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(
        slide,
        "2. 穴挿入時の縁接触検出＆力覚スパイラル探索プログラム（insert_peg_r1）",
        "1.0 mm クリアランス穴に対し、手首 F/T センサの反力 Fz と降下深さ depth で縁接触・着底を判定しながら同心スパイラル探索を実行",
    )

    # Left card: Spiral Search Pattern Diagram
    lx, ly, lw, lh = 0.34, 1.12, 5.55, 5.88
    _add_card(slide, lx, ly, lw, lh, "同心六角スパイラル探索パターン（計 13 点）", PURPLE)

    # Center of spiral canvas
    cx = lx + lw / 2.0
    cy = ly + 2.72
    scale_in_per_mm = 0.92  # 1.6 mm -> 1.47 in radius

    # Outer hole rim square (illustrative)
    rim_s = 3.55
    rim = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx - rim_s / 2), Inches(cy - rim_s / 2), Inches(rim_s), Inches(rim_s))
    rim.adjustments[0] = 0.04
    rim.fill.solid()
    rim.fill.fore_color.rgb = BG_LIGHT
    rim.line.color.rgb = BORDER_GRAY
    rim.line.width = Pt(1.2)

    # Guide rings for r = 0.8 mm and r = 1.6 mm
    for r_mm, col in [(1.6, BORDER_GRAY), (0.8, RGBColor(0x93, 0xC5, 0xFD))]:
        rad_in = r_mm * scale_in_per_mm
        ring = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - rad_in), Inches(cy - rad_in), Inches(2 * rad_in), Inches(2 * rad_in))
        ring.fill.background()
        ring.line.color.rgb = col
        ring.line.width = Pt(1.2)

    # 13 probe points
    pts: list[tuple[int, float, float, RGBColor]] = [(0, 0.0, 0.0, GREEN)]
    idx = 1
    for rad_mm, col in [(0.8, BLUE), (1.6, PURPLE)]:
        for deg in range(0, 360, 60):
            ox = rad_mm * math.cos(math.radians(deg))
            oy = rad_mm * math.sin(math.radians(deg))
            pts.append((idx, ox, oy, col))
            idx += 1

    for pid, ox, oy, col in pts:
        px = cx + ox * scale_in_per_mm
        py = cy - oy * scale_in_per_mm
        d_sz = 0.34 if pid == 0 else 0.30
        node = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(px - d_sz / 2), Inches(py - d_sz / 2), Inches(d_sz), Inches(d_sz))
        node.fill.solid()
        node.fill.fore_color.rgb = col
        node.line.color.rgb = WHITE
        node.line.width = Pt(1.2)
        tf = node.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(pid)
        _font(r, 9.0 if pid == 0 else 8.2, bold=True, color=WHITE)

    # Ring annotations
    tb_r = slide.shapes.add_textbox(Inches(lx + 0.22), Inches(ly + 4.62), Inches(lw - 0.44), Inches(1.16))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    lines_r = [
        ("● 0（緑）：", "中心 (0, 0) mm — 視覚整列が良好ならここで一発着底"),
        ("● 1〜6（青）：", "第1リング r = 0.8 mm（60°刻み・6方向）"),
        ("● 7〜12（紫）：", "第2リング r = 1.6 mm（60°刻み・6方向）"),
    ]
    for i, (k, v) in enumerate(lines_r):
        p = tf_r.paragraphs[0] if i == 0 else tf_r.add_paragraph()
        p.space_after = Pt(4)
        r1 = p.add_run()
        r1.text = k
        _font(r1, 9.6, bold=True, color=GREEN if i == 0 else (BLUE if i == 1 else PURPLE))
        r2 = p.add_run()
        r2.text = v
        _font(r2, 9.6, bold=False, color=TEXT_DARK)

    # Right card: Force-guided Insertion Control Flow
    rx, ry, rw, rh = 6.18, 1.12, 6.81, 5.88
    _add_card(slide, rx, ry, rw, rh, "力覚フィードバック挿入アルゴリズム（insert_peg_r1）", GREEN)

    # Step boxes vertically
    fx = rx + 0.24
    fw = rw - 0.48
    _add_pill(
        slide,
        fx,
        ry + 0.62,
        fw,
        0.58,
        "① オフセット移動：p_start = p_entry + (ox, oy, 0) へ目標姿勢 r_cmd を維持して移動",
        BLUE_LIGHT,
        NAVY,
        BLUE,
        size=10.0,
    )

    arr1 = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(fx + fw / 2 - 0.14), Inches(ry + 1.24), Inches(0.28), Inches(0.22))
    arr1.fill.solid()
    arr1.fill.fore_color.rgb = TEXT_MUTED
    arr1.line.fill.background()

    _add_pill(
        slide,
        fx,
        ry + 1.50,
        fw,
        0.72,
        "② 微小垂直降下ループ（k = 1..124, 0.75 mm/step, 最大 72 mm）\n手首 F/T センサの重力補償済み垂直反力 Fz と実降下量 depth を毎ステップ計測",
        TEAL_LIGHT,
        NAVY,
        TEAL,
        size=9.8,
    )

    arr2 = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(fx + fw / 2 - 0.14), Inches(ry + 2.26), Inches(0.28), Inches(0.22))
    arr2.fill.solid()
    arr2.fill.fore_color.rgb = TEXT_MUTED
    arr2.line.fill.background()

    # 3 Branch cards side-by-side
    bw = (fw - 0.28) / 3.0
    by = ry + 2.54
    bh = 2.02

    branches = [
        (
            "縁接触（hit_rim）",
            "depth < 11 mm\nかつ Fz > 28 N",
            "穴の縁に当たったと判定。\n降下を即座に中断し、\n+12 mm 真上へ退避して\n次のスパイラル点へ移行。",
            RED,
            RED_LIGHT,
        ),
        (
            "着底完了（成功）",
            "depth ≥ 52 mm ＆ Fz > 35 N\nまたは depth ≥ 71 mm",
            "穴の底（深さ 60 mm）へ\n完全着底したと判定。\n探索を終了して開手・\n真上へ退避（成功）。",
            GREEN,
            GREEN_LIGHT,
        ),
        (
            "挿入継続",
            "上記以外\n（穴内部を滑らかに降下）",
            "目標姿勢 r_cmd を保持\nしたまま次のステップ\n（-0.75 mm）へ降下継続。",
            AMBER,
            AMBER_LIGHT,
        ),
    ]

    for j, (btitle, cond, desc, col, bgcol) in enumerate(branches):
        bx = fx + j * (bw + 0.14)
        bcard = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(by), Inches(bw), Inches(bh))
        bcard.adjustments[0] = 0.06
        bcard.fill.solid()
        bcard.fill.fore_color.rgb = bgcol
        bcard.line.color.rgb = col
        bcard.line.width = Pt(1.6)

        bhdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx + 0.015), Inches(by + 0.015), Inches(bw - 0.03), Inches(0.34))
        bhdr.fill.solid()
        bhdr.fill.fore_color.rgb = col
        bhdr.line.fill.background()
        tf_bh = bhdr.text_frame
        tf_bh.vertical_anchor = MSO_ANCHOR.MIDDLE
        p_bh = tf_bh.paragraphs[0]
        p_bh.alignment = PP_ALIGN.CENTER
        r_bh = p_bh.add_run()
        r_bh.text = btitle
        _font(r_bh, 9.8, bold=True, color=WHITE)

        tb_bc = slide.shapes.add_textbox(Inches(bx + 0.08), Inches(by + 0.40), Inches(bw - 0.16), Inches(bh - 0.46))
        tf_bc = tb_bc.text_frame
        tf_bc.word_wrap = True
        p0 = tf_bc.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.space_after = Pt(5)
        r0 = p0.add_run()
        r0.text = cond
        _font(r0, 8.8, bold=True, color=col)

        p1 = tf_bc.add_paragraph()
        p1.alignment = PP_ALIGN.LEFT
        r1 = p1.add_run()
        r1.text = desc
        _font(r1, 8.8, bold=False, color=TEXT_DARK)

    # Bottom takeaway callout
    _add_pill(
        slide,
        fx,
        ry + 4.74,
        fw,
        0.96,
        "【設計ポイント】視覚サーボ（直交カメラ）でクリアランス ±0.5 mm 以内に収まれば probe 0 で一発着底し、\n残留ズレや外乱で縁に当たった場合のみ力覚スパイラル探索（probe 1〜12）が自動発動する二段構え制御",
        WHITE,
        NAVY,
        NAVY,
        size=9.5,
        bold=True,
    )

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.34), Inches(7.08), Inches(12.65), Inches(0.32))
    pft = ft.text_frame.paragraphs[0]
    pft.alignment = PP_ALIGN.RIGHT
    rft = pft.add_run()
    rft.text = "実装：insert_peg_r1（run_dual_hx5_handover_peg_in_hole.py） ／ get_tcp_force（重力補償済み 6軸力覚）"
    _font(rft, 8.8, bold=False, color=TEXT_MUTED)


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    _build_slide1_hole_detection(prs)
    _build_slide2_spiral_insertion(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved: {OUT_PPTX}")


if __name__ == "__main__":
    build()
