"""Build a 2-slide 16:9 Japanese PPTX comparing the Dual-Robot Handover & Peg-in-Hole flows:
  Slide 1: 4指上・親指下 軸方向把持版 (run_dual_hx5_handover_20261202_051733)
  Slide 2: 最新・親指上・4指下 軸方向把持＆無駄動作削減版 (run_dual_hx5_handover_20261202_071736)
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path("/home/ikeuchi/LFO")
RUN_DIR_V1 = REPO / "outputs/run_dual_hx5_handover_20261202_051733"
RUN_DIR_V2 = REPO / "outputs/run_dual_hx5_handover_20261202_071736"
OUT_PPTX = REPO / "docs/slides/dual_robot_handover_flow_ja.pptx"

FONT_JA = "Noto Sans CJK JP"

# Palette
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BG_LIGHT = RGBColor(0xF6, 0xF8, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)

COL_RIGHT = RGBColor(0x1E, 0x5A, 0xA8)   # 右ロボット
COL_LEFT = RGBColor(0x0E, 0x7C, 0x7B)    # 左ロボット
COL_COOP = RGBColor(0x5B, 0x4B, 0x8A)    # 協調受渡し
COL_INSERT = RGBColor(0x2E, 0x7D, 0x32)  # 精密挿入・完了
ARROW_GRAY = RGBColor(0x64, 0x74, 0x8B)


def _set_font(run, size_pt: float, bold: bool = False, color: RGBColor = TEXT_DARK) -> None:
    run.font.name = FONT_JA
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color


def _add_phase_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    badge: str,
    robot_tag: str,
    title: str,
    bullets: list[str],
    accent: RGBColor,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.adjustments[0] = 0.06
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = accent
    card.line.width = Pt(1.8)

    hdr_h = 0.56
    hdr = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left + 0.015),
        Inches(top + 0.015),
        Inches(width - 0.03),
        Inches(hdr_h),
    )
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = accent
    hdr.line.fill.background()

    tf_h = hdr.text_frame
    tf_h.word_wrap = True
    tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_h.margin_left = Inches(0.08)
    tf_h.margin_right = Inches(0.08)
    tf_h.margin_top = Inches(0.03)
    tf_h.margin_bottom = Inches(0.03)

    p0 = tf_h.paragraphs[0]
    p0.alignment = PP_ALIGN.LEFT
    r0 = p0.add_run()
    r0.text = f"{badge}  |  {robot_tag}"
    _set_font(r0, 9.5, bold=True, color=RGBColor(0xE2, 0xE8, 0xF0))

    p1 = tf_h.add_paragraph()
    p1.alignment = PP_ALIGN.LEFT
    r1 = p1.add_run()
    r1.text = title
    _set_font(r1, 11.5, bold=True, color=WHITE)

    body = slide.shapes.add_textbox(
        Inches(left + 0.08),
        Inches(top + hdr_h + 0.08),
        Inches(width - 0.16),
        Inches(height - hdr_h - 0.14),
    )
    tf_b = body.text_frame
    tf_b.word_wrap = True
    tf_b.margin_left = Inches(0.02)
    tf_b.margin_right = Inches(0.02)
    tf_b.margin_top = Inches(0.02)
    tf_b.margin_bottom = Inches(0.02)

    for i, line in enumerate(bullets):
        p = tf_b.paragraphs[0] if i == 0 else tf_b.add_paragraph()
        p.space_after = Pt(4.5)
        r = p.add_run()
        r.text = f"• {line}"
        _set_font(r, 9.8, bold=False, color=TEXT_DARK)


def _add_arrow(slide, left: float, top: float, width: float = 0.24, height: float = 0.30) -> None:
    arr = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    arr.fill.solid()
    arr.fill.fore_color.rgb = ARROW_GRAY
    arr.line.fill.background()


def _add_image_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    img_path: Path,
    caption: str,
    accent: RGBColor,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = BORDER_GRAY
    box.line.width = Pt(1.2)

    cap_h = 0.40
    avail_h = height - cap_h - 0.10
    avail_w = width - 0.12
    img_w = min(avail_w, avail_h * (4.0 / 3.0))
    img_h = img_w * (3.0 / 4.0)
    img_x = left + (width - img_w) / 2.0
    img_y = top + 0.06
    slide.shapes.add_picture(str(img_path), Inches(img_x), Inches(img_y), width=Inches(img_w), height=Inches(img_h))

    cap = slide.shapes.add_textbox(
        Inches(left + 0.04),
        Inches(top + height - cap_h - 0.01),
        Inches(width - 0.08),
        Inches(cap_h),
    )
    tf = cap.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.01)
    tf.margin_right = Inches(0.01)
    tf.margin_top = Inches(0.0)
    tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = caption
    _set_font(r, 8.6, bold=True, color=accent)


def _add_flow_slide(
    prs: Presentation,
    title_text: str,
    subtitle_text: str,
    phases: list[tuple[str, str, str, list[str], RGBColor]],
    snap_label: str,
    images: list[tuple[Path, str, RGBColor]],
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG_LIGHT
    bg.line.fill.background()

    # Header bar
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.92))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    tb_title = slide.shapes.add_textbox(Inches(0.38), Inches(0.08), Inches(12.55), Inches(0.78))
    tf_t = tb_title.text_frame
    tf_t.word_wrap = True
    p0 = tf_t.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title_text
    _set_font(r0, 20.0, bold=True, color=WHITE)

    p1 = tf_t.add_paragraph()
    p1.space_before = Pt(2)
    r1 = p1.add_run()
    r1.text = subtitle_text
    _set_font(r1, 10.6, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1))

    margin_x = 0.32
    gap_w = 0.30
    n = len(phases)
    card_w = (13.333 - 2 * margin_x - (n - 1) * gap_w) / n
    card_top = 1.10
    card_h = 2.48

    for i, (badge, rtag, title, bullets, accent) in enumerate(phases):
        x = margin_x + i * (card_w + gap_w)
        _add_phase_card(slide, x, card_top, card_w, card_h, badge, rtag, title, bullets, accent)
        if i < n - 1:
            _add_arrow(slide, x + card_w + 0.03, card_top + card_h / 2.0 - 0.15, width=0.24, height=0.30)

    # Section label for keyframes
    lbl = slide.shapes.add_textbox(Inches(0.34), Inches(3.72), Inches(12.6), Inches(0.28))
    tf_l = lbl.text_frame
    tf_l.margin_left = tf_l.margin_top = tf_l.margin_bottom = Inches(0)
    pl = tf_l.paragraphs[0]
    rl = pl.add_run()
    rl.text = snap_label
    _set_font(rl, 11.0, bold=True, color=NAVY)

    # Bottom 4 keyframe image cards
    img_gap = 0.22
    img_card_w = (13.333 - 2 * margin_x - 3 * img_gap) / 4.0
    img_card_top = 4.06
    img_card_h = 2.92

    for j, (path, cap, accent) in enumerate(images):
        ix = margin_x + j * (img_card_w + img_gap)
        _add_image_card(slide, ix, img_card_top, img_card_w, img_card_h, path, cap, accent)

    # Footer / Legend strip
    foot = slide.shapes.add_textbox(Inches(0.34), Inches(7.06), Inches(12.65), Inches(0.34))
    tf_f = foot.text_frame
    tf_f.margin_left = tf_f.margin_top = tf_f.margin_bottom = Inches(0)
    pf = tf_f.paragraphs[0]
    pf.alignment = PP_ALIGN.RIGHT
    rf = pf.add_run()
    rf.text = "■ 青：右ロボット（robot0）   ■ ティール：左ロボット（robot1）   ■ 紫：協調受渡し   ■ 緑：精密挿入・完了   ｜   MuJoCo / robosuite"
    _set_font(rf, 9.2, bold=False, color=TEXT_MUTED)


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # -------------------------------------------------------------------------
    # SLIDE 1: Previous version (4指上・親指下)
    # -------------------------------------------------------------------------
    phases_v1 = [
        (
            "Phase 1",
            "右ロボット",
            "把持・水平持上げ",
            [
                "俯瞰カメラ（wide_top）で右デスク上の棒を検出",
                "-Y 端側を 5指 SAC 把持（30.8 N）",
                "水平に持ち上げ、能動姿勢保持で待機",
            ],
            COL_RIGHT,
        ),
        (
            "Phase 2",
            "左ロボット",
            "手元カメラ知覚・軸方向把持",
            [
                "手元カメラ（gripper1）で +Y 端を検出（12,808点）",
                "重心ではなく「端から 60 mm 内側」へ軸方向接近",
                "4指(上)＋親指(下)で軸方向把持（70.2 N）",
            ],
            COL_LEFT,
        ),
        (
            "Phase 3",
            "協調受渡し",
            "解放・退避・空中保持",
            [
                "右ロボットが開手し、真上（+18 cm）＆ -Y へ退避",
                "ロボット同士の干渉ゼロで受渡し完了",
                "左ロボット単独で棒を空中保持（22.8 N）",
            ],
            COL_COOP,
        ),
        (
            "Phase 4",
            "左ロボット",
            "垂直化・穴知覚・搬送",
            [
                "ベース上昇後に Rx(+35°) コサイン SLERP 垂直化",
                "12ステップ滑らか把持ロック（43.6 N）",
                "wide_top で左デスク穴を検出し真上へ搬送",
            ],
            COL_LEFT,
        ),
        (
            "Phase 5",
            "左ロボット",
            "精密アライメント・垂直挿入",
            [
                "直交カメラ（left_front / left_side）視覚サーボ",
                "傾き 0.35°・縁上 15 mm へ収束",
                "初回プローブで一発挿入（71 mm）→ 解放・退避",
            ],
            COL_INSERT,
        ),
    ]
    images_v1 = [
        (RUN_DIR_V1 / "phase2_wrist_cam.png", "① 左手元カメラ（+Y端 12,808点検出）", COL_LEFT),
        (RUN_DIR_V1 / "phase2_handover.png", "② 軸方向受渡し（端から60 mm内側）", COL_COOP),
        (RUN_DIR_V1 / "phase5_aligned.png", "③ 直交カメラ垂直整列（傾き 0.35°）", COL_LEFT),
        (RUN_DIR_V1 / "after.png", "④ 一発挿入完了（誤差0.2 mm・0.01°）", COL_INSERT),
    ]
    _add_flow_slide(
        prs,
        title_text="2台移動式ロボット（Franka + HX5-D20）協調ハンドオーバー＆垂直ペグ挿入フロー",
        subtitle_text="棒：45 × 45 × 360 mm（1/5軽量・約65 g） ｜ 穴クリアランス：1.0 mm ｜ 4指(上)＋親指(下) 軸方向把持版",
        phases=phases_v1,
        snap_label="シミュレーション実行スナップショット（4指上・親指下版・成功報酬 1.0000）",
        images=images_v1,
    )

    # -------------------------------------------------------------------------
    # SLIDE 2: Latest version (親指上・4指下・無駄動作削減版)
    # -------------------------------------------------------------------------
    phases_v2 = [
        (
            "Phase 1",
            "右ロボット",
            "把持・水平持上げ",
            [
                "俯瞰カメラ（wide_top）で右デスク上の棒を検出",
                "-Y 端側を 5指 SAC 把持（30.8 N）",
                "水平に持ち上げ、能動姿勢保持で待機",
            ],
            COL_RIGHT,
        ),
        (
            "Phase 2",
            "左ロボット",
            "最短移動・親指上把持",
            [
                "ベース移動を1回に統合（無駄動作・再配置ゼロ）",
                "手首35°傾けのみで手元カメラ検出（3,259点）",
                "親指(上)＋4指(下)で端から60 mm内側を把持（44.2 N）",
            ],
            COL_LEFT,
        ),
        (
            "Phase 3",
            "協調受渡し",
            "解放・退避・下支え保持",
            [
                "右ロボットが開手し、真上（+18 cm）＆ -Y へ退避",
                "下側の4指が棒を支え、親指が上から押さえて保持",
                "ロボット同士の干渉ゼロでスムーズに受渡し完了",
            ],
            COL_COOP,
        ),
        (
            "Phase 4",
            "左ロボット",
            "一括SLERP垂直化・搬送",
            [
                "Ry(+72°) @ r_down へ1回の滑らか SLERP で垂直化",
                "12ステップ把持ロック（18.9 N）→ 穴をゼロオラクル検出",
                "左デスク穴の真上へ直接搬送（13.6 N 維持）",
            ],
            COL_LEFT,
        ),
        (
            "Phase 5",
            "左ロボット",
            "精密アライメント・一発挿入",
            [
                "直交カメラ視覚サーボ（全20回 13.0 N 一定保持）",
                "傾き 0.21°・ヨー 0.00°・誤差 ±0.5 mm へ収束",
                "初回プローブで一発挿入（71 mm）→ 最終傾き 0.00°",
            ],
            COL_INSERT,
        ),
    ]
    images_v2 = [
        (RUN_DIR_V2 / "phase2_wrist_cam.png", "① 左手元カメラ（35°チルト・3,259点）", COL_LEFT),
        (RUN_DIR_V2 / "phase2_handover.png", "② 親指(上)＋4指(下) 軸方向受渡し", COL_COOP),
        (RUN_DIR_V2 / "phase5_aligned.png", "③ 直交カメラ垂直整列（0.21°・13 N一定）", COL_LEFT),
        (RUN_DIR_V2 / "after.png", "④ 一発挿入完了（誤差0.3 mm・傾き0.00°）", COL_INSERT),
    ]
    _add_flow_slide(
        prs,
        title_text="【改良版】親指(上)＋4指(下) 軸方向把持＆最短動作ハンドオーバーフロー",
        subtitle_text="棒：45 × 45 × 360 mm（1/5軽量・約65 g） ｜ 左ロボット無駄動作削減 ｜ 親指上・4指下で下支え把持 ｜ reward = 1.0000",
        phases=phases_v2,
        snap_label="シミュレーション実行スナップショット（最新：親指上・4指下・最短動作版・最終傾き 0.00°）",
        images=images_v2,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 2-slide PPTX: {OUT_PPTX}")


if __name__ == "__main__":
    build()
