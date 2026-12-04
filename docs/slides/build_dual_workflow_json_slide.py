"""Build a 1-slide 16:9 Japanese PPTX visualizing the Dual-Robot GaP v3 workflow.json."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[2]
RUN_DIR = REPO / "outputs/run_gap_dual_hx5_20261203_033132"
OUT_PPTX = REPO / "docs/slides/dual_robot_workflow_json_ja.pptx"

FONT_JA = "Noto Sans CJK JP"

# Palette (consistent with existing LFO slides)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BG_LIGHT = RGBColor(0xF6, 0xF8, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)

COL_RIGHT = RGBColor(0x1E, 0x5A, 0xA8)   # 右ロボット (arm_id=0)
COL_LEFT = RGBColor(0x0E, 0x7C, 0x7B)    # 左ロボット (arm_id=1)
COL_HAND = RGBColor(0x9A, 0x34, 0x12)    # ハンドシェイク同期 (強調)
COL_SCRIPT = RGBColor(0x47, 0x55, 0x69)  # タスク固有知覚・計算
COL_INSERT = RGBColor(0x2E, 0x7D, 0x32)  # 精密挿入・完了
COL_ABORT = RGBColor(0xB9, 0x1C, 0x1C)   # abort 安全停止
ARROW_COL = RGBColor(0x64, 0x74, 0x8B)
BG_TINT_HAND = RGBColor(0xFF, 0xF7, 0xED)
BG_TINT_DONE = RGBColor(0xEC, 0xFD, 0xF5)


def _font(run, size: float, bold: bool = False, color: RGBColor = TEXT_DARK) -> None:
    run.font.name = FONT_JA
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def _add_node(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    tag: str,
    node_name: str,
    skill_line: str,
    desc: str,
    accent: RGBColor,
    fill_color: RGBColor = WHITE,
    border_pt: float = 1.6,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = fill_color
    box.line.color.rgb = accent
    box.line.width = Pt(border_pt)

    # Top badge strip
    hdr_h = 0.25
    hdr = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left + 0.015), Inches(top + 0.015), Inches(width - 0.03), Inches(hdr_h)
    )
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = accent
    hdr.line.fill.background()
    tf_h = hdr.text_frame
    tf_h.margin_left = Inches(0.06)
    tf_h.margin_right = Inches(0.06)
    tf_h.margin_top = Inches(0.01)
    tf_h.margin_bottom = Inches(0.01)
    tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_h = tf_h.paragraphs[0]
    p_h.alignment = PP_ALIGN.CENTER
    r_h = p_h.add_run()
    r_h.text = tag
    _font(r_h, 8.0, bold=True, color=WHITE)

    # Body text
    tb = slide.shapes.add_textbox(
        Inches(left + 0.05), Inches(top + hdr_h + 0.04), Inches(width - 0.10), Inches(height - hdr_h - 0.07)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = node_name
    _font(r1, 8.8, bold=True, color=TEXT_DARK)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = skill_line
    _font(r2, 7.6, bold=True, color=accent)

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(2)
    r3 = p3.add_run()
    r3.text = desc
    _font(r3, 7.5, bold=False, color=TEXT_MUTED)


def _add_arrow_right(slide, left: float, top: float, width: float = 0.20, height: float = 0.22, color: RGBColor = ARROW_COL) -> None:
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height))
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()


def _add_panel(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    accent: RGBColor,
    lines: list[tuple[str, str]],
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.06
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = accent
    card.line.width = Pt(1.4)

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left + 0.015), Inches(top + 0.015), Inches(width - 0.03), Inches(0.30)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    tf_b = bar.text_frame
    tf_b.margin_left = Inches(0.10)
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_b = tf_b.paragraphs[0]
    r_b = p_b.add_run()
    r_b.text = title
    _font(r_b, 9.8, bold=True, color=WHITE)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.10), Inches(top + 0.36), Inches(width - 0.20), Inches(height - 0.42)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)

    for i, (head, body) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(3 if i > 0 else 0)
        r_head = p.add_run()
        r_head.text = f"• {head}: "
        _font(r_head, 8.6, bold=True, color=TEXT_DARK)
        r_body = p.add_run()
        r_body.text = body
        _font(r_body, 8.4, bold=False, color=TEXT_MUTED)


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG_LIGHT
    bg.line.fill.background()

    # Header banner
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.84))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    tb_t = slide.shapes.add_textbox(Inches(0.35), Inches(0.08), Inches(12.6), Inches(0.42))
    p_t = tb_t.text_frame.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = "2台協調ハンドオーバー＆ペグ挿入の GaP v3 ワークフロー（workflow.json）"
    _font(r_t, 19.5, bold=True, color=WHITE)

    tb_s = slide.shapes.add_textbox(Inches(0.35), Inches(0.49), Inches(12.6), Inches(0.30))
    p_s = tb_s.text_frame.paragraphs[0]
    r_s = p_s.add_run()
    r_s.text = (
        "右ロボット（arm_id=0, 右手 HX5）＋ 左ロボット（arm_id=1, ミラー左手 HX5・ミラー姿勢）"
        "｜10種の lfo_skills 本家をコピーゼロで直接実行｜検証結果: reward = 1.0000"
    )
    _font(r_s, 10.0, bold=False, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Legend strip
    leg_y = 0.92
    legend_items = [
        ("右ロボット (arm_id=0)", COL_RIGHT, 2.25),
        ("左ロボット (arm_id=1)", COL_LEFT, 2.25),
        ("ハンドシェイク同期分岐", COL_HAND, 2.35),
        ("タスク固有知覚・計算 (script)", COL_SCRIPT, 2.85),
        ("精密挿入・完了", COL_INSERT, 2.00),
    ]
    lx = 0.35
    for label, col, step_w in legend_items:
        sw = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx), Inches(leg_y + 0.04), Inches(0.18), Inches(0.15))
        sw.fill.solid()
        sw.fill.fore_color.rgb = col
        sw.line.fill.background()
        tb_l = slide.shapes.add_textbox(Inches(lx + 0.24), Inches(leg_y), Inches(step_w - 0.28), Inches(0.24))
        tf_l = tb_l.text_frame
        tf_l.margin_left = Inches(0.0)
        tf_l.margin_top = Inches(0.02)
        p_l = tf_l.paragraphs[0]
        p_l.alignment = PP_ALIGN.LEFT
        r_l = p_l.add_run()
        r_l.text = label
        _font(r_l, 8.8, bold=True, color=TEXT_DARK)
        lx += step_w

    # =========================================================================
    # ROW 1 (Phase 1 -> Phase 2): Right Desk Grasp -> Left Robot End Perception
    # =========================================================================
    row1_y = 1.26
    row_h = 1.56
    nw1 = 1.64
    gap1 = 0.20

    row1_nodes = [
        ("script (zero-oracle)", "perceive_peg_right", "wide_top RGB-D", "右机の青い棒を検出し\n両ロボット目標を計算", COL_SCRIPT),
        ("右ロボット (arm_id=0)", "r0_approach_dx/dy/dz", "lfo-move-dx/dy/dz", "右デスク前へ\nベース移動", COL_RIGHT),
        ("右ロボット (arm_id=0)", "r0_move_above/grasp", "lfo-bring-nc-nc", "棒の -Y 側上空へ\n接近・下降", COL_RIGHT),
        ("右ロボット (arm_id=0)", "r0_grasp_sac", "lfo-grasp-hx5", "20-DOF SAC 把持\n(active_size.zip)", COL_RIGHT),
        ("右ロボット (arm_id=0)", "r0_lift + handover_xyz", "lfo-bring / move-dx/dz/dy", "持上げ→後方・高所\n(z≈0.90m)へ安全移動", COL_RIGHT),
        ("左ロボット (arm_id=1)", "r1_move + wrist_look", "lfo-move / bring(SLERP)", "ベース移動1回→\n手元カメラ観察姿勢", COL_LEFT),
        ("新設スキル + script", "r1_perceive_end", "lfo-perceive-end-wrist-cam", "棒の +Y 端を検出→\n軸把持姿勢を算出", COL_LEFT),
    ]
    x = 0.35
    for idx, (tag, nname, sk, desc, col) in enumerate(row1_nodes):
        _add_node(slide, x, row1_y, nw1, row_h, tag, nname, sk, desc, col)
        if idx < len(row1_nodes) - 1:
            _add_arrow_right(slide, x + nw1 + 0.02, row1_y + row_h / 2 - 0.11, 0.16, 0.22)
        x += nw1 + gap1

    # Connector arrow from Row 1 end down-left to Row 2 start
    lbl_turn = slide.shapes.add_textbox(Inches(0.35), Inches(2.87), Inches(12.6), Inches(0.24))
    p_turn = lbl_turn.text_frame.paragraphs[0]
    p_turn.alignment = PP_ALIGN.CENTER
    r_turn = p_turn.add_run()
    r_turn.text = "▼  $ref で grasp_point → r1_standoff_pose / r1_axial_grasp_pose を引き継ぎ、Phase 3〜5（協調受渡し・垂直化・精密挿入）へ  ▼"
    _font(r_turn, 8.8, bold=True, color=NAVY)

    # =========================================================================
    # ROW 2 (Phase 2 end -> Phase 5): Handover Handshake -> Reorient -> Insert
    # =========================================================================
    row2_y = 3.16
    row2_nodes = [
        ("左ロボット (arm_id=1)", "r1_standoff → slide", "lfo-bring-nc-nc", "親指上・4指下で\n端部へ軸方向接近", COL_LEFT, WHITE, 1.6),
        ("ハンドシェイク同期", "r1_grasp_axial", "lfo-grasp-axial-hx5", "軸方向把持＆指トルク\n確認 (effort ≥ 5 N)", COL_HAND, BG_TINT_HAND, 2.4),
        ("右ロボット (arm_id=0)", "r0_release → retract", "open / pick / move-dy", "grasped 時のみ開手\n真上+18cm・-Y退避", COL_RIGHT, WHITE, 1.6),
        ("左ロボット (arm_id=1)", "r1_reorient → lock", "bring(SLERP) / axial(lock)", "水平→垂直 SLERP 回転\n＋12step 把持ロック", COL_LEFT, WHITE, 1.6),
        ("左ロボット (arm_id=1)", "perceive_hole → transit", "script / lfo-move-dx/dy/dz", "左机穴を RGB-D 検出\nベースを穴後方へ搬送", COL_LEFT, WHITE, 1.6),
        ("精密視覚サーボ", "r1_align_peg", "lfo-align-peg-camera", "直交2カメラ3軸サーボ\n0.07° / 0.39 mm 収束", COL_INSERT, WHITE, 1.8),
        ("精密挿入・完了", "r1_insert → done", "lfo-insert-nc-pr / pick", "probe 0 一発着底→\n開手・退避 → ✓ done", COL_INSERT, BG_TINT_DONE, 2.2),
    ]
    x = 0.35
    for idx, (tag, nname, sk, desc, col, fc, bpt) in enumerate(row2_nodes):
        _add_node(slide, x, row2_y, nw1, row_h, tag, nname, sk, desc, col, fill_color=fc, border_pt=bpt)
        if idx < len(row2_nodes) - 1:
            acol = COL_HAND if idx == 1 else ARROW_COL
            _add_arrow_right(slide, x + nw1 + 0.02, row2_y + row_h / 2 - 0.11, 0.16, 0.22, color=acol)
        x += nw1 + gap1

    # Conditional branch note below Row 2 (abort path)
    abort_bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.35), Inches(4.82), Inches(12.63), Inches(0.34))
    abort_bar.adjustments[0] = 0.25
    abort_bar.fill.solid()
    abort_bar.fill.fore_color.rgb = RGBColor(0xFE, 0xF2, 0xF2)
    abort_bar.line.color.rgb = COL_ABORT
    abort_bar.line.width = Pt(1.0)
    tf_ab = abort_bar.text_frame
    tf_ab.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_ab = tf_ab.paragraphs[0]
    p_ab.alignment = PP_ALIGN.CENTER
    r_ab1 = p_ab.add_run()
    r_ab1.text = "安全分岐（conditional_edges）:  "
    _font(r_ab1, 8.6, bold=True, color=COL_ABORT)
    r_ab2 = p_ab.add_run()
    r_ab2.text = (
        "r1_grasp_axial が not_grasped なら右ロボットは棒を離さず abort（両腕 stop_arm）へ遷移。"
        "その他すべてのノードも failed / jammed 時は abort で安全停止。"
    )
    _font(r_ab2, 8.4, bold=False, color=TEXT_DARK)

    # =========================================================================
    # BOTTOM 3 PANELS: Skills Summary | 2-Layer Architecture | Visual Results
    # =========================================================================
    pan_y = 5.30
    pan_h = 2.02

    _add_panel(
        slide,
        left=0.35,
        top=pan_y,
        width=4.35,
        height=pan_h,
        title="1. lfo_skills 本家の構成（全10スキル直結・コピーゼロ）",
        accent=COL_RIGHT,
        lines=[
            ("既存汎用スキル (8種)", "lfo-move-dx/dy/dz, lfo-bring-nc-nc, lfo-pick-pc-nc, lfo-grasp-hx5, lfo-align-peg-camera, lfo-insert-nc-pr（すべて arm_id 対応・1台版と完全互換）"),
            ("新設共通スキル (2種)", "lfo-grasp-axial-hx5（軸方向把持＆ロック＋トルク確認）, lfo-perceive-end-wrist-cam（手元カメラ端部知覚）"),
            ("品質チェック", "gap skills check: 16/16 PASS｜workflow.json: 0 errors, 0 warnings"),
        ],
    )

    _add_panel(
        slide,
        left=4.85,
        top=pan_y,
        width=4.15,
        height=pan_h,
        title="2. 2層分離アーキテクチャ（実機・ヒューマノイド移植性）",
        accent=COL_LEFT,
        lines=[
            ("上層 (workflow.json + スキル)", "すべて ctx.tool(...) 経由で動作し MuJoCo 非依存。データ連携は $ref で明示。"),
            ("下層 (DualMobileHX5Connector)", "14ツール（arm_id=0/1）と待機アーム自動保持・SLERP補間を内部で吸収。"),
            ("次のステップへの布石", "Connector を差し替えるだけで、同じ workflow.json を車輪付き双腕ヒューマノイドや実機へそのまま移植可能。"),
        ],
    )

    # Panel 3: Visual thumbnails + metrics
    p3_x, p3_w = 9.15, 3.83
    card3 = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(p3_x), Inches(pan_y), Inches(p3_w), Inches(pan_h))
    card3.adjustments[0] = 0.06
    card3.fill.solid()
    card3.fill.fore_color.rgb = WHITE
    card3.line.color.rgb = COL_INSERT
    card3.line.width = Pt(1.4)

    bar3 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(p3_x + 0.015), Inches(pan_y + 0.015), Inches(p3_w - 0.03), Inches(0.30))
    bar3.fill.solid()
    bar3.fill.fore_color.rgb = COL_INSERT
    bar3.line.fill.background()
    tf_b3 = bar3.text_frame
    tf_b3.margin_left = Inches(0.10)
    tf_b3.vertical_anchor = MSO_ANCHOR.MIDDLE
    r_b3 = tf_b3.paragraphs[0].add_run()
    r_b3.text = "3. 検証結果（左手ミラー＋左Frankaミラー姿勢）"
    _font(r_b3, 9.6, bold=True, color=WHITE)

    before_png = RUN_DIR / "before.png"
    after_png = RUN_DIR / "after.png"
    img_w = 1.72
    img_y = pan_y + 0.38
    if before_png.exists():
        slide.shapes.add_picture(str(before_png), Inches(p3_x + 0.12), Inches(img_y), width=Inches(img_w))
    if after_png.exists():
        slide.shapes.add_picture(str(after_png), Inches(p3_x + 1.98), Inches(img_y), width=Inches(img_w))

    tb_m = slide.shapes.add_textbox(Inches(p3_x + 0.10), Inches(pan_y + 1.70), Inches(p3_w - 0.20), Inches(0.28))
    p_m = tb_m.text_frame.paragraphs[0]
    p_m.alignment = PP_ALIGN.CENTER
    r_m = p_m.add_run()
    r_m.text = "reward = 1.0000 ｜ probe 0 一発挿入 ｜ 2,519 frames"
    _font(r_m, 8.6, bold=True, color=COL_INSERT)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved PPTX: {OUT_PPTX}")


if __name__ == "__main__":
    main()
