# 引継ぎメモ：2台移動式 Franka + 20自由度 HX5-D20 協調ハンドオーバー＆垂直ペグ挿入

- **作成日**: 2026-12-02
- **ワークスペース**: `/home/ikeuchi/LFO`
- **Python 環境**: `.venv/bin/python`（MuJoCo オフスクリーン描画は `MUJOCO_GL=egl` を付与）
- **チャット名**: `dual robot mujoco プラットフォーム`

---

## 1. 用語・ロボット呼称ルール（重要）
ユーザー指定により、以降は以下のように統一して呼称すること：
- **右ロボット** = `robot0`（右デスク `y = -0.50 m` 側、棒を持ち上げて受け渡す側）
- **左ロボット** = `robot1`（左デスク `y = +0.50 m` 側、手元カメラで端部を知覚し軸方向把持→左デスクの穴へ挿入する側）

---

## 2. 最新の到達状態（完全成功）
- **棒の仕様**: `45 × 45 × 360 mm`（初期 240 mm の 1.5 倍 / 480 mm の 0.75 倍）、密度 **1/5**（`450 → 90 kg/m³`, 約 65 g）
- **穴の仕様**: `46 × 46 × 60 mm`（クリアランス **1.0 mm**、片側 ±0.5 mm）
- **最新ベスト実行結果**（親指上・4指下 軸方向把持＆最短動作版）:
  - `task_success`: **`True`（`reward = 1.0000`）**
  - `peg_final_pos`: **`[+0.0002, +0.4997, +0.6899] m`**（理論値 `[0.000, 0.500, 0.6900] m`、誤差 **0.3 mm**）
  - `peg_final_tilt`: **`0.00°`**
  - **Phase 1（右ロボット）**: `wide_top` 知覚 → `-Y` 側を `grasp_sac`（`30.78 N`）で把持 → 水平持上げ・能動姿勢保持
  - **Phase 2（左ロボット）**: ベース移動 **1回のみ** → `r_axial_thumb_up` から手首 `35°` チルトのみで **手元カメラ（`gripper1_gripper_cam`）** 検出（3,259 点） → 重心ではなく **端から 60 mm 内側** へ最短経路で軸方向スライドイン → **親指が上・4指が下**（`r_axial_thumb_up`）で軸方向把持（`44.24 N`）
  - **Phase 3（協調受渡し）**: 右ロボット開手・真上 `+18 cm`＆`-Y` 退避 → 干渉ゼロで受渡し
  - **Phase 4（左ロボット）**: `Ry(+72°) @ r_down` へ1回の滑らか SLERP 垂直化＋12ステップ把持ロック（`18.85 N`） → `wide_top` で左デスク穴検出 → 左デスクへ搬送（`13.56 N`）
  - **Phase 5（左ロボット）**: 直交カメラ（`left_front` / `left_side`）減衰視覚サーボ（全20回 `13.0 N` 一定保持、`tilt = 0.21°`, `yaw = 0.00°`, `err = (-0.50, +0.50) mm`） → **初回プローブ（`probe 0`）で一発挿入（`71.1 mm`, `hit_rim = False`）** → 開手・退避

---

## 3. 実行コマンド
```bash
# 最新推奨設定（棒長 360 mm・重量 1/5・親指上/4指下 軸方向把持・滑らか動画録画）
MUJOCO_GL=egl .venv/bin/python examples/lfo_verify/run_dual_hx5_handover_peg_in_hole.py --peg-length 0.360

# 既存の1ロボット版ベースライン（後方互換性を完全維持）
MUJOCO_GL=egl .venv/bin/python examples/lfo_verify/run_gap_two_desk_hx5_peg_in_hole.py
```

---

## 4. 主要コードファイル
| ファイル | 役割・主な変更点 |
| :--- | :--- |
| `examples/lfo_verify/two_desk_dual_mobile_env.py` | 2台移動式 Franka + 20-DOF HX5-D20 環境（`TwoDeskDualMobilePegEnv`, `action_dim = 52`）。`peg_density=90.0`（1/5軽量）をデフォルト設定。`is_peg_seated()` は任意の棒長に対応するため棒の下端 XY と傾き（`< 3.0°`）で判定。`_is_peg_clamped()` は厳密集合一致に修正済み。 |
| `examples/lfo_verify/run_dual_hx5_handover_peg_in_hole.py` | 2台協調ハンドオーバー＆垂直ペグ挿入コントローラ（`DualHX5HandoverRunner`）。`--peg-length` CLI 引数対応。全ステップ録画（`rec_stride=1`）＋コサイン補間 SLERP（`movel_smooth_ori`）で滑らかな動画を生成。力覚スパイラル探索（`insert_peg_r1`、13点）をスキルとして保持。 |
| `lfo_skills/skills/lfo-align-peg-camera/scripts/align_peg_camera.py` | ゼロオラクル直交2カメラ（`left_front` / `left_side`）点群抽出・面フィット（`C = M_f + M_s - P_corner`）共通モジュール。 |

---

## 5. 主な実行出力（動画・キーフレーム）
| バージョン | 出力ディレクトリ | 特徴 |
| :--- | :--- | :--- |
| **最新：360 mm・1/5軽量・親指上/4指下・最短動作版** | `outputs/run_dual_hx5_handover_20261202_071736/` | **`reward=1.0000`, `tilt=0.00°`, 誤差 `0.3 mm`**, 一発挿入（1,998フレーム） |
| 360 mm・1/5軽量・4指上/親指下版 | `outputs/run_dual_hx5_handover_20261202_051733/` | `reward=1.0000`, `tilt=0.01°`, 誤差 `0.2 mm`, 一発挿入（1,922フレーム） |
| 480 mm（2倍長）・横把持版 | `outputs/run_dual_hx5_handover_20261202_042104/` | 一発挿入（`63.0 mm`）、ロボット間隔十分（1,376フレーム） |
| 240 mm（初期長）・横把持版 | `outputs/run_dual_hx5_handover_20261201_133306/` | `reward=1.0000`, `tilt=0.32°`（ロボット間が近接） |

---

## 6. 作成済みスライド資料（`docs/slides/`）
すべて `.venv` の `python-pptx==1.0.2` で生成し、LibreOffice + `pdftoppm` で視覚確認済み：
1. **2台協調ハンドオーバー＆ペグ挿入フロー図（全2枚）**
   - `docs/slides/dual_robot_handover_flow_ja.pptx`
   - Slide 1：4指上・親指下版 / Slide 2：改良版（親指上・4指下＆最短動作版）
   - 生成スクリプト: `docs/slides/build_dual_handover_flow_slide.py`
2. **穴の縁検出アルゴリズム＆力覚スパイラル探索（全2枚）**
   - `docs/slides/hole_rim_and_spiral_search_ja.pptx`
   - Slide 1：ゼロオラクル RGB-D 穴縁検出（`perceive_hole` + `align_peg_camera`）
   - Slide 2：縁接触検出＆同心六角スパイラル探索（`insert_peg_r1`, 計13点）
   - 生成スクリプト: `docs/slides/build_hole_rim_and_search_slides.py`
3. **CaP vs. GaP vs. LfO 比較表スライド（1枚）**
   - `docs/slides/cap_gap_comparison_slide_ja.pptx`
4. **Graph-as-Policies (GaP) 概要スライド（1枚）**
   - `docs/slides/gap_overview_ja.pptx`

---

## 7. 重要なデバッグ知見（再発防止メモ）
- **待機アームの垂れ防止**: 非動作側ロボットは `_hold_target[rid]` で能動姿勢保持すること。
- **手元カメラ観察時の肘ブランチ**: `r_axial_thumb_up` へ移る前に `r_handover` 系の大きな回転を挟むと逆の肘ブランチに入り X 到達不能になる。`r_axial_thumb_up` からの小さなチルト（`Rx(+35°)`）で観察すること。
- **左デスクでのベース位置**: 左ロボットのベースが `x > -0.54` まで前進すると、黒いベース柱が `left_front` カメラの箱領域に映り込んで誤検出する。`x <= -0.56` を維持すること。
- **ホバー高さ（`hover_clearance = 0.015`）**: 側面カメラの 5% パーセンタイル `tip_z` は実底面より約 7 mm 高く出るため、ホバー高度を `15 mm` に確保してアライメント中の縁擦れを防ぐこと。
- **挿入時の目標姿勢引き継ぎ**: `align_peg_camera_r1` から `insert_peg_r1` へは実測 `r_cur` ではなく目標 `r_cmd` を渡すこと（挿入開始時の姿勢垂れ防止）。
- **高速物理テスト**: カメラ描画なし（`has_offscreen_renderer=False, use_camera_obs=False`）なら約 10 秒で物理検証可能（フル動画版は約 2〜2.5 分）。

---

## 8. ミーティング後の次ステップ候補
- 箱の位置オフセット・回転（`--box-dx`, `--box-dy`, `--box-yaw`）を与えた汎化テスト
- わざと `1–2 mm` ずらして力覚スパイラル探索（`probe 1〜12`）が発動するデモ動画の収録
- `run_dual_hx5_handover_peg_in_hole.py` のワークフローを LfO / GaP の `workflow.json` グラフ形式へ統合
