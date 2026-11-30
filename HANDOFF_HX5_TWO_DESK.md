# 引継ぎメモ：2机 Mobile Franka + Robotis HX5-D20 Peg-in-Hole（GaP v3 / ゼロオラクル）

- **更新日時**：2026-11-30
- **ワークスペース**：`/home/ikeuchi/UCB`（Python: `.venv/bin/python`）
- **ステータス**：**完全成功・再現確認済み**（`exit_status = success`, `task_success = True`, `reward = 1.0000`）

---

## 1. 達成済みの成果概要

1. **Robotis HX5-D20 5本指ハンドの統合**
   - `size_cal2.py` と同一の URDF（`/home/ikeuchi/flower/calvin_env/data/panda_hx5/panda_hx5_right.urdf`）、9種の STL メッシュ、Franka 接続（`panda_hand -> hx5_d20_right_base`, `xyz="0 0 0", rpy="0 -pi/2 0"`）を MuJoCo / robosuite グリッパとして実装・登録（`examples/lfo_verify/robotis_hx5_gripper.py`）。
   - 指関節上限を `0.82 rad` とし、親指の腹と 4 本指の指先の腹が正面から対向して把持するよう調整（過度な丸まりによる指背押し出しを解消）。

2. **LfO 把持スキル `lfo-grasp-hx5` の新設**
   - `lfo_skills/skills/lfo-grasp-hx5/`（`SKILL.md` + `scripts/grasp_size_cal2.py`）を作成。
   - `/home/ikeuchi/robotis/grasp/grasp_agents/active_size/active_size.zip`（`policy.pth`）から学習済み SAC アクター（`64 -> 256 -> 256 -> 2`）を純粋 PyTorch でロードして閉ループ実行。
   - `gap skills check`：**13/13 PASS, 0 WARN, 0 FAIL**。

3. **シミュレーション環境の拡張（後方互換あり）**
   - `examples/lfo_verify/two_desk_mobile_env.py` をパラメータ化（`peg_width_m`, `peg_length_m`, `hole_clearance_m`）。
   - **HX5-D20 実験仕様**：
     - 角棒：**45 × 45 × 240 mm**（従来の 1.5 倍太さ・2 倍長さ。45 mm は `active_size.zip` 学習範囲 40〜60 mm の中央、240 mm 長さで上半分把持時に小指下 >100 mm を確保）
     - 角穴：**46 × 46 × 深さ 60 mm**（クリアランス **1.0 mm** 維持、片側 0.5 mm）
     - 左机に直交近接 RGB-D カメラ `left_front`（`+X` 水平視）と `left_side`（`+Y` 水平視）を追加（オンデマンド描画）。
   - 既存の Panda パラレルグリッパ版（30×30×120 mm → 31 mm 穴、`reward = 1.0000`）はデフォルト引数で完全互換。

4. **ゼロオラクル・カメラ姿勢検知＆閉ループ補正（`align_peg_pose_hx5.py`）**
   - 左机直上で `left_front` + `left_side` の RGB-D 点群から、小指より下の `+X` / `+Y` 平面に対する最小二乗平面フィッティングと正面フィルタ付きサブピクセル平均を実施。
   - **手首（傾き・Yaw・Y・Z）＋移動台車（X）の協調ビジュアルサーボ**（減衰付き積分制御＋アンチワインドアップ）により、初期 `傾き 16.79° / Yaw -14.00°` → 挿入直前 **`傾き 0.02° / Yaw -0.01°`・先端誤差 `< 0.5 mm`** まで自動補正。

5. **フル GaP v3 ワークフロー検証結果**
   - `gap run examples/lfo_verify/graph_two_desk_hx5_peg_in_hole --validate-only`：**`OK: 0 errors, 0 warning(s)`**
   - 最新実行（`outputs/run_gap_two_desk_hx5_20261130_053707`）：
     - 右机棒検出誤差：**2.9 mm** / 左机穴検出誤差：**3.7 mm**（完全ゼロオラクル）
     - 挿入：初回プローブ（Probe 0）で縁接触なし（`hit_rim = False`）のまま `48.5 mm` 進入 → 緩めガイドスリーブ＋対称開放で 60 mm 底へ着底
     - 最終棒位置：**`[0.0004, 0.5004, 0.6299]`**（理論着底 `[0.000, 0.500, 0.6300]`、誤差 **0.4 mm / 0.1 mm**）
     - 最終棒姿勢：**`GT tilt = 0.01°, GT yaw = +0.17°`**
     - **`exit_status = success` / `task_success = True (reward = 1.0000)`**

---

## 2. 主要ファイル一覧

| 種別 | パス |
|---|---|
| 環境（2机・移動Franka・パラメータ化） | `examples/lfo_verify/two_desk_mobile_env.py` |
| HX5-D20 グリッパ生成・登録 | `examples/lfo_verify/robotis_hx5_gripper.py` |
| HX5 2机実験 実行スクリプト & コネクタ | `examples/lfo_verify/run_gap_two_desk_hx5_peg_in_hole.py` |
| HX5 GaP v3 ワークフロー定義 | `examples/lfo_verify/graph_two_desk_hx5_peg_in_hole/workflow.json` |
| 右机 棒検出（ゼロオラクル） | `examples/lfo_verify/graph_two_desk_hx5_peg_in_hole/scripts/perceive_peg_hx5.py` |
| 左机 穴検出（ゼロオラクル） | `examples/lfo_verify/graph_two_desk_hx5_peg_in_hole/scripts/perceive_hole_hx5.py` |
| 把持中 姿勢検知＆閉ループ補正 | `examples/lfo_verify/graph_two_desk_hx5_peg_in_hole/scripts/align_peg_pose_hx5.py` |
| 挿入スキル実装 | `examples/lfo_verify/graph_two_desk_hx5_peg_in_hole/scripts/lfo/insert_and_seat.py` |
| LfO 把持スキル（`lfo-grasp-hx5`） | `lfo_skills/skills/lfo-grasp-hx5/SKILL.md` & `scripts/grasp_size_cal2.py` |
| Panda版 2机実験（既存成功版） | `examples/lfo_verify/run_gap_two_desk_peg_in_hole.py` & `graph_two_desk_peg_in_hole/workflow.json` |

---

## 3. 主要な出力物（動画・画像）

- **最新成功ラン（フル動画・前後画像）**：
  - `outputs/run_gap_two_desk_hx5_20261130_053707/run_video.mp4`（1752 フレーム）
  - `outputs/run_gap_two_desk_hx5_20261130_053707/before.png`
  - `outputs/run_gap_two_desk_hx5_20261130_053707/after.png`
- **挿入直前の姿勢チェック画像（補正前 vs 挿入直前）**：
  - 2×2 比較サマリ：`outputs/hx5_pose_check/pose_check_before_after.png`
  - 個別：`outputs/hx5_pose_check/{before,after}_{left_front,left_side}.png`
- **ハンド把持クローズアップデモ**：
  - `outputs/hx5_hand_demo/hx5_pad_grasp_demo.mp4`
  - `outputs/hx5_hand_demo/hx5_pad_grasp_lifted_side.png`（指先対向把持の断面確認）

---

## 4. 再現コマンド

```bash
cd /home/ikeuchi/UCB

# 1. LfOスキル & GaPワークフロー検証
GAP_SKILLS_PATH=/home/ikeuchi/UCB/lfo_skills .venv/bin/gap skills check
GAP_SKILLS_PATH=/home/ikeuchi/UCB/lfo_skills .venv/bin/gap run examples/lfo_verify/graph_two_desk_hx5_peg_in_hole --validate-only

# 2. HX5-D20 2机 Peg-in-Hole フル実験実行（約50秒）
MUJOCO_GL=egl GAP_SKILLS_PATH=/home/ikeuchi/UCB/lfo_skills \
  .venv/bin/python examples/lfo_verify/run_gap_two_desk_hx5_peg_in_hole.py
```

---

## 5. ハマりポイント・技術メモ（今後の参考）

- **指の閉じすぎ注意**：`active_size.zip` の指角上限を `1.15〜1.25 rad` にすると指が丸まりきって指背で棒を押し出す。`0.82 rad` 付近が親指–4本指の腹同士の対向把持になる。
- **垂直挿入時の作業領域**：左机での台車位置は `x = hx - 0.68 m, z = 0.42 m` が最適（`z = 0.24` だと肘が机端に当たり、`z = 0.52` だと下向き Z リーチ限界 `0.701 m` に達する）。
- **アーム X リーチ限界の回避**：垂直手首姿勢の Panda は X 伸縮余裕が小さいため、精密 X 位置決めは移動台車（`base.move_delta(dx)`）に任せると傾き・Yaw を乱さずにサブミリ収束する。
- **IDE inotify 警告対策済み**：`/etc/sysctl.conf` に `fs.inotify.max_user_watches=524288` を反映済み、かつ `.vscode/settings.json` で `outputs/**` を監視除外済み。

---

## 6. 次に進められること（任意）

- `workflow_ppt_half.png` と同様に、HX5-D20 版（`align_peg_pose`・`lfo-grasp-hx5` 込み）のスライド用フローチャート図を生成する。
- 棒の初期配置位置・向きをランダム化した複数シードでの成功率ベンチマークを実行する。
- `align_peg_pose_hx5.py` を汎用 LfO スキル（例：`lfo-align-peg-camera`）として `lfo_skills/` にパッケージ化する。
