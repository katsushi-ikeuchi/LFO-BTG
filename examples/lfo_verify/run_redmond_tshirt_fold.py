"""Zero-Oracle Bimanual T-Shirt Folding with Redmond (NEXTAGE x SEED-Noid + L/R HX5-D20).

Uses ONLY Redmond's onboard head RGB-D camera (`head_cam`) to detect T-shirt keypoints:
  1. Right arm (`robot0`): pinch right sleeve cuff and fold smoothly inward across torso.
  2. Left arm (`robot1`): pinch left sleeve cuff and fold smoothly inward across torso.
  3. Both arms simultaneously: pinch right & left bottom hem corners and fold forward
     onto the shoulder/collar line in a synchronized bimanual half-fold.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import quat2mat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redmond_tshirt_env import RedmondTshirtEnv


def _backproject_mask(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    cam_pos: np.ndarray,
    cam_R_cv: np.ndarray,
) -> np.ndarray:
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    zs = depth[vs, us].astype(np.float64)
    valid = (zs > 0.05) & (zs < 3.5)
    us, vs, zs = us[valid].astype(np.float64), vs[valid].astype(np.float64), zs[valid]
    if len(zs) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=-1)
    return (pts_cam @ cam_R_cv.T) + cam_pos


def _make_pinch_qpos(closed: bool) -> np.ndarray:
    """HX5-D20 20-DOF open vs closed pinch posture."""
    q = np.zeros(20, dtype=np.float64)
    if not closed:
        q[0] = 0.175
        q[1] = -1.745
        q[2] = -0.15
        q[3] = -0.15
        return q
    # Closed pinch: thumb opposes index + middle + ring + pinky cleanly
    q[0] = 0.175
    q[1] = -1.745
    q[2] = -0.58
    q[3] = -0.55
    for f in range(1, 5):
        q[f * 4 + 1] = 0.82
        q[f * 4 + 2] = 0.72
        q[f * 4 + 3] = 0.55
    return q


class RedmondFolder:
    """Dual-arm OSC_POSE + onboard head_cam RGB-D controller for Redmond T-shirt folding."""

    def __init__(self) -> None:
        self._cam_h = 480
        self._cam_w = 640
        c0 = load_controller_config(default_controller="OSC_POSE")
        c1 = load_controller_config(default_controller="OSC_POSE")
        for c in (c0, c1):
            c["kp"] = 240.0
            c["damping_ratio"] = 1.2

        self.env = RedmondTshirtEnv(
            controller_configs=[c0, c1],
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["wide_front", "head_cam"],
            camera_heights=self._cam_h,
            camera_widths=self._cam_w,
            camera_depths=True,
            control_freq=20,
            horizon=6000,
        )
        self._frames_front: list[np.ndarray] = []
        self._hand_cmd = [_make_pinch_qpos(False), _make_pinch_qpos(False)]
        self._hold_target: list[tuple[np.ndarray, np.ndarray] | None] = [None, None]
        self._obs = self.env.reset()

        # Mirrored elbow-out initial posture
        rest_q0 = np.array([-0.24, 0.08, 0.28, -1.42, -0.18, 1.18, -2.35], dtype=np.float64)
        q7m = -1.5 * math.pi - rest_q0[6]
        rest_q1 = np.array([-rest_q0[0], rest_q0[1], -rest_q0[2], rest_q0[3], -rest_q0[4], rest_q0[5], q7m], dtype=np.float64)
        for idx, rq in enumerate([rest_q0, rest_q1]):
            self.env.robots[idx].init_qpos = rq.copy()
            if hasattr(self.env.robots[idx].controller, "initial_joint"):
                self.env.robots[idx].controller.initial_joint = rq.copy()
            for j, val in enumerate(rq):
                jid = self.env.sim.model.joint_name2id(f"robot{idx}_joint{j + 1}")
                self.env.sim.data.qpos[self.env.sim.model.jnt_qposadr[jid]] = float(val)
        self.env.sim.forward()
        for idx in range(2):
            self.env.robots[idx].controller.update(force=True)
            self.env.robots[idx].controller.reset_goal()

        for _ in range(15):
            self._step(None, None, record=False)
        for idx in range(2):
            self._hold_target[idx] = self._get_eef(idx)
        self._capture()

        # Natural palm-down size_cal2 pinch orientation (19 deg tilt so fingertips descend cleanly)
        th = math.radians(19.0)
        ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]], dtype=np.float64)
        self._pinch_R = ry @ np.diag([-1.0, 1.0, -1.0])
        # Exact fingertip midpoint in EE frame (from size_cal2 geometry)
        self._mid_local = [
            np.array([-0.126, +0.016, -0.043], dtype=np.float64),
            np.array([-0.126, -0.016, -0.043], dtype=np.float64),
        ]

    def _ee_for_pinch(self, arm_id: int, pinch_pt: np.ndarray) -> np.ndarray:
        return np.asarray(pinch_pt, dtype=np.float64) - (self._pinch_R @ self._mid_local[int(arm_id)])

    def _get_eef(self, rid: int) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self._obs[f"robot{rid}_eef_pos"], dtype=np.float64).copy()
        mat = quat2mat(np.asarray(self._obs[f"robot{rid}_eef_quat"], dtype=np.float64))
        return pos, mat

    def _capture(self) -> None:
        self._frames_front.append(self._obs["wide_front_image"][::-1].copy())

    def _render_cam(self, cam_name: str, depth: bool = False) -> Any:
        out = self.env.sim.render(width=self._cam_w, height=self._cam_h, camera_name=cam_name, depth=depth)
        if depth:
            rgb, raw_d = out
            return rgb[::-1].copy(), raw_d[::-1].copy()
        return out[::-1].copy()

    def _hold_action(self, rid: int) -> np.ndarray:
        tgt = self._hold_target[rid]
        if tgt is None:
            return np.zeros(6, dtype=np.float64)
        p, m = self._get_eef(rid)
        dp = np.clip((tgt[0] - p) * 5.0, -0.35, 0.35)
        dr = np.clip(orientation_error(tgt[1], m) * 1.4, -0.45, 0.45)
        return np.concatenate([dp, dr])

    def _step(self, a0: np.ndarray | None = None, a1: np.ndarray | None = None, record: bool = True) -> None:
        v0 = self._hold_action(0) if a0 is None else np.asarray(a0, dtype=np.float64)
        v1 = self._hold_action(1) if a1 is None else np.asarray(a1, dtype=np.float64)
        act = np.concatenate([v0, self._hand_cmd[0], v1, self._hand_cmd[1]])
        self._obs, _, _, _ = self.env.step(act)
        if record:
            self._capture()

    def perceive_tshirt_head_cam(self) -> dict[str, Any]:
        """Detect T-shirt 3D point cloud and keypoints using ONLY onboard head_cam RGB-D."""
        sim = self.env.sim
        rgb = self._obs["head_cam_image"][::-1].copy()
        raw_depth = self._obs["head_cam_depth"][::-1]
        if raw_depth.ndim == 3:
            raw_depth = raw_depth[..., 0]
        extent = float(sim.model.stat.extent)
        near = float(sim.model.vis.map.znear) * extent
        far = float(sim.model.vis.map.zfar) * extent
        depth = near / (1.0 - np.clip(raw_depth, 0.0, 0.999999) * (1.0 - near / far))

        cam_id = sim.model.camera_name2id("head_cam")
        img_h, img_w = rgb.shape[:2]
        fovy_rad = math.radians(float(sim.model.cam_fovy[cam_id]))
        f = 0.5 * img_h / math.tan(0.5 * fovy_rad)
        intr = np.array([[f, 0.0, img_w / 2.0], [0.0, f, img_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_pos = np.asarray(sim.data.cam_xpos[cam_id], dtype=np.float64)
        cam_R_cv = np.asarray(sim.data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])

        rgb_i = rgb.astype(np.int16)
        r, g, b = rgb_i[..., 0], rgb_i[..., 1], rgb_i[..., 2]
        mask = (b > 75) & ((b - r) > 30)
        pts = _backproject_mask(mask, depth, intr, cam_pos, cam_R_cv)
        pts = pts[(pts[:, 2] >= self.env.table_height - 0.02) & (pts[:, 2] <= self.env.table_height + 0.12)]
        if len(pts) < 100:
            raise RuntimeError(f"T-shirt not detected in head_cam ({len(pts)} pts)")

        x_lo, x_hi = float(np.percentile(pts[:, 0], 2)), float(np.percentile(pts[:, 0], 98))
        y_lo, y_hi = float(np.percentile(pts[:, 1], 1)), float(np.percentile(pts[:, 1], 99))
        z_surf = float(np.median(pts[:, 2]))

        r_slv = pts[pts[:, 1] <= y_lo + 0.045]
        l_slv = pts[pts[:, 1] >= y_hi - 0.045]
        # Bottom hem is at +X (x_hi), collar/shoulders at -X (x_lo)
        hem_pts = pts[pts[:, 0] >= x_hi - 0.055]
        r_hem = hem_pts[hem_pts[:, 1] <= float(np.percentile(hem_pts[:, 1], 30))]
        l_hem = hem_pts[hem_pts[:, 1] >= float(np.percentile(hem_pts[:, 1], 70))]
        r_hem_y_outer = float(np.percentile(hem_pts[:, 1], 15))
        l_hem_y_outer = float(np.percentile(hem_pts[:, 1], 85))

        kp = {
            "n_pts": int(len(pts)),
            "x_collar": x_lo,
            "x_hem": x_hi,
            "y_right": y_lo,
            "y_left": y_hi,
            "z_surf": z_surf,
            "right_sleeve": np.array([float(np.median(r_slv[:, 0])), y_lo + 0.025, z_surf], dtype=np.float64),
            "left_sleeve": np.array([float(np.median(l_slv[:, 0])), y_hi - 0.025, z_surf], dtype=np.float64),
            "right_hem": np.array([x_hi - 0.020, float(np.median(r_hem[:, 1])), z_surf], dtype=np.float64),
            "left_hem": np.array([x_hi - 0.020, float(np.median(l_hem[:, 1])), z_surf], dtype=np.float64),
            "right_hem_corner": np.array([x_hi - 0.010, r_hem_y_outer, z_surf], dtype=np.float64),
            "left_hem_corner": np.array([x_hi - 0.010, l_hem_y_outer, z_surf], dtype=np.float64),
        }
        print(
            f"[head_cam] T-shirt ({kp['n_pts']} pts): x=[{x_lo:+.3f},{x_hi:+.3f}] y=[{y_lo:+.3f},{y_hi:+.3f}] "
            f"r_slv={kp['right_sleeve'].round(3)} l_slv={kp['left_sleeve'].round(3)}"
        )
        return kp

    def move_arm(self, rid: int, tpos: np.ndarray, tmat: np.ndarray, n_steps: int = 45) -> None:
        start_p, _ = self._get_eef(rid)
        for k in range(1, n_steps + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * k / float(n_steps))
            wp = (1.0 - a) * start_p + a * tpos
            p, m = self._get_eef(rid)
            dp = np.clip((wp - p) * 6.0, -0.45, 0.45)
            dr = np.clip(orientation_error(tmat, m) * 1.8, -0.55, 0.55)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        for _ in range(8):
            p, m = self._get_eef(rid)
            dp = np.clip((tpos - p) * 6.0, -0.35, 0.35)
            dr = np.clip(orientation_error(tmat, m) * 1.8, -0.45, 0.45)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        self._hold_target[rid] = (tpos.copy(), tmat.copy())

    def move_arc(self, rid: int, target_ee: np.ndarray, tmat: np.ndarray, arc_height_m: float = 0.13, n_steps: int = 55) -> None:
        start_p, _ = self._get_eef(rid)
        for k in range(1, n_steps + 1):
            u = k / float(n_steps)
            a = 0.5 - 0.5 * math.cos(math.pi * u)
            wp = (1.0 - a) * start_p + a * target_ee
            wp[2] += arc_height_m * math.sin(math.pi * u)
            p, m = self._get_eef(rid)
            dp = np.clip((wp - p) * 6.0, -0.45, 0.45)
            dr = np.clip(orientation_error(tmat, m) * 1.8, -0.55, 0.55)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        for _ in range(10):
            p, m = self._get_eef(rid)
            dp = np.clip((target_ee - p) * 6.0, -0.35, 0.35)
            dr = np.clip(orientation_error(tmat, m) * 1.8, -0.45, 0.45)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        self._hold_target[rid] = (target_ee.copy(), tmat.copy())

    def move_both_arms(self, tp0: np.ndarray, tp1: np.ndarray, tmat: np.ndarray, arc_height_m: float = 0.0, n_steps: int = 55) -> None:
        s0, _ = self._get_eef(0)
        s1, _ = self._get_eef(1)
        for k in range(1, n_steps + 1):
            u = k / float(n_steps)
            a = 0.5 - 0.5 * math.cos(math.pi * u)
            w0 = (1.0 - a) * s0 + a * tp0
            w1 = (1.0 - a) * s1 + a * tp1
            if arc_height_m > 0.0:
                dz = arc_height_m * math.sin(math.pi * u)
                w0[2] += dz
                w1[2] += dz
            p0, m0 = self._get_eef(0)
            p1, m1 = self._get_eef(1)
            a0 = np.concatenate([np.clip((w0 - p0) * 6.0, -0.45, 0.45), np.clip(orientation_error(tmat, m0) * 1.8, -0.55, 0.55)])
            a1 = np.concatenate([np.clip((w1 - p1) * 6.0, -0.45, 0.45), np.clip(orientation_error(tmat, m1) * 1.8, -0.55, 0.55)])
            self._step(a0=a0, a1=a1, record=True)
        for _ in range(25):
            p0, m0 = self._get_eef(0)
            p1, m1 = self._get_eef(1)
            if np.linalg.norm(tp0 - p0) < 0.015 and np.linalg.norm(tp1 - p1) < 0.015:
                break
            a0 = np.concatenate([np.clip((tp0 - p0) * 6.0, -0.45, 0.45), np.clip(orientation_error(tmat, m0) * 1.8, -0.45, 0.45)])
            a1 = np.concatenate([np.clip((tp1 - p1) * 6.0, -0.45, 0.45), np.clip(orientation_error(tmat, m1) * 1.8, -0.45, 0.45)])
            self._step(a0=a0, a1=a1, record=True)
        self._hold_target[0] = (tp0.copy(), tmat.copy())
        self._hold_target[1] = (tp1.copy(), tmat.copy())

    def set_hand(
        self,
        rid: int,
        closed: bool,
        pinch_pt: np.ndarray | None = None,
        radius_m: float = 0.055,
        max_verts: int = 2,
        hinge_axis: str = "x",
    ) -> None:
        q_start = self._hand_cmd[rid].copy()
        q_tgt = _make_pinch_qpos(closed)
        for k in range(1, 13):
            alpha = k / 12.0
            self._hand_cmd[rid] = (1.0 - alpha) * q_start + alpha * q_tgt
            self._step(None, None, record=(k % 2 == 0))
        if closed and pinch_pt is not None:
            n_v = self.env.engage_cloth_pinch(
                rid, pinch_pt, radius_m=radius_m, max_verts=max_verts, hinge_axis=hinge_axis
            )
            print(f"  [arm {rid}] hinge-pinched cloth ({n_v} vertices, axis={hinge_axis}) at {pinch_pt.round(3)}")
        elif not closed:
            self.env.release_cloth_pinch(rid)
        for _ in range(6):
            self._step(None, None, record=True)

    def set_both_hands(
        self,
        closed: bool,
        pt0: np.ndarray | None = None,
        pt1: np.ndarray | None = None,
        radius_m: float = 0.085,
        max_verts: int = 4,
        hinge_axis: str = "y",
    ) -> None:
        qs0, qs1 = self._hand_cmd[0].copy(), self._hand_cmd[1].copy()
        qt = _make_pinch_qpos(closed)
        for k in range(1, 13):
            alpha = k / 12.0
            self._hand_cmd[0] = (1.0 - alpha) * qs0 + alpha * qt
            self._hand_cmd[1] = (1.0 - alpha) * qs1 + alpha * qt
            self._step(None, None, record=(k % 2 == 0))
        if closed and pt0 is not None and pt1 is not None:
            n0 = self.env.engage_cloth_pinch(0, pt0, radius_m=radius_m, max_verts=max_verts, hinge_axis=hinge_axis)
            n1 = self.env.engage_cloth_pinch(1, pt1, radius_m=radius_m, max_verts=max_verts, hinge_axis=hinge_axis)
            print(f"  [bimanual] hinge-pinched both hem corners (r0={n0}v, r1={n1}v, axis={hinge_axis})")
        elif not closed:
            self.env.release_cloth_pinch(0)
            self.env.release_cloth_pinch(1)
        for _ in range(8):
            self._step(None, None, record=True)

    def run_fold(self, out_dir: Path) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        m_init = self.env.compute_fold_metrics()
        print("Initial T-shirt:", m_init)
        imageio.imwrite(out_dir / "before.png", self._frames_front[0])
        imageio.imwrite(out_dir / "before_top.png", self._render_cam("top_view", depth=False))

        kp = self.perceive_tshirt_head_cam()
        z_tbl = self.env.table_height
        home0 = self._hold_target[0][0].copy()
        home1 = self._hold_target[1][0].copy()

        # --- Fold 1 (Phase 2): Right Arm folds Right Sleeve flat inward (-Y -> +Y) ---
        print("\n[Step 1] Right arm (robot0) folding right sleeve flat inward...")
        y_torso_r = float(kp["right_hem"][1]) - 0.045
        y_slv_r = float(kp["y_right"])
        y_place_r = y_torso_r + 0.80 * (y_torso_r - y_slv_r)
        rs = kp["right_sleeve"].copy()
        rs[1] = y_slv_r + 0.012
        rs[2] = z_tbl + 0.010
        rs_ee = self._ee_for_pinch(0, rs)
        rs_place = np.array([rs[0] + 0.020, y_place_r, z_tbl + 0.010], dtype=np.float64)
        rs_place_ee = self._ee_for_pinch(0, rs_place)

        self.move_arm(0, rs_ee + np.array([0.0, 0.0, 0.12]), self._pinch_R, n_steps=24)
        self.move_arm(0, rs_ee, self._pinch_R, n_steps=18)
        self.set_hand(0, True, rs, radius_m=0.055, max_verts=2, hinge_axis="x")
        self.move_arc(0, rs_place_ee, self._pinch_R, arc_height_m=0.075, n_steps=40)
        self.set_hand(0, False)
        self.move_arm(0, rs_place_ee + np.array([0.0, 0.0, 0.14]), self._pinch_R, n_steps=18)
        self.move_arm(0, home0, self._pinch_R, n_steps=20)

        # --- Fold 2 (Phase 3): Left Arm folds Left Sleeve flat inward (+Y -> -Y) ---
        print("\n[Step 2] Left arm (robot1) folding left sleeve flat inward...")
        y_torso_l = float(kp["left_hem"][1]) + 0.045
        y_slv_l = float(kp["y_left"])
        y_place_l = y_torso_l + 0.80 * (y_torso_l - y_slv_l)
        ls = kp["left_sleeve"].copy()
        ls[1] = y_slv_l - 0.012
        ls[2] = z_tbl + 0.010
        ls_ee = self._ee_for_pinch(1, ls)
        ls_place = np.array([ls[0] + 0.020, y_place_l, z_tbl + 0.010], dtype=np.float64)
        ls_place_ee = self._ee_for_pinch(1, ls_place)

        self.move_arm(1, ls_ee + np.array([0.0, 0.0, 0.12]), self._pinch_R, n_steps=24)
        self.move_arm(1, ls_ee, self._pinch_R, n_steps=18)
        self.set_hand(1, True, ls, radius_m=0.055, max_verts=2, hinge_axis="x")
        self.move_arc(1, ls_place_ee, self._pinch_R, arc_height_m=0.075, n_steps=40)
        self.set_hand(1, False)
        self.move_arm(1, ls_place_ee + np.array([0.0, 0.0, 0.14]), self._pinch_R, n_steps=18)
        self.move_arm(1, home1, self._pinch_R, n_steps=20)

        m_sleeves = self.env.compute_fold_metrics()
        print("After sleeves folded:", m_sleeves)

        # --- Re-perceive from head_cam before bimanual half-fold ---
        kp2 = self.perceive_tshirt_head_cam()

        # --- Fold 3 (Phase 4): Bimanual Synchronized Bottom-to-Top Half-Fold (+X hem -> -X collar) ---
        print("\n[Step 3] Bimanual synchronized half-fold (bottom hem +X -> collar -X)...")
        rh = kp2["right_hem_corner"].copy()
        lh = kp2["left_hem_corner"].copy()
        rh[2] = z_tbl + 0.010
        lh[2] = z_tbl + 0.010
        rh_ee = self._ee_for_pinch(0, rh)
        lh_ee = self._ee_for_pinch(1, lh)

        x_tgt = kp2["x_collar"] - 0.015
        # Keep palm clear of table collision (ee_p rests at z=0.555 at pinch; +0.060 places cloth at ~0.515 with zero table-friction braking)
        rh_place = np.array([x_tgt, rh[1], z_tbl + 0.060], dtype=np.float64)
        lh_place = np.array([x_tgt, lh[1], z_tbl + 0.060], dtype=np.float64)
        rh_place_ee = self._ee_for_pinch(0, rh_place)
        lh_place_ee = self._ee_for_pinch(1, lh_place)

        self.move_both_arms(rh_ee + np.array([0.0, 0.0, 0.14]), lh_ee + np.array([0.0, 0.0, 0.14]), self._pinch_R, n_steps=28)
        self.move_both_arms(rh_ee, lh_ee, self._pinch_R, n_steps=20)
        self.set_both_hands(True, rh, lh, radius_m=0.065, max_verts=3, hinge_axis="y")
        self.move_both_arms(rh_place_ee, lh_place_ee, self._pinch_R, arc_height_m=0.11, n_steps=58)
        for _ in range(6):
            self._step(None, None, record=True)
        self.set_both_hands(False)
        self.move_both_arms(rh_place_ee + np.array([0.0, 0.0, 0.16]), lh_place_ee + np.array([0.0, 0.0, 0.16]), self._pinch_R, n_steps=20)
        self.move_both_arms(home0, home1, self._pinch_R, n_steps=24)

        # Let fabric settle flat for 15 steps
        for _ in range(15):
            self._step(None, None, record=True)

        m_final = self.env.compute_fold_metrics()
        success = self.env._check_success()

        imageio.imwrite(out_dir / "after.png", self._frames_front[-1])
        imageio.imwrite(out_dir / "after_top.png", self._render_cam("top_view", depth=False))
        imageio.mimsave(out_dir / "run_video.mp4", self._frames_front, fps=20)

        print("\n=== Redmond T-Shirt Folding Summary ===")
        print(f"Initial : x={m_init['x_span_m']*100:.1f}cm  y={m_init['y_span_m']*100:.1f}cm  area_ratio=1.00")
        print(f"Sleeves : x={m_sleeves['x_span_m']*100:.1f}cm  y={m_sleeves['y_span_m']*100:.1f}cm  area_ratio={m_sleeves['area_ratio']:.2f}")
        print(f"Final   : x={m_final['x_span_m']*100:.1f}cm  y={m_final['y_span_m']*100:.1f}cm  area_ratio={m_final['area_ratio']:.2f}")
        print(f"Success : {success}")
        print(f"Video   : {out_dir / 'run_video.mp4'} ({len(self._frames_front)} frames)")
        return {"success": success, "init": m_init, "sleeves": m_sleeves, "final": m_final, "out_dir": str(out_dir)}

    def close(self) -> None:
        self.env.close()


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = repo / "outputs" / f"run_redmond_tshirt_fold_{ts}"
    folder = RedmondFolder()
    try:
        folder.run_fold(out_dir)
    finally:
        folder.close()


if __name__ == "__main__":
    main()
