"""Dual-Robot Mobile Franka + Robotis HX5-D20 Handover & Vertical Peg-in-Hole.

Task sequence (zero-oracle RGB-D perception throughout):
  1. Robot 0 perceives the horizontal blue peg on Right Desk, approaches, grasps
     its -Y half from the side with the trained 20-DOF SAC policy (active_size.zip),
     and lifts it straight up horizontally into the handover zone.
  2. Robot 1 perceives the held peg's free +Y end, approaches from the +Y side
     with its HX5-D20 hand turned sideways (fingers pointing along -Y, palm facing
     the peg's end-cap), slides axially onto the peg's end, and grasps it with its
     20-DOF HX5-D20 hand.
  3. Robot 0 smoothly opens its hand and retracts toward Right Desk.
  4. Robot 1 performs a smooth 90-deg wrist rotation (R_handover -> R_down) so the
     peg points straight down (-Z) from its hand, perceives the Left Desk hole,
     aligns the peg using zero-oracle orthogonal cameras (left_front + left_side),
     and inserts the peg straight down from above into the 46x46x60 mm hole.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.utils.camera_utils import get_real_depth_map
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import mat2quat, quat2mat
from scipy.spatial.transform import Rotation as R, Slerp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "lfo_skills/skills/lfo-grasp-hx5/scripts"))
sys.path.insert(0, str(REPO_ROOT / "lfo_skills/skills/lfo-align-peg-camera/scripts"))

import robotis_hx5_gripper  # noqa: E402, F401
from two_desk_dual_mobile_env import TwoDeskDualMobilePegEnv  # noqa: E402
from grasp_size_cal2 import _get_actor  # noqa: E402
from align_peg_camera import _estimate_pose, _extract_cam_clouds  # noqa: E402


def _quat_xyzw_to_wxyz_dict(q_xyzw: np.ndarray) -> dict[str, float]:
    return {"w": float(q_xyzw[3]), "x": float(q_xyzw[0]), "y": float(q_xyzw[1]), "z": float(q_xyzw[2])}


def _backproject_mask(mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, cam_pos: np.ndarray, cam_R_cv: np.ndarray) -> np.ndarray:
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    zs = depth[vs, us].astype(np.float64)
    valid = (zs > 0.05) & (zs < 5.0)
    us, vs, zs = us[valid].astype(np.float64), vs[valid].astype(np.float64), zs[valid]
    if len(zs) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=-1)
    return (pts_cam @ cam_R_cv.T) + cam_pos


class DualHX5HandoverRunner:
    """Controller wrapper for two Mobile Franka + HX5-D20 robots in TwoDeskDualMobilePegEnv."""

    def __init__(self, box_offset_xy: tuple[float, float] = (0.0, 0.0), box_yaw_deg: float = 0.0, peg_length_m: float = 0.240) -> None:
        np.random.seed(7)
        self._cam_h = 480
        self._cam_w = 640
        self.peg_length_m = float(peg_length_m)
        c0 = load_controller_config(default_controller="OSC_POSE")
        c1 = load_controller_config(default_controller="OSC_POSE")
        for c in (c0, c1):
            c["kp"] = 260.0
            c["damping_ratio"] = 1.2

        self.env = TwoDeskDualMobilePegEnv(
            desk_distance_m=1.00,
            init_base_pos_0=(-0.82, -0.42, 0.24),
            init_yaw_deg_0=0.0,
            init_base_pos_1=(-0.82, +0.42, 0.24),
            init_yaw_deg_1=0.0,
            peg_width_m=0.045,
            peg_length_m=self.peg_length_m,
            hole_clearance_m=0.001,
            box_offset_xy=box_offset_xy,
            box_yaw_deg=box_yaw_deg,
            controller_configs=[c0, c1],
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["wide_front", "wide_top"],
            camera_heights=self._cam_h,
            camera_widths=self._cam_w,
            camera_depths=True,
            control_freq=20,
            horizon=12000,
        )
        self._frames: list[np.ndarray] = []
        preshape = robotis_hx5_gripper.compute_size_cal2_preshape((0.0225, 0.0225, 0.120))
        self._hand_cmd = [preshape.copy(), preshape.copy()]
        self._hold_target: list[tuple[np.ndarray, np.ndarray] | None] = [None, None]
        self._obs: dict[str, Any] = self.env.reset()

        rest_q = np.array([-0.01664124, 0.07485258, -0.01176343, -1.42680791, -0.01028490, 1.16893920, -2.39960431], dtype=np.float64)
        for idx in range(2):
            self.env.robots[idx].init_qpos = rest_q.copy()
            if hasattr(self.env.robots[idx].controller, "initial_joint"):
                self.env.robots[idx].controller.initial_joint = rest_q.copy()
            for j, val in enumerate(rest_q):
                jid = self.env.sim.model.joint_name2id(f"robot{idx}_joint{j + 1}")
                self.env.sim.data.qpos[self.env.sim.model.jnt_qposadr[jid]] = float(val)
        self.env.sim.forward()
        for idx in range(2):
            self.env.robots[idx].controller.update(force=True)
            self.env.robots[idx].controller.reset_goal()

        sim = self.env.sim
        self._f_jids = [
            [sim.model.joint_name2id(f"gripper{idx}_finger_r_joint{i}") for i in range(1, 21)]
            for idx in range(2)
        ]
        self._f_aids = [
            [sim.model.actuator_name2id(f"gripper{idx}_act_finger_r_joint{i}") for i in range(1, 21)]
            for idx in range(2)
        ]
        self._m_grip = [
            sum(
                float(sim.model.body_mass[b])
                for b in range(sim.model.nbody)
                if (sim.model.body_id2name(b) or "").startswith(f"gripper{idx}_")
            )
            for idx in range(2)
        ]
        self._g_world = np.asarray(sim.model.opt.gravity, dtype=np.float64).reshape(3)
        self._site_ids = [
            int(sim.model.sensor_objid[sim.model.sensor_name2id(f"gripper{idx}_force_ee")])
            for idx in range(2)
        ]

        for _ in range(12):
            self._step(np.zeros(6), np.zeros(6), record=False)
        self._capture()

    def _capture(self) -> None:
        self._frames.append(self._obs["wide_front_image"][::-1].copy())

    def _compute_hold_action(self, rid: int) -> np.ndarray:
        ht = self._hold_target[rid]
        if ht is None:
            return np.zeros(6, dtype=np.float64)
        tpos, tmat = ht
        cpos, cmat = self.get_eef(rid)
        dpos = tpos - cpos
        dori = orientation_error(tmat, cmat)
        return np.concatenate([np.clip(dpos / 0.014, -1.0, 1.0), np.clip(dori / 0.10, -1.0, 1.0)])

    def _step(self, a0: np.ndarray | None = None, a1: np.ndarray | None = None, record: bool = True) -> None:
        act0 = self._compute_hold_action(0) if a0 is None else a0
        act1 = self._compute_hold_action(1) if a1 is None else a1
        act = np.concatenate([act0, self._hand_cmd[0], act1, self._hand_cmd[1]])
        self._obs, _, _, _ = self.env.step(act)
        if record:
            self._capture()

    def get_eef(self, rid: int) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self._obs[f"robot{rid}_eef_pos"], dtype=np.float64).copy()
        rmat = quat2mat(np.asarray(self._obs[f"robot{rid}_eef_quat"], dtype=np.float64))
        return pos, rmat

    def get_tcp_force(self, rid: int) -> np.ndarray:
        robot = self.env.robots[rid]
        sim = self.env.sim
        f_local = np.asarray(robot.ee_force, dtype=np.float64).reshape(3)
        t_local = np.asarray(robot.ee_torque, dtype=np.float64).reshape(3)
        r_site = np.asarray(sim.data.site_xmat[self._site_ids[rid]], dtype=np.float64).reshape(3, 3)
        f_world = r_site @ (-f_local) - self._m_grip[rid] * self._g_world
        t_world = r_site @ (-t_local)
        return np.concatenate([f_world, t_world])

    def get_hand_state(self, rid: int) -> dict[str, Any]:
        sim = self.env.sim
        arm_q = [float(v) for v in self.env.robots[rid]._joint_positions]
        fq = [float(sim.data.qpos[sim.model.jnt_qposadr[j]]) for j in self._f_jids[rid]]
        fe = [float(sim.data.actuator_force[a]) for a in self._f_aids[rid]]
        return {
            "arm_qpos": arm_q,
            "finger_qpos": fq,
            "finger_efforts": fe,
            "total_finger_effort": float(np.sum(np.abs(fe))),
        }

    def move_base(self, rid: int, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, step_m: float = 0.008) -> None:
        dist = float(np.linalg.norm([dx, dy, dz]))
        if dist < 1e-4:
            return
        n_steps = max(10, int(round(dist / step_m)))
        n_sub = int(round(self.env.control_timestep / self.env.model_timestep))
        total_sub = n_steps * n_sub
        self.env._substep_base_deltas[rid] = [dx / total_sub, dy / total_sub, dz / total_sub, 0.0]
        rec_stride = 1
        try:
            for i in range(n_steps):
                # Keep holding target synced with base translation if active
                if self._hold_target[rid] is not None:
                    tp, tm = self._hold_target[rid]
                    self._hold_target[rid] = (tp + np.array([dx / n_steps, dy / n_steps, dz / n_steps]), tm)
                self._step(None, None, record=(i % rec_stride == 0 or i == n_steps - 1))
        finally:
            self.env._substep_base_deltas[rid] = 0.0

    def movel(self, rid: int, tpos: np.ndarray, tmat: np.ndarray, max_steps: int = 140, rec_stride: int = 1) -> None:
        for i in range(max_steps):
            cpos, cmat = self.get_eef(rid)
            dpos = tpos - cpos
            dori = orientation_error(tmat, cmat)
            act = np.concatenate([np.clip(dpos / 0.014, -1.0, 1.0), np.clip(dori / 0.10, -1.0, 1.0)])
            a0, a1 = (act, None) if rid == 0 else (None, act)
            self._step(a0, a1, record=(i % rec_stride == 0 or i == max_steps - 1))
            if float(np.linalg.norm(dpos)) < 0.0005 and float(np.linalg.norm(dori)) < 0.002:
                break
        if self._hold_target[rid] is not None:
            self._hold_target[rid] = (tpos.copy(), tmat.copy())

    def movel_smooth_ori(self, rid: int, tpos: np.ndarray, tmat: np.ndarray, n_steps: int = 90, settle_steps: int = 45) -> None:
        """Continuous per-step cosine-eased SLERP trajectory (zero waypoint pauses or angular jerks)."""
        p0, r0 = self.get_eef(rid)
        slerp = Slerp([0.0, 1.0], R.from_matrix([r0, tmat]))
        for k in range(1, n_steps + 1):
            u = k / float(n_steps)
            alpha = 0.5 * (1.0 - math.cos(math.pi * u))  # smooth ease-in / ease-out
            pk = (1.0 - alpha) * p0 + alpha * tpos
            rk = slerp(alpha).as_matrix()
            cpos, cmat = self.get_eef(rid)
            dpos = pk - cpos
            dori = orientation_error(rk, cmat)
            act = np.concatenate([np.clip(dpos / 0.014, -1.0, 1.0), np.clip(dori / 0.10, -1.0, 1.0)])
            a0, a1 = (act, None) if rid == 0 else (None, act)
            self._step(a0, a1, record=True)
        self.movel(rid, tpos, tmat, max_steps=settle_steps, rec_stride=1)

    def grasp_sac(self, rid: int, half_size: tuple[float, float, float] = (0.0225, 0.0225, 0.120), max_steps: int = 32, f_max: float = 0.82, keep_current_open: bool = False) -> float:
        """Close Robot `rid`'s 20-DOF HX5-D20 hand using trained active_size.zip SAC policy."""
        actor = _get_actor()
        if keep_current_open:
            cur_q = self._hand_cmd[rid].copy()
        else:
            cur_q = robotis_hx5_gripper.compute_size_cal2_preshape(half_size)
            self._hand_cmd[rid] = cur_q.copy()
            for _ in range(8):
                self._step(None, None, record=False)

        prev_a = np.zeros(2, dtype=np.float32)
        ee_pos, _ = self.get_eef(rid)
        effort = 0.0
        for st in range(1, max_steps + 1):
            hs = self.get_hand_state(rid)
            dof = np.concatenate([hs["arm_qpos"], hs["finger_qpos"]]).astype(np.float32)
            obs64 = np.concatenate([
                dof[:15],
                np.asarray(ee_pos, dtype=np.float32),
                np.asarray(hs["finger_qpos"], dtype=np.float32),
                np.asarray(half_size, dtype=np.float32),
                np.asarray(hs["finger_efforts"], dtype=np.float32),
                prev_a,
                np.array([st / float(max_steps)], dtype=np.float32),
            ])
            a = np.clip(actor.predict(obs64), -1.0, 1.0)
            prev_a = a.copy()
            a0_cmd = max(0.35, float(a[0])) if keep_current_open else float(a[0])
            a1_cmd = max(0.35, float(a[1])) if keep_current_open else float(a[1])
            t_max = 0.85
            for i in range(5):
                idx = i * 4
                if i == 0:
                    cur_q[idx + 2] = np.clip(cur_q[idx + 2] + a0_cmd * 0.030, -0.2, t_max)
                    cur_q[idx + 3] = np.clip(cur_q[idx + 3] + a0_cmd * 0.030, -0.2, t_max)
                else:
                    cur_q[idx + 1] = np.clip(cur_q[idx + 1] + a1_cmd * 0.038, 0.0, f_max)
                    cur_q[idx + 2] = np.clip(cur_q[idx + 2] + a1_cmd * 0.038, 0.0, f_max)
                    cur_q[idx + 3] = np.clip(cur_q[idx + 3] + a1_cmd * 0.038, 0.0, f_max)
            self._hand_cmd[rid] = cur_q.copy()
            for _ in range(3):
                self._step(None, None, record=(st % 2 == 0))
            effort = self.get_hand_state(rid)["total_finger_effort"]
            if st >= 28 and effort > 38.0:
                break
        return effort

    def grasp_axial_flat(self, rid: int, q_mcp: float = 0.62, q_pip: float = 0.35, q_dip: float = 0.22, q_t2: float = 0.70, q_t3: float = 0.48, steps: int = 25) -> float:
        """Close Robot `rid`'s 20-DOF HX5-D20 hand in a flat-finger axial vise grasp
        so middle+ring phalanges and thumb lie flat along the peg's longitudinal axis."""
        q = self._hand_cmd[rid].copy()
        for k in range(1, steps + 1):
            a = k / float(steps)
            q[0] = 0.175
            q[1] = -1.745
            q[2] = -0.15 + a * (q_t2 + 0.15)
            q[3] = -0.15 + a * (q_t3 + 0.15)
            for f in range(1, 5):
                q[f * 4 + 1] = a * q_mcp
                q[f * 4 + 2] = a * q_pip
                q[f * 4 + 3] = a * q_dip
            self._hand_cmd[rid] = q.copy()
            for _ in range(2):
                self._step(None, None, record=(k % 2 == 0))
        return self.get_hand_state(rid)["total_finger_effort"]

    def open_hand(self, rid: int, settle_steps: int = 24) -> None:
        q_start = self._hand_cmd[rid].copy()
        q_open = np.zeros(20, dtype=np.float64)
        q_open[0] = 0.175
        q_open[1] = -1.745
        q_open[2] = -0.15
        q_open[3] = -0.15
        ramp = 12
        for k in range(1, ramp + 1):
            alpha = k / float(ramp)
            self._hand_cmd[rid] = (1.0 - alpha) * q_start + alpha * q_open
            self._step(None, None, record=(k % 2 == 0))
        for k in range(max(1, settle_steps - ramp)):
            self._step(None, None, record=(k % 2 == 0))

    def build_cam_frame(self, cam_name: str) -> dict[str, Any]:
        sim = self.env.sim
        if f"{cam_name}_image" in self._obs:
            rgb = self._obs[f"{cam_name}_image"][::-1].copy()
            raw_depth = self._obs[f"{cam_name}_depth"][::-1]
        else:
            rgb_raw, depth_raw = sim.render(width=self._cam_w, height=self._cam_h, camera_name=cam_name, depth=True)
            rgb = rgb_raw[::-1].copy()
            raw_depth = depth_raw[::-1]
        raw_depth = np.clip(np.nan_to_num(raw_depth, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        depth_metric = np.asarray(get_real_depth_map(sim, raw_depth), dtype=np.float32)
        if depth_metric.ndim == 3 and depth_metric.shape[-1] == 1:
            depth_metric = depth_metric[..., 0]
        cam_id = sim.model.camera_name2id(cam_name)
        fovy = float(sim.model.cam_fovy[cam_id])
        f = 0.5 * self._cam_h / np.tan(fovy * np.pi / 360.0)
        intrinsics = np.array([[f, 0.0, 0.5 * self._cam_w], [0.0, f, 0.5 * self._cam_h], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_xpos = np.asarray(sim.data.get_camera_xpos(cam_name), dtype=np.float64)
        cam_xmat = np.asarray(sim.data.get_camera_xmat(cam_name), dtype=np.float64).reshape(3, 3)
        r_world_cv = cam_xmat @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = mat2quat(r_world_cv)
        return {
            "name": cam_name,
            "rgb": rgb,
            "depth": depth_metric,
            "intrinsics": intrinsics,
            "pose": {
                "position": {"x": float(cam_xpos[0]), "y": float(cam_xpos[1]), "z": float(cam_xpos[2])},
                "rotation": _quat_xyzw_to_wxyz_dict(q_xyzw),
            },
            "_pos": cam_xpos,
            "_r_cv": r_world_cv,
        }

    def perceive_blue_peg(self, cam_name: str, near_xy: tuple[float, float], z_bounds: tuple[float, float]) -> dict[str, float]:
        cf = self.build_cam_frame(cam_name)
        rgb = cf["rgb"]
        r = rgb[..., 0].astype(np.float32)
        b = rgb[..., 2].astype(np.float32)
        mask = (b > 125) & ((b - r) > 55)
        pts = _backproject_mask(mask, cf["depth"], cf["intrinsics"], cf["_pos"], cf["_r_cv"])
        keep = (
            (np.hypot(pts[:, 0] - near_xy[0], pts[:, 1] - near_xy[1]) < 0.45)
            & (pts[:, 2] > z_bounds[0])
            & (pts[:, 2] < z_bounds[1])
        )
        pts = pts[keep]
        if len(pts) < 20:
            raise RuntimeError(f"perceive_blue_peg({cam_name}): too few pts ({len(pts)})")
        z_top = float(np.percentile(pts[:, 2], 95))
        top = pts[pts[:, 2] >= z_top - 0.010]
        x_min, x_max = float(np.percentile(top[:, 0], 1)), float(np.percentile(top[:, 0], 99))
        y_min, y_max = float(np.percentile(top[:, 1], 1)), float(np.percentile(top[:, 1], 99))
        peg_w = float(np.clip(x_max - x_min, 0.025, 0.065))
        return {
            "cx": 0.5 * (x_min + x_max),
            "cy": 0.5 * (y_min + y_max),
            "cz": z_top - 0.5 * peg_w,
            "y_min": y_min,
            "y_max": y_max,
            "w": peg_w,
            "len": float(np.clip(y_max - y_min, 0.08, 0.65)),
        }

    def perceive_peg_end_wrist_cam(self, out_dir: Path | None = None) -> dict[str, float]:
        """Zero-oracle close-range perception of the held peg's +Y end using Robot 1's
        eye-in-hand wrist camera (`gripper1_gripper_cam`)."""
        cf = self.build_cam_frame("gripper1_gripper_cam")
        rgb = cf["rgb"]
        if out_dir is not None:
            imageio.imwrite(out_dir / "phase2_wrist_cam.png", rgb)
        r = rgb[..., 0].astype(np.float32)
        g = rgb[..., 1].astype(np.float32)
        b = rgb[..., 2].astype(np.float32)
        mask = (b > 75) & ((b - r) > 35) & ((b - g) > 15)
        pts = _backproject_mask(mask, cf["depth"], cf["intrinsics"], cf["_pos"], cf["_r_cv"])
        keep = (pts[:, 2] > 0.62) & (pts[:, 2] < 1.15) & (pts[:, 1] < 0.25) & (pts[:, 1] > -0.60)
        pts = pts[keep]
        if len(pts) < 30:
            raise RuntimeError(f"perceive_peg_end_wrist_cam: too few blue peg pts ({len(pts)})")
        y_end = float(np.percentile(pts[:, 1], 99.0))
        end_pts = pts[pts[:, 1] >= y_end - 0.08]
        if len(end_pts) < 20:
            end_pts = pts
        # Wrist cam views the -X side face of the 45 mm peg from -X, so add half peg width (+22.5 mm) to surface x_min
        cx = float(np.percentile(end_pts[:, 0], 5.0)) + 0.0225
        cz = 0.5 * (float(np.percentile(end_pts[:, 2], 2.0)) + float(np.percentile(end_pts[:, 2], 98.0)))
        return {"cx": cx, "y_end": y_end, "cz": cz, "num_pts": float(len(pts))}

    def perceive_hole(self, coarse_xy: tuple[float, float] = (-0.07, 0.58)) -> tuple[float, float, float]:
        cf = self.build_cam_frame("wide_top")
        pts = _backproject_mask(np.ones(cf["depth"].shape, dtype=bool), cf["depth"], cf["intrinsics"], cf["_pos"], cf["_r_cv"])
        near = np.hypot(pts[:, 0] - coarse_xy[0], pts[:, 1] - coarse_xy[1]) < 0.30
        dpts = pts[near]
        box_reg = dpts[(dpts[:, 2] > 0.565) & (dpts[:, 2] < 0.585)]
        if len(box_reg) < 30:
            raise RuntimeError(f"perceive_hole: box not found ({len(box_reg)} pts)")
        box_top_z = float(np.median(box_reg[:, 2]))
        bxy = box_reg[:, :2]
        best_score = 1e9
        best_cx = best_cy = 0.0
        for deg in np.linspace(-45.0, 45.0, 361):
            rad = math.radians(float(deg))
            c, s = math.cos(rad), math.sin(rad)
            rx = c * bxy[:, 0] + s * bxy[:, 1]
            ry = -s * bxy[:, 0] + c * bxy[:, 1]
            rxmin, rxmax = float(np.percentile(rx, 1.5)), float(np.percentile(rx, 98.5))
            rymin, rymax = float(np.percentile(ry, 1.5)), float(np.percentile(ry, 98.5))
            sc = (rxmax - rxmin) + (rymax - rymin)
            if sc < best_score:
                best_score = sc
                rcx, rcy = 0.5 * (rxmin + rxmax), 0.5 * (rymin + rymax)
                best_cx = c * rcx - s * rcy
                best_cy = s * rcx + c * rcy
        return best_cx, best_cy, box_top_z

    def align_peg_camera_r1(self, hx: float, hy: float, box_top_z: float, half_w: float = 0.0225, max_iter: int = 14) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Zero-oracle orthogonal RGB-D visual servoing for Robot 1 above Left Desk hole."""
        p_ee, r_cmd = self.get_eef(1)
        hover_clearance = 0.015
        tilt_deg = 99.0
        yaw_deg = 99.0
        for it in range(max_iter):
            obs_cams = {"cameras": [self.build_cam_frame("left_front"), self.build_cam_frame("left_side")]}
            pts_f, box_f = _extract_cam_clouds(obs_cams, "left_front", hx, hy, box_top_z)
            pts_s, box_s = _extract_cam_clouds(obs_cams, "left_side", hx, hy, box_top_z)
            if len(pts_f) + len(pts_s) < 80:
                print(f"[align_r1 iter {it}] too few blue peg pts ({len(pts_f)}, {len(pts_s)})")
                break
            axis, peg_yaw, box_yaw, tip_xyz, box_cx, box_cy = _estimate_pose(pts_f, pts_s, box_f, box_s, hx, hy, half_w)
            yaw_deg = ((peg_yaw - box_yaw + 45.0) % 90.0) - 45.0
            tilt_deg = math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))
            err_x = box_cx - float(tip_xyz[0])
            err_y = box_cy - float(tip_xyz[1])
            eff_now = self.get_hand_state(1)["total_finger_effort"]
            print(
                f"[align_r1 iter {it:2d}] tilt={tilt_deg:.3f} deg rel_yaw={yaw_deg:+.3f} deg "
                f"err=({err_x*1000:+.2f}, {err_y*1000:+.2f}) mm tip_z={tip_xyz[2]:.4f} eff={eff_now:.1f}"
            )
            if tilt_deg < 0.25 and abs(yaw_deg) < 0.25 and abs(err_x) < 0.00045 and abs(err_y) < 0.00045 and abs(float(tip_xyz[2]) - (box_top_z + hover_clearance)) < 0.003:
                break

            _, r_cur = self.get_eef(1)
            if tilt_deg > 3.0:
                r_cmd = r_cur
            if tilt_deg >= 0.12 or abs(yaw_deg) >= 0.12:
                ori_gain = 0.72 if tilt_deg > 1.5 else 0.35
                yaw_gain = 0.72 if abs(yaw_deg) > 1.5 else 0.35
                z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                cross = np.cross(axis, z_hat)
                sin_a = float(np.linalg.norm(cross))
                cos_a = float(np.dot(axis, z_hat))
                tilt_ang = min(math.radians(7.0), math.atan2(sin_a, cos_a) * ori_gain)
                r_tilt = R.from_rotvec((cross / sin_a) * tilt_ang).as_matrix() if sin_a > 1e-6 else np.eye(3)
                r_yaw = R.from_euler("z", -float(np.clip(yaw_deg * yaw_gain, -8.0, 8.0)), degrees=True).as_matrix()
                r_cmd = r_yaw @ r_tilt @ r_cmd

            p_ee, _ = self.get_eef(1)
            gain_xy = 0.65 if (abs(err_x) > 0.006 or abs(err_y) > 0.006) else 0.45
            step_x = float(np.clip(err_x * gain_xy, -0.025, 0.025))
            step_y = float(np.clip(err_y * gain_xy, -0.025, 0.025))
            if tilt_deg > 3.0:
                # Keep safe Z clearance above the box rim while straightening tilt!
                dz = 0.0
            else:
                target_tip_z = box_top_z + (0.020 if (abs(err_x) > 0.010 or abs(err_y) > 0.010) else hover_clearance)
                dz = float(np.clip((target_tip_z - float(tip_xyz[2])) * 0.65, -0.025, 0.025))

            # Use Robot 1 mobile base for X and Z precision (zero arm lower-Z joint limit!) + arm for Y/orientation
            if abs(step_x) > 0.00025 or abs(dz) > 0.0005:
                self.move_base(1, dx=step_x, dz=dz)
                p_ee, _ = self.get_eef(1)
            p_target = np.array([p_ee[0], p_ee[1] + step_y, p_ee[2]], dtype=np.float64)
            if tilt_deg > 2.5 or abs(yaw_deg) > 2.5:
                self.movel_smooth_ori(1, p_target, r_cmd, n_steps=30, settle_steps=15)
            else:
                self.movel(1, p_target, r_cmd, max_steps=80, rec_stride=1)

        p_final, _ = self.get_eef(1)
        return p_final, r_cmd, tilt_deg, yaw_deg

    def insert_peg_r1(self, p_entry: np.ndarray, r_entry: np.ndarray, max_depth: float = 0.064) -> tuple[bool, float]:
        """Force-guided downward insertion with spiral probe fallback for Robot 1."""
        offsets = [(0.0, 0.0)]
        for rad in (0.0008, 0.0016):
            for deg in range(0, 360, 60):
                offsets.append((rad * math.cos(math.radians(deg)), rad * math.sin(math.radians(deg))))

        for idx, (ox, oy) in enumerate(offsets):
            p_start = p_entry + np.array([ox, oy, 0.0], dtype=np.float64)
            self.movel(1, p_start, r_entry, max_steps=60, rec_stride=1)
            z_start = float(self.get_eef(1)[0][2])
            depth = 0.0
            hit_rim = False
            for k in range(1, 125):
                target_z = p_start[2] - min(max_depth, k * 0.00075)
                p_cmd = np.array([p_start[0], p_start[1], target_z], dtype=np.float64)
                cpos, cmat = self.get_eef(1)
                dpos = p_cmd - cpos
                dori = orientation_error(r_entry, cmat)
                a1 = np.concatenate([np.clip(dpos / 0.014, -1.0, 1.0), np.clip(dori / 0.10, -1.0, 1.0)])
                self._step(None, a1, record=True)
                depth = z_start - float(self.get_eef(1)[0][2])
                wrench = self.get_tcp_force(1)
                fz = float(wrench[2])
                if depth < 0.011 and fz > 28.0:
                    hit_rim = True
                    break
                if depth >= 0.052 and fz > 35.0:
                    break
                if depth >= max_depth - 0.001:
                    break
            print(f"[insert_r1 probe {idx}] offset=({ox*1000:+.1f},{oy*1000:+.1f})mm depth={depth*1000:.1f}mm hit_rim={hit_rim}")
            if depth >= 0.048 and not hit_rim:
                return True, depth
            # Retract before next probe
            self.movel(1, p_entry + np.array([0.0, 0.0, 0.012]), r_entry, max_steps=60, rec_stride=1)
        return False, 0.0

    def run(self, out_dir: Path) -> bool:
        out_dir.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(out_dir / "before.png", self._frames[0])

        # =====================================================================
        # PHASE 1: Robot 0 perceives peg on Right Desk, grasps -Y side, lifts
        # =====================================================================
        peg_info = self.perceive_blue_peg("wide_top", near_xy=(0.08, -0.43), z_bounds=(0.48, 0.60))
        px, py, pz = peg_info["cx"], peg_info["cy"], peg_info["cz"]
        print(f"[Phase 1] Perceived peg on Right Desk: ({px:+.4f}, {py:+.4f}, {pz:.4f}), len={peg_info['len']*1000:.1f}mm")

        extra_len = max(0.0, self.peg_length_m - 0.240)
        # Grasp on -Y half so +Y side protrudes freely for Robot 1 with wide robot-to-robot clearance!
        grasp_y0 = py - (0.072 + 0.12 * extra_len)
        b0 = self.env.get_base_pose_dict(0)
        self.move_base(0, dx=(px - 0.62) - b0["x"], dy=grasp_y0 - b0["y"], dz=0.24 - b0["z"])

        th = math.radians(19.0)
        ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
        r_grasp0 = ry @ np.diag([-1.0, 1.0, -1.0])

        ee0_grasp = np.array([px - 0.125, grasp_y0 - 0.012, pz + 0.035], dtype=np.float64)
        self.movel(0, ee0_grasp + np.array([0.0, 0.0, 0.12]), r_grasp0)
        self.movel(0, ee0_grasp, r_grasp0)

        eff0 = self.grasp_sac(0, half_size=(0.0225, 0.0225, 0.120), max_steps=32, f_max=0.82)
        print(f"[Phase 1] Robot 0 grasped peg (effort={eff0:.2f}), lifting horizontally...")

        # Lift straight up keeping peg horizontal along Y at comfortable handover height (~0.73 m)
        ee0_lift = ee0_grasp + np.array([0.0, 0.0, 0.20])
        self.movel(0, ee0_lift, r_grasp0)

        # Move Robot 0 base slightly toward handover zone (+Y)
        self.move_base(0, dx=0.0, dy=0.15, dz=0.0)
        # Actively hold Robot 0 EEF pose steady while Robot 1 approaches and grasps!
        self._hold_target[0] = self.get_eef(0)
        imageio.imwrite(out_dir / "phase1_lifted.png", self._frames[-1])

        # =====================================================================
        # PHASE 2: Left Robot (robot1) moves base ONCE, perceives peg's +Y end with its
        #          OWN WRIST CAMERA (gripper1_gripper_cam), then slides directly along -Y
        #          with r_axial_thumb_up (THUMB ON TOP, 4 FINGERS UNDERNEATH!) at 60 mm inward!
        # =====================================================================
        r_handover = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        # r_axial_thumb_up: eef +X = +Y (fingers along -Y, axial!), eef +Y = -X, eef +Z = +Z (THUMB ON TOP, 4 FINGERS UNDERNEATH!)
        r_axial_thumb_up = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Move Left Robot base ONCE directly to handover position (no redundant base shuffles!)
        b1 = self.env.get_base_pose_dict(1)
        self.move_base(1, dx=-0.52 - b1["x"], dy=(0.07 + 0.5 * extra_len) - b1["y"], dz=0.26 - b1["z"], step_m=0.012)
        self.open_hand(1, settle_steps=12)
        # Aim wrist cam directly from a small tilt of r_axial_thumb_up (zero elbow flip, zero wasted motion!)
        r_wrist_look = R.from_euler("x", 35.0, degrees=True).as_matrix() @ r_axial_thumb_up
        wrist_look_pos = np.array([0.00, 0.04 + 0.5 * extra_len, 0.72], dtype=np.float64)
        self.movel_smooth_ori(1, wrist_look_pos, r_wrist_look, n_steps=55, settle_steps=15)

        # Perceive the held peg's +Y end directly from Left Robot's wrist camera (gripper1_gripper_cam)!
        gt_p = self.env.get_peg_pos()
        end_grasp_depth_m = 0.060  # grasp 60 mm inward from +Y end (NOT center of mass!)
        try:
            w_info = self.perceive_peg_end_wrist_cam(out_dir=out_dir)
            hpx, hpy_end, hpz = w_info["cx"], w_info["y_end"], w_info["cz"]
            print(
                f"[Phase 2] Wrist cam (gripper1_gripper_cam) detected peg end: "
                f"cx={hpx:+.4f}, y_end={hpy_end:+.4f}, cz={hpz:.4f} ({int(w_info['num_pts'])} pts; GT center={gt_p.round(4)})"
            )
            gp = np.array([hpx + 0.004, hpy_end - end_grasp_depth_m, hpz + 0.003], dtype=np.float64)
        except RuntimeError as e:
            print(f"[Phase 2] Wrist cam fallback ({e}), using wide_top")
            held_info = self.perceive_blue_peg("wide_top", near_xy=(0.0, -0.35), z_bounds=(0.60, 0.90))
            hpx, hpy_end, hpz = held_info["cx"], held_info["y_max"], held_info["cz"]
            gp = np.array([hpx, hpy_end - end_grasp_depth_m, hpz], dtype=np.float64)

        # Exact pocket offset for r_axial_thumb_up (-30 mm Z clearance so 4 fingers glide cleanly UNDER the bar!)
        ee1_grasp = gp - (r_axial_thumb_up @ np.array([-0.122, +0.012, -0.016], dtype=np.float64))
        ee1_grasp[2] -= 0.030

        # Direct smooth transition to standoff -> straight axial slide along -Y onto +Y end (no redundant base moves!)
        ee1_standoff = ee1_grasp + np.array([0.0, 0.18, 0.0], dtype=np.float64)
        self.movel_smooth_ori(1, ee1_standoff, r_axial_thumb_up, n_steps=75, settle_steps=20)
        imageio.imwrite(out_dir / "phase2_approach.png", self._frames[-1])

        self.movel(1, ee1_grasp, r_axial_thumb_up, max_steps=110, rec_stride=1)
        print(f"[Phase 2] Left Robot EEF at thumb-up axial grasp: {np.round(self.get_eef(1)[0], 4)} vs target {np.round(ee1_grasp, 4)} (GT peg={self.env.get_peg_pos().round(4)})")

        # Clamp Left Robot's 20-DOF HX5-D20 hand axially (THUMB ON TOP, 4 FINGERS UNDERNEATH!)
        self._hold_target[1] = self.get_eef(1)
        eff1 = self.grasp_axial_flat(1, q_mcp=0.64, q_pip=0.38, q_dip=0.24, q_t2=0.76, q_t3=0.52, steps=25)
        print(f"[Phase 2] Left Robot grasped peg end axially (thumb-on-top, effort={eff1:.2f}, clamped={self.env._is_peg_clamped(1)})")
        imageio.imwrite(out_dir / "phase2_handover.png", self._frames[-1])

        # =====================================================================
        # PHASE 3: Right Robot (robot0) releases peg and retracts cleanly
        # =====================================================================
        self._hold_target[0] = None
        self.open_hand(0, settle_steps=20)
        ee0_cur, r0_cur = self.get_eef(0)
        self.movel(0, ee0_cur + np.array([0.0, 0.0, 0.18]), r0_cur, max_steps=45, rec_stride=2)
        self.move_base(0, dx=0.0, dy=-0.18, dz=0.0, step_m=0.015)
        print(f"[Phase 3] Right Robot released & lifted clear. peg={self.env.get_peg_pos().round(4)} L_clamped={self.env._is_peg_clamped(1)} L_eff={self.get_hand_state(1)['total_finger_effort']:.2f}")

        # =====================================================================
        # PHASE 4: Left Robot lifts clearance, smoothly rotates directly to vertical
        #          (Ry(+55) @ r_down), locks grip, perceives hole, carries directly over hole
        # =====================================================================
        self.move_base(1, dx=0.0, dy=0.0, dz=0.22 + extra_len, step_m=0.015)
        r_down = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        r_vert_thumb_up = R.from_euler("y", 72.0, degrees=True).as_matrix() @ r_down
        ee1_cur, _ = self.get_eef(1)
        self.movel_smooth_ori(1, ee1_cur.copy(), r_vert_thumb_up, n_steps=80, settle_steps=20)
        # Smoothly lock axial grip over 12 steps before Left Desk transit
        q_start = self._hand_cmd[1].copy()
        q_end = q_start.copy()
        q_end[2] = min(0.92, q_end[2] + 0.14)
        q_end[3] = min(0.72, q_end[3] + 0.12)
        for f in range(1, 5):
            q_end[f * 4 + 1] = min(0.86, q_end[f * 4 + 1] + 0.16)
            q_end[f * 4 + 2] = min(0.56, q_end[f * 4 + 2] + 0.12)
            q_end[f * 4 + 3] = min(0.40, q_end[f * 4 + 3] + 0.10)
        for s in range(1, 13):
            self._hand_cmd[1] = q_start + (s / 12.0) * (q_end - q_start)
            self._step(None, None, record=True)
        print(f"[Phase 4a] After thumb-up vertical reorient + lock: peg={self.env.get_peg_pos().round(4)} L_clamped={self.env._is_peg_clamped(1)} L_eff={self.get_hand_state(1)['total_finger_effort']:.2f}")
        imageio.imwrite(out_dir / "phase4_reoriented.png", self._frames[-1])

        # Perceive Left Desk hole (zero oracle)
        hx, hy, box_top_z = self.perceive_hole(coarse_xy=(-0.07, 0.58))
        print(f"[Phase 4b] Perceived Left Desk hole: ({hx:+.4f}, {hy:+.4f}, {box_top_z:.4f})")

        # Carry firmly-held vertical peg directly above Left Desk hole (keep base cleanly behind desk!)
        ee1_cur, _ = self.get_eef(1)
        b1 = self.env.get_base_pose_dict(1)
        target_ee_x = hx + 0.06
        target_ee_y = hy - 0.02
        target_ee_z = box_top_z + self.peg_length_m + 0.09
        dx_base = target_ee_x - ee1_cur[0]
        if b1["x"] + dx_base > hx - 0.54:
            dx_base = (hx - 0.56) - b1["x"]
        self.move_base(1, dx=dx_base, dy=target_ee_y - ee1_cur[1], dz=target_ee_z - ee1_cur[2], step_m=0.012)
        ee1_after, r1_after = self.get_eef(1)
        if abs(target_ee_x - ee1_after[0]) > 0.01:
            self.movel(1, np.array([target_ee_x, ee1_after[1], ee1_after[2]], dtype=np.float64), r1_after, max_steps=60, rec_stride=1)
        print(f"[Phase 4c] Arrived above Left Desk hole: peg={self.env.get_peg_pos().round(4)} L_clamped={self.env._is_peg_clamped(1)} L_eff={self.get_hand_state(1)['total_finger_effort']:.2f}")
        imageio.imwrite(out_dir / "phase4_above_hole.png", self._frames[-1])

        # =====================================================================
        # PHASE 5: Zero-oracle orthogonal camera alignment + vertical insertion
        # =====================================================================
        p_entry, r_entry, tilt_deg, yaw_deg = self.align_peg_camera_r1(hx, hy, box_top_z, half_w=0.0225, max_iter=20)
        print(f"[Phase 5] Aligned: cam_tilt={tilt_deg:.2f} deg, cam_yaw={yaw_deg:+.2f} deg")
        imageio.imwrite(out_dir / "phase5_aligned.png", self._frames[-1])

        seated_ok, depth = self.insert_peg_r1(p_entry, r_entry, max_depth=0.072)
        print(f"[Phase 5] Insertion finished: ok={seated_ok}, depth={depth*1000:.1f} mm")

        # Open Robot 1 hand smoothly and retract straight up
        self.open_hand(1, settle_steps=35)
        ee1_seated, r1_seated = self.get_eef(1)
        self.movel(1, ee1_seated + np.array([0.0, 0.0, 0.14]), r1_seated, max_steps=90, rec_stride=2)

        imageio.imwrite(out_dir / "after.png", self._frames[-1])
        imageio.mimsave(out_dir / "run_video.mp4", self._frames, fps=20)

        success = self.env.is_peg_seated()
        peg_final = self.env.get_peg_pos()
        peg_R = self.env.sim.data.body_xmat[self.env.peg_body_id].reshape(3, 3)
        ax = peg_R[:, 2] if peg_R[2, 2] >= 0 else -peg_R[:, 2]
        gt_tilt = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
        expected_z = self.env.desk_height + self.env.floor_thick_m + self.env.peg_half_size[2]
        print("\n=== Dual-Robot HX5-D20 Handover & Peg-in-Hole Summary ===")
        print(f"peg_length_m  : {self.peg_length_m:.3f} m")
        print(f"peg_final_pos : {peg_final.round(4)} (expected: [{self.env.box_center_xy[0]:.3f}, {self.env.box_center_xy[1]:.3f}, {expected_z:.4f}])")
        print(f"peg_final_tilt: {gt_tilt:.2f} deg")
        print(f"task_success  : {success} (reward={self.env.reward():.4f})")
        print(f"output_dir    : {out_dir}")
        print(f"video         : {out_dir / 'run_video.mp4'} ({len(self._frames)} frames)")
        return success

    def close(self) -> None:
        self.env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dual-Robot Mobile HX5-D20 Handover & Peg-in-Hole.")
    parser.add_argument("--box-dx", type=float, default=0.0)
    parser.add_argument("--box-dy", type=float, default=0.0)
    parser.add_argument("--box-yaw", type=float, default=0.0)
    parser.add_argument("--peg-length", type=float, default=0.240, help="Peg length in meters (default: 0.240).")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = REPO_ROOT / f"outputs/run_dual_hx5_handover_{stamp}"

    runner = DualHX5HandoverRunner(
        box_offset_xy=(args.box_dx, args.box_dy),
        box_yaw_deg=args.box_yaw,
        peg_length_m=args.peg_length,
    )
    try:
        runner.run(out_dir)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
