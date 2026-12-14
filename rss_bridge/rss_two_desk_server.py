"""Unified Two-Desk Mobile Redmond RSS Physics Server (runs in RSS `.venv`).

Hosts our physically mirrored, colored-HX5-D20 Redmond wheeled humanoid with a
3-DOF mobile base (`base_slide_x`, `base_slide_y`, `base_slide_z`) in `cell="void"`
at exact MuJoCo `TwoDeskMobilePegEnv` / `NextageSeedNoidEnv` coordinates:
  - Right Desk: (0.0, -0.50), top z = 0.500 m, horizontal blue square peg (45x45x240 mm or 360 mm)
  - Left Desk : (0.0, +0.50), top z = 0.500 m, gray 5-part box (180x180x70 mm) with exact
    46.0x46.0x60.0 mm square hole (+1.0 mm clearance)

Exposes the complete GaP `ToolRegistry` JSON-RPC interface over localhost HTTP so
LFO-BTG's `.venv/bin/python` can execute the REAL unmodified
`graph_two_desk_hx5_peg_in_hole/workflow.json` (and `graph_nextage_seednoid_handover/workflow.json`)
using `lfo-grasp-hx5` (trained `size_cal2.py` SAC), `lfo-align-peg-camera`, `lfo-insert-nc-pr`, etc.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import robosimstudio as rss
from robosimstudio.robots.registry import register_gripper
from robosimstudio.specs import ArmSpec, AssetSpec, CameraSpec, EmbodimentSpec, GripperSpec

BRIDGE_DIR = Path(__file__).resolve().parent
REDMOND_MOBILE_XML = BRIDGE_DIR / "generated_assets/redmond_hx5_mobile.xml"

# Natural relaxed open hand for idle/start pose (thumb naturally tucked, not -100 deg!)
RELAXED_OPEN_Q = np.array([
    0.15, -1.15, 0.20, 0.15,
    0.00,  0.12, 0.20, 0.15,
    0.00,  0.12, 0.20, 0.15,
    0.00,  0.12, 0.20, 0.15,
    0.00,  0.12, 0.20, 0.15,
], dtype=np.float32)


def size_cal2_preshape_q(half_size: tuple[float, float, float]) -> np.ndarray:
    dx, dy = float(half_size[0]), float(half_size[1])
    q = np.zeros(20, dtype=np.float32)
    base_c = 0.30
    x_off = max(0.0, (dx - 0.015) * 1.5)
    y_off = (dy - 0.04) * 1.5
    q[2::4] += base_c + x_off
    q[3::4] += base_c + x_off
    q[1::4] += y_off * 0.5
    q[0] = 0.175
    q[1] = -1.745
    q[2] = 0.175
    q[3] = 0.0
    for i in range(1, 5):
        q[i * 4 + 1] = max(0.0, q[i * 4 + 1])
    return q


def _cam_extrinsics_cv(eye: tuple[float, float, float], look_at: tuple[float, float, float], up=(0.0, 0.0, 1.0)):
    """Return (pos, quat_wxyz) in OpenCV camera frame (+Z forward, +X right, +Y down)."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(look_at, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    z_axis = t - e
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, u)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    q_xyzw = Rot.from_matrix(R).as_quat()
    return e, np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


class RssTwoDeskWorld:
    def __init__(
        self,
        mode: str = "single",
        peg_offset: tuple[float, float] = (0.0, 0.0),
        box_offset: tuple[float, float] = (0.0, 0.0),
        wall_size: tuple[float, float, float] | None = None,
    ) -> None:
        self.mode = mode
        self.peg_xy = (float(peg_offset[0]), -0.50 + float(peg_offset[1]))
        self.box_xy = (float(box_offset[0]), 0.50 + float(box_offset[1]))
        self.wall_size = wall_size
        self.peg_w = 0.045
        self.peg_len = 0.240 if mode == "single" else 0.360
        self.hole_w = self.peg_w + 0.001  # 46.0 mm (+1.0 mm clearance)
        self.box_outer = 0.180
        self.box_h = 0.070
        self.floor_thick = 0.010
        self.hole_depth = self.box_h - self.floor_thick  # 60.0 mm
        self.desk_z = 0.500

        self.preshape_r = size_cal2_preshape_q((self.peg_w / 2, self.peg_w / 2, self.peg_len / 2))
        open_t = tuple(float(v) for v in RELAXED_OPEN_Q)
        pre_t = tuple(float(v) for v in self.preshape_r)

        register_gripper(
            GripperSpec(
                name="hx5_td_right",
                finger_names=tuple(f"gripper0_finger_r_joint{i}" for i in range(1, 21)),
                finger_open_q=pre_t,
                finger_closed_q=pre_t,
                linear_travel=False,
                tcp_offset=(0.0, 0.0, 0.0),
            )
        )
        register_gripper(
            GripperSpec(
                name="hx5_td_left",
                finger_names=tuple(f"gripper1_finger_l_joint{i}" for i in range(1, 21)),
                finger_open_q=open_t,
                finger_closed_q=open_t,
                linear_travel=False,
                tcp_offset=(0.0, 0.0, 0.0),
            )
        )

        home_sym = (0.24, 0.08, -0.28, -1.42, 0.18, 1.18, -2.362)
        redmond = EmbodimentSpec(
            name="redmond_two_desk",
            asset=AssetSpec(path=str(REDMOND_MOBILE_XML)),
            base_offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            hull_colliders=True,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            arms=(
                ArmSpec(
                    name="right",
                    joint_names=tuple(f"robot0_joint{i}" for i in range(1, 8)),
                    ee_body_name="gripper0_eef",
                    gripper="hx5_td_right",
                    home_q=home_sym,
                    home_gripper_q=pre_t,
                ),
                ArmSpec(
                    name="left",
                    joint_names=tuple(f"robot1_joint{i}" for i in range(1, 8)),
                    ee_body_name="gripper1_eef",
                    gripper="hx5_td_left",
                    home_q=home_sym,
                    home_gripper_q=open_t,
                ),
            ),
        )

        if mode == "handover":
            base_phys = rss.MUJOCO_500HZ
            b0 = base_phys.backends[0][1]
            phys = dataclasses.replace(
                base_phys,
                backends=(
                    (
                        "*",
                        dataclasses.replace(
                            b0,
                            params=b0.params + (("impratio", 50.0), ("iterations", 100), ("cone", "elliptic")),
                        ),
                    ),
                ),
            )
        else:
            phys = rss.MUJOCO_500HZ
        scene = rss.Scene(cell="void", physics=phys, name=f"rss_two_desk_{mode}")
        scene.add(rss.robot(redmond))

        # Visual floor well below mobile base's vertical lift range (z_min ~ -0.15)
        scene.add(rss.box(name="floor_plane", half=(3.0, 3.0, 0.02), at=(0.0, 0.0, -0.42), color=(0.24, 0.26, 0.30), static=True))

        # Right Desk at (0.0, -0.50), top at z=0.500
        scene.add(rss.box(name="right_desk", half=(0.30, 0.30, self.desk_z / 2), at=(0.0, -0.50, self.desk_z / 2), color=(0.93, 0.93, 0.95), static=True))
        # Left Desk at (0.0, +0.50), top at z=0.500
        scene.add(rss.box(name="left_desk", half=(0.30, 0.30, self.desk_z / 2), at=(0.0, 0.50, self.desk_z / 2), color=(0.93, 0.93, 0.95), static=True))

        # Optional inter-desk obstacle wall (width along Y, depth along X, height along Z from floor z=0)
        if self.wall_size is not None:
            w_y, d_x, h_z = (float(v) for v in self.wall_size)
            scene.add(
                rss.box(
                    name="inter_desk_wall",
                    half=(d_x / 2.0, w_y / 2.0, h_z / 2.0),
                    at=(0.0, 0.0, h_z / 2.0),
                    color=(0.74, 0.36, 0.24),
                    static=True,
                )
            )

        # Horizontal blue square peg on Right Desk lying along +Y
        peg_half = (self.peg_w / 2, self.peg_len / 2, self.peg_w / 2)
        peg_mass = 0.16 if mode == "single" else 0.135
        scene.add(
            rss.box(
                name="square_peg",
                half=peg_half,
                at=(self.peg_xy[0], self.peg_xy[1], self.desk_z + self.peg_w / 2 + 0.0005),
                mass=peg_mass,
                color=(0.15, 0.45, 0.92),
                friction=2.5,
            )
        )

        # 5-part holed box on Left Desk at self.box_xy, top z = 0.570, hole 46.0x46.0x60.0 mm
        R = self.box_outer / 2
        h = self.hole_w / 2
        w_half = (R - h) / 2
        c_off = h + w_half
        wall_hz = self.hole_depth / 2
        floor_hz = self.floor_thick / 2
        bx, by = self.box_xy
        parts = [
            ("box_floor", (R, R, floor_hz), (bx, by, self.desk_z + floor_hz), (0.12, 0.13, 0.16)),
            ("box_wall_nx", (w_half, R, wall_hz), (bx - c_off, by, self.desk_z + self.floor_thick + wall_hz), (0.76, 0.78, 0.82)),
            ("box_wall_px", (w_half, R, wall_hz), (bx + c_off, by, self.desk_z + self.floor_thick + wall_hz), (0.76, 0.78, 0.82)),
            ("box_wall_ny", (h, w_half, wall_hz), (bx, by - c_off, self.desk_z + self.floor_thick + wall_hz), (0.76, 0.78, 0.82)),
            ("box_wall_py", (h, w_half, wall_hz), (bx, by + c_off, self.desk_z + self.floor_thick + wall_hz), (0.76, 0.78, 0.82)),
        ]
        for pname, half_sz, pos, col in parts:
            scene.add(rss.box(name=pname, half=half_sz, at=pos, color=col, friction=0.10, static=True))

        self.sim = scene.build(control_mode="joint_position")
        self.q_target = self.sim.state.joint_q.numpy().astype(np.float32).copy()
        self._side = {0: "right", 1: "left"}
        self._arm_coords = {aid: list(self.sim.arm(s).arm_coords) for aid, s in self._side.items()}
        self._finger_coords = {aid: list(self.sim.gripper(s).coords) for aid, s in self._side.items()}
        self._cmd_tcp_pos: dict[int, np.ndarray | None] = {0: None, 1: None}
        self._last_servol_pose: dict[int, np.ndarray | None] = {0: None, 1: None}
        self._servol_p_trim: dict[int, np.ndarray] = {0: np.zeros(3), 1: np.zeros(3)}
        self._servol_r_trim: dict[int, np.ndarray] = {0: np.zeros(3), 1: np.zeros(3)}
        self._servol_repeat: dict[int, int] = {0: 0, 1: 0}

        # Mobile base offset between virtual base and Redmond mobile_base:
        # robot0_base is at (0.0, -0.29, +0.32), robot1_base is at (0.0, +0.29, +0.32) relative to mobile_base.
        if mode == "single":
            self._shoulder_offset = np.array([0.0, -0.29, +0.32], dtype=np.float64)
            init_virtual = np.array([-0.82, -0.42, 0.24], dtype=np.float64)
        else:
            self._shoulder_offset = np.array([0.0, 0.0, +0.32], dtype=np.float64)
            init_virtual = np.array([-0.82, 0.00, 0.24], dtype=np.float64)
        init_mobile = init_virtual - self._shoulder_offset
        self.q_target[0:3] = init_mobile.astype(np.float32)
        # Explicitly apply exact size_cal2_preshape_q to right hand (and left hand in handover mode)
        self.q_target[self._finger_coords[0]] = self.preshape_r
        self.q_target[self._finger_coords[1]] = self.preshape_r if mode == "handover" else RELAXED_OPEN_Q
        self.sim.state.joint_q.assign(self.q_target)
        self.sim.control.joint_target_q.assign(self.q_target)

        # Perception & movie cameras matching TwoDeskMobilePegEnv
        self.cam_wide_top = CameraSpec(
            name="wide_top",
            eye=(0.00, 0.00, 2.25),
            look_at=(0.00, 0.00, 0.50),
            up=(1.0, 0.0, 0.0),
            width=640,
            height=480,
            fov_y=52.0,
        )
        self.cam_wide_front = CameraSpec(
            name="wide_front",
            eye=(1.55, 0.00, 1.45),
            look_at=(-0.15, 0.00, 0.72),
            width=640,
            height=480,
            fov_y=50.0,
        )
        self.cam_left_front = CameraSpec(
            name="left_front",
            eye=(0.65, 0.50, 0.78),
            look_at=(0.00, 0.50, 0.68),
            width=480,
            height=360,
            fov_y=45.0,
        )
        self.cam_left_side = CameraSpec(
            name="left_side",
            eye=(0.00, 1.15, 0.78),
            look_at=(0.00, 0.50, 0.68),
            width=480,
            height=360,
            fov_y=45.0,
        )

        self.step_count = 0
        self.record_stride = 8 if mode == "handover" else 4
        self.frames: list[np.ndarray] = []
        self.onboard_cam_frames: list[np.ndarray] = []
        self._wall_min_clear = 999.0
        self._wall_closest_body = ""
        self._wall_body_watch: list[tuple[int, str]] = []
        if self.wall_size is not None:
            for bi, bname in enumerate(self.sim.model.body_label):
                bn = str(bname)
                if any(k in bn for k in ("robot0_link", "robot1_link", "gripper0_", "gripper1_", "square_peg")):
                    self._wall_body_watch.append((bi, bn))
        # Settle initial mobile base pose cleanly without recording initial jump
        self.sim.control.joint_target_q.assign(self.q_target)
        for _ in range(45):
            self.sim.step()
        self.frames.append(self._render_frame())

    def _render_frame(self) -> np.ndarray:
        return self.sim.render(camera=self.cam_wide_front)["rgb"]

    def _step(self, n: int = 1, record: bool = True) -> None:
        self.sim.control.joint_target_q.assign(self.q_target)
        for _ in range(n):
            self.sim.step()
            self.step_count += 1
            if record and (self.step_count % self.record_stride == 0):
                self.frames.append(self._render_frame())
                if self.wall_size is not None and self._wall_body_watch:
                    w_y, d_x, h_z = (float(v) for v in self.wall_size)
                    bq = self.sim.state.body_q.numpy()
                    for bi, bn in self._wall_body_watch:
                        p = bq[bi, :3]
                        dx = max(0.0, abs(float(p[0])) - d_x / 2.0)
                        dy = max(0.0, abs(float(p[1])) - w_y / 2.0)
                        dz = max(0.0, float(p[2]) - h_z, -float(p[2]))
                        center_dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                        rad = 0.055 if ("robot0_link" in bn or "robot1_link" in bn) else (0.0225 if "square_peg" in bn else 0.020)
                        surf_dist = center_dist - rad
                        if surf_dist < self._wall_min_clear:
                            self._wall_min_clear = surf_dist
                            self._wall_closest_body = bn

    def _cam_packet(self, cam: CameraSpec) -> dict[str, Any]:
        out = self.sim.render(camera=cam, channels=("rgb", "depth"))
        rgb = np.asarray(out["rgb"], dtype=np.uint8)
        depth = np.asarray(out["depth"], dtype=np.float32)
        f = 0.5 * cam.height / np.tan(np.deg2rad(cam.fov_y) * 0.5)
        K = [[f, 0.0, 0.5 * cam.width], [0.0, f, 0.5 * cam.height], [0.0, 0.0, 1.0]]
        pos, qwxyz = _cam_extrinsics_cv(cam.eye, cam.look_at, cam.up)
        R_cv = Rot.from_quat([qwxyz[1], qwxyz[2], qwxyz[3], qwxyz[0]]).as_matrix()
        return {
            "name": cam.name,
            "width": cam.width,
            "height": cam.height,
            "rgb_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
            "depth_b64": base64.b64encode(depth.tobytes()).decode("ascii"),
            "intrinsics": K,
            "pose": {
                "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                "rotation": {"w": float(qwxyz[0]), "x": float(qwxyz[1]), "y": float(qwxyz[2]), "z": float(qwxyz[3])},
            },
            "extrinsics": {"position": pos.tolist(), "rotation_matrix": R_cv.tolist()},
        }

    def _onboard_cam_specs(self) -> list[CameraSpec]:
        names = [str(n) for n in self.sim.model.body_label]
        bq = self.sim.state.body_q.numpy()
        def bpose(sub: str):
            i = next(idx for idx, n in enumerate(names) if sub in n)
            return bq[i, :3].astype(np.float64), Rot.from_quat(bq[i, 3:7].astype(np.float64)).as_matrix()

        tp, R_t = bpose("nextage_torso")
        head = CameraSpec(
            name="head_cam",
            eye=tuple((tp + R_t @ np.array([0.07, 0.0, 0.80])).tolist()),
            look_at=tuple((tp + R_t @ np.array([0.95, 0.0, 0.22])).tolist()),
            up=(0.0, 0.0, 1.0),
            width=640,
            height=480,
            fov_y=78.0,
        )
        specs = [head]
        for cname in ("gripper0_gripper_cam", "gripper1_gripper_cam"):
            cp, R_b = bpose(cname)
            fwd = R_b @ np.array([0.0, 1.0, 0.0])
            eye = cp + 0.030 * fwd  # clear the 10 mm gripper_cam_vis box in RSS raytracer
            # Use world-Z up (matching RSS CameraSpec convention) so extrinsics match rendered pixels exactly
            up_vec = (0.0, 0.0, 1.0) if abs(float(fwd[2])) < 0.95 else (1.0, 0.0, 0.0)
            specs.append(
                CameraSpec(
                    name=cname,
                    eye=tuple(eye.tolist()),
                    look_at=tuple((eye + 0.5 * fwd).tolist()),
                    up=up_vec,
                    width=640,
                    height=480,
                    fov_y=75.0,
                )
            )
        return specs

    def _solve_arm_lm(self, side: str, aid: int, pt: np.ndarray, qt_xyzw: np.ndarray) -> None:
        # Use RSS's FD staged solver for large motions, then polish with exact 6-DOF DLS
        q_seed = self.sim.state.joint_q.numpy().astype(np.float32)
        q_seed[self._arm_coords[aid]] = self.q_target[self._arm_coords[aid]]
        q_sol = self.sim.arm(side).solve_q_full(
            q_seed,
            pt,
            qt_xyzw,
            polish_passes=2,
            iterations=160,
            pos_scale=25.0,
        )
        self.q_target[self._arm_coords[aid]] = q_sol[self._arm_coords[aid]]

    def _solve_arm_dls_6dof(
        self,
        side: str,
        aid: int,
        pt: np.ndarray,
        qt_xyzw: np.ndarray,
        max_iter: int = 25,
    ) -> None:
        """Exact 6-DOF damped least-squares IK using RSS's fk_ee (0.05 mm / 0.03 deg, zero deadband)."""
        arm = self.sim.arm(side)
        coords = self._arm_coords[aid]
        dofs = arm.arm_dofs
        lower = self.sim.model.joint_limit_lower.numpy()[dofs].astype(np.float64)
        upper = self.sim.model.joint_limit_upper.numpy()[dofs].astype(np.float64)
        q = self.sim.state.joint_q.numpy().astype(np.float64)
        q[coords] = self.q_target[coords].astype(np.float64)
        R_tgt = Rot.from_quat(qt_xyzw)
        w_pos = 10.0
        fd_eps = 1e-4
        lam2 = 0.02 ** 2
        for _ in range(max_iter):
            pos, quat = arm.fk_ee(q.astype(np.float32))
            pos = np.asarray(pos, dtype=np.float64)
            R_cur = Rot.from_quat(np.asarray(quat, dtype=np.float64))
            p_err = pt - pos
            r_err = (R_tgt * R_cur.inv()).as_rotvec()
            if float(np.linalg.norm(p_err)) < 5e-5 and float(np.linalg.norm(r_err)) < 5e-4:
                break
            err = np.concatenate([p_err * w_pos, r_err])
            jac = np.zeros((6, len(coords)), dtype=np.float64)
            R_cur_inv = R_cur.inv()
            for k, c in enumerate(coords):
                qp = q.copy()
                qp[c] += fd_eps
                pos_p, quat_p = arm.fk_ee(qp.astype(np.float32))
                jac[:3, k] = (np.asarray(pos_p, dtype=np.float64) - pos) * (w_pos / fd_eps)
                jac[3:, k] = (Rot.from_quat(np.asarray(quat_p, dtype=np.float64)) * R_cur_inv).as_rotvec() / fd_eps
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(6), err)
            dq = np.clip(dq, -0.08, 0.08)
            q[coords] = np.clip(q[coords] + 0.75 * dq, lower, upper)
        self.q_target[coords] = q[coords].astype(np.float32)

    def _base_pose_dict(self) -> dict[str, Any]:
        q_all = self.sim.state.joint_q.numpy()
        q_m = q_all[:3].astype(np.float64)
        yaw_rad = float(q_all[3])
        v = q_m + self._shoulder_offset
        qy = Rot.from_euler("z", yaw_rad).as_quat()
        return {
            "x": float(v[0]),
            "y": float(v[1]),
            "z": float(v[2]),
            "yaw_deg": float(np.degrees(yaw_rad)),
            "pose": {
                "position": {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])},
                "rotation": {"w": float(qy[3]), "x": float(qy[0]), "y": float(qy[1]), "z": float(qy[2])},
            },
        }

    def dispatch(self, method: str, params: dict[str, Any]) -> Any:
        aid = int(params.get("arm_id", 0))
        side = self._side[aid]

        if method == "ping":
            return {"ok": True, "mode": self.mode, "step_count": self.step_count}

        if method == "base.get_pose":
            return self._base_pose_dict()

        if method == "base.move_delta":
            dx = float(params.get("dx", 0.0))
            dy = float(params.get("dy", 0.0))
            dz = float(params.get("dz", 0.0))
            dyaw_deg = float(params.get("dyaw_deg", params.get("dtheta_deg", 0.0)))
            dyaw_rad = float(np.radians(dyaw_deg))
            dist = float(np.linalg.norm([dx, dy, dz]))
            if dist >= 1e-4 or abs(dyaw_rad) >= 1e-4:
                q0 = self.q_target[0:4].copy()
                q1 = q0 + np.array([dx, dy, dz, dyaw_rad], dtype=np.float32)
                if self.mode == "handover":
                    n_lin = int(np.ceil(dist / 0.005)) if dist >= 1e-4 else 0
                    n_yaw = int(np.ceil(abs(dyaw_deg) / 0.5)) if abs(dyaw_deg) >= 0.05 else 0
                    n_steps = max(30, min(140, max(n_lin, n_yaw)))
                    b_sub = 2
                else:
                    n_steps = max(20, min(80, int(np.ceil(max(dist / 0.010, abs(dyaw_deg) / 1.0)))))
                    b_sub = 1
                for s in range(1, n_steps + 1):
                    a = 0.5 * (1.0 - np.cos(np.pi * s / n_steps))
                    self.q_target[0:4] = (1.0 - a) * q0 + a * q1
                    self._step(b_sub)
                # Wait until the heavy mobile base physically settles within 2 mm / 0.2 deg of target
                for _ in range(160):
                    q_cur = self.sim.state.joint_q.numpy()[:4].astype(np.float32)
                    if float(np.linalg.norm(q_cur[:3] - q1[:3])) < 0.002 and abs(float(q_cur[3] - q1[3])) < 0.003:
                        break
                    self._step(2)
            if self.mode == "handover" and dist < 0.010 and abs(dyaw_deg) < 0.01:
                peg_p = np.asarray(self.sim["square_peg"].pose, dtype=np.float64)
                R_peg = Rot.from_quat(peg_p[3:7]).as_matrix()
                ax = R_peg[:, 1]
                if ax[2] < 0:
                    ax = -ax
                gt_tilt = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
                fx = R_peg[:, 0]
                gt_yaw = float(((np.degrees(np.arctan2(fx[1], fx[0])) + 45.0) % 90.0) - 45.0)
                tip_p = peg_p[:3] - (self.peg_len / 2.0) * ax
                print(
                    f"[base_dz] d=({dx*1000:+.2f},{dy*1000:+.2f},{dz*1000:+.2f})mm "
                    f"gt_tilt={gt_tilt:.3f} gt_yaw={gt_yaw:+.3f} deg "
                    f"tip_xy=({tip_p[0]*1000:+.2f},{(tip_p[1]-0.5)*1000:+.2f})mm tip_z={tip_p[2]*1000:.2f}mm",
                    flush=True,
                )
            out = self._base_pose_dict()
            out["status"] = "completed"
            return out

        if method == "robot.get_observation":
            if self.mode == "handover":
                cams = [self._cam_packet(c) for c in self._onboard_cam_specs()]
                # Record side-by-side [head_cam | gripper0_gripper_cam] frame whenever observed
                cam_map = {c["name"]: c for c in cams}
                if "head_cam" in cam_map and "gripper0_gripper_cam" in cam_map:
                    h_rgb = np.frombuffer(base64.b64decode(cam_map["head_cam"]["rgb_b64"]), dtype=np.uint8).reshape(480, 640, 3)
                    r0_rgb = np.frombuffer(base64.b64decode(cam_map["gripper0_gripper_cam"]["rgb_b64"]), dtype=np.uint8).reshape(480, 640, 3)
                    self.onboard_cam_frames.append(np.concatenate([h_rgb, r0_rgb], axis=1))
            else:
                cams = [
                    self._cam_packet(self.cam_wide_front),
                    self._cam_packet(self.cam_wide_top),
                    self._cam_packet(self.cam_left_front),
                    self._cam_packet(self.cam_left_side),
                ]
            arms = [{"arm_id": i, "ee_pose": self.dispatch("robot.get_ee_pose", {"arm_id": i})["pose"], "gripper_fraction": 0.5} for i in (0, 1)]
            return {"cameras": cams, "arms": arms}

        if method == "robot.get_tcp_pose":
            pos, q_xyzw = self.sim.arm(side).ee_pose(self.sim.state)
            return [
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
            ]

        if method == "robot.get_ee_pose":
            p = self.dispatch("robot.get_tcp_pose", {"arm_id": aid})
            return {
                "pose": {
                    "position": {"x": p[0], "y": p[1], "z": p[2]},
                    "rotation": {"w": p[3], "x": p[4], "y": p[5], "z": p[6]},
                }
            }

        if method == "robot.get_hand_state":
            q = self.sim.state.joint_q.numpy()
            arm_q = q[self._arm_coords[aid]]
            fq = q[self._finger_coords[aid]]
            fq_tgt = self.q_target[self._finger_coords[aid]]
            eff = np.clip(50.0 * (fq_tgt - fq), -20.0, 20.0)
            return {
                "arm_qpos": arm_q.tolist(),
                "finger_qpos": fq.tolist(),
                "finger_efforts": eff.tolist(),
                "total_finger_effort": float(np.sum(np.abs(eff))),
            }

        if method == "robot.set_hand_qpos":
            fq_tgt = np.asarray(params["finger_qpos"], dtype=np.float32).reshape(20)
            sub_steps = int(params.get("sub_steps", 3))
            n_sim = max(1, sub_steps * (2 if (self.mode == "handover" and aid == 1) else 1))
            self.q_target[self._finger_coords[aid]] = fq_tgt
            self._step(n_sim)
            return self.dispatch("robot.get_hand_state", {"arm_id": aid})

        if method == "robot.get_tcp_force":
            pos, _ = self.sim.arm(side).ee_pose(self.sim.state)
            pos = np.asarray(pos, dtype=np.float64)
            cmd = self._cmd_tcp_pos[aid]
            if cmd is None:
                return [0.0] * 6
            f_xyz = 350.0 * (pos - cmd)
            return [float(f_xyz[0]), float(f_xyz[1]), float(f_xyz[2]), 0.0, 0.0, 0.0]

        if method in ("robot.movel", "robot.movel_smooth_ori"):
            self._last_servol_pose[aid] = None
            self._servol_p_trim[aid] = np.zeros(3)
            self._servol_r_trim[aid] = np.zeros(3)
            pose = np.asarray(params["pose"], dtype=np.float64)
            vel = float(params.get("velocity", 0.08))
            pos_goal = pose[:3]
            q_goal_xyzw = np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64)
            pos_start, q_start_xyzw = self.sim.arm(side).ee_pose(self.sim.state)
            pos_start = np.asarray(pos_start, dtype=np.float64)
            q_start_xyzw = np.asarray(q_start_xyzw, dtype=np.float64)
            if float(np.dot(q_start_xyzw, q_goal_xyzw)) < 0.0:
                q_goal_xyzw = -q_goal_xyzw
            dist = float(np.linalg.norm(pos_goal - pos_start))
            ang = float(Rot.from_quat(q_start_xyzw).inv().__mul__(Rot.from_quat(q_goal_xyzw)).magnitude())
            dur = params.get("duration_steps")
            if self.mode == "handover":
                if dist > 0.30 or ang > 1.2:
                    # Large arm swings (e.g. r0_aim_side_cam ~0.48 m, 110 deg) need more steps
                    # to match the calm speed of shorter motions without altering fine alignment steps.
                    n_steps = int(min(170, max(125, int(np.ceil(max(dist / 0.004, ang / 0.018))))))
                else:
                    n_steps = int(min(100, max(40, int(dur)))) if dur is not None else max(32, min(80, int(np.ceil(max(dist / max(vel * 0.012, 1.0e-3), ang / 0.025)))))
            else:
                n_steps = int(min(70, max(24, int(dur) // 2))) if dur is not None else max(22, min(50, int(np.ceil(max(dist / max(vel * 0.018, 1.5e-3), ang / 0.04)))))
            sub = 2 if self.mode == "handover" else 1
            coords = self._arm_coords[aid]
            use_dls = (dist < 0.08 and ang < 0.35) or (dist < 0.22 and ang < 0.05)
            for s in range(1, n_steps + 1):
                alpha = 0.5 * (1.0 - np.cos(np.pi * s / n_steps))
                pt = (1.0 - alpha) * pos_start + alpha * pos_goal
                qt = (1.0 - alpha) * q_start_xyzw + alpha * q_goal_xyzw
                qt /= np.linalg.norm(qt)
                if use_dls:
                    self._solve_arm_dls_6dof(side, aid, pt, qt, max_iter=12)
                else:
                    self._solve_arm_lm(side, aid, pt, qt)
                self._cmd_tcp_pos[aid] = pt.copy()
                self._step(sub)
            # Closed-loop steady-state PD trim using exact 6-DOF DLS IK (zero deadband)
            for _ in range(3):
                p_act, q_act = self.sim.arm(side).ee_pose(self.sim.state)
                p_err = pos_goal - np.asarray(p_act, dtype=np.float64)
                r_err = Rot.from_quat(q_goal_xyzw) * Rot.from_quat(np.asarray(q_act, dtype=np.float64)).inv()
                if float(np.linalg.norm(p_err)) < 0.0003 and float(r_err.magnitude()) < 0.0015:
                    break
                p_trim = pos_goal + 0.6 * p_err
                q_trim = (Rot.from_rotvec(0.6 * r_err.as_rotvec()) * Rot.from_quat(q_goal_xyzw)).as_quat()
                self._solve_arm_dls_6dof(side, aid, p_trim, q_trim, max_iter=15)
                self._step(4)
            return {"status": "completed"}

        if method == "robot.servol":
            pose = np.asarray(params["pose"], dtype=np.float64)
            pos_goal = pose[:3]
            q_goal_xyzw = np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64)
            coords = self._arm_coords[aid]
            prev = self._last_servol_pose[aid]
            if prev is not None and float(np.max(np.abs(pose - prev))) < 1e-6:
                # Same target repeated in align_peg_camera's settle loop:
                # settle with one gentle 6-DOF DLS PD-droop trim at rep==6 (zero deadband, zero nullspace drift).
                self._servol_repeat[aid] += 1
                if self.mode == "handover" and self._servol_repeat[aid] == 7:
                    p_act, q_act = self.sim.arm(side).ee_pose(self.sim.state)
                    p_err = pos_goal - np.asarray(p_act, dtype=np.float64)
                    r_err = Rot.from_quat(q_goal_xyzw) * Rot.from_quat(np.asarray(q_act, dtype=np.float64)).inv()
                    if float(np.linalg.norm(p_err)) > 0.0002 or float(r_err.magnitude()) > 0.0012:
                        dp = np.clip(0.55 * p_err, -0.004, 0.004)
                        dr = r_err.as_rotvec() * 0.55
                        if float(np.linalg.norm(dr)) > 0.025:
                            dr = dr * (0.025 / float(np.linalg.norm(dr)))
                        self._servol_p_trim[aid] = dp.copy()
                        self._servol_r_trim[aid] = dr.copy()
                        p_trim = pos_goal + dp
                        q_trim = (Rot.from_rotvec(dr) * Rot.from_quat(q_goal_xyzw)).as_quat()
                        q0 = self.q_target[coords].copy()
                        self._solve_arm_dls_6dof(side, aid, p_trim, q_trim, max_iter=15)
                        q1 = self.q_target[coords].copy()
                        for s in range(1, 5):
                            a = 0.5 * (1.0 - np.cos(np.pi * s / 4.0))
                            self.q_target[coords] = (1.0 - a) * q0 + a * q1
                            self._step(2)
                        return {"status": "ok"}
                self._step(2)
                return {"status": "ok"}
            self._last_servol_pose[aid] = pose.copy()
            self._servol_repeat[aid] = 0
            q0 = self.q_target[coords].copy()
            p_act, q_act = self.sim.arm(side).ee_pose(self.sim.state)
            dist = float(np.linalg.norm(pos_goal - np.asarray(p_act, dtype=np.float64)))
            ang = float((Rot.from_quat(q_goal_xyzw) * Rot.from_quat(np.asarray(q_act, dtype=np.float64)).inv()).magnitude())
            if self.mode == "handover" and aid == 1 and dist < 0.020 and ang < 0.08:
                p_solve = pos_goal + self._servol_p_trim[aid]
                q_solve = (Rot.from_rotvec(self._servol_r_trim[aid]) * Rot.from_quat(q_goal_xyzw)).as_quat()
            else:
                p_solve = pos_goal
                q_solve = q_goal_xyzw
            if dist < 0.10 and ang < 0.40:
                self._solve_arm_dls_6dof(side, aid, p_solve, q_solve, max_iter=25)
            else:
                self._solve_arm_lm(side, aid, p_solve, q_solve)
                self._solve_arm_dls_6dof(side, aid, p_solve, q_solve, max_iter=15)
            q1 = self.q_target[coords].copy()
            self._cmd_tcp_pos[aid] = pos_goal.copy()
            n_ramp = 10 if self.mode == "handover" else 2
            for s in range(1, n_ramp + 1):
                a = 0.5 * (1.0 - np.cos(np.pi * s / float(n_ramp)))
                self.q_target[coords] = (1.0 - a) * q0 + a * q1
                self._step(2)
            if self.mode == "handover" and aid == 1:
                peg_p = np.asarray(self.sim["square_peg"].pose, dtype=np.float64)
                R_peg = Rot.from_quat(peg_p[3:7]).as_matrix()
                ax = R_peg[:, 1]  # peg length axis is local +Y
                if ax[2] < 0:
                    ax = -ax
                gt_tilt = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
                # Peg cross-section face normal in XY (local +X axis) -> yaw mod 90 deg
                fx = R_peg[:, 0]
                gt_yaw = float(((np.degrees(np.arctan2(fx[1], fx[0])) + 45.0) % 90.0) - 45.0)
                tip_p = peg_p[:3] - (self.peg_len / 2.0) * ax
                p_post, q_post = self.sim.arm(side).ee_pose(self.sim.state)
                ee_r_err = float(np.degrees((Rot.from_quat(q_goal_xyzw) * Rot.from_quat(np.asarray(q_post, dtype=np.float64)).inv()).magnitude()))
                dofs = self.sim.arm(side).arm_dofs
                lo = self.sim.model.joint_limit_lower.numpy()[dofs]
                hi = self.sim.model.joint_limit_upper.numpy()[dofs]
                qa = self.q_target[coords]
                m_lo = qa - lo
                m_hi = hi - qa
                j_idx = int(np.argmin(np.minimum(m_lo, m_hi)))
                j_mgn = float(min(m_lo[j_idx], m_hi[j_idx]))
                print(
                    f"[servol aid=1] gt_tilt={gt_tilt:.3f} gt_yaw={gt_yaw:+.3f} deg "
                    f"tip_xy=({tip_p[0]*1000:+.2f},{(tip_p[1]-0.5)*1000:+.2f})mm tip_z={tip_p[2]*1000:.2f}mm "
                    f"ee_r_err={ee_r_err:.3f} deg j{j_idx+1}_mgn={j_mgn:.3f}",
                    flush=True,
                )
            return {"status": "ok"}

        if method == "robot.stop_arm":
            q_now = self.sim.state.joint_q.numpy().astype(np.float32)
            self.q_target[self._arm_coords[aid]] = q_now[self._arm_coords[aid]]
            self._step(2)
            return {"status": "stopped"}

        if method == "robot.open_gripper":
            settle = int(params.get("settle_steps", 25))
            q0 = self.q_target[self._finger_coords[aid]].copy()
            tgt = self.preshape_r if (aid == 0 or self.mode == "handover") else RELAXED_OPEN_Q
            for s in range(1, settle + 1):
                a = s / float(settle)
                self.q_target[self._finger_coords[aid]] = (1.0 - a) * q0 + a * tgt
                self._step(1)
            return {"position": 1.0}

        if method == "robot.go_home":
            cur = self.dispatch("robot.get_tcp_pose", {"arm_id": aid})
            cur[2] = max(cur[2], self.desk_z + 0.30)
            self.dispatch("robot.movel", {"pose": cur, "arm_id": aid})
            return {"status": "ok"}

        if method == "sim.get_gt":
            peg = np.asarray(self.sim["square_peg"].pose, dtype=np.float64)
            return {
                "peg_pos": peg[:3].tolist(),
                "peg_quat_xyzw": peg[3:7].tolist(),
                "hole_top": [self.box_xy[0], self.box_xy[1], self.desk_z + self.box_h],
                "expected_seated_z": float(self.desk_z + self.floor_thick + self.peg_len / 2.0),
            }

        if method == "sim.check_success":
            peg = np.asarray(self.sim["square_peg"].pose, dtype=np.float64)
            pos = peg[:3]
            dx, dy = abs(pos[0] - self.box_xy[0]), abs(pos[1] - self.box_xy[1])
            ez = self.desk_z + self.floor_thick + self.peg_len / 2.0
            dz = abs(pos[2] - ez)
            ok = bool(dx < 0.012 and dy < 0.012 and dz < 0.020)
            return {
                "task_completed": ok,
                "success": ok,
                "reward": 1.0 if ok else 0.0,
                "dx": float(dx),
                "dy": float(dy),
                "dz": float(dz),
                "peg_pos": pos.tolist(),
                "expected_seated_z": float(ez),
                "wall_min_clearance_m": float(self._wall_min_clear) if self.wall_size is not None else None,
                "wall_closest_body": self._wall_closest_body if self.wall_size is not None else None,
            }

        if method == "sim.save_video":
            out_mp4 = Path(params["path"])
            fps = int(params.get("fps", 20))
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=7)
            try:
                for fr in self.frames:
                    writer.append_data(fr)
            finally:
                writer.close()
            if self.frames:
                imageio.imwrite(str(out_mp4.with_suffix(".before.png")), self.frames[0])
                imageio.imwrite(str(out_mp4.with_suffix(".after.png")), self.frames[-1])
            if self.onboard_cam_frames:
                cam_mp4 = out_mp4.with_name(out_mp4.stem + "_onboard_cams.mp4")
                cwriter = imageio.get_writer(str(cam_mp4), fps=4, codec="libx264", quality=7)
                try:
                    for fr in self.onboard_cam_frames:
                        cwriter.append_data(fr)
                finally:
                    cwriter.close()
            return {"file_path": str(out_mp4), "num_frames": len(self.frames), "onboard_cam_frames": len(self.onboard_cam_frames)}

        raise ValueError(f"Unknown RPC method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--mode", choices=("single", "handover"), default="single")
    parser.add_argument("--peg-offset", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"))
    parser.add_argument("--box-offset", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"))
    parser.add_argument("--wall-size", type=float, nargs=3, default=None, metavar=("WIDTH_Y", "DEPTH_X", "HEIGHT_Z"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    world = RssTwoDeskWorld(
        mode=args.mode,
        peg_offset=tuple(args.peg_offset),
        box_offset=tuple(args.box_offset),
        wall_size=tuple(args.wall_size) if args.wall_size is not None else None,
    )
    print(
        f"[rss_two_desk_server] Ready ({args.mode}, peg_xy={world.peg_xy}, box_xy={world.box_xy}, wall={world.wall_size}) "
        f"on http://127.0.0.1:{args.port} ({time.perf_counter()-t0:.2f}s)",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                res = world.dispatch(req["method"], req.get("params", {}))
                body = json.dumps({"ok": True, "result": res}).encode("utf-8")
                self.send_response(200)
            except Exception as exc:
                body = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
