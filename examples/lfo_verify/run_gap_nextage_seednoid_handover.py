"""Run full LFO-BT (GaP v3) Wheeled Dual-Arm Humanoid (Kawada NEXTAGE upper body +
SEED-Noid wheeled lifter + L/R HX5-D20 hands) Handover & Vertical Peg-in-Hole.

Demonstrates embodiment-agnostic transfer: the exact same 10 canonical `lfo_skills/`
routines used on the dual-robot mobile Franka platform execute directly on the single
NEXTAGE x SEED-Noid humanoid by swapping only the GaP Connector.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import gap
import imageio.v2 as imageio
import numpy as np
from gap.connector.core import Capabilities
from gap_core.tools import ToolRegistry
from gap_core.types import make_pose
from robosuite.controllers import load_controller_config
from robosuite.utils.camera_utils import get_real_depth_map
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import mat2quat, quat2mat
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robotis_hx5_gripper  # noqa: E402, F401
from nextage_seednoid_env import NextageSeednoidPegEnv  # noqa: E402


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> list[float]:
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


class NextageSeednoidHX5GaPConnector:
    """GaP Connector for Wheeled Dual-Arm Humanoid (NEXTAGE upper + SEED-Noid lower + L/R HX5-D20)."""

    def __init__(
        self,
        box_offset_xy: tuple[float, float] = (0.0, 0.0),
        box_yaw_deg: float = 0.0,
        peg_length_m: float = 0.360,
    ) -> None:
        np.random.seed(7)
        self._cam_h = 480
        self._cam_w = 640
        self.peg_length_m = float(peg_length_m)
        c0 = load_controller_config(default_controller="OSC_POSE")
        c1 = load_controller_config(default_controller="OSC_POSE")
        for c in (c0, c1):
            c["kp"] = 260.0
            c["damping_ratio"] = 1.2

        self.env = NextageSeednoidPegEnv(
            desk_distance_m=1.00,
            init_base_pos=(-0.82, 0.00, 0.24),
            init_yaw_deg=0.0,
            shoulder_half_y=0.29,
            peg_width_m=0.045,
            peg_length_m=self.peg_length_m,
            hole_clearance_m=0.001,
            box_offset_xy=box_offset_xy,
            box_yaw_deg=box_yaw_deg,
            gripper_types=("RobotisHX5Gripper", "RobotisHX5LeftGripper"),
            controller_configs=[c0, c1],
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["wide_front", "head_cam"],
            camera_heights=self._cam_h,
            camera_widths=self._cam_w,
            camera_depths=True,
            control_freq=20,
            horizon=12000,
        )
        self.capabilities = Capabilities(reset=True, success_check=True, video=True, world_state=False)
        self._frames: list[np.ndarray] = []
        preshape = robotis_hx5_gripper.compute_size_cal2_preshape((0.0225, 0.0225, 0.120))
        self._hand_cmd = [preshape.copy(), preshape.copy()]
        self._hold_target: list[tuple[np.ndarray, np.ndarray] | None] = [None, None]
        self._obs: dict[str, Any] = self.env.reset()

        # Elbow-out mirrored dual-arm posture for wide central chest workspace
        rest_q0 = np.array([-0.24, 0.08, 0.28, -1.42, -0.18, 1.18, -2.35], dtype=np.float64)
        q7_mirror = -1.5 * math.pi - rest_q0[6]
        rest_q1 = np.array([-rest_q0[0], rest_q0[1], -rest_q0[2], rest_q0[3], -rest_q0[4], rest_q0[5], q7_mirror], dtype=np.float64)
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

        sim = self.env.sim
        self._f_jids = [
            [sim.model.joint_name2id(f"gripper0_finger_r_joint{i}") for i in range(1, 21)],
            [sim.model.joint_name2id(f"gripper1_finger_l_joint{i}") for i in range(1, 21)],
        ]
        self._f_aids = [
            [sim.model.actuator_name2id(f"gripper0_act_finger_r_joint{i}") for i in range(1, 21)],
            [sim.model.actuator_name2id(f"gripper1_act_finger_l_joint{i}") for i in range(1, 21)],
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
        self._site_ids = [int(sim.model.sensor_objid[sim.model.sensor_name2id(f"gripper{idx}_force_ee")]) for idx in range(2)]

        for _ in range(10):
            self._step(None, None, record=False)
        for idx in range(2):
            self._hold_target[idx] = self._get_eef_raw(idx)
        self._capture()
        self._tool_registry = self._build_registry()

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    def _capture(self) -> None:
        self._frames.append(self._obs["wide_front_image"][::-1].copy())

    def _get_eef_raw(self, rid: int) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self._obs[f"robot{rid}_eef_pos"], dtype=np.float64).copy()
        mat = quat2mat(np.asarray(self._obs[f"robot{rid}_eef_quat"], dtype=np.float64))
        return pos, mat

    def _compute_hold_action(self, rid: int) -> np.ndarray:
        tgt = self._hold_target[rid]
        if tgt is None:
            return np.zeros(6, dtype=np.float64)
        cur_pos, cur_mat = self._get_eef_raw(rid)
        tpos, tmat = tgt
        dp = np.clip((tpos - cur_pos) * 5.0, -0.35, 0.35)
        dr = np.clip(orientation_error(tmat, cur_mat) * 1.4, -0.45, 0.45)
        return np.concatenate([dp, dr])

    def _step(self, a0: np.ndarray | None = None, a1: np.ndarray | None = None, record: bool = True) -> None:
        v0 = self._compute_hold_action(0) if a0 is None else np.asarray(a0, dtype=np.float64)
        v1 = self._compute_hold_action(1) if a1 is None else np.asarray(a1, dtype=np.float64)
        act = np.concatenate([v0, self._hand_cmd[0], v1, self._hand_cmd[1]])
        self._obs, _, _, _ = self.env.step(act)
        if record:
            self._capture()

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        rc = reg.register_callable
        rc("robot.get_observation", self._get_observation, summary="Capture RGB-D cameras + both arm states.")
        rc("robot.get_tcp_pose", self._get_tcp_pose, summary="Get EE TCP pose [x,y,z,qw,qx,qy,qz] for arm_id.")
        rc("robot.get_ee_pose", self._get_ee_pose, summary="Get EE pose as Se3Pose dict for arm_id.")
        rc("robot.get_tcp_force", self._get_tcp_force, summary="Get gravity-compensated 6-axis wrist wrench for arm_id.")
        rc("robot.get_hand_state", self._get_hand_state, summary="Get 20-DOF HX5-D20 finger angles and torques for arm_id.")
        rc("robot.set_hand_qpos", self._set_hand_qpos, summary="Command 20-DOF HX5-D20 finger targets for arm_id.", tags=("sim_step",))
        rc("robot.movel", self._movel, summary="Linear Cartesian move to target TCP pose for arm_id.", tags=("sim_step",))
        rc("robot.movel_smooth_ori", self._movel_smooth_ori, summary="Cosine-eased SLERP move for arm_id.", tags=("sim_step",))
        rc("robot.servol", self._servol, summary="One-step OSC_POSE Cartesian servo for arm_id.", tags=("sim_step",))
        rc("robot.stop_arm", self._stop_arm, summary="Hold current pose for arm_id.", tags=("sim_step",))
        rc("robot.open_gripper", self._open_gripper, summary="Smoothly open HX5-D20 hand for arm_id.", tags=("sim_step",))
        rc("robot.go_home", self._go_home, summary="Retract arm_id upward.", tags=("sim_step",))
        rc("base.get_pose", self._base_get_pose, summary="Get single SEED-Noid mobile base & lifter pose.")
        rc("base.move_delta", self._base_move_delta, summary="Move SEED-Noid wheeled base & lifter by (dx, dy, dz, dtheta_deg).", tags=("sim_step",))
        rc("sim.check_success", self._tool_check_success, summary="Check whether peg is seated in Left Desk hole.")
        return reg

    def _build_cam_frame(self, cam_name: str) -> dict[str, Any]:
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
        intrinsics = np.array(
            [[f, 0.0, 0.5 * self._cam_w], [0.0, f, 0.5 * self._cam_h], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        cam_pos = np.asarray(sim.data.cam_xpos[cam_id], dtype=np.float64)
        cam_R_gl = np.asarray(sim.data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        cam_R_cv = cam_R_gl @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = mat2quat(cam_R_cv)
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        return {
            "name": cam_name,
            "rgb": rgb,
            "depth": depth_metric,
            "intrinsics": intrinsics,
            "pose": make_pose(cam_pos, q_wxyz),
            "extrinsics": {"position": cam_pos.tolist(), "rotation_matrix": cam_R_cv.tolist()},
        }

    def _get_observation(self, **_: Any) -> dict[str, Any]:
        """Expose ONLY the 3 onboard robot RGB-D cameras (ZERO external arena cameras!)."""
        arms = [{"arm_id": rid, "ee_pose": self._get_ee_pose(arm_id=rid)["pose"]} for rid in range(2)]
        cameras = [
            self._build_cam_frame("head_cam"),
            self._build_cam_frame("gripper0_gripper_cam"),
            self._build_cam_frame("gripper1_gripper_cam"),
        ]
        return {"arms": arms, "cameras": cameras}

    def _get_tcp_pose(self, arm_id: int = 0, origin_link_name: str = "world", **_: Any) -> list[float]:
        rid = int(arm_id)
        pos = np.asarray(self._obs[f"robot{rid}_eef_pos"], dtype=np.float64)
        q_xyzw = np.asarray(self._obs[f"robot{rid}_eef_quat"], dtype=np.float64)
        return [float(pos[0]), float(pos[1]), float(pos[2]), *_quat_xyzw_to_wxyz(q_xyzw)]

    def _get_ee_pose(self, arm_id: int = 0, **_: Any) -> dict[str, Any]:
        p = self._get_tcp_pose(arm_id=arm_id)
        return {
            "pose": {
                "position": {"x": p[0], "y": p[1], "z": p[2]},
                "rotation": {"w": p[3], "x": p[4], "y": p[5], "z": p[6]},
            }
        }

    def _get_tcp_force(self, arm_id: int = 0, origin_link_name: str = "world", **_: Any) -> list[float]:
        rid = int(arm_id)
        sim = self.env.sim
        R_site = np.asarray(sim.data.site_xmat[self._site_ids[rid]], dtype=np.float64).reshape(3, 3)
        f_raw = np.asarray(self.env.robots[rid].ee_force, dtype=np.float64)
        t_raw = np.asarray(self.env.robots[rid].ee_torque, dtype=np.float64)
        f_world = R_site @ f_raw + self._m_grip[rid] * self._g_world
        t_world = R_site @ t_raw
        return [float(v) for v in np.concatenate([f_world, t_world])]

    def _get_hand_state(self, arm_id: int = 0, **_: Any) -> dict[str, Any]:
        rid = int(arm_id)
        sim = self.env.sim
        arm_q = np.asarray(self.env.robots[rid]._joint_positions, dtype=np.float64)
        finger_q = np.array([float(sim.data.qpos[sim.model.jnt_qposadr[j]]) for j in self._f_jids[rid]], dtype=np.float64)
        finger_eff = np.array([float(sim.data.actuator_force[a]) for a in self._f_aids[rid]], dtype=np.float64)
        return {
            "arm_qpos": arm_q.tolist(),
            "finger_qpos": finger_q.tolist(),
            "finger_efforts": finger_eff.tolist(),
            "total_finger_effort": float(np.sum(np.abs(finger_eff))),
        }

    def _set_hand_qpos(self, finger_qpos: list[float], sub_steps: int = 2, arm_id: int = 0, **_: Any) -> dict[str, Any]:
        rid = int(arm_id)
        self._hand_cmd[rid] = np.asarray(finger_qpos, dtype=np.float64).reshape(20).copy()
        self._hold_target[rid] = self._get_eef_raw(rid)
        n = max(1, int(sub_steps))
        for k in range(n):
            self._step(None, None, record=(k == 0))
        return self._get_hand_state(arm_id=rid)

    def _base_get_pose(self, arm_id: int = 0, **_: Any) -> dict[str, Any]:
        return self.env.get_base_pose_dict(int(arm_id))

    def _base_move_delta(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        dtheta_deg: float = 0.0,
        arm_id: int = 0,
        step_m: float = 0.012,
        **_: Any,
    ) -> dict[str, Any]:
        """Move the single SEED-Noid base & lifter; both NEXTAGE arms track smoothly with the torso."""
        dist = float(np.linalg.norm([dx, dy, dz]))
        n_ctrl = max(1, int(math.ceil(max(dist / float(step_m), abs(dtheta_deg) / 2.0))))
        n_sub = int(round(self.env.control_timestep / self.env.model_timestep))
        n_total = n_ctrl * n_sub
        self.env._substep_base_delta[:] = [dx / n_total, dy / n_total, dz / n_total, dtheta_deg / n_total]

        starts = [self._get_eef_raw(0), self._get_eef_raw(1)]
        delta_vec = np.array([dx, dy, dz], dtype=np.float64)
        for k in range(1, n_ctrl + 1):
            frac = k / float(n_ctrl)
            acts = []
            for rid in range(2):
                tpos = starts[rid][0] + delta_vec * frac
                p_now, r_now = self._get_eef_raw(rid)
                dp = np.clip((tpos - p_now) * 4.5, -0.35, 0.35)
                dr = np.clip(orientation_error(starts[rid][1], r_now) * 1.4, -0.45, 0.45)
                acts.append(np.concatenate([dp, dr]))
            self._step(a0=acts[0], a1=acts[1], record=True)
        self.env._substep_base_delta[:] = 0.0
        for rid in range(2):
            self._hold_target[rid] = (starts[rid][0] + delta_vec, starts[rid][1])
        return {"status": "completed", **self.env.get_base_pose_dict(int(arm_id))}

    def _movel(
        self,
        pose: list[float],
        arm_id: int = 0,
        velocity: float = 0.12,
        origin_link_name: str = "world",
        max_steps: int = 110,
        **_: Any,
    ) -> dict[str, Any]:
        rid = int(arm_id)
        tpos = np.asarray(pose[:3], dtype=np.float64)
        tmat = quat2mat(np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64))
        for _ in range(int(max_steps)):
            cur_pos, cur_mat = self._get_eef_raw(rid)
            perr = tpos - cur_pos
            oerr = orientation_error(tmat, cur_mat)
            if float(np.linalg.norm(perr)) < 0.0020 and float(np.linalg.norm(oerr)) < 0.015:
                break
            dp = np.clip(perr * 5.0, -0.42, 0.42)
            dr = np.clip(oerr * 1.6, -0.55, 0.55)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        self._hold_target[rid] = (tpos.copy(), tmat.copy())
        return {"status": "completed"}

    def _movel_smooth_ori(
        self,
        pose: list[float],
        arm_id: int = 0,
        velocity: float = 0.10,
        origin_link_name: str = "world",
        n_steps: int = 75,
        settle_steps: int = 20,
        **_: Any,
    ) -> dict[str, Any]:
        rid = int(arm_id)
        tpos = np.asarray(pose[:3], dtype=np.float64)
        tmat = quat2mat(np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64))
        start_pos, start_mat = self._get_eef_raw(rid)
        slerp = Slerp([0.0, 1.0], R.from_matrix([start_mat, tmat]))
        for k in range(1, int(n_steps) + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * k / float(n_steps))
            wp_pos = (1.0 - a) * start_pos + a * tpos
            wp_mat = slerp(a).as_matrix()
            cur_pos, cur_mat = self._get_eef_raw(rid)
            dp = np.clip((wp_pos - cur_pos) * 5.0, -0.40, 0.40)
            dr = np.clip(orientation_error(wp_mat, cur_mat) * 1.8, -0.60, 0.60)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        for _ in range(int(settle_steps)):
            cur_pos, cur_mat = self._get_eef_raw(rid)
            dp = np.clip((tpos - cur_pos) * 5.0, -0.35, 0.35)
            dr = np.clip(orientation_error(tmat, cur_mat) * 1.8, -0.55, 0.55)
            act = np.concatenate([dp, dr])
            self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        self._hold_target[rid] = (tpos.copy(), tmat.copy())
        return {"status": "completed"}

    def _servol(self, pose: list[float], arm_id: int = 0, origin_link_name: str = "world", **_: Any) -> dict[str, Any]:
        rid = int(arm_id)
        tpos = np.asarray(pose[:3], dtype=np.float64)
        tmat = quat2mat(np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64))
        cur_pos, cur_mat = self._get_eef_raw(rid)
        dp = np.clip((tpos - cur_pos) / 0.015, -0.60, 0.60)
        dr = np.clip(orientation_error(tmat, cur_mat) / 0.08, -0.60, 0.60)
        act = np.concatenate([dp, dr])
        self._step(a0=act if rid == 0 else None, a1=act if rid == 1 else None, record=True)
        self._hold_target[rid] = (tpos.copy(), tmat.copy())
        return {"status": "completed"}

    def _stop_arm(self, arm_id: int = 0, **_: Any) -> dict[str, Any]:
        rid = int(arm_id)
        self._hold_target[rid] = self._get_eef_raw(rid)
        self._step(None, None, record=True)
        return {"status": "stopped"}

    def _open_gripper(self, settle_steps: int = 20, arm_id: int = 0, **_: Any) -> dict[str, Any]:
        rid = int(arm_id)
        self._hold_target[rid] = self._get_eef_raw(rid)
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
        for k in range(max(1, int(settle_steps) - ramp)):
            self._step(None, None, record=(k % 2 == 0))
        return {"position": 0.0}

    def _go_home(self, arm_id: int = 0, lift_m: float = 0.18, **_: Any) -> dict[str, Any]:
        rid = int(arm_id)
        cur = self._get_tcp_pose(arm_id=rid)
        cur[2] = float(cur[2]) + float(lift_m)
        return self._movel(cur, arm_id=rid)

    def check_success(self) -> tuple[bool, float]:
        ok = self.env.is_peg_seated()
        return ok, 1.0 if ok else 0.0

    def _tool_check_success(self) -> dict[str, Any]:
        ok, rew = self.check_success()
        return {"task_completed": ok, "reward": rew}

    def save_video(self, output_path: str | Path, fps: int = 20) -> dict[str, Any]:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, self._frames, fps=fps)
        return {"success": True, "file_path": str(out), "num_frames": len(self._frames)}

    def close(self) -> None:
        self.env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEXTAGE x SEED-Noid Humanoid GaP Handover workflow.")
    parser.add_argument("--box-dx", type=float, default=0.0, help="Holed box X offset on Left Desk (m)")
    parser.add_argument("--box-dy", type=float, default=0.0, help="Holed box Y offset on Left Desk (m)")
    parser.add_argument("--box-yaw", type=float, default=0.0, help="Holed box yaw rotation (deg)")
    parser.add_argument("--peg-length", type=float, default=0.360, help="Blue peg length (m)")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    graph_dir = repo / "examples/lfo_verify/graph_nextage_seednoid_handover"
    wf = json.loads((graph_dir / "workflow.json").read_text())

    print("=== GaP Wheeled Humanoid (NEXTAGE x SEED-Noid + L/R HX5-D20) Graph ===")
    print(gap.viz.to_text(wf))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = repo / f"outputs/run_gap_nextage_seednoid_{stamp}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    conn = NextageSeednoidHX5GaPConnector(
        box_offset_xy=(args.box_dx, args.box_dy),
        box_yaw_deg=args.box_yaw,
        peg_length_m=args.peg_length,
    )
    try:
        gt_hole = np.array([conn.env.box_center_xy[0], conn.env.box_center_xy[1], conn.env.desk_height + conn.env.box_height_m])
        result = gap.execute(graph_dir, conn, skills=[repo / "lfo_skills"], trace_dir=trace_dir)
        completed, reward = conn.check_success()
        peg_final = conn.env.get_peg_pos()
        expected_z = conn.env.desk_height + conn.env.floor_thick_m + conn.env.peg_half_size[2]

        vid = conn.save_video(trace_dir / "run_video.mp4", fps=20)
        imageio.imwrite(trace_dir / "before.png", conn._frames[0])
        imageio.imwrite(trace_dir / "after.png", conn._frames[-1])

        peg_R = conn.env.sim.data.body_xmat[conn.env.peg_body_id].reshape(3, 3)
        ax = peg_R[:, 2] if peg_R[2, 2] >= 0 else -peg_R[:, 2]
        gt_tilt = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
        gt_yaw = ((float(np.degrees(np.arctan2(peg_R[1, 0], peg_R[0, 0]))) + 45.0) % 90.0) - 45.0

        print("\n=== GaP NEXTAGE x SEED-Noid Summary ===")
        print(f"exit_status   : {result.exit_status}")
        if result.error:
            print(f"error         : {result.error}")
        print(f"peg_final_pos : {peg_final.round(4)} (expected: [{gt_hole[0]:.3f}, {gt_hole[1]:.3f}, {expected_z:.4f}])")
        print(f"peg_final_ori : GT tilt={gt_tilt:.2f} deg, GT yaw={gt_yaw:+.2f} deg")
        print(f"task_success  : {completed} (reward={reward:.4f})")
        print(f"trace_dir     : {trace_dir}")
        print(f"video         : {vid['file_path']} ({vid['num_frames']} frames)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
