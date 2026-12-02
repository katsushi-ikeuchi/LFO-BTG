"""Run full LFO-BT (GaP v3) Two-Desk Mobile Peg-in-Hole with the 20-DOF Robotis HX5-D20
Right Hand and ``lfo-grasp-hx5`` (trained ``size_cal2.py`` / ``active_size.zip`` SAC policy).

Zero oracle information:
  - Receives ONLY a noisy coarse map (~10 cm error) of the two desks.
  - Uses RGB-D cameras (wide_top + wide_front) and mobile platform skills (lfo-move-dx/dy/dz).
  - Replaces Panda parallel gripper with Robotis HX5-D20 (exact URDF & Franka connection).
  - Invokes ``lfo-grasp-hx5`` (size_cal2.py SAC) when closing/grasping the peg.
"""

from __future__ import annotations

import argparse
import json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robotis_hx5_gripper  # noqa: E402, F401
from two_desk_mobile_env import TwoDeskMobilePegEnv  # noqa: E402


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> list[float]:
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


class TwoDeskMobileHX5GaPConnector:
    """GaP Connector for Mobile Franka + 20-DOF Robotis HX5-D20 (zero oracle)."""

    def __init__(self, box_offset_xy: tuple[float, float] = (0.0, 0.0), box_yaw_deg: float = 0.0) -> None:
        np.random.seed(7)
        self._cam_h = 480
        self._cam_w = 640
        ctrl = load_controller_config(default_controller="OSC_POSE")
        ctrl["kp"] = 260.0
        ctrl["damping_ratio"] = 1.2
        self.env = TwoDeskMobilePegEnv(
            gripper_types="RobotisHX5Gripper",
            desk_distance_m=1.00,
            init_base_pos=(-0.82, -0.42, 0.24),  # intentionally ~20 cm back so wide_top sees full peg unoccluded
            init_yaw_deg=0.0,
            peg_width_m=0.045,       # 1.5x width (45 mm) matching active_size.zip training range
            peg_length_m=0.240,      # 2.0x length (240 mm) so >100 mm clears the pinky for 60 mm hole
            hole_clearance_m=0.001,  # 1.0 mm clearance (46 x 46 x 60 mm hole)
            box_offset_xy=box_offset_xy,
            box_yaw_deg=box_yaw_deg,
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["wide_front", "wide_top"],
            camera_heights=self._cam_h,
            camera_widths=self._cam_w,
            camera_depths=True,
            control_freq=20,
            horizon=9000,
        )
        self.capabilities = Capabilities(reset=True, success_check=True, video=True, world_state=False)
        self._frames: list[np.ndarray] = []
        self._hand_q_cmd: np.ndarray = robotis_hx5_gripper.compute_size_cal2_preshape((0.0225, 0.0225, 0.120))
        self._obs: dict[str, Any] = self.env.reset()

        # Initialize Panda arm & OSC nullspace target to size_cal2.py rest posture
        rest_q = np.array([-0.01664124, 0.07485258, -0.01176343, -1.42680791, -0.01028490, 1.16893920, -2.39960431], dtype=np.float64)
        self.env.robots[0].init_qpos = rest_q.copy()
        if hasattr(self.env.robots[0].controller, "initial_joint"):
            self.env.robots[0].controller.initial_joint = rest_q.copy()
        for i, val in enumerate(rest_q):
            jid = self.env.sim.model.joint_name2id(f"robot0_joint{i + 1}")
            self.env.sim.data.qpos[self.env.sim.model.jnt_qposadr[jid]] = float(val)
        self.env.sim.forward()
        self.env.robots[0].controller.update(force=True)
        self.env.robots[0].controller.reset_goal()

        sim = self.env.sim
        self._f_jids = [sim.model.joint_name2id(f"gripper0_finger_r_joint{i}") for i in range(1, 21)]
        self._f_aids = [sim.model.actuator_name2id(f"gripper0_act_finger_r_joint{i}") for i in range(1, 21)]
        for _ in range(10):
            self._step(np.concatenate([np.zeros(6), self._hand_q_cmd]), record=False)
        self._capture()

        self._m_grip = sum(
            float(sim.model.body_mass[b])
            for b in range(sim.model.nbody)
            if (sim.model.body_id2name(b) or "").startswith("gripper0_")
        )
        self._g_world = np.asarray(sim.model.opt.gravity, dtype=np.float64).reshape(3)
        sensor_id = sim.model.sensor_name2id("gripper0_force_ee")
        self._site_id = int(sim.model.sensor_objid[sensor_id])
        self._tool_registry = self._build_registry()

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    def _capture(self) -> None:
        self._frames.append(self._obs["wide_front_image"][::-1].copy())

    def _step(self, action: np.ndarray, record: bool = True) -> None:
        self._obs, _, _, _ = self.env.step(action)
        if record:
            self._capture()

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        rc = reg.register_callable
        rc("robot.get_observation", self._get_observation, summary="Capture RGB-D cameras + arm state.")
        rc("robot.get_tcp_pose", self._get_tcp_pose, summary="Get EE TCP pose [x,y,z,qw,qx,qy,qz].")
        rc("robot.get_ee_pose", self._get_ee_pose, summary="Get EE pose as Se3Pose dict.")
        rc("robot.get_tcp_force", self._get_tcp_force, summary="Get gravity-compensated 6-axis wrist wrench.")
        rc("robot.get_hand_state", self._get_hand_state, summary="Get 20-DOF HX5-D20 finger angles and torques.")
        rc("robot.set_hand_qpos", self._set_hand_qpos, summary="Command 20-DOF HX5-D20 finger targets.", tags=("sim_step",))
        rc("robot.movel", self._movel, summary="Linear Cartesian move to target TCP pose.", tags=("sim_step",))
        rc("robot.servol", self._servol, summary="One-step OSC_POSE Cartesian servo.", tags=("sim_step",))
        rc("robot.stop_arm", self._stop_arm, summary="Hold current pose for one step.", tags=("sim_step",))
        rc("robot.open_gripper", self._open_gripper, summary="Open HX5-D20 fingers to preshape.", tags=("sim_step",))
        rc("robot.close_gripper", self._close_gripper, summary="Run size_cal2.py SAC grasp on HX5-D20.", tags=("sim_step",))
        rc("robot.go_home", self._go_home, summary="Retract arm upward.", tags=("sim_step",))
        rc("base.get_pose", self._base_get_pose, summary="Get mobile platform pose.")
        rc("base.move_delta", self._base_move_delta, summary="Move mobile platform by (dx, dy, dz, dtheta_deg).", tags=("sim_step",))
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
        raw_depth = np.clip(
            np.nan_to_num(raw_depth, nan=1.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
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
        cam_xpos = np.asarray(sim.data.get_camera_xpos(cam_name), dtype=np.float64)
        cam_xmat = np.asarray(sim.data.get_camera_xmat(cam_name), dtype=np.float64).reshape(3, 3)
        r_world_cv = cam_xmat @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = mat2quat(r_world_cv)
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        return {
            "name": cam_name,
            "rgb": rgb,
            "depth": depth_metric,
            "intrinsics": intrinsics,
            "pose": make_pose(cam_xpos, q_wxyz),
        }

    def _get_observation(self) -> dict[str, Any]:
        cams = [
            self._build_cam_frame("wide_front"),
            self._build_cam_frame("wide_top"),
            self._build_cam_frame("left_front"),
            self._build_cam_frame("left_side"),
        ]
        try:
            gcam = self._build_cam_frame("gripper0_gripper_cam")
            gcam["name"] = "gripper_cam"
            cams.append(gcam)
        except ValueError:
            pass
        return {
            "cameras": cams,
            "arms": [{"ee_pose": self._get_ee_pose(0)["pose"], "gripper_fraction": 0.5}],
        }

    def _get_hand_state(self) -> dict[str, Any]:
        sim = self.env.sim
        arm_q = [float(v) for v in self.env.robots[0]._joint_positions]
        fq = [float(sim.data.qpos[sim.model.jnt_qposadr[j]]) for j in self._f_jids]
        fe = [float(sim.data.actuator_force[a]) for a in self._f_aids]
        return {
            "arm_qpos": arm_q,
            "finger_qpos": fq,
            "finger_efforts": fe,
            "total_finger_effort": float(np.sum(np.abs(fe))),
        }

    def _set_hand_qpos(self, finger_qpos: list[float], sub_steps: int = 3) -> dict[str, Any]:
        self._hand_q_cmd = np.asarray(finger_qpos, dtype=np.float64).reshape(20)
        act = np.concatenate([np.zeros(6, dtype=np.float64), self._hand_q_cmd])
        for _ in range(max(1, int(sub_steps))):
            self._step(act)
        return self._get_hand_state()

    def _base_get_pose(self) -> dict[str, Any]:
        return self.env.get_base_pose_dict()

    def _base_move_delta(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, dtheta_deg: float = 0.0) -> dict[str, Any]:
        dist = float(np.linalg.norm([dx, dy, dz]))
        if dist < 1e-4 and abs(dtheta_deg) < 1e-3:
            out = self.env.get_base_pose_dict()
            out["status"] = "completed"
            return out
        n_steps = max(10, int(round(max(dist / 0.005, abs(dtheta_deg) / 2.0))))
        n_sub = int(round(self.env.control_timestep / self.env.model_timestep))
        total_sub = n_steps * n_sub
        self.env._substep_base_delta[:] = [
            float(dx) / total_sub,
            float(dy) / total_sub,
            float(dz) / total_sub,
            -float(dtheta_deg) / total_sub,
        ]
        hold_arm = np.concatenate([np.zeros(6, dtype=np.float64), self._hand_q_cmd])
        rec_stride = max(1, n_steps // 45)
        try:
            for i in range(n_steps):
                self._step(hold_arm, record=(i % rec_stride == 0 or i == n_steps - 1))
        finally:
            self.env._substep_base_delta[:] = 0.0
        out = self.env.get_base_pose_dict()
        out["status"] = "completed"
        return out

    def _get_tcp_pose(self, arm_id: int = 0, origin_link_name: str = "world") -> list[float]:
        del arm_id, origin_link_name
        pos = np.asarray(self._obs["robot0_eef_pos"], dtype=np.float64)
        q = _quat_xyzw_to_wxyz(np.asarray(self._obs["robot0_eef_quat"], dtype=np.float64))
        return [float(pos[0]), float(pos[1]), float(pos[2]), *q]

    def _get_ee_pose(self, arm_id: int = 0) -> dict[str, Any]:
        p = self._get_tcp_pose(arm_id=arm_id)
        return {
            "pose": {
                "position": {"x": p[0], "y": p[1], "z": p[2]},
                "rotation": {"w": p[3], "x": p[4], "y": p[5], "z": p[6]},
            }
        }

    def _get_tcp_force(self, arm_id: int = 0, origin_link_name: str = "world") -> list[float]:
        del arm_id, origin_link_name
        robot = self.env.robots[0]
        sim = self.env.sim
        f_local = np.asarray(robot.ee_force, dtype=np.float64).reshape(3)
        t_local = np.asarray(robot.ee_torque, dtype=np.float64).reshape(3)
        r_site = np.asarray(sim.data.site_xmat[self._site_id], dtype=np.float64).reshape(3, 3)
        f_world = r_site @ (-f_local) - self._m_grip * self._g_world
        t_world = r_site @ (-t_local)
        return [float(v) for v in np.concatenate([f_world, t_world])]

    def _servol(self, pose: list[float], arm_id: int = 0, origin_link_name: str = "world") -> dict[str, str]:
        del arm_id, origin_link_name
        tpos = np.asarray(pose[:3], dtype=np.float64)
        tquat_xyzw = np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64)
        cpos = np.asarray(self._obs["robot0_eef_pos"], dtype=np.float64)
        cquat_xyzw = np.asarray(self._obs["robot0_eef_quat"], dtype=np.float64)
        dpos = tpos - cpos
        dori = orientation_error(quat2mat(tquat_xyzw), quat2mat(cquat_xyzw))
        arm_act = np.concatenate([np.clip(dpos / 0.014, -1.0, 1.0), np.clip(dori / 0.10, -1.0, 1.0)])
        self._step(np.concatenate([arm_act, self._hand_q_cmd]))
        return {"status": "ok"}

    def _movel(self, pose: list[float], arm_id: int = 0, velocity: float = 0.08, origin_link_name: str = "world") -> dict[str, str]:
        del velocity
        tpos = np.asarray(pose[:3], dtype=np.float64)
        tmat = quat2mat(np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64))
        for _ in range(130):
            self._servol(pose, arm_id=arm_id, origin_link_name=origin_link_name)
            cpos = np.asarray(self._obs["robot0_eef_pos"], dtype=np.float64)
            cmat = quat2mat(np.asarray(self._obs["robot0_eef_quat"], dtype=np.float64))
            if float(np.linalg.norm(tpos - cpos)) < 0.0004 and float(np.linalg.norm(orientation_error(tmat, cmat))) < 0.001:
                break
        return {"status": "completed"}

    def _stop_arm(self, arm_id: int = 0) -> dict[str, str]:
        del arm_id
        self._step(np.concatenate([np.zeros(6, dtype=np.float64), self._hand_q_cmd]))
        return {"status": "stopped"}

    def _open_gripper(self, settle_steps: int = 20, arm_id: int = 0) -> dict[str, float]:
        del arm_id
        # Smooth, symmetric wide-open release so neither thumb nor fingers nudge the seated peg
        q_start = self._hand_q_cmd.copy()
        q_open = np.zeros(20, dtype=np.float64)
        q_open[0] = 0.175
        q_open[1] = -1.745
        q_open[2] = -0.15
        q_open[3] = -0.15
        ramp_steps = 12
        for k in range(1, ramp_steps + 1):
            alpha = k / float(ramp_steps)
            self._hand_q_cmd = (1.0 - alpha) * q_start + alpha * q_open
            self._step(np.concatenate([np.zeros(6, dtype=np.float64), self._hand_q_cmd]))
        act = np.concatenate([np.zeros(6, dtype=np.float64), self._hand_q_cmd])
        for _ in range(max(1, int(settle_steps) - ramp_steps)):
            self._step(act)
        return {"position": 1.0}

    def _close_gripper(self, settle_steps: int = 45, arm_id: int = 0) -> dict[str, float]:
        """Direct close tool also invokes the trained size_cal2.py SAC actor."""
        del arm_id
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lfo_skills" / "skills" / "lfo-grasp-hx5" / "scripts"))
        from grasp_size_cal2 import _get_actor  # noqa: E402

        actor = _get_actor()
        prev_a = np.zeros(2, dtype=np.float32)
        cur_q = self._hand_q_cmd.copy()
        ee = self._get_tcp_pose()[:3]
        for st in range(1, max(15, int(settle_steps)) + 1):
            hs = self._get_hand_state()
            dof = np.concatenate([hs["arm_qpos"], hs["finger_qpos"]]).astype(np.float32)
            obs64 = np.concatenate(
                [
                    dof[:15],
                    np.asarray(ee, dtype=np.float32),
                    np.asarray(hs["finger_qpos"], dtype=np.float32),
                    np.array([0.015, 0.015, 0.060], dtype=np.float32),
                    np.asarray(hs["finger_efforts"], dtype=np.float32),
                    prev_a,
                    np.array([st / float(settle_steps)], dtype=np.float32),
                ]
            )
            a = np.clip(actor.predict(obs64), -1.0, 1.0)
            prev_a = a.copy()
            for i in range(5):
                idx = i * 4
                if i == 0:
                    cur_q[idx + 2] = np.clip(cur_q[idx + 2] + float(a[0]) * 0.02, -0.2, 0.95)
                    cur_q[idx + 3] = np.clip(cur_q[idx + 3] + float(a[0]) * 0.02, -0.2, 0.95)
                else:
                    cur_q[idx + 1] = np.clip(cur_q[idx + 1] + float(a[1]) * 0.03, 0.0, 1.15)
                    cur_q[idx + 2] = np.clip(cur_q[idx + 2] + float(a[1]) * 0.03, 0.0, 1.15)
                    cur_q[idx + 3] = np.clip(cur_q[idx + 3] + float(a[1]) * 0.03, 0.0, 1.15)
            self._set_hand_qpos(cur_q.tolist(), sub_steps=3)
        return {"position": 0.0}

    def _go_home(self) -> None:
        cur = self._get_tcp_pose()
        cur[2] = max(cur[2], float(self.env.desk_height) + 0.25)
        self._movel(cur)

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
    parser = argparse.ArgumentParser(description="Run Two-Desk Mobile HX5-D20 Peg-in-Hole GaP workflow.")
    parser.add_argument("--box-dx", type=float, default=0.0, help="Holed box X offset on Left Desk (m), e.g. -0.01")
    parser.add_argument("--box-dy", type=float, default=0.0, help="Holed box Y offset on Left Desk (m)")
    parser.add_argument("--box-yaw", type=float, default=0.0, help="Holed box yaw rotation (deg), e.g. -5.0")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    graph_dir = repo / "examples/lfo_verify/graph_two_desk_hx5_peg_in_hole"
    wf = json.loads((graph_dir / "workflow.json").read_text())

    print("=== GaP Two-Desk Mobile HX5-D20 Peg-in-Hole Graph (gap.viz.to_text) ===")
    print(gap.viz.to_text(wf))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = repo / f"outputs/run_gap_two_desk_hx5_{stamp}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    conn = TwoDeskMobileHX5GaPConnector(box_offset_xy=(args.box_dx, args.box_dy), box_yaw_deg=args.box_yaw)
    try:
        gt_peg = conn.env.get_peg_pos()
        gt_hole = np.array([conn.env.box_center_xy[0], conn.env.box_center_xy[1], conn.env.desk_height + conn.env.box_height_m])
        result = gap.execute(graph_dir, conn, skills=[repo / "lfo_skills"], trace_dir=trace_dir)
        completed, reward = conn.check_success()
        peg_final = conn.env.get_peg_pos()
        expected_z = conn.env.desk_height + conn.env.floor_thick_m + conn.env.peg_half_size[2]

        vid = conn.save_video(trace_dir / "run_video.mp4", fps=20)
        imageio.imwrite(trace_dir / "before.png", conn._frames[0])
        imageio.imwrite(trace_dir / "after.png", conn._frames[-1])

        print("\n=== GaP Two-Desk Mobile HX5-D20 Summary ===")
        for label, rel, gt in [
            ("perceived_peg ", "node_data/perceive_peg/output.json", gt_peg),
            ("perceived_hole", "node_data/perceive_hole/output.json", gt_hole),
        ]:
            f = trace_dir / rel
            if f.exists():
                d = json.loads(f.read_text())
                val = np.array(d.get("perceived_peg_center", d.get("perceived_hole_top"))[:3])
                err = float(np.linalg.norm(val - gt) * 1000.0)
                print(f"{label}: {np.round(val, 4)} vs GT {gt.round(4)} (err={err:.1f} mm)")
        gf = trace_dir / "node_data/grasp_hx5_sg.grasp_size_cal2/output.json"
        if gf.exists():
            gd = json.loads(gf.read_text())
            print(f"grasp_hx5     : steps={gd['grasp_steps']}, effort={gd['total_finger_effort']:.2f}")
        ins_file = trace_dir / "node_data/insert_peg_sg.insert_and_seat/output.json"
        if ins_file.exists():
            ins = json.loads(ins_file.read_text())
            print(f"insert_route  : {ins['route']} (depth={ins['insertion_depth_m']*1000:.1f} mm)")
        al_file = trace_dir / "node_data/align_peg_sg.align_peg_camera/output.json"
        if not al_file.exists():
            al_file = trace_dir / "node_data/align_peg_pose/output.json"
        if al_file.exists():
            al = json.loads(al_file.read_text())
            print(f"align_peg_pose: cam_tilt={al['final_tilt_deg']:.2f} deg, cam_yaw={al['final_yaw_deg']:+.2f} deg, tip={np.round(al['estimated_tip_pos'], 4)}")
        peg_R = conn.env.sim.data.body_xmat[conn.env.peg_body_id].reshape(3, 3)
        ax = peg_R[:, 2] if peg_R[2, 2] >= 0 else -peg_R[:, 2]
        gt_tilt = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
        gt_yaw = ((float(np.degrees(np.arctan2(peg_R[1, 0], peg_R[0, 0]))) + 45.0) % 90.0) - 45.0
        print(f"peg_final_pos : {peg_final.round(4)} (expected seated: [{gt_hole[0]:.3f}, {gt_hole[1]:.3f}, {expected_z:.4f}])")
        print(f"peg_final_ori : GT tilt={gt_tilt:.2f} deg, GT yaw={gt_yaw:+.2f} deg")
        print(f"exit_status   : {result.exit_status}")
        print(f"task_success  : {completed} (reward={reward:.4f})")
        print(f"trace_dir     : {trace_dir}")
        print(f"video         : {vid['file_path']} ({vid['num_frames']} frames)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
