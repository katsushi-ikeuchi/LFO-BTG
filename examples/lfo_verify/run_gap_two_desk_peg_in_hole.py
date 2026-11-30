"""Run full LFO-BT (GaP v3) Two-Desk Mobile Peg-in-Hole via ``gap.execute()``.

Zero oracle information:
  - Receives ONLY a noisy coarse map (~10 cm error) of the two desks.
  - Before grasping and before inserting, perceives exact 3D peg / hole poses via
    RGB-D camera (``robot.get_observation``) and drives the mobile platform
    (``lfo-move-dx``, ``lfo-move-dy``, ``lfo-move-dz``) to IK-reachable distance.
  - Picks the horizontal 30 mm square peg by one end, reorients 90 deg to vertical,
    drives 1.0 m to the Left Desk, and inserts into the 31 mm hole (1.0 mm clearance)
    using ``lfo-insert-nc-pr``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import gap
from gap.connector.core import Capabilities
from gap_core.tools import ToolRegistry
from gap_core.types import make_pose
from robosuite.controllers import load_controller_config
from robosuite.utils.camera_utils import get_real_depth_map
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import mat2quat, quat2mat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from two_desk_mobile_env import TwoDeskMobilePegEnv  # noqa: E402


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> list[float]:
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


class TwoDeskMobileGaPConnector:
    """GaP Connector wrapping ``TwoDeskMobilePegEnv`` (RGB-D + 6-axis force + mobile base, zero oracle)."""

    def __init__(self) -> None:
        np.random.seed(7)
        self._cam_h = 480
        self._cam_w = 640
        ctrl = load_controller_config(default_controller="OSC_POSE")
        self.env = TwoDeskMobilePegEnv(
            desk_distance_m=1.00,
            init_base_pos=(-0.62, -0.42, 0.62),  # intentionally offset ~10 cm from ideal peg standoff
            init_yaw_deg=0.0,
            controller_configs=ctrl,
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
        self.capabilities = Capabilities(reset=True, success_check=True, video=True, world_state=False)
        self._frames: list[np.ndarray] = []
        self._gripper_cmd: float = -1.0
        self._obs: dict[str, Any] = self.env.reset()
        for _ in range(10):
            self._step(np.array([0, 0, 0, 0, 0, 0, self._gripper_cmd], dtype=np.float64), record=False)
        self._capture()

        sim = self.env.sim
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
        # Record wide_front so both desks, mobile base, peg, and holed box are all visible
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
        rc("robot.movel", self._movel, summary="Linear Cartesian move to target TCP pose.", tags=("sim_step",))
        rc("robot.servol", self._servol, summary="One-step OSC_POSE Cartesian servo.", tags=("sim_step",))
        rc("robot.stop_arm", self._stop_arm, summary="Hold current pose for one step.", tags=("sim_step",))
        rc("robot.open_gripper", self._open_gripper, summary="Open gripper and settle.", tags=("sim_step",))
        rc("robot.close_gripper", self._close_gripper, summary="Close gripper and settle.", tags=("sim_step",))
        rc("robot.go_home", self._go_home, summary="Retract arm upward.", tags=("sim_step",))
        rc("base.get_pose", self._base_get_pose, summary="Get mobile platform pose.")
        rc("base.move_delta", self._base_move_delta, summary="Move mobile platform by (dx, dy, dz [m], dtheta_deg).", tags=("sim_step",))
        rc("sim.check_success", self._tool_check_success, summary="Check whether peg is seated in Left Desk hole.")
        return reg

    def _build_cam_frame(self, cam_name: str) -> dict[str, Any]:
        sim = self.env.sim
        rgb = self._obs[f"{cam_name}_image"][::-1].copy()
        raw_depth = np.clip(
            np.nan_to_num(self._obs[f"{cam_name}_depth"][::-1], nan=1.0, posinf=1.0, neginf=0.0),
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
        return {
            "cameras": [self._build_cam_frame("wide_front"), self._build_cam_frame("wide_top")],
            "arms": [
                {
                    "ee_pose": self._get_ee_pose(0)["pose"],
                    "gripper_fraction": 1.0 if self._gripper_cmd < 0 else 0.0,
                }
            ],
        }

    def _base_get_pose(self) -> dict[str, Any]:
        return self.env.get_base_pose_dict()

    def _base_move_delta(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        dtheta_deg: float = 0.0,
    ) -> dict[str, Any]:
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
        hold_arm = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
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
        action = np.empty(7, dtype=np.float64)
        action[:3] = np.clip(dpos / 0.025, -1.0, 1.0)
        action[3:6] = np.clip(dori / 0.30, -1.0, 1.0)
        action[6] = self._gripper_cmd
        self._step(action)
        return {"status": "ok"}

    def _movel(
        self,
        pose: list[float],
        arm_id: int = 0,
        velocity: float = 0.08,
        origin_link_name: str = "world",
    ) -> dict[str, str]:
        del velocity
        tpos = np.asarray(pose[:3], dtype=np.float64)
        tmat = quat2mat(np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64))
        for _ in range(120):
            self._servol(pose, arm_id=arm_id, origin_link_name=origin_link_name)
            cpos = np.asarray(self._obs["robot0_eef_pos"], dtype=np.float64)
            cmat = quat2mat(np.asarray(self._obs["robot0_eef_quat"], dtype=np.float64))
            pos_err = float(np.linalg.norm(tpos - cpos))
            ori_err = float(np.linalg.norm(orientation_error(tmat, cmat)))
            if pos_err < 0.0025 and ori_err < 0.03:
                break
        return {"status": "completed"}

    def _stop_arm(self, arm_id: int = 0) -> dict[str, str]:
        del arm_id
        self._step(np.array([0, 0, 0, 0, 0, 0, self._gripper_cmd], dtype=np.float64))
        return {"status": "stopped"}

    def _open_gripper(self, settle_steps: int = 20, arm_id: int = 0) -> dict[str, float]:
        del arm_id
        self._gripper_cmd = -1.0
        for _ in range(max(1, int(settle_steps))):
            self._step(np.array([0, 0, 0, 0, 0, 0, self._gripper_cmd], dtype=np.float64))
        return {"position": 1.0}

    def _close_gripper(self, settle_steps: int = 25, arm_id: int = 0) -> dict[str, float]:
        del arm_id
        self._gripper_cmd = 1.0
        for _ in range(max(1, int(settle_steps))):
            self._step(np.array([0, 0, 0, 0, 0, 0, self._gripper_cmd], dtype=np.float64))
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
    repo = Path(__file__).resolve().parents[2]
    graph_dir = repo / "examples/lfo_verify/graph_two_desk_peg_in_hole"
    wf = json.loads((graph_dir / "workflow.json").read_text())

    print("=== GaP Two-Desk Mobile Peg-in-Hole Graph (gap.viz.to_text) ===")
    print(gap.viz.to_text(wf))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = repo / f"outputs/run_gap_two_desk_{stamp}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    conn = TwoDeskMobileGaPConnector()
    try:
        gt_peg = conn.env.get_peg_pos()
        gt_hole = np.array([conn.env.left_desk_xy[0], conn.env.left_desk_xy[1], conn.env.desk_height + conn.env.box_height_m])
        result = gap.execute(graph_dir, conn, skills=[repo / "lfo_skills"], trace_dir=trace_dir)
        completed, reward = conn.check_success()
        peg_final = conn.env.get_peg_pos()
        expected_z = conn.env.desk_height + conn.env.floor_thick_m + conn.env.peg_half_size[2]

        vid = conn.save_video(trace_dir / "run_video.mp4", fps=20)
        imageio.imwrite(trace_dir / "before.png", conn._frames[0])
        imageio.imwrite(trace_dir / "after.png", conn._frames[-1])

        print("\n=== GaP Two-Desk Mobile Peg-in-Hole Summary ===")
        p_peg_file = trace_dir / "node_data/perceive_peg/output.json"
        if p_peg_file.exists():
            pp = json.loads(p_peg_file.read_text())
            err_p = float(np.linalg.norm(np.array(pp["perceived_peg_center"][:3]) - gt_peg) * 1000.0)
            print(f"perceived_peg : {np.round(pp['perceived_peg_center'][:3], 4)} vs GT {gt_peg.round(4)} (err={err_p:.1f} mm)")
        p_hole_file = trace_dir / "node_data/perceive_hole/output.json"
        if p_hole_file.exists():
            ph = json.loads(p_hole_file.read_text())
            err_h = float(np.linalg.norm(np.array(ph["perceived_hole_top"]) - gt_hole) * 1000.0)
            print(f"perceived_hole: {np.round(ph['perceived_hole_top'], 4)} vs GT {gt_hole.round(4)} (err={err_h:.1f} mm)")
        ins_file = trace_dir / "node_data/insert_peg_sg.insert_and_seat/output.json"
        if ins_file.exists():
            ins = json.loads(ins_file.read_text())
            print(f"insert_route  : {ins['route']} (depth={ins['insertion_depth_m']*1000:.1f} mm)")
        print(f"peg_final_pos : {peg_final.round(4)} (expected seated: [{gt_hole[0]:.3f}, {gt_hole[1]:.3f}, {expected_z:.4f}])")
        print(f"exit_status   : {result.exit_status}")
        print(f"task_success  : {completed} (reward={reward:.4f})")
        print(f"trace_dir     : {trace_dir}")
        print(f"video         : {vid['file_path']} ({vid['num_frames']} frames)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
