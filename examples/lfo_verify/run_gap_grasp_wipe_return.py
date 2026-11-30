"""Run the GaP v3 workflow ``graph_grasp_wipe_return`` via ``gap.execute()``.

Utilizes GaP's full stack:
  - GaP v3 ``workflow.json`` DAG with 12 LfO subgraphs + native ``robot.*`` tool nodes
  - Unmodified canonical LfO skill scripts (``lfo-pick-pc-nc``, ``lfo-bring-nc-nc``,
    ``lfo-place-nc-pc``, ``lfo-wipe-pc1-pc1``)
  - GaP ``WorkflowExecutor`` (``gap.execute``) with full ``dag_trace.json`` & ``node_data/``
  - GaP ``ToolRegistry``, ``Capabilities``, ``sim.check_success``, and ``gap.viz.to_text``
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

# Reuse SpongeWipeDeskEnv from our verified MuJoCo scene
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_grasp_wipe_return_demo import SpongeWipeDeskEnv  # noqa: E402


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> list[float]:
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


class SpongeWipeGaPConnector:
    """GaP-compatible Connector wrapping ``SpongeWipeDeskEnv`` for ``gap.execute()``."""

    def __init__(self) -> None:
        np.random.seed(7)
        ctrl = load_controller_config(default_controller="OSC_POSE")
        self._cam_h = 480
        self._cam_w = 640
        self.env = SpongeWipeDeskEnv(
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names="agentview",
            camera_heights=self._cam_h,
            camera_widths=self._cam_w,
            camera_depths=True,
            control_freq=20,
            horizon=2000,
        )
        self.capabilities = Capabilities(
            reset=True,
            success_check=True,
            video=True,
            world_state=False,
        )
        self._frames: list[np.ndarray] = []
        self._gripper_cmd: float = -1.0  # -1 open, +1 closed
        self._obs: dict[str, Any] = self.env.reset()
        for _ in range(5):
            self._step(np.array([0, 0, 0, 0, 0, 0, self._gripper_cmd], dtype=np.float64), record=False)
        self._capture()
        self.sponge_init = self.env.get_sponge_pos()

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
        self._frames.append(self._obs["agentview_image"][::-1].copy())

    def _step(self, action: np.ndarray, record: bool = True) -> None:
        self._obs, _, _, _ = self.env.step(action)
        if record:
            self._capture()

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        rc = reg.register_callable
        rc("robot.get_observation", self._get_observation, summary="Capture RGB-D camera observation + arm state.")
        rc("robot.get_tcp_pose", self._get_tcp_pose, summary="Get EE TCP pose [x,y,z,qw,qx,qy,qz].")
        rc("robot.get_ee_pose", self._get_ee_pose, summary="Get EE pose as Se3Pose dict.")
        rc("robot.get_tcp_force", self._get_tcp_force, summary="Get gravity-compensated 6-axis wrist wrench.")
        rc("robot.movel", self._movel, summary="Linear Cartesian move to target TCP pose.", tags=("sim_step",))
        rc("robot.servol", self._servol, summary="One-step OSC_POSE Cartesian servo.", tags=("sim_step",))
        rc("robot.stop_arm", self._stop_arm, summary="Hold current pose for one step.", tags=("sim_step",))
        rc("robot.open_gripper", self._open_gripper, summary="Open gripper and settle.", tags=("sim_step",))
        rc("robot.close_gripper", self._close_gripper, summary="Close gripper and settle.", tags=("sim_step",))
        rc("robot.go_home", self._go_home, summary="Retract arm upward to safe home height.", tags=("sim_step",))
        rc("sim.check_success", self._tool_check_success, summary="Check dirt wiped and sponge returned.")
        return reg

    def _get_observation(self) -> dict[str, Any]:
        """Return GaP Observation with agentview RGB, metric Depth, K, and OpenCV cam-to-world pose."""
        sim = self.env.sim
        cam_name = "agentview"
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
        # Convert MuJoCo OpenGL camera frame (+Y up, -Z forward) to OpenCV (+Y down, +Z forward)
        cam_xpos = np.asarray(sim.data.get_camera_xpos(cam_name), dtype=np.float64)
        cam_xmat = np.asarray(sim.data.get_camera_xmat(cam_name), dtype=np.float64).reshape(3, 3)
        r_world_cv = cam_xmat @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = mat2quat(r_world_cv)
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

        return {
            "cameras": [
                {
                    "name": cam_name,
                    "rgb": rgb,
                    "depth": depth_metric,
                    "intrinsics": intrinsics,
                    "pose": make_pose(cam_xpos, q_wxyz),
                }
            ],
            "arms": [
                {
                    "ee_pose": self._get_ee_pose(0)["pose"],
                    "gripper_fraction": 1.0 if self._gripper_cmd < 0 else 0.0,
                }
            ],
        }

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
        self.env.update_wiped_dirt(float(f_world[2]))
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
        action[:3] = np.clip(dpos / 0.05, -1.0, 1.0)
        action[3:6] = np.clip(dori / 0.5, -1.0, 1.0)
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
        for _ in range(90):
            self._servol(pose, arm_id=arm_id, origin_link_name=origin_link_name)
            cpos = np.asarray(self._obs["robot0_eef_pos"], dtype=np.float64)
            if float(np.linalg.norm(np.asarray(pose[:3]) - cpos)) < 0.004:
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
        cur[2] = max(cur[2], float(self.env.table_offset[2]) + 0.16)
        self._movel(cur)

    def _get_wipe_scene(self) -> dict[str, Any]:
        return {
            "sponge_pos": self.sponge_init.tolist(),
            "table_z": float(self.env.table_offset[2]),
            "num_dirt": len(self.env.dirt_positions),
        }

    def check_success(self) -> tuple[bool, float]:
        wiped_ratio = len(self.env.wiped_indices) / max(1, len(self.env.dirt_positions))
        s_final = self.env.get_sponge_pos()
        err_xy = float(np.linalg.norm(s_final[:2] - self.sponge_init[:2]))
        err_z = float(abs(s_final[2] - self.sponge_init[2]))
        returned = err_xy < 0.015 and err_z < 0.015
        completed = (len(self.env.wiped_indices) == len(self.env.dirt_positions)) and returned
        reward = 1.0 if completed else 0.5 * wiped_ratio
        return completed, float(reward)

    def _tool_check_success(self) -> dict[str, Any]:
        completed, reward = self.check_success()
        return {"task_completed": completed, "reward": reward}

    def save_video(self, output_path: str | Path, fps: int = 20) -> dict[str, Any]:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, self._frames, fps=fps)
        return {"success": True, "file_path": str(out), "num_frames": len(self._frames)}

    def close(self) -> None:
        self.env.close()


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    graph_dir = repo / "examples/lfo_verify/graph_grasp_wipe_return"
    wf = json.loads((graph_dir / "workflow.json").read_text())

    print("=== GaP Workflow Graph (gap.viz.to_text) ===")
    print(gap.viz.to_text(wf))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = repo / f"outputs/run_gap_sponge_wipe_{stamp}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    conn = SpongeWipeGaPConnector()
    try:
        result = gap.execute(
            graph_dir,
            conn,
            skills=[repo / "lfo_skills"],
            trace_dir=trace_dir,
        )
        completed, reward = conn.check_success()
        s_final = conn.env.get_sponge_pos()
        err_xy_mm = float(np.linalg.norm(s_final[:2] - conn.sponge_init[:2]) * 1000.0)
        err_z_mm = float(abs(s_final[2] - conn.sponge_init[2]) * 1000.0)
        vid = conn.save_video(trace_dir / "run_video.mp4", fps=20)
        imageio.imwrite(trace_dir / "before.png", conn._frames[0])
        imageio.imwrite(trace_dir / "after.png", conn._frames[-1])

        print("\n=== GaP Execution Summary ===")
        p_out = json.loads((trace_dir / "node_data/perceive_scene/output.json").read_text())
        ps = np.array(p_out["perceived_sponge_pos"], dtype=float)
        p_err_mm = float(np.linalg.norm(ps - conn.sponge_init) * 1000.0)
        print(f"perceived_sponge: {ps.round(4)} vs GT {conn.sponge_init.round(4)} (3D err={p_err_mm:.1f} mm)")
        print(f"perceived_dirt  : {p_out['perceived_dirt_bounds']} | wipe_y={p_out['wipe_y_dist']:.3f}m, shift_x={p_out['shift_x_dist']:.3f}m")
        print(f"exit_status : {result.exit_status}")
        print(f"task_success: {completed} (reward={reward:.4f})")
        print(f"dirt_wiped  : {len(conn.env.wiped_indices)}/{len(conn.env.dirt_positions)}")
        print(f"return_error: XY={err_xy_mm:.1f} mm, Z={err_z_mm:.1f} mm")
        print(f"trace_dir   : {trace_dir}")
        print(f"video       : {vid['file_path']} ({vid['num_frames']} frames)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
