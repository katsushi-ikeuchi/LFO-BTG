"""Run GaP v3 Mobile Franka verification workflow exercising all 4 platform LfO skills:
  - lfo-move-dx   (meters)
  - lfo-move-dy   (meters)
  - lfo-move-dz   (meters)
  - lfo-rotate-dt (degrees: + = right / clockwise, - = left / counter-clockwise)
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
from robosuite.controllers import load_controller_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mobile_franka_env import MobileFrankaEnv  # noqa: E402


class MobileFrankaGaPConnector:
    """GaP Connector exposing ``base.get_pose`` and ``base.move_delta`` on ``MobileFrankaEnv``."""

    def __init__(self) -> None:
        np.random.seed(7)
        ctrl = load_controller_config(default_controller="OSC_POSE")
        self.env = MobileFrankaEnv(
            init_base_offset=(-0.25, 0.0, 0.0),
            init_yaw_deg=0.0,
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["birdview", "sideview"],
            camera_heights=480,
            camera_widths=640,
            control_freq=20,
            horizon=2000,
        )
        self.capabilities = Capabilities(reset=True, success_check=False, video=True, world_state=False)
        self._frames: list[np.ndarray] = []
        self._obs: dict[str, Any] = self.env.reset()
        self._capture()
        self._tool_registry = self._build_registry()

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    def _capture(self) -> None:
        # Side-by-side birdview + sideview so X/Y/Yaw AND Z elevation are all clearly visible!
        top = self._obs["birdview_image"][::-1]
        side = self._obs["sideview_image"][::-1]
        self._frames.append(np.concatenate([top, side], axis=1).copy())

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        rc = reg.register_callable
        rc("base.get_pose", self._base_get_pose, summary="Get mobile platform pose (x, y, z, yaw_deg, Se3Pose).")
        rc("base.move_delta", self._base_move_delta, summary="Move mobile platform by (dx, dy, dz [m], dtheta_deg [+ right / - left]).", tags=("sim_step",))
        return reg

    def _base_get_pose(self) -> dict[str, Any]:
        return self.env.get_base_pose_dict()

    def _base_move_delta(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        dtheta_deg: float = 0.0,
    ) -> dict[str, Any]:
        """Smoothly interpolate mobile platform displacement in 20 Hz steps."""
        dist = float(np.linalg.norm([dx, dy, dz]))
        n_steps = max(12, int(round(max(dist / 0.015, abs(dtheta_deg) / 2.5))))
        ddx, ddy, ddz = float(dx) / n_steps, float(dy) / n_steps, float(dz) / n_steps
        # Convention: +dtheta_deg = right (clockwise) = -yaw_deg in right-handed Z-up frame
        dyaw = -float(dtheta_deg) / n_steps

        zero_arm = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(n_steps):
            self.env.base_x += ddx
            self.env.base_y += ddy
            self.env.base_z += ddz
            self.env.base_yaw_deg += dyaw
            self.env._apply_base_pose()
            self._obs, _, _, _ = self.env.step(zero_arm)
            self._capture()
        out = self.env.get_base_pose_dict()
        out["status"] = "completed"
        return out

    def save_video(self, output_path: str | Path, fps: int = 20) -> dict[str, Any]:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, self._frames, fps=fps)
        return {"success": True, "file_path": str(out), "num_frames": len(self._frames)}

    def close(self) -> None:
        self.env.close()


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    graph_dir = repo / "examples/lfo_verify/graph_mobile_franka"
    wf = json.loads((graph_dir / "workflow.json").read_text())

    print("=== GaP Mobile Franka Workflow (gap.viz.to_text) ===")
    print(gap.viz.to_text(wf))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = repo / f"outputs/run_gap_mobile_franka_{stamp}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    conn = MobileFrankaGaPConnector()
    try:
        p0 = conn._base_get_pose()
        print(f"[INIT] base pose: x={p0['x']:.3f}, y={p0['y']:.3f}, z={p0['z']:.3f}, yaw={p0['yaw_deg']:.1f} deg")
        result = gap.execute(graph_dir, conn, skills=[repo / "lfo_skills"], trace_dir=trace_dir)
        p1 = conn._base_get_pose()
        vid = conn.save_video(trace_dir / "run_video.mp4", fps=20)
        imageio.imwrite(trace_dir / "before.png", conn._frames[0])
        imageio.imwrite(trace_dir / "after.png", conn._frames[-1])

        print("\n=== GaP Mobile Franka Summary ===")
        print(f"exit_status: {result.exit_status}")
        print(f"final_pose : x={p1['x']:.3f}, y={p1['y']:.3f}, z={p1['z']:.3f}, yaw={p1['yaw_deg']:.1f} deg")
        for node_name in ("move_forward_sg.move_dx", "move_left_sg.move_dy", "lift_up_sg.move_dz", "rotate_right_sg.rotate_dt", "rotate_left_sg.rotate_dt"):
            d = json.loads((trace_dir / f"node_data/{node_name}/output.json").read_text())
            print(f"  {node_name}: { {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items() if k != 'base_pose_after'} }")
        print(f"trace_dir  : {trace_dir}")
        print(f"video      : {vid['file_path']} ({vid['num_frames']} frames)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
