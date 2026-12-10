"""Real GaP Client (runs in LFO-BTG `.venv/bin/python`).

Connects to `rss_two_desk_server.py` (running in RSS `.venv` on localhost HTTP)
and executes the REAL, UNMODIFIED `examples/lfo_verify/graph_two_desk_hx5_peg_in_hole/workflow.json`
through `gap.execute(graph_dir, conn, skills=[repo / "lfo_skills"])`!
"""

from __future__ import annotations

import argparse
import base64
import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import gap
import numpy as np
from gap.connector.core import Capabilities
from gap_core.tools import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


class RssHttpGaPConnector:
    def __init__(self, url: str = "http://127.0.0.1:18765") -> None:
        self.url = url
        self.capabilities = Capabilities(reset=False, success_check=True, video=True, world_state=False)
        self._tool_registry = self._build_registry()

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        payload = json.dumps({"method": method, "params": params or {}}).encode("utf-8")
        req = urllib.request.Request(self.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"RSS RPC {method} failed: {data.get('error')}")
        return data["result"]

    def _get_observation(self) -> dict[str, Any]:
        raw = self.rpc("robot.get_observation")
        cams = []
        for c in raw["cameras"]:
            w, h = int(c["width"]), int(c["height"])
            rgb = np.frombuffer(base64.b64decode(c["rgb_b64"]), dtype=np.uint8).reshape(h, w, 3).copy()
            depth = np.frombuffer(base64.b64decode(c["depth_b64"]), dtype=np.float32).reshape(h, w).copy()
            cams.append({
                "name": c["name"],
                "rgb": rgb,
                "depth": depth,
                "intrinsics": np.asarray(c["intrinsics"], dtype=np.float64),
                "pose": c["pose"],
                "extrinsics": c.get("extrinsics"),
            })
        return {"cameras": cams, "arms": raw["arms"]}

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        rc = reg.register_callable
        rc("robot.get_observation", self._get_observation, summary="Capture RGB-D cameras + arm state.")
        rc("robot.get_tcp_pose", lambda arm_id=0, origin_link_name="world": self.rpc("robot.get_tcp_pose", {"arm_id": arm_id}), summary="Get EE TCP pose.")
        rc("robot.get_ee_pose", lambda arm_id=0: self.rpc("robot.get_ee_pose", {"arm_id": arm_id}), summary="Get EE pose as Se3Pose.")
        rc("robot.get_tcp_force", lambda arm_id=0, origin_link_name="world": self.rpc("robot.get_tcp_force", {"arm_id": arm_id}), summary="Get 6-axis TCP wrench.")
        rc("robot.get_hand_state", lambda arm_id=0: self.rpc("robot.get_hand_state", {"arm_id": arm_id}), summary="Get 20-DOF HX5-D20 finger state.")
        rc("robot.set_hand_qpos", lambda finger_qpos, sub_steps=3, arm_id=0: self.rpc("robot.set_hand_qpos", {"finger_qpos": list(finger_qpos), "sub_steps": sub_steps, "arm_id": arm_id}), summary="Set 20-DOF HX5-D20 finger targets.", tags=("sim_step",))
        rc("robot.movel", lambda pose, arm_id=0, velocity=0.08, origin_link_name="world", **_: self.rpc("robot.movel", {"pose": list(pose), "arm_id": arm_id, "velocity": velocity}), summary="Linear Cartesian move.", tags=("sim_step",))
        rc("robot.movel_smooth_ori", lambda pose, arm_id=0, duration_steps=80, origin_link_name="world", **_: self.rpc("robot.movel_smooth_ori", {"pose": list(pose), "arm_id": arm_id, "duration_steps": duration_steps}), summary="Smooth SLERP Cartesian move.", tags=("sim_step",))
        rc("robot.servol", lambda pose, arm_id=0, origin_link_name="world", **_: self.rpc("robot.servol", {"pose": list(pose), "arm_id": arm_id}), summary="One-step Cartesian servo.", tags=("sim_step",))
        rc("robot.stop_arm", lambda arm_id=0, **_: self.rpc("robot.stop_arm", {"arm_id": arm_id}), summary="Stop arm.", tags=("sim_step",))
        rc("robot.open_gripper", lambda settle_steps=25, arm_id=0, **_: self.rpc("robot.open_gripper", {"settle_steps": settle_steps, "arm_id": arm_id}), summary="Open HX5-D20.", tags=("sim_step",))
        rc("robot.go_home", lambda arm_id=0, **_: self.rpc("robot.go_home", {"arm_id": arm_id}), summary="Retract arm.", tags=("sim_step",))
        rc("base.get_pose", lambda arm_id=0, **_: self.rpc("base.get_pose", {"arm_id": arm_id}), summary="Get mobile platform pose.")
        rc("base.move_delta", lambda dx=0.0, dy=0.0, dz=0.0, dtheta_deg=0.0, dyaw_deg=0.0, arm_id=0, **_: self.rpc("base.move_delta", {"dx": dx, "dy": dy, "dz": dz, "dtheta_deg": dtheta_deg, "dyaw_deg": dyaw_deg if dyaw_deg != 0.0 else dtheta_deg, "arm_id": arm_id}), summary="Move mobile platform.", tags=("sim_step",))
        rc("sim.check_success", lambda: self.rpc("sim.check_success"), summary="Check insertion success.")
        return reg

    def check_success(self) -> tuple[bool, float]:
        res = self.rpc("sim.check_success")
        return bool(res["success"]), float(res["reward"])

    def save_video(self, path: Path, fps: int = 20) -> dict[str, Any]:
        return self.rpc("sim.save_video", {"path": str(path), "fps": fps})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--graph", default="examples/lfo_verify/graph_two_desk_hx5_peg_in_hole")
    parser.add_argument("--video", default=str(REPO_ROOT / "outputs/redmond_rss_gap_two_desk_hx5.mp4"))
    args = parser.parse_args()

    repo = REPO_ROOT
    graph_dir = repo / args.graph
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = repo / f"outputs/run_rss_gap_two_desk_hx5_{stamp}"
    trace_dir.mkdir(parents=True, exist_ok=True)

    conn = RssHttpGaPConnector(f"http://127.0.0.1:{args.port}")
    print("[client] Ping RSS server:", conn.rpc("ping"), flush=True)

    result = gap.execute(
        graph_dir,
        conn,
        skills=[repo / "lfo_skills"],
        trace_dir=trace_dir,
    )
    chk = conn.rpc("sim.check_success")
    vid = conn.save_video(Path(args.video), fps=20)

    print("\n=== REAL GaP x RSS Two-Desk HX5 Peg-in-Hole Summary ===")
    print(f"graph_dir   : {graph_dir}")
    print(f"exit_status : {result.exit_status}")
    print(f"check       : {chk}")
    print(f"trace_dir   : {trace_dir}")
    print(f"video       : {vid}")


if __name__ == "__main__":
    main()
