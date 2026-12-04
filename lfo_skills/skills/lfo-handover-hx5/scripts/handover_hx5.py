"""LfO Bimanual Handover Skill (`lfo-handover-hx5`):

Dynamically anchors handover to the giver arm's current end-effector pose
(`robot.get_ee_pose(arm_id=giver_arm_id)`), localizes the protruding bar end
from onboard RGB-D cameras, approaches axially, grasps with the canonical
`lfo-grasp-hx5` SAC controller, verifies finger-effort handshake, and safely
releases & retracts the giver arm.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R


class Output(TypedDict):
    route: str
    grasp_point: list[float]
    total_finger_effort: float
    lift_dz_m: float
    used_camera: str


def _load_sibling_skill_module(skill_name: str, script_name: str) -> Any:
    script_path = Path(__file__).resolve().parents[2] / skill_name / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"_lfo_{skill_name}_{script_name}", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load sibling skill script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rotmat_to_pose_list(pos: np.ndarray, mat: np.ndarray) -> list[float]:
    q = R.from_matrix(mat).as_quat()  # xyzw
    return [float(pos[0]), float(pos[1]), float(pos[2]), float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def run(
    ctx: NodeContext,
    giver_arm_id: int = 0,
    receiver_arm_id: int = 1,
    peg_half_size: list[float] | None = None,
    peg_length_m: float = 0.360,
    receiver_wrist_camera: str = "gripper1_gripper_cam",
    fallback_camera: str = "head_cam",
    left_hand_mirrored: bool = True,
    z_clearance_m: float = 0.030,
    end_grasp_depth_m: float = 0.060,
    x_bias_m: float = 0.004,
    z_bias_m: float = 0.003,
    min_effort_n: float = 5.0,
    giver_retract_lift_m: float = 0.18,
) -> Output:
    """Execute bimanual handover dynamically at the giver arm's current hand pose."""
    g_id = int(giver_arm_id)
    r_id = int(receiver_arm_id)
    half_size = list(peg_half_size if peg_half_size is not None else [0.0225, 0.0225, 0.120])[:3]
    extra_len = max(0.0, float(peg_length_m) - 0.240)
    lift_dz_m = float(0.10 + 0.5 * extra_len)

    # 1. Anchor handover location dynamically to the giver's current hand pose
    giver_ee = ctx.tool("robot.get_ee_pose", arm_id=g_id)["pose"]
    g_pos = np.array(
        [
            float(giver_ee["position"]["x"]),
            float(giver_ee["position"]["y"]),
            float(giver_ee["position"]["z"]),
        ],
        dtype=np.float64,
    )
    print(f"[lfo-handover-hx5] anchor = giver(arm_id={g_id}) hand pos ({g_pos[0]:+.4f}, {g_pos[1]:+.4f}, {g_pos[2]:.4f})")

    # 2. Open receiver hand and move to observation/standoff pose ALREADY in the symmetric palm-down
    # size_cal2 grasp orientation (`r_grasp`: 4 fingers directly above, thumb directly below, v || -Z)
    # so the hand never flips palm-up -> palm-down before approaching the bar.
    ctx.tool("robot.open_gripper", settle_steps=12, arm_id=r_id)
    r_axial_base = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_grasp = (
        R.from_euler("y", 180.0, degrees=True).as_matrix()
        @ r_axial_base
        @ R.from_euler("y", -67.9, degrees=True).as_matrix()
    )
    # Position receiver hand to the +Y side of giver's hand in the exact palm-down grasp orientation
    wrist_look_pos = g_pos + np.array([0.145, float(peg_length_m) + 0.140, -0.040], dtype=np.float64)
    ctx.tool("robot.movel", pose=_rotmat_to_pose_list(wrist_look_pos, r_grasp), velocity=0.14, arm_id=r_id)

    # 3. Localize protruding bar end from onboard RGB-D cameras within dynamic ROI around giver hand
    perceive_mod = _load_sibling_skill_module("lfo-perceive-end-wrist-cam", "perceive_end_wrist_cam.py")
    obs = ctx.tool("robot.get_observation")
    cams = {c["name"]: c for c in obs.get("cameras", []) if "name" in c}
    z_min, z_max = float(g_pos[2] - 0.18), float(g_pos[2] + 0.18)

    def _filter_roi(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return pts
        keep = (
            (pts[:, 0] >= g_pos[0] - 0.15)
            & (pts[:, 0] <= g_pos[0] + 0.45)
            & (pts[:, 1] >= g_pos[1] - 0.10)
            & (pts[:, 1] <= g_pos[1] + float(peg_length_m) + 0.30)
        )
        return pts[keep]

    used_cam = str(receiver_wrist_camera)
    pts = np.zeros((0, 3), dtype=np.float64)
    if used_cam in cams:
        pts = _filter_roi(perceive_mod._extract_blue_pts(cams[used_cam], z_min, z_max))
    if len(pts) < 40 and fallback_camera and str(fallback_camera) in cams:
        used_cam = str(fallback_camera)
        pts = _filter_roi(perceive_mod._extract_blue_pts(cams[used_cam], z_min, z_max))

    if len(pts) < 40:
        return {
            "route": "not_detected",
            "grasp_point": [0.0, 0.0, 0.0],
            "total_finger_effort": 0.0,
            "lift_dz_m": lift_dz_m,
            "used_camera": used_cam,
        }

    y_end = float(np.percentile(pts[:, 1], 97))
    end_pts = pts[pts[:, 1] >= y_end - 0.070]
    cx = float(np.median(end_pts[:, 0]))
    cz = float(np.median(end_pts[:, 2]))
    gp = np.array([cx + float(x_bias_m), y_end - float(end_grasp_depth_m), cz + float(z_bias_m)], dtype=np.float64)
    print(
        f"[lfo-handover-hx5] ({used_cam}) detected bar end: cx={cx:+.4f}, y_end={y_end:+.4f}, cz={cz:.4f} "
        f"({len(pts)} pts) -> grasp_point={[round(float(v), 4) for v in gp]}"
    )

    # 4. Size_cal2 symmetric thumb-middle alignment:
    # Using the same palm-down `r_grasp` (v || -Z: thumb directly below, 4 fingers directly above),
    # place the exact thumb-middle midpoint `mid` on `gp` and slide in smoothly along -Y.
    mid_y = -0.0161 if bool(left_hand_mirrored) else +0.0161
    mid_local = np.array([-0.1261, mid_y, -0.0428], dtype=np.float64)
    ee_grasp = gp - (r_grasp @ mid_local)
    ee_standoff = ee_grasp + np.array([0.0, 0.18, 0.0], dtype=np.float64)

    ctx.tool("robot.movel", pose=_rotmat_to_pose_list(ee_standoff, r_grasp), velocity=0.14, arm_id=r_id)
    ctx.tool("robot.movel", pose=_rotmat_to_pose_list(ee_grasp, r_grasp), velocity=0.10, arm_id=r_id)

    # 5. Closed-loop SAC grasp on receiver hand (`lfo-grasp-hx5` / grasp_size_cal2.py)
    grasp_mod = _load_sibling_skill_module("lfo-grasp-hx5", "grasp_size_cal2.py")
    grasp_res = grasp_mod.run(
        ctx,
        target_object_pos=[float(v) for v in gp],
        object_half_size=half_size,
        max_steps=28,
        effort_threshold=0.45,
        arm_id=r_id,
        finger_limit_rad=0.82,
        effort_stop_threshold=55.0,
        min_effort_n=float(min_effort_n),
        finger_joint_ratios=[0.85, 0.65, 0.45],
        thumb_joint_ratios=[-1.15, -0.95, 0.0],
    )
    effort = float(grasp_res.get("total_finger_effort", 0.0))
    if grasp_res.get("route") != "grasped":
        # Safe abort: giver keeps holding the bar!
        return {
            "route": "not_grasped",
            "grasp_point": [float(v) for v in gp],
            "total_finger_effort": effort,
            "lift_dz_m": lift_dz_m,
            "used_camera": used_cam,
        }

    # 6. Handshake verified -> release and retract giver arm upward
    ctx.tool("robot.open_gripper", settle_steps=20, arm_id=g_id)
    ctx.tool("robot.go_home", arm_id=g_id, lift_m=float(giver_retract_lift_m))

    return {
        "route": "handed_over",
        "grasp_point": [float(v) for v in gp],
        "total_finger_effort": effort,
        "lift_dz_m": lift_dz_m,
        "used_camera": used_cam,
    }
