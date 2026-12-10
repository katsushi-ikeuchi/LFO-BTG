"""Oracle-free onboard head_cam obstacle (inter-desk wall) perception before arm motion."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    wall_detected: bool
    wall_top_z_m: float
    wall_x_min_m: float
    wall_x_max_m: float
    wall_y_max_m: float
    r1_tuck_dx_m: float
    r1_tuck_dy_m: float
    r1_tuck_dz_m: float
    handover_extra_dx_m: float
    detour_pre_perceive_dy_m: float
    approach_yaw_deg: float
    approach_extra_dx_m: float
    approach_extra_dy_m: float
    handover_extra_dy_m: float
    handover_unyaw_deg: float
    insert_yaw_deg: float
    r1_wall_clear_pose: dict[str, Any]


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
    valid = (zs > 0.05) & (zs < 5.0)
    us, vs, zs = us[valid].astype(np.float64), vs[valid].astype(np.float64), zs[valid]
    if len(zs) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=-1)
    return (pts_cam @ cam_R_cv.T) + cam_pos


def run(ctx: NodeContext) -> Output:
    """Measure inter-desk wall height and X-extent from unoccluded onboard head_cam RGB-D (zero oracle)."""
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "head_cam")

    rgb = np.asarray(cam["rgb"], dtype=np.int16)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    intr = np.asarray(cam["intrinsics"], dtype=np.float64)
    ext = cam["extrinsics"]
    cam_pos = np.asarray(ext["position"], dtype=np.float64)
    cam_R = np.asarray(ext["rotation_matrix"], dtype=np.float64)

    valid_px = depth > 0.05
    pts = _backproject_mask(valid_px, depth, intr, cam_pos, cam_R)

    # Scan the inter-desk corridor (y in [-0.18, +0.18], x in [-0.42, +0.42], above desk z=0.515)
    pts_wall = pts[
        (pts[:, 1] >= -0.18)
        & (pts[:, 1] <= 0.18)
        & (pts[:, 0] >= -0.42)
        & (pts[:, 0] <= 0.42)
        & (pts[:, 2] >= 0.515)
        & (pts[:, 2] <= 1.80)
    ]

    if len(pts_wall) >= 80:
        wall_detected = True
        wall_top_z = float(np.percentile(pts_wall[:, 2], 98.0))
        wall_x_min = float(np.percentile(pts_wall[:, 0], 2.0))
        wall_x_max = float(np.percentile(pts_wall[:, 0], 98.0))
        wall_y_max = float(np.percentile(pts_wall[:, 1], 98.0))
    else:
        wall_detected = False
        wall_top_z = 0.500
        wall_x_min = -0.300
        wall_x_max = 0.300
        wall_y_max = 0.000

    # Compute wall-safe tucked pose for idle left arm (arm_id=1) before moving right to grasp peg
    ee1 = ctx.tool("robot.get_ee_pose", arm_id=1)["pose"]
    p1 = ee1["position"]
    if wall_detected and wall_top_z > 0.90:
        # Tall wall (>90 cm):
        # R_z(yaw)@[0, y] = [-y*sin(yaw), y*cos(yaw)]
        # 1) Turn +25 deg (CCW): right shoulder swings +12 cm FORWARD toward peg, left shoulder swings -12 cm BACK away from wall!
        # 2) Pull back -0.52 m behind wall_x_min, turn -25 deg back to 0 deg & square r0 for clean handover.
        # 3) Turn -25 deg (CW) on Left Desk side: left shoulder swings +12 cm FORWARD toward box, right shoulder swings -12 cm BACK away from wall!
        tuck_dx = -0.14
        tuck_dy = 0.04
        tuck_dz = 0.12
        safe_r1_z = float(p1["z"]) + tuck_dz
        approach_yaw_deg = 25.0
        approach_extra_dx = -0.14
        approach_extra_dy = -0.12
        handover_unyaw_deg = -25.0
        insert_yaw_deg = -18.0
        handover_extra_dx = -0.48
        detour_pre_perceive_dy = 0.30
    elif wall_detected:
        # Medium wall (<=90 cm): lift left arm cleanly above wall_top_z
        safe_r1_z = max(float(p1["z"]), wall_top_z + 0.20)
        tuck_dx = -0.04
        tuck_dy = 0.0
        tuck_dz = safe_r1_z - float(p1["z"])
        approach_yaw_deg = 0.0
        approach_extra_dx = 0.0
        approach_extra_dy = 0.0
        handover_unyaw_deg = 0.0
        insert_yaw_deg = 0.0
        handover_extra_dx = 0.0
        detour_pre_perceive_dy = 0.0
    else:
        safe_r1_z = float(p1["z"])
        tuck_dx = 0.0
        tuck_dy = 0.0
        tuck_dz = 0.0
        approach_yaw_deg = 0.0
        approach_extra_dx = 0.0
        approach_extra_dy = 0.0
        handover_unyaw_deg = 0.0
        insert_yaw_deg = 0.0
        handover_extra_dx = 0.0
        detour_pre_perceive_dy = 0.0
    r1_wall_clear_pose = {
        "position": {"x": float(p1["x"]) + tuck_dx, "y": float(p1["y"]) + tuck_dy, "z": safe_r1_z},
        "rotation": ee1["rotation"],
    }

    print(
        f"[perceive_wall] onboard head_cam detected={wall_detected} ({len(pts_wall)} pts): "
        f"wall_top_z={wall_top_z:.4f}m, x=[{wall_x_min:+.3f},{wall_x_max:+.3f}], y_max={wall_y_max:+.3f}m "
        f"-> r1_clear_z={safe_r1_z:.3f}m, handover_extra_dx={handover_extra_dx:+.3f}m"
    )
    return {
        "wall_detected": wall_detected,
        "wall_top_z_m": wall_top_z,
        "wall_x_min_m": wall_x_min,
        "wall_x_max_m": wall_x_max,
        "wall_y_max_m": wall_y_max,
        "r1_tuck_dx_m": float(tuck_dx),
        "r1_tuck_dy_m": float(tuck_dy),
        "r1_tuck_dz_m": float(tuck_dz),
        "handover_extra_dx_m": float(handover_extra_dx),
        "detour_pre_perceive_dy_m": float(detour_pre_perceive_dy),
        "approach_yaw_deg": float(approach_yaw_deg),
        "approach_extra_dx_m": float(approach_extra_dx),
        "approach_extra_dy_m": float(approach_extra_dy),
        "handover_extra_dy_m": float(-approach_extra_dy),
        "handover_unyaw_deg": float(handover_unyaw_deg),
        "insert_yaw_deg": float(insert_yaw_deg),
        "r1_wall_clear_pose": r1_wall_clear_pose,
    }
