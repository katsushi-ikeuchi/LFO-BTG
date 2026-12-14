"""Oracle-free onboard head_cam obstacle (inter-desk wall) perception and clearance planner."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    wall_detected: bool
    wall_top_z_m: float
    wall_x_min_m: float
    wall_x_max_m: float
    wall_lift_dz_m: float
    detour_dx_m: float
    detour_return_dx_m: float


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


def run(
    ctx: NodeContext,
    arm_id: int = 1,
    peg_length_m: float = 0.360,
    safety_margin_m: float = 0.120,
    default_lift_dz_m: float = 0.160,
    max_reachable_ee_z_m: float = 1.420,
) -> Output:
    """Measure any inter-desk obstacle height from onboard head_cam RGB-D (zero oracle)
    and decide between dynamic overhead clearance ('clear_over') or lateral detour ('detour_x')."""
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "head_cam")

    rgb = np.asarray(cam["rgb"], dtype=np.int16)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    intr = np.asarray(cam["intrinsics"], dtype=np.float64)
    ext = cam["extrinsics"]
    cam_pos = np.asarray(ext["position"], dtype=np.float64)
    cam_R = np.asarray(ext["rotation_matrix"], dtype=np.float64)

    # Exclude blue peg pixels so the held peg is never mistaken for an obstacle wall
    not_blue_peg = ~((rgb[:, :, 2] > 130) & ((rgb[:, :, 2] - rgb[:, :, 0]) > 60))
    pts = _backproject_mask(not_blue_peg, depth, intr, cam_pos, cam_R)

    # Scan the inter-desk corridor (y in [-0.18, +0.18], x in [-0.45, +0.45], above desk z=0.51)
    pts_wall = pts[
        (pts[:, 1] >= -0.18)
        & (pts[:, 1] <= 0.18)
        & (pts[:, 0] >= -0.45)
        & (pts[:, 0] <= 0.45)
        & (pts[:, 2] >= 0.515)
        & (pts[:, 2] <= 1.80)
    ]

    if len(pts_wall) >= 80:
        wall_detected = True
        wall_top_z = float(np.percentile(pts_wall[:, 2], 98.0))
        wall_x_min = float(np.percentile(pts_wall[:, 0], 2.0))
        wall_x_max = float(np.percentile(pts_wall[:, 0], 98.0))
    else:
        wall_detected = False
        wall_top_z = 0.500
        wall_x_min = -0.300
        wall_x_max = 0.300

    ee1 = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    b = ctx.tool("base.get_pose", arm_id=int(arm_id))
    cur_ee_z = float(ee1["position"]["z"])

    required_ee_z = max(cur_ee_z + float(default_lift_dz_m), wall_top_z + float(peg_length_m) + float(safety_margin_m))
    if required_ee_z <= float(max_reachable_ee_z_m):
        route = "clear_over"
        wall_lift_dz = max(float(default_lift_dz_m), required_ee_z - cur_ee_z)
        detour_dx = 0.0
    else:
        route = "detour_x"
        wall_lift_dz = float(default_lift_dz_m)
        # Pull mobile base back along -X to clear the near end of the wall with margin
        detour_dx = min(-0.20, (wall_x_min - 0.30) - float(b["x"]))

    print(
        f"[perceive_wall] onboard head_cam detected={wall_detected} ({len(pts_wall)} pts): "
        f"wall_top_z={wall_top_z:.4f}m, x=[{wall_x_min:+.3f},{wall_x_max:+.3f}] -> "
        f"route={route}, cur_ee_z={cur_ee_z:.3f}m, wall_lift_dz={wall_lift_dz:+.3f}m, detour_dx={detour_dx:+.3f}m"
    )
    return {
        "route": route,
        "wall_detected": wall_detected,
        "wall_top_z_m": wall_top_z,
        "wall_x_min_m": wall_x_min,
        "wall_x_max_m": wall_x_max,
        "wall_lift_dz_m": float(wall_lift_dz),
        "detour_dx_m": float(detour_dx),
        "detour_return_dx_m": float(-detour_dx),
    }
