"""Perceive the horizontal blue square peg via RGB-D camera (no oracle) and compute
mobile base approach deltas (for IK reachability) plus grasp & reorientation poses.
"""

from __future__ import annotations

import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    base_dx_m: float
    base_dy_m: float
    base_dz_m: float
    above_peg: Se3Pose
    grasp_peg: Se3Pose
    reorient_pose: Se3Pose
    coarse_transit_dy_m: float
    perceived_peg_center: list[float]


def _quat_wxyz_to_rotmat(q: dict[str, float]) -> np.ndarray:
    w, x, y, z = float(q["w"]), float(q["x"]), float(q["y"]), float(q["z"])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _backproject_mask(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    cam_pose: dict[str, Any],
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
    r_wc = _quat_wxyz_to_rotmat(cam_pose["rotation"])
    t_wc = np.array(
        [
            float(cam_pose["position"]["x"]),
            float(cam_pose["position"]["y"]),
            float(cam_pose["position"]["z"]),
        ],
        dtype=np.float64,
    )
    return (pts_cam @ r_wc.T) + t_wc


def run(
    ctx: NodeContext,
    coarse_peg_desk_xy: list[float] | None = None,
    coarse_hole_desk_xy: list[float] | None = None,
) -> Output:
    """Detect horizontal blue peg around ``coarse_peg_desk_xy`` (~10 cm noisy map)."""
    c_peg = np.asarray(coarse_peg_desk_xy if coarse_peg_desk_xy is not None else [0.08, -0.43], dtype=float)
    c_hole = np.asarray(coarse_hole_desk_xy if coarse_hole_desk_xy is not None else [-0.07, 0.58], dtype=float)

    obs = ctx.tool("robot.get_observation")
    cam = next((c for c in obs["cameras"] if c.get("name") == "wide_top"), obs["cameras"][0])
    rgb = np.asarray(cam["rgb"], dtype=np.uint8)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    intrinsics = np.asarray(cam["intrinsics"], dtype=np.float64)
    cam_pose = cam["pose"]

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)

    # Search for blue square peg within a 30 cm radius of the noisy coarse map location
    peg_mask = (b > 130) & ((b - r) > 60)
    peg_pts = _backproject_mask(peg_mask, depth, intrinsics, cam_pose)
    near_coarse = (np.hypot(peg_pts[:, 0] - c_peg[0], peg_pts[:, 1] - c_peg[1]) < 0.30) & (peg_pts[:, 2] > 0.48)
    peg_pts = peg_pts[near_coarse]
    if len(peg_pts) < 15:
        raise RuntimeError(f"perceive_peg: blue peg not found near coarse map {c_peg.tolist()} ({len(peg_pts)} pts)")

    peg_top_z = float(np.percentile(peg_pts[:, 2], 95))
    top_pts = peg_pts[peg_pts[:, 2] >= peg_top_z - 0.005]
    px = 0.5 * float(np.percentile(top_pts[:, 0], 5) + np.percentile(top_pts[:, 0], 95))
    py = 0.5 * float(np.percentile(top_pts[:, 1], 5) + np.percentile(top_pts[:, 1], 95))
    y_min = float(np.percentile(top_pts[:, 1], 2))
    y_max = float(np.percentile(top_pts[:, 1], 98))
    peg_len = max(0.08, y_max - y_min)
    peg_center_z = peg_top_z - 0.015  # 30 mm tall lying flat -> center 15 mm below top

    # Grasp near the +Y end of the horizontal peg (40 mm inward from +Y end -> ~80 mm tail along -Y)
    grasp_y = y_max - 0.040

    # Compute mobile base deltas so Panda is at optimal IK-reachable standoff:
    # base at (x = px - 0.48, y = grasp_y, z = peg_center_z + 0.12)
    base = ctx.tool("base.get_pose")
    target_bx = px - 0.48
    target_by = grasp_y
    target_bz = peg_center_z + 0.18
    base_dx_m = float(target_bx - float(base["x"]))
    base_dy_m = float(target_by - float(base["y"]))
    base_dz_m = float(target_bz - float(base["z"]))

    # Top-down grasp rotated +90 deg around Z so Panda fingers close along world X (across 30 mm peg width):
    # R_grasp = Rx(180) @ Rz(90) -> quat wxyz = (0, cos(45), sin(45), 0) = (0, 0.7071, 0.7071, 0)
    s2 = math.sqrt(0.5)
    rot_grasp_horiz = {"w": 0.0, "x": s2, "y": s2, "z": 0.0}

    # Reorient 90 deg around world X: R_vert = Rx(+90) @ R_grasp
    # Maps the -Y peg tail straight down along -Z while keeping fingers closing along world X!
    # quat(Rx(90)) * quat(0, s2, s2, 0) = (s2, s2, 0, 0) * (0, s2, s2, 0) = (-0.5, 0.5, 0.5, 0.5) -> (0.5, -0.5, -0.5, -0.5)
    rot_vertical = {"w": 0.5, "x": -0.5, "y": -0.5, "z": -0.5}

    above_peg: Se3Pose = {
        "position": {"x": px, "y": grasp_y, "z": peg_center_z + 0.10},
        "rotation": rot_grasp_horiz,
    }
    grasp_peg: Se3Pose = {
        "position": {"x": px, "y": grasp_y, "z": peg_center_z},
        "rotation": rot_grasp_horiz,
    }
    # After lifting, swing peg 90 deg to vertical at safe altitude well above Left Desk box (0.57 m)
    reorient_pose: Se3Pose = {
        "position": {"x": px, "y": grasp_y, "z": peg_center_z + 0.29},
        "rotation": rot_vertical,
    }

    # Coarse transit along Y toward a staging point 25 cm before the noisy Left Desk location
    # so the robot arm does not occlude the holed box in wide_top during perceive_hole
    coarse_transit_dy_m = float((c_hole[1] - 0.25) - target_by)

    return {
        "base_dx_m": base_dx_m,
        "base_dy_m": base_dy_m,
        "base_dz_m": base_dz_m,
        "above_peg": above_peg,
        "grasp_peg": grasp_peg,
        "reorient_pose": reorient_pose,
        "coarse_transit_dy_m": coarse_transit_dy_m,
        "perceived_peg_center": [px, py, peg_center_z, peg_len],
    }
