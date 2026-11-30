"""Zero-oracle RGB-D perception of the horizontal blue peg on the Right Desk
for the Robotis HX5-D20 5-finger hand (``size_cal2.py`` grasp orientation).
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
    peg_half_size: list[float]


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


def _rotmat_to_quat_wxyz(r: np.ndarray) -> dict[str, float]:
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return {"w": float(w / n), "x": float(x / n), "y": float(y / n), "z": float(z / n)}


def _backproject_mask(mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, cam_pose: dict[str, Any]) -> np.ndarray:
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
        [float(cam_pose["position"]["x"]), float(cam_pose["position"]["y"]), float(cam_pose["position"]["z"])],
        dtype=np.float64,
    )
    return (pts_cam @ r_wc.T) + t_wc


def run(
    ctx: NodeContext,
    coarse_peg_desk_xy: list[float] | None = None,
    coarse_hole_desk_xy: list[float] | None = None,
) -> Output:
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
    b = rgb[..., 2].astype(np.float32)
    peg_mask = (b > 130) & ((b - r) > 60)
    peg_pts = _backproject_mask(peg_mask, depth, intrinsics, cam_pose)
    near_coarse = (
        (np.hypot(peg_pts[:, 0] - c_peg[0], peg_pts[:, 1] - c_peg[1]) < 0.30)
        & (peg_pts[:, 2] > 0.48)
        & (peg_pts[:, 2] < 0.60)
    )
    peg_pts = peg_pts[near_coarse]
    if len(peg_pts) < 15:
        raise RuntimeError(f"perceive_peg_hx5: blue peg not found near coarse map {c_peg.tolist()} ({len(peg_pts)} pts)")

    peg_top_z = float(np.percentile(peg_pts[:, 2], 95))
    top_pts = peg_pts[peg_pts[:, 2] >= peg_top_z - 0.006]
    x_min = float(np.percentile(top_pts[:, 0], 0.5))
    x_max = float(np.percentile(top_pts[:, 0], 99.5))
    y_min = float(np.percentile(top_pts[:, 1], 0.5))
    y_max = float(np.percentile(top_pts[:, 1], 99.5))
    px = 0.5 * (x_min + x_max)
    py = 0.5 * (y_min + y_max)
    peg_w = float(np.clip(x_max - x_min, 0.025, 0.065))
    peg_len = float(np.clip(y_max - y_min, 0.080, 0.300))
    peg_center_z = peg_top_z - 0.5 * peg_w

    # Grasp on the upper half (+Y end becomes TOP after Rx(+90)) so >100 mm protrudes
    # cleanly below the pinky finger to clear the 60 mm deep hole without finger collision.
    grasp_y = py + min(0.040, 0.18 * peg_len)

    # IK-reachable standoff for Panda + HX5-D20 (base_z = 0.24 gives headroom for 240 mm peg)
    base = ctx.tool("base.get_pose")
    target_bx = px - 0.62
    target_by = grasp_y
    target_bz = 0.24
    base_dx_m = float(target_bx - float(base["x"]))
    base_dy_m = float(target_by - float(base["y"]))
    base_dz_m = float(target_bz - float(base["z"]))

    # Exact size_cal2.py grasp orientation: Ry(+19 deg) @ diag(-1, 1, -1)
    # Thumb on -X, 4 fingers on +X, pad-to-pad opposition across peg width
    th = math.radians(19.0)
    ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    r_grasp = ry @ np.diag([-1.0, 1.0, -1.0])
    rx90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    # Coarse vertical orientation (fine tilt + yaw corrected closed-loop by cameras at Left Desk)
    r_vert = rx90 @ r_grasp

    rot_grasp = _rotmat_to_quat_wxyz(r_grasp)
    rot_vert = _rotmat_to_quat_wxyz(r_vert)

    # Thumb/middle pad midpoint at size_cal2.py grasp is ee + (+0.125, +0.012, -0.035)
    ee_grasp_x = px - 0.125
    ee_grasp_y = grasp_y - 0.012
    ee_grasp_z = peg_center_z + 0.035

    above_peg: Se3Pose = {
        "position": {"x": ee_grasp_x, "y": ee_grasp_y, "z": ee_grasp_z + 0.12},
        "rotation": rot_grasp,
    }
    grasp_peg: Se3Pose = {
        "position": {"x": ee_grasp_x, "y": ee_grasp_y, "z": ee_grasp_z},
        "rotation": rot_grasp,
    }
    reorient_pose: Se3Pose = {
        "position": {"x": px - 0.125, "y": grasp_y, "z": peg_center_z + 0.36},
        "rotation": rot_vert,
    }

    # Stop 38 cm before noisy Left Desk so wide_top sees the holed box completely unoccluded
    coarse_transit_dy_m = float((c_hole[1] - 0.38) - target_by)

    return {
        "base_dx_m": base_dx_m,
        "base_dy_m": base_dy_m,
        "base_dz_m": base_dz_m,
        "above_peg": above_peg,
        "grasp_peg": grasp_peg,
        "reorient_pose": reorient_pose,
        "coarse_transit_dy_m": coarse_transit_dy_m,
        "perceived_peg_center": [px, py, peg_center_z, peg_len],
        "peg_half_size": [0.5 * peg_w, 0.5 * peg_w, 0.5 * peg_len],
    }
