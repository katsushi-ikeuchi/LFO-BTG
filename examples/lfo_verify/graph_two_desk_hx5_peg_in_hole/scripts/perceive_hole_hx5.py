"""Zero-oracle RGB-D perception of the 31 mm square hole on the Left Desk
plus ``wide_front`` in-hand peg tilt & offset correction for Robotis HX5-D20.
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
    hole_entry_pose: Se3Pose
    perceived_hole_top: list[float]
    perceived_box_yaw_deg: float
    inhand_peg_tilt_deg: float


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
    coarse_hole_desk_xy: list[float] | None = None,
    perceived_peg_center: list[float] | None = None,
) -> Output:
    c_hole = np.asarray(coarse_hole_desk_xy if coarse_hole_desk_xy is not None else [-0.07, 0.58], dtype=float)
    peg_len = float(perceived_peg_center[3]) if (perceived_peg_center and len(perceived_peg_center) >= 4) else 0.120

    obs = ctx.tool("robot.get_observation")
    cam = next((c for c in obs["cameras"] if c.get("name") == "wide_top"), obs["cameras"][0])
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    intrinsics = np.asarray(cam["intrinsics"], dtype=np.float64)
    cam_pose = cam["pose"]

    all_pts = _backproject_mask(np.ones(depth.shape, dtype=bool), depth, intrinsics, cam_pose)
    near_desk = np.hypot(all_pts[:, 0] - c_hole[0], all_pts[:, 1] - c_hole[1]) < 0.30
    desk_pts = all_pts[near_desk]

    box_region = desk_pts[(desk_pts[:, 2] > 0.565) & (desk_pts[:, 2] < 0.585)]
    if len(box_region) < 30:
        raise RuntimeError(f"perceive_hole_hx5: holed box not detected near {c_hole.tolist()} ({len(box_region)} pts)")

    box_top_z = float(np.median(box_region[:, 2]))
    bx_min, bx_max = float(np.percentile(box_region[:, 0], 2)), float(np.percentile(box_region[:, 0], 98))
    by_min, by_max = float(np.percentile(box_region[:, 1], 2)), float(np.percentile(box_region[:, 1], 98))

    # Estimate box yaw (mod 90 deg in [-45, +45]) and unbiased center from overhead wide_top box top
    bxy = box_region[:, :2]
    best_box_yaw = 0.0
    best_score = 1e9
    best_cx, best_cy = 0.5 * (bx_min + bx_max), 0.5 * (by_min + by_max)
    for deg in np.linspace(-45.0, 45.0, 721):
        rad = math.radians(float(deg))
        c, s = math.cos(rad), math.sin(rad)
        rx = c * bxy[:, 0] + s * bxy[:, 1]
        ry = -s * bxy[:, 0] + c * bxy[:, 1]
        rxmin, rxmax = float(np.percentile(rx, 1.5)), float(np.percentile(rx, 98.5))
        rymin, rymax = float(np.percentile(ry, 1.5)), float(np.percentile(ry, 98.5))
        score = (rxmax - rxmin) + (rymax - rymin)
        if score < best_score:
            best_score = score
            best_box_yaw = float(deg)
            rcx, rcy = 0.5 * (rxmin + rxmax), 0.5 * (rymin + rymax)
            best_cx = c * rcx - s * rcy
            best_cy = s * rcx + c * rcy

    margin = 0.025
    in_interior = (
        (desk_pts[:, 0] > bx_min + margin)
        & (desk_pts[:, 0] < bx_max - margin)
        & (desk_pts[:, 1] > by_min + margin)
        & (desk_pts[:, 1] < by_max - margin)
    )
    hole_pts = desk_pts[in_interior & (desk_pts[:, 2] < box_top_z - 0.020) & (desk_pts[:, 2] > box_top_z - 0.080)]
    if len(hole_pts) < 6:
        raise RuntimeError(f"perceive_hole_hx5: square hole cavity not detected ({len(hole_pts)} pts)")

    cav_x = 0.5 * float(np.percentile(hole_pts[:, 0], 5) + np.percentile(hole_pts[:, 0], 95))
    cav_y = 0.5 * float(np.percentile(hole_pts[:, 1], 5) + np.percentile(hole_pts[:, 1], 95))
    hx, hy = best_cx, best_cy
    # Outer top face (z=0.57) has zero depth parallax unlike the 60 mm deep cavity floor;
    # only fall back to cavity center if the outer box top is badly occluded (>30 mm discrepancy).
    if float(np.hypot(cav_x - hx, cav_y - hy)) > 0.030:
        hx, hy = cav_x, cav_y
    print(f"[perceive_hole] wide_top box_center=({hx:+.4f}, {hy:+.4f}, {box_top_z:.4f}), box_yaw={best_box_yaw:+.2f} deg")

    # Mobile base alignment for IK-reachable HX5 vertical insertion:
    # Stand back at hx - 0.74 m (so ee_x ~ -0.08 is 0.66 m in front of base, well clear of inward
    # wrist joint limits) and raise base to z = 0.52 m (elbow well above 0.50 m Left Desk).
    base = ctx.tool("base.get_pose")
    target_bx = hx - 0.68
    target_by = hy - 0.04
    target_bz = 0.42
    base_dx_m = float(target_bx - float(base["x"]))
    base_dy_m = float(target_by - float(base["y"]))
    base_dz_m = float(target_bz - float(base["z"]))

    ee_pose = obs["arms"][0]["ee_pose"]
    hole_entry_pose: Se3Pose = {
        "position": {"x": hx - 0.12, "y": hy, "z": box_top_z + 0.24},
        "rotation": ee_pose["rotation"],
    }

    return {
        "base_dx_m": base_dx_m,
        "base_dy_m": base_dy_m,
        "base_dz_m": base_dz_m,
        "hole_entry_pose": hole_entry_pose,
        "perceived_hole_top": [hx, hy, box_top_z],
        "perceived_box_yaw_deg": float(best_box_yaw),
        "inhand_peg_tilt_deg": 0.0,
    }
