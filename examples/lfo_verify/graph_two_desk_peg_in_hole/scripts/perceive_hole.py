"""Perceive the 31 mm square hole on the Left Desk via RGB-D camera (no oracle),
compute fine mobile base deltas for IK reachability, and output ``hole_entry_pose``.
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
    inhand_peg_tilt_deg: float


def _rotmat_to_quat_wxyz(r: np.ndarray) -> dict[str, float]:
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return {"w": float(w / n), "x": float(x / n), "y": float(y / n), "z": float(z / n)}


def _rodrigues_align(v_from: np.ndarray, v_to: np.ndarray, max_rad: float = 0.20) -> np.ndarray:
    a = v_from / max(1e-9, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-9, float(np.linalg.norm(v_to)))
    cross = np.cross(a, b)
    s = float(np.linalg.norm(cross))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if s < 1e-7:
        return np.eye(3, dtype=np.float64)
    angle = min(math.atan2(s, c), max_rad)
    axis = cross / s
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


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
    coarse_hole_desk_xy: list[float] | None = None,
    perceived_peg_center: list[float] | None = None,
) -> Output:
    """Detect the central 31 mm square hole cavity near ``coarse_hole_desk_xy``."""
    c_hole = np.asarray(coarse_hole_desk_xy if coarse_hole_desk_xy is not None else [-0.07, 0.58], dtype=float)
    peg_len = float(perceived_peg_center[3]) if (perceived_peg_center and len(perceived_peg_center) >= 4) else 0.120

    obs = ctx.tool("robot.get_observation")
    cam = next((c for c in obs["cameras"] if c.get("name") == "wide_top"), obs["cameras"][0])
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    intrinsics = np.asarray(cam["intrinsics"], dtype=np.float64)
    cam_pose = cam["pose"]

    # Back-project all pixels near the coarse Left Desk location (within 30 cm)
    all_pts = _backproject_mask(np.ones(depth.shape, dtype=bool), depth, intrinsics, cam_pose)
    near_desk = np.hypot(all_pts[:, 0] - c_hole[0], all_pts[:, 1] - c_hole[1]) < 0.30
    desk_pts = all_pts[near_desk]

    # Tabletop is around z ~ 0.50 m; box top is ~70 mm above tabletop (z in [0.555, 0.590])
    box_region = desk_pts[(desk_pts[:, 2] > 0.550) & (desk_pts[:, 2] < 0.595)]
    if len(box_region) < 30:
        raise RuntimeError(f"perceive_hole: holed box not detected near {c_hole.tolist()} ({len(box_region)} pts)")

    box_top_z = float(np.median(box_region[:, 2]))
    bx_min, bx_max = float(np.percentile(box_region[:, 0], 2)), float(np.percentile(box_region[:, 0], 98))
    by_min, by_max = float(np.percentile(box_region[:, 1], 2)), float(np.percentile(box_region[:, 1], 98))

    # Hole cavity: strictly inside box footprint, z significantly below box_top_z
    margin = 0.025
    in_interior = (
        (desk_pts[:, 0] > bx_min + margin)
        & (desk_pts[:, 0] < bx_max - margin)
        & (desk_pts[:, 1] > by_min + margin)
        & (desk_pts[:, 1] < by_max - margin)
    )
    hole_pts = desk_pts[in_interior & (desk_pts[:, 2] < box_top_z - 0.020) & (desk_pts[:, 2] > box_top_z - 0.080)]
    if len(hole_pts) < 6:
        raise RuntimeError(f"perceive_hole: square hole cavity not detected ({len(hole_pts)} pts)")

    # Cavity center (may have small perspective parallax from off-nadir camera)
    cav_x = 0.5 * float(np.percentile(hole_pts[:, 0], 5) + np.percentile(hole_pts[:, 0], 95))
    cav_y = 0.5 * float(np.percentile(hole_pts[:, 1], 5) + np.percentile(hole_pts[:, 1], 95))

    # Top-plane box center has zero cavity-depth parallax; cross-check with detected cavity
    hx = 0.5 * (bx_min + bx_max)
    hy = 0.5 * (by_min + by_max)
    if float(np.hypot(cav_x - hx, cav_y - hy)) > 0.030:
        hx, hy = cav_x, cav_y

    # Compute fine mobile base alignment to bring the Left Desk hole into ideal IK reach
    base = ctx.tool("base.get_pose")
    target_bx = hx - 0.48
    target_by = hy - 0.10  # slight -Y offset gives wrist comfortable clearance for side-held vertical peg
    target_bz = box_top_z + 0.14
    base_dx_m = float(target_bx - float(base["x"]))
    base_dy_m = float(target_by - float(base["y"]))
    base_dz_m = float(target_bz - float(base["z"]))

    # Measure in-hand peg YZ tilt (dy/dz) and Y offset via wide_front RGB-D camera (zero oracle)
    rot_vertical: dict[str, float] = {"w": 0.5, "x": -0.5, "y": -0.5, "z": -0.5}
    peg_hang = max(0.065, peg_len - 0.040)
    off_x, off_y = 0.0, 0.0
    inhand_tilt_deg = 0.0

    front_cam = next((c for c in obs["cameras"] if c.get("name") == "wide_front"), None)
    if front_cam is not None:
        frgb = np.asarray(front_cam["rgb"], dtype=np.uint8)
        fdepth = np.asarray(front_cam["depth"], dtype=np.float64)
        if fdepth.ndim == 3:
            fdepth = fdepth[..., 0]
        fmask = (frgb[..., 2].astype(np.float32) > 130) & (
            (frgb[..., 2].astype(np.float32) - frgb[..., 0].astype(np.float32)) > 60
        )
        fpts = _backproject_mask(fmask, fdepth, np.asarray(front_cam["intrinsics"], dtype=np.float64), front_cam["pose"])
        ee_pose = obs["arms"][0]["ee_pose"]
        p_ee = np.array(
            [float(ee_pose["position"]["x"]), float(ee_pose["position"]["y"]), float(ee_pose["position"]["z"])],
            dtype=np.float64,
        )
        fpts = fpts[fpts[:, 2] > 0.60]
        if len(fpts) >= 30:
            zs = fpts[:, 2]
            ys = fpts[:, 1]
            z_span = float(np.percentile(zs, 98) - np.percentile(zs, 2))
            if z_span > 0.045:
                # Linear regression y(z) = slope_y * z + c (immune to width/height SVD flip)
                z_c = zs - float(np.mean(zs))
                y_c = ys - float(np.mean(ys))
                slope_y = float(np.dot(z_c, y_c) / max(1e-9, float(np.dot(z_c, z_c))))
                tilt_rad = math.atan(slope_y)
                inhand_tilt_deg = math.degrees(tilt_rad)
                if abs(inhand_tilt_deg) < 8.0:
                    th = float(np.clip(tilt_rad, -0.08, 0.08))
                    c, s = math.cos(th), math.sin(th)
                    r_corr = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
                    r_ee = _quat_wxyz_to_rotmat(ee_pose["rotation"])
                    rot_vertical = _rotmat_to_quat_wxyz(r_corr @ r_ee)
            # Compensate lateral Y offset of the peg bottom tip relative to EE TCP
            # Use midpoint of [p5, p95] (unbiased even when oblique camera sees -Y side face)
            peg_tip_z = float(np.percentile(zs, 2))
            bot_pts = fpts[zs <= peg_tip_z + 0.025]
            if len(bot_pts) >= 5:
                tip_y_mid = 0.5 * float(np.percentile(bot_pts[:, 1], 5) + np.percentile(bot_pts[:, 1], 95))
                off_y = float(np.clip(tip_y_mid - p_ee[1], -0.012, 0.012))

    hole_entry_pose: Se3Pose = {
        "position": {"x": hx - off_x, "y": hy - off_y, "z": box_top_z + peg_hang},
        "rotation": rot_vertical,
    }

    return {
        "base_dx_m": base_dx_m,
        "base_dy_m": base_dy_m,
        "base_dz_m": base_dz_m,
        "hole_entry_pose": hole_entry_pose,
        "perceived_hole_top": [hx, hy, box_top_z],
        "inhand_peg_tilt_deg": float(inhand_tilt_deg),
    }
