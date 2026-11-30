"""Perceive the blue square peg and the central square hole purely from RGB-D camera.

Zero oracle information: calls only ``robot.get_observation`` and ``robot.get_tcp_pose``.
Uses the overhead ``birdview`` RGB-D camera to segment:
  1. The blue square peg's top end -> grasp pose near the upper end of the peg
  2. The dark square hole inside the gray center box -> hole entry TCP pose
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    above_peg: Se3Pose
    grasp_peg: Se3Pose
    hole_entry_pose: Se3Pose
    perceived_peg_top: list[float]
    perceived_hole_top: list[float]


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


def run(ctx: NodeContext) -> Output:
    obs = ctx.tool("robot.get_observation")
    cam = next((c for c in obs["cameras"] if c.get("name") == "birdview"), obs["cameras"][0])
    rgb = np.asarray(cam["rgb"], dtype=np.uint8)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    intrinsics = np.asarray(cam["intrinsics"], dtype=np.float64)
    cam_pose = cam["pose"]

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)

    # 1. Segment white tabletop to estimate table_z
    table_mask = (r > 215) & (g > 215) & (b > 215)
    table_pts = _backproject_mask(table_mask, depth, intrinsics, cam_pose)
    table_pts = table_pts[(np.abs(table_pts[:, 0]) < 0.35) & (np.abs(table_pts[:, 1]) < 0.35)]
    table_z = float(np.median(table_pts[:, 2])) if len(table_pts) > 50 else 0.800

    # 2. Segment blue square peg (high B relative to R)
    peg_mask = (b > 130) & ((b - r) > 60)
    peg_pts = _backproject_mask(peg_mask, depth, intrinsics, cam_pose)
    peg_pts = peg_pts[(np.abs(peg_pts[:, 0]) < 0.35) & (np.abs(peg_pts[:, 1]) < 0.35) & (peg_pts[:, 2] > table_z + 0.05)]
    if len(peg_pts) < 10:
        raise RuntimeError(f"perceive_peg_and_hole: blue peg not detected ({len(peg_pts)} pts)")

    peg_top_z = float(np.percentile(peg_pts[:, 2], 98))
    top_face = peg_pts[peg_pts[:, 2] >= peg_top_z - 0.002]
    px = 0.5 * float(np.percentile(top_face[:, 0], 2) + np.percentile(top_face[:, 0], 98))
    py = 0.5 * float(np.percentile(top_face[:, 1], 2) + np.percentile(top_face[:, 1], 98))

    # 3. Detect the center box top surface (z ~ table_z + 0.070) and the square hole
    #    purely from 3D geometry (a deep cavity surrounded by the box rim!)
    all_pts = _backproject_mask(np.ones(depth.shape, dtype=bool), depth, intrinsics, cam_pose)
    in_desk = (np.abs(all_pts[:, 0]) < 0.30) & (np.abs(all_pts[:, 1]) < 0.30)
    desk_pts = all_pts[in_desk]

    # Exclude the blue peg region (within 3.5 cm of peg XY)
    not_peg = np.hypot(desk_pts[:, 0] - px, desk_pts[:, 1] - py) > 0.04
    box_region = desk_pts[not_peg & (desk_pts[:, 2] > table_z + 0.055) & (desk_pts[:, 2] < table_z + 0.085)]
    if len(box_region) < 50:
        raise RuntimeError(f"perceive_peg_and_hole: center box not detected ({len(box_region)} pts)")

    box_top_z = float(np.median(box_region[:, 2]))
    bx_min, bx_max = float(np.percentile(box_region[:, 0], 2)), float(np.percentile(box_region[:, 0], 98))
    by_min, by_max = float(np.percentile(box_region[:, 1], 2)), float(np.percentile(box_region[:, 1], 98))

    # Hole pixels: strictly inside the box XY footprint, with depth significantly below box_top_z
    margin = 0.025
    in_box_interior = (
        (desk_pts[:, 0] > bx_min + margin)
        & (desk_pts[:, 0] < bx_max - margin)
        & (desk_pts[:, 1] > by_min + margin)
        & (desk_pts[:, 1] < by_max - margin)
    )
    hole_pts = desk_pts[in_box_interior & (desk_pts[:, 2] < box_top_z - 0.020)]
    if len(hole_pts) < 10:
        raise RuntimeError(f"perceive_peg_and_hole: square hole cavity not detected ({len(hole_pts)} pts)")

    hole_floor_z = float(np.percentile(hole_pts[:, 2], 10))
    floor_pts = hole_pts[hole_pts[:, 2] <= hole_floor_z + 0.004]
    if len(floor_pts) >= 5:
        hole_pts = floor_pts
    hx = 0.5 * float(np.percentile(hole_pts[:, 0], 2) + np.percentile(hole_pts[:, 0], 98))
    hy = 0.5 * float(np.percentile(hole_pts[:, 1], 2) + np.percentile(hole_pts[:, 1], 98))

    # Grasp near the UPPER END of the square peg (25 mm below peg top)
    grasp_below_top = 0.025
    grasp_z = peg_top_z - grasp_below_top
    peg_height = max(0.08, peg_top_z - table_z)
    peg_hang_below_tcp = peg_height - grasp_below_top  # ~0.095 m below TCP

    # Exact axis-aligned top-down orientation (yaw = 0 deg) so the 30 mm square peg
    # aligns with the 31 mm square hole (max yaw tolerance for 1 mm clearance is ~1.9 deg).
    down_rot = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}

    above_peg: Se3Pose = {
        "position": {"x": px, "y": py, "z": peg_top_z + 0.08},
        "rotation": down_rot,
    }
    grasp_peg: Se3Pose = {
        "position": {"x": px, "y": py, "z": grasp_z},
        "rotation": down_rot,
    }
    # TCP pose when peg bottom tip is right at the hole top mouth
    hole_entry_pose: Se3Pose = {
        "position": {"x": hx, "y": hy, "z": box_top_z + peg_hang_below_tcp},
        "rotation": down_rot,
    }

    return {
        "above_peg": above_peg,
        "grasp_peg": grasp_peg,
        "hole_entry_pose": hole_entry_pose,
        "perceived_peg_top": [px, py, peg_top_z],
        "perceived_hole_top": [hx, hy, box_top_z],
    }
