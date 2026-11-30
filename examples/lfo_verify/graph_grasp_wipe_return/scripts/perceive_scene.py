"""Perceive sponge and dirt 3D locations purely from RGB-D camera observation.

Calls only ``robot.get_observation`` and ``robot.get_tcp_pose`` (no privileged
simulator ground truth). Segments the yellow sponge and brown dirt stains in
RGB, back-projects masked depth pixels to 3D world coordinates via the camera
intrinsics and camera-to-world pose, and outputs all motion poses and wipe
distances for downstream LfO skills.
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    above_sponge: Se3Pose
    grasp_sponge: Se3Pose
    dirt_start: Se3Pose
    return_above: Se3Pose
    wipe_y_dist: float
    shift_x_dist: float
    perceived_sponge_pos: list[float]
    perceived_dirt_bounds: dict[str, float]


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
    """Back-project masked depth pixels into 3D world points (N, 3)."""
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
    x_c = (us - cx) * zs / fx
    y_c = (vs - cy) * zs / fy
    pts_cam = np.stack([x_c, y_c, zs], axis=-1)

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
    cam = obs["cameras"][0]
    rgb = np.asarray(cam["rgb"], dtype=np.uint8)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    intrinsics = np.asarray(cam["intrinsics"], dtype=np.float64)
    cam_pose = cam["pose"]

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)

    # 1. Segment yellow sponge in RGB (high R & G, low B) and back-project to 3D world
    sponge_mask = (r > 140) & (g > 110) & (b < 80) & ((r - b) > 80)
    sponge_pts = _backproject_mask(sponge_mask, depth, intrinsics, cam_pose)
    if len(sponge_pts) < 20:
        raise RuntimeError(f"perceive_scene: yellow sponge not detected ({len(sponge_pts)} pts)")

    # Filter to tabletop height band (z in [0.78, 0.90]) to reject any background outliers
    sponge_pts = sponge_pts[(sponge_pts[:, 2] > 0.78) & (sponge_pts[:, 2] < 0.90)]
    sx = float(np.median(sponge_pts[:, 0]))
    sy = float(np.median(sponge_pts[:, 1]))
    s_top_z = float(np.percentile(sponge_pts[:, 2], 95))

    # 2. Segment brown dirt stains on the desk (dark warm brown: R > G > B, low brightness)
    dirt_mask = (r > 40) & (r < 140) & (g > 20) & (g < 100) & (b < 65) & ((r - b) > 25) & ((r - g) > 10)
    dirt_pts = _backproject_mask(dirt_mask, depth, intrinsics, cam_pose)
    # Keep only points on the tabletop surface (within desk workspace x in [-0.35, 0.35], y in [-0.35, 0.35], z ~ 0.80)
    if len(dirt_pts) > 0:
        in_table = (
            (np.abs(dirt_pts[:, 0]) < 0.35)
            & (np.abs(dirt_pts[:, 1]) < 0.35)
            & (dirt_pts[:, 2] > 0.78)
            & (dirt_pts[:, 2] < 0.83)
        )
        dirt_pts = dirt_pts[in_table]
    if len(dirt_pts) < 20:
        raise RuntimeError(f"perceive_scene: brown dirt patch not detected ({len(dirt_pts)} pts)")

    table_z = float(np.median(dirt_pts[:, 2]))
    dirt_min_x = float(np.percentile(dirt_pts[:, 0], 5))
    dirt_max_x = float(np.percentile(dirt_pts[:, 0], 95))
    dirt_min_y = float(np.percentile(dirt_pts[:, 1], 5))
    dirt_max_y = float(np.percentile(dirt_pts[:, 1], 95))

    # Derive grasp center Z (halfway between tabletop and sponge top surface)
    sponge_center_z = 0.5 * (table_z + s_top_z)

    # Derive two-row wipe geometry directly from perceived dirt bounding box
    row1_x = dirt_min_x + 0.015
    row2_x = dirt_max_x - 0.015
    shift_x_dist = max(0.02, float(row2_x - row1_x))
    wipe_y_dist = max(0.05, float(dirt_max_y - dirt_min_y) + 0.015)

    tcp = ctx.tool("robot.get_tcp_pose", arm_id=0, origin_link_name="world")
    down_rot = {"w": float(tcp[3]), "x": float(tcp[4]), "y": float(tcp[5]), "z": float(tcp[6])}

    above_sponge: Se3Pose = {
        "position": {"x": sx, "y": sy, "z": sponge_center_z + 0.10},
        "rotation": down_rot,
    }
    grasp_sponge: Se3Pose = {
        "position": {"x": sx, "y": sy, "z": sponge_center_z + 0.002},
        "rotation": down_rot,
    }
    dirt_start: Se3Pose = {
        "position": {"x": row1_x, "y": dirt_min_y - 0.005, "z": table_z + 0.085},
        "rotation": down_rot,
    }
    return_above: Se3Pose = {
        "position": {"x": sx, "y": sy, "z": sponge_center_z + 0.09},
        "rotation": down_rot,
    }

    return {
        "above_sponge": above_sponge,
        "grasp_sponge": grasp_sponge,
        "dirt_start": dirt_start,
        "return_above": return_above,
        "wipe_y_dist": wipe_y_dist,
        "shift_x_dist": shift_x_dist,
        "perceived_sponge_pos": [sx, sy, sponge_center_z],
        "perceived_dirt_bounds": {
            "min_x": dirt_min_x,
            "max_x": dirt_max_x,
            "min_y": dirt_min_y,
            "max_y": dirt_max_y,
            "table_z": table_z,
        },
    }
