"""Onboard-only Left Desk hole perception (head_cam RGB-D) + right-hand side-cam pose."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    perceived_hole_top: list[float]
    r1_transit_dx_m: float
    r1_transit_dy_m: float
    r1_transit_dz_m: float
    r1_above_hole_pose: dict[str, Any]
    r0_side_cam_pose: dict[str, Any]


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
    coarse_left_desk_xy: list[float] | None = None,
    peg_length_m: float = 0.360,
    arm_id: int = 1,
    wall_top_z_m: float = 0.500,
    wall_y_max_m: float = 0.000,
    insert_yaw_deg: float = 0.0,
) -> Output:
    """Detect Left Desk hole using ONLY onboard head_cam RGB-D and plan Left Desk transit
    plus right-arm hand-camera side-inspection pose."""
    coarse = coarse_left_desk_xy if coarse_left_desk_xy is not None else [-0.07, 0.58]
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "head_cam")

    rgb = np.asarray(cam["rgb"], dtype=np.int16)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    intr = np.asarray(cam["intrinsics"], dtype=np.float64)
    ext = cam["extrinsics"]
    cam_pos = np.asarray(ext["position"], dtype=np.float64)
    cam_R = np.asarray(ext["rotation_matrix"], dtype=np.float64)

    gray = np.mean(rgb, axis=-1)
    sat = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    pts_box = _backproject_mask((gray > 110) & (sat < 35), depth, intr, cam_pos, cam_R)
    pts_box = pts_box[
        (np.abs(pts_box[:, 0] - float(coarse[0])) < 0.25)
        & (np.abs(pts_box[:, 1] - float(coarse[1])) < 0.25)
        & (pts_box[:, 2] >= 0.54)
        & (pts_box[:, 2] <= 0.62)
    ]
    if len(pts_box) < 60:
        raise RuntimeError(f"Left Desk box not detected in head_cam ({len(pts_box)} pts)")
    box_top_z = float(np.percentile(pts_box[:, 2], 75))

    # Top face of box in head_cam gives true box XY center cleanly;
    # if the -Y edge is partially occluded by the tall wall, infer center from the unoccluded +Y edge (box width = 0.18 m).
    top_pts = pts_box[pts_box[:, 2] >= box_top_z - 0.004]
    if len(top_pts) >= 50:
        box_cx = 0.5 * float(np.percentile(top_pts[:, 0], 0.5) + np.percentile(top_pts[:, 0], 99.5))
        y_lo = float(np.percentile(top_pts[:, 1], 0.5))
        y_hi = float(np.percentile(top_pts[:, 1], 99.5))
        box_cy = (y_hi - 0.090) if (y_hi - y_lo) < 0.165 else 0.5 * (y_lo + y_hi)
    else:
        box_cx = float(np.median(pts_box[:, 0]))
        box_cy = float(np.median(pts_box[:, 1]))

    pts_hole = _backproject_mask((gray < 105) & (sat < 35), depth, intr, cam_pos, cam_R)
    pts_hole = pts_hole[
        (np.abs(pts_hole[:, 0] - box_cx) < 0.030)
        & (np.abs(pts_hole[:, 1] - box_cy) < 0.030)
        & (pts_hole[:, 2] >= 0.495)
        & (pts_hole[:, 2] <= box_top_z - 0.012)
    ]
    if len(pts_hole) >= 15:
        hx, hy = float(np.median(pts_hole[:, 0])), float(np.median(pts_hole[:, 1]))
    else:
        hx, hy = box_cx, box_cy
    print(f"[perceive_hole_left] onboard head_cam detected hole top: ({hx:+.4f}, {hy:+.4f}, {box_top_z:.4f}) (box={len(pts_box)}, hole={len(pts_hole)} pts)")

    aid = int(arm_id)
    ee1 = ctx.tool("robot.get_ee_pose", arm_id=aid)["pose"]
    b = ctx.tool("base.get_pose", arm_id=aid)
    cur_x = float(ee1["position"]["x"])
    cur_y = float(ee1["position"]["y"])
    cur_z = float(ee1["position"]["z"])

    target_ee_x = hx + 0.016
    target_ee_y = hy + 0.133
    target_ee_z = box_top_z + float(peg_length_m) + 0.02

    dx_base = target_ee_x - cur_x
    if float(b["x"]) + dx_base > hx - 0.54:
        dx_base = (hx - 0.54) - float(b["x"])
    dy_base = target_ee_y - cur_y
    if abs(float(insert_yaw_deg)) > 1.0 and float(b["y"]) + dy_base < hy - 0.02:
        dy_base = (hy - 0.02) - float(b["y"])
    dz_base = target_ee_z - cur_z

    above_hole_pose = {
        "position": {"x": float(target_ee_x), "y": float(target_ee_y), "z": float(target_ee_z)},
        "rotation": ee1["rotation"],
    }

    # Right arm (arm_id=0) aims its onboard wrist camera (gripper0_gripper_cam) horizontally
    # along +Y from Left Desk's -Y side, keeping clear of any perceived inter-desk wall!
    r0_y = max(float(hy - 0.220), float(wall_y_max_m) + 0.240)
    r0_z = float(box_top_z + 0.245) if abs(float(insert_yaw_deg)) > 1.0 else min(float(box_top_z + 0.270), max(float(box_top_z + 0.250), float(wall_top_z_m) + 0.130))
    # Keep gripper0_gripper_cam strictly orthogonal (+Y) so align_peg_camera's dual-view yaw estimator never flips!
    r0_x = float(hx + 0.020) if abs(float(insert_yaw_deg)) > 1.0 else float(hx + 0.066)
    r0_side_cam_pose = {
        "position": {"x": r0_x, "y": r0_y, "z": r0_z},
        "rotation": {"w": -0.507112, "x": 0.492399, "y": 0.620741, "z": 0.339207},
    }

    return {
        "route": "perceived",
        "perceived_hole_top": [hx, hy, box_top_z],
        "r1_transit_dx_m": float(dx_base),
        "r1_transit_dy_m": float(dy_base),
        "r1_transit_dz_m": float(dz_base),
        "r1_above_hole_pose": above_hole_pose,
        "r0_side_cam_pose": r0_side_cam_pose,
    }
