"""Zero-oracle Right Desk peg perception & single-base humanoid handover setup (NEXTAGE x SEED-Noid)."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R


class Output(TypedDict):
    route: str
    perceived_peg_center: list[float]
    peg_half_size: list[float]
    r0_base_dx_m: float
    r0_base_dy_m: float
    r0_base_dz_m: float
    r0_above_peg: dict[str, Any]
    r0_grasp_peg: dict[str, Any]
    r0_lift_peg: dict[str, Any]
    handover_dx_m: float
    handover_dy_m: float
    handover_dz_m: float


def _rotmat_to_se3(pos: np.ndarray, mat: np.ndarray) -> dict[str, Any]:
    q = R.from_matrix(mat).as_quat()  # xyzw
    return {
        "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
        "rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])},
    }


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
    coarse_right_desk_xy: list[float] | None = None,
    peg_length_m: float = 0.360,
    peg_width_m: float = 0.045,
    shoulder_half_y: float = 0.29,
) -> Output:
    """Detect Right Desk peg using ONLY onboard head_cam RGB-D and compute handover poses."""
    near_xy = coarse_right_desk_xy if coarse_right_desk_xy is not None else [0.0, -0.50]
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "head_cam")

    rgb = np.asarray(cam["rgb"], dtype=np.int16)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    intr = np.asarray(cam["intrinsics"], dtype=np.float64)
    ext = cam["extrinsics"]
    cam_pos = np.asarray(ext["position"], dtype=np.float64)
    cam_R = np.asarray(ext["rotation_matrix"], dtype=np.float64)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    blue_mask = (b > 110) & ((b - r) > 45) & ((b - g) > 15)
    pts = _backproject_mask(blue_mask, depth, intr, cam_pos, cam_R)
    keep = (
        (np.abs(pts[:, 0] - float(near_xy[0])) < 0.35)
        & (np.abs(pts[:, 1] - float(near_xy[1])) < 0.35)
        & (pts[:, 2] >= 0.50)
        & (pts[:, 2] <= 0.62)
    )
    pts = pts[keep]
    if len(pts) < 30:
        raise RuntimeError(f"Right Desk peg not found in head_cam ({len(pts)} pts)")

    px = float(np.median(pts[:, 0])) + 0.012  # head_cam sees -X front face of 45mm bar -> shift toward bar center
    py = float(np.median(pts[:, 1]))
    pz = float(np.percentile(pts[:, 2], 70)) - 0.0225
    print(f"[perceive_peg_right] onboard head_cam detected peg: ({px:+.4f}, {py:+.4f}, {pz:.4f}) ({len(pts)} pts)")

    extra_len = max(0.0, float(peg_length_m) - 0.240)
    grasp_y0 = py - (0.072 + 0.12 * extra_len)

    # Single humanoid base: right shoulder is at (base_x, base_y - shoulder_half_y, base_z)
    b = ctx.tool("base.get_pose", arm_id=0)
    target_bx = px - 0.62
    target_by = grasp_y0 + float(shoulder_half_y)
    target_bz = 0.24
    r0_dx = target_bx - float(b["x"])
    r0_dy = target_by - float(b["y"])
    r0_dz = target_bz - float(b["z"])

    th = np.radians(19.0)
    ry = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]], dtype=np.float64)
    r0_mat = ry @ np.diag([-1.0, 1.0, -1.0])

    ee0_grasp_pos = np.array([px - 0.125, grasp_y0 - 0.012, pz + 0.035], dtype=np.float64)
    ee0_above_pos = ee0_grasp_pos + np.array([0.0, 0.0, 0.12], dtype=np.float64)
    # Shift right hand 14 cm to the right (-Y) while lifting so left shoulder has 36+ cm clean reach to the +Y end!
    ee0_lift_pos = ee0_grasp_pos + np.array([0.0, -0.14, 0.22], dtype=np.float64)

    # Safe rear-elevated center handover position for the humanoid (-0.74, 0.00, 0.38)
    ho_bx, ho_by, ho_bz = -0.74, 0.00, 0.38
    ho_dx = ho_bx - target_bx
    ho_dy = ho_by - target_by
    ho_dz = ho_bz - target_bz

    half_w = float(peg_width_m) / 2.0
    return {
        "route": "perceived",
        "perceived_peg_center": [px, grasp_y0, pz],
        "peg_half_size": [half_w, half_w, 0.120],
        "r0_base_dx_m": float(r0_dx),
        "r0_base_dy_m": float(r0_dy),
        "r0_base_dz_m": float(r0_dz),
        "r0_above_peg": _rotmat_to_se3(ee0_above_pos, r0_mat),
        "r0_grasp_peg": _rotmat_to_se3(ee0_grasp_pos, r0_mat),
        "r0_lift_peg": _rotmat_to_se3(ee0_lift_pos, r0_mat),
        "handover_dx_m": float(ho_dx),
        "handover_dy_m": float(ho_dy),
        "handover_dz_m": float(ho_dz),
    }
