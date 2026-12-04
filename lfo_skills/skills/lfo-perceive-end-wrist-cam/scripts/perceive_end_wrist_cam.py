"""Zero-oracle wrist-camera RGB-D perception skill (`lfo-perceive-end-wrist-cam`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import imageio.v2 as imageio
import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    end_pos: list[float]
    grasp_point: list[float]
    num_pts: int
    used_camera: str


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


def _extract_blue_pts(cam: dict[str, Any], z_min: float, z_max: float) -> np.ndarray:
    rgb = np.asarray(cam["rgb"], dtype=np.int16)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    intr = np.asarray(cam["intrinsics"], dtype=np.float64)
    ext = cam["extrinsics"]
    cam_pos = np.asarray(ext["position"], dtype=np.float64)
    cam_R = np.asarray(ext["rotation_matrix"], dtype=np.float64)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    blue_mask = (b > 110) & ((b - r) > 45) & ((b - g) > 15)
    pts = _backproject_mask(blue_mask, depth, intr, cam_pos, cam_R)
    if len(pts) == 0:
        return pts
    keep = (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
    return pts[keep]


def run(
    ctx: NodeContext,
    camera_name: str = "gripper1_gripper_cam",
    fallback_camera: str = "wide_top",
    z_min_m: float = 0.62,
    z_max_m: float = 1.10,
    end_grasp_depth_m: float = 0.060,
    x_bias_m: float = 0.004,
    z_bias_m: float = 0.003,
    snapshot_path: str = "",
) -> Output:
    """Detect the held blue bar's +Y free end via wrist RGB-D camera (with fallback)."""
    obs = ctx.tool("robot.get_observation")
    cams = {c["name"]: c for c in obs.get("cameras", []) if "name" in c}

    used_cam = str(camera_name)
    pts = np.zeros((0, 3), dtype=np.float64)
    if used_cam in cams:
        if snapshot_path:
            out_p = Path(snapshot_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(out_p, np.asarray(cams[used_cam]["rgb"], dtype=np.uint8))
        pts = _extract_blue_pts(cams[used_cam], float(z_min_m), float(z_max_m))
        if len(pts) > 0:
            pts = pts[(pts[:, 0] > -0.50) & (pts[:, 0] < 0.35) & (pts[:, 1] > -0.60) & (pts[:, 1] < 0.35)]

    if len(pts) < 40 and fallback_camera and str(fallback_camera) in cams:
        used_cam = str(fallback_camera)
        pts = _extract_blue_pts(cams[used_cam], float(z_min_m), float(z_max_m))
        if len(pts) > 0:
            pts = pts[(pts[:, 0] > -0.50) & (pts[:, 0] < 0.35) & (pts[:, 1] > -0.60) & (pts[:, 1] < 0.35)]

    if len(pts) < 40:
        return {
            "route": "failed",
            "end_pos": [0.0, 0.0, 0.0],
            "grasp_point": [0.0, 0.0, 0.0],
            "num_pts": int(len(pts)),
            "used_camera": used_cam,
        }

    y_end = float(np.percentile(pts[:, 1], 97))
    end_slice = pts[pts[:, 1] >= y_end - 0.10]
    if len(end_slice) < 20:
        end_slice = pts
    cx = float(np.median(end_slice[:, 0]))
    cz = float(np.median(end_slice[:, 2]))

    gp = [cx + float(x_bias_m), y_end - float(end_grasp_depth_m), cz + float(z_bias_m)]
    print(
        f"[lfo-perceive-end-wrist-cam] ({used_cam}) cx={cx:+.4f}, y_end={y_end:+.4f}, cz={cz:.4f} "
        f"({len(pts)} pts) -> grasp_point={[round(v, 4) for v in gp]}"
    )
    return {
        "route": "detected",
        "end_pos": [cx, y_end, cz],
        "grasp_point": gp,
        "num_pts": int(len(pts)),
        "used_camera": used_cam,
    }
