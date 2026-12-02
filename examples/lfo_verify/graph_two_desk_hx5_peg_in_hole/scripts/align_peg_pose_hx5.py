"""Zero-oracle closed-loop RGB-D visual servoing for held-peg pose & peg-to-hole
alignment above the Left Desk hole (`left_front` + `left_side`).

Measures directly in the SAME orthogonal camera frames (zero extrinsic/parallax bias):
  1. 3D peg axis tilt (roll/pitch) from unoccluded lower-section full-face midpoints.
  2. Square cross-section yaw (mod 90 deg) from 2D tight bounding-box fit.
  3. Relative XY error between peg bottom tip and gray holed box (`left_side` X, `left_front` Y).

Applies integral closed-loop wrist correction via `robot.movel` just ~30 mm above
the hole entrance until |err_x| < 0.5 mm, |err_y| < 0.5 mm, tilt < 0.35 deg, |yaw| < 0.35 deg.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, TypedDict

import imageio.v2 as imageio
import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose
from scipy.spatial.transform import Rotation as R


class Output(TypedDict):
    hole_entry_pose: Se3Pose
    final_tilt_deg: float
    final_yaw_deg: float
    estimated_tip_pos: list[float]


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
    q_xyzw = R.from_matrix(r).as_quat()
    return {"w": float(q_xyzw[3]), "x": float(q_xyzw[0]), "y": float(q_xyzw[1]), "z": float(q_xyzw[2])}


def _backproject_mask(mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, cam_pose: dict[str, Any]) -> np.ndarray:
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    zs = depth[vs, us].astype(np.float64)
    valid = (zs > 0.05) & (zs < 3.0)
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


def _extract_cam_clouds(
    obs: dict[str, Any], cam_name: str, hx: float, hy: float, box_top_z: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (blue_peg_pts, gray_box_pts) in world frame from `cam_name`."""
    c = next((cm for cm in obs["cameras"] if cm.get("name") == cam_name), None)
    if c is None:
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty, empty
    rgb = np.asarray(c["rgb"], dtype=np.uint8)
    depth = np.asarray(c["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    intr = np.asarray(c["intrinsics"], dtype=np.float64)
    cpose = c["pose"]

    r_ch = rgb[..., 0].astype(np.int32)
    g_ch = rgb[..., 1].astype(np.int32)
    b_ch = rgb[..., 2].astype(np.int32)
    blue_mask = (b_ch > 110) & ((b_ch - r_ch) > 55) & ((b_ch - g_ch) > 25)
    peg_pts = _backproject_mask(blue_mask, depth, intr, cpose)
    if len(peg_pts) > 0:
        keep = (
            (np.abs(peg_pts[:, 0] - hx) < 0.28)
            & (np.abs(peg_pts[:, 1] - hy) < 0.28)
            & (peg_pts[:, 2] > box_top_z + 0.005)
            & (peg_pts[:, 2] < box_top_z + 0.55)
        )
        peg_pts = peg_pts[keep]

    # Gray holed box side wall (z in [desk+0.015, box_top-0.005], near (hx, hy))
    all_pts = _backproject_mask(depth < 1.5, depth, intr, cpose)
    if len(all_pts) > 0:
        bkeep = (
            (np.abs(all_pts[:, 0] - hx) < 0.14)
            & (np.abs(all_pts[:, 1] - hy) < 0.14)
            & (all_pts[:, 2] > box_top_z - 0.055)
            & (all_pts[:, 2] < box_top_z - 0.005)
        )
        box_pts = all_pts[bkeep]
    else:
        box_pts = np.zeros((0, 3), dtype=np.float64)
    return peg_pts, box_pts


def _fit_orthogonal_faces_xy(
    pts_f: np.ndarray,
    pts_s: np.ndarray,
    interior_half_span: float,
    inlier_tol: float = 0.0025,
) -> tuple[float | None, float | None, float | None]:
    """Fit flat +X face (from left_front) and +Y face (from left_side) to get
    (yaw_deg, center_x, center_y) via exact zero-oracle identity C = M_f + M_s - P_corner."""
    ay = cx_line = None
    bx = cy_line = None
    yaws = []
    mf = ms = None

    if len(pts_f) >= 80:
        ym = float(np.median(pts_f[:, 1]))
        seed = pts_f[(np.abs(pts_f[:, 1] - ym) < interior_half_span) & (pts_f[:, 0] > float(np.percentile(pts_f[:, 0], 25)))]
        if len(seed) >= 40:
            A = np.column_stack([seed[:, 1], np.ones(len(seed))])
            coef, _, _, _ = np.linalg.lstsq(A, seed[:, 0], rcond=None)
            ay_0, cx_0 = float(coef[0]), float(coef[1])
            resid = np.abs(pts_f[:, 0] - (ay_0 * pts_f[:, 1] + cx_0))
            inliers = pts_f[resid < inlier_tol]
            if len(inliers) >= 40:
                A2 = np.column_stack([inliers[:, 1], np.ones(len(inliers))])
                coef2, _, _, _ = np.linalg.lstsq(A2, inliers[:, 0], rcond=None)
                ay, cx_line = float(coef2[0]), float(coef2[1])
                yaws.append(-math.degrees(math.atan(ay)))
                mf = np.mean(inliers[:, :2], axis=0)

    if len(pts_s) >= 80:
        xm = float(np.median(pts_s[:, 0]))
        seed = pts_s[(np.abs(pts_s[:, 0] - xm) < interior_half_span) & (pts_s[:, 1] > float(np.percentile(pts_s[:, 1], 25)))]
        if len(seed) >= 40:
            A = np.column_stack([seed[:, 0], np.ones(len(seed))])
            coef, _, _, _ = np.linalg.lstsq(A, seed[:, 1], rcond=None)
            bx_0, cy_0 = float(coef[0]), float(coef[1])
            resid = np.abs(pts_s[:, 1] - (bx_0 * pts_s[:, 0] + cy_0))
            inliers = pts_s[resid < inlier_tol]
            if len(inliers) >= 40:
                A2 = np.column_stack([inliers[:, 0], np.ones(len(inliers))])
                coef2, _, _, _ = np.linalg.lstsq(A2, inliers[:, 1], rcond=None)
                bx, cy_line = float(coef2[0]), float(coef2[1])
                yaws.append(+math.degrees(math.atan(bx)))
                ms = np.mean(inliers[:, :2], axis=0)

    yaw_out = float(np.mean(yaws)) if yaws else None
    cx_out = cy_out = None
    if ay is not None and bx is not None and mf is not None and ms is not None:
        det = 1.0 - ay * bx
        if abs(det) > 0.2:
            pc_x = (cx_line + ay * cy_line) / det
            pc_y = (bx * cx_line + cy_line) / det
            center = mf + ms - np.array([pc_x, pc_y], dtype=np.float64)
            cx_out, cy_out = float(center[0]), float(center[1])
    return yaw_out, cx_out, cy_out


def _estimate_pose(
    pts_f: np.ndarray, pts_s: np.ndarray, box_f: np.ndarray, box_s: np.ndarray, hx: float, hy: float, half_w: float
) -> tuple[np.ndarray, float, float, np.ndarray, float, float]:
    """Estimate (axis_unit_vec, peg_yaw_deg, box_yaw_deg, bottom_tip_xyz, box_cx, box_cy)."""
    pts = np.vstack([pts_f, pts_s]) if (len(pts_f) > 0 and len(pts_s) > 0) else (pts_f if len(pts_f) > 0 else pts_s)
    z_min = float(np.percentile(pts[:, 2], 0.1))
    z_max = float(np.percentile(pts[:, 2], 99.5))
    span_z = z_max - z_min

    # 1. Unbiased 3D axis tilt from orthogonal full-face midpoints over exposed lower 75 mm (well below pinky!)
    lo_z = z_min + 0.006
    hi_z = min(z_min + 0.075, z_min + 0.45 * span_z)
    edges = np.linspace(lo_z, hi_z, 7)
    centers = []
    for k in range(len(edges) - 1):
        sf = pts_f[(pts_f[:, 2] >= edges[k]) & (pts_f[:, 2] < edges[k + 1])] if len(pts_f) else np.zeros((0, 3))
        ss = pts_s[(pts_s[:, 2] >= edges[k]) & (pts_s[:, 2] < edges[k + 1])] if len(pts_s) else np.zeros((0, 3))
        if len(sf) >= 15 and len(ss) >= 15:
            cx = 0.5 * float(np.percentile(ss[:, 0], 1) + np.percentile(ss[:, 0], 99))
            cy = 0.5 * float(np.percentile(sf[:, 1], 1) + np.percentile(sf[:, 1], 99))
            cz = 0.5 * float(edges[k] + edges[k + 1])
            centers.append([cx, cy, cz])
    if len(centers) >= 3:
        c_arr = np.asarray(centers, dtype=np.float64)
        _, _, vh = np.linalg.svd(c_arr - c_arr.mean(axis=0), full_matrices=False)
        axis = vh[0]
    else:
        _, _, vh = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
        axis = vh[0]
    if axis[2] < 0.0:
        axis = -axis
    axis = axis / max(1e-9, float(np.linalg.norm(axis)))

    # 2. Cross-section yaw (mod 90 deg in [-45, 45])
    # Stage A: Coarse 2D tight bounding-box fit (works at any angle in [-45, +45])
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(axis, z_hat)
    sin_a = float(np.linalg.norm(cross))
    cos_a = float(np.dot(axis, z_hat))
    r_align = R.from_rotvec((cross / sin_a) * math.atan2(sin_a, cos_a)).as_matrix() if sin_a > 1e-6 else np.eye(3)
    pts_aligned = (pts - pts.mean(axis=0)) @ r_align.T
    az_lo = float(np.percentile(pts_aligned[:, 2], 5))
    az_hi = float(np.percentile(pts_aligned[:, 2], 50))
    xy = pts_aligned[(pts_aligned[:, 2] >= az_lo) & (pts_aligned[:, 2] <= az_hi), :2]
    best_yaw = 0.0
    best_score = 1e9
    if len(xy) >= 30:
        for deg in np.linspace(-45.0, 45.0, 721):
            rad = math.radians(float(deg))
            c, s = math.cos(rad), math.sin(rad)
            rx = c * xy[:, 0] + s * xy[:, 1]
            ry = -s * xy[:, 0] + c * xy[:, 1]
            score = float((np.percentile(rx, 98.5) - np.percentile(rx, 1.5)) + (np.percentile(ry, 98.5) - np.percentile(ry, 1.5)))
            if score < best_score:
                best_score = score
                best_yaw = float(deg)

    # Stage B: Fine exact flat-face least-squares plane fit when |yaw| < 20 deg & tilt < 8 deg
    # left_front (+X) observes the flat +X face: x = a_y * y + a_z * z + c_x  -> yaw = -atan(a_y), tilt_x = a_z
    # left_side  (+Y) observes the flat +Y face: y = b_x * x + b_z * z + c_y  -> yaw = +atan(b_x), tilt_y = b_z
    if abs(best_yaw) < 20.0 and float(axis[2]) > math.cos(math.radians(8.0)):
        pf = pts_f[(pts_f[:, 2] >= lo_z) & (pts_f[:, 2] <= hi_z)] if len(pts_f) else np.zeros((0, 3))
        ps = pts_s[(pts_s[:, 2] >= lo_z) & (pts_s[:, 2] <= hi_z)] if len(pts_s) else np.zeros((0, 3))
        yaws_fine = []
        tx_fine = float(axis[0] / max(1e-6, float(axis[2])))
        ty_fine = float(axis[1] / max(1e-6, float(axis[2])))
        if len(pf) >= 100:
            # Keep interior 65% of +X face (excludes side edges & corners)
            ym = float(np.median(pf[:, 1]))
            pf_in = pf[(np.abs(pf[:, 1] - ym) < 0.015) & (pf[:, 0] > float(np.percentile(pf[:, 0], 15)))]
            if len(pf_in) >= 60:
                A = np.column_stack([pf_in[:, 1], pf_in[:, 2], np.ones(len(pf_in))])
                coef, _, _, _ = np.linalg.lstsq(A, pf_in[:, 0], rcond=None)
                yaws_fine.append(-math.degrees(math.atan(float(coef[0]))))
                tx_fine = float(coef[1])
        if len(ps) >= 100:
            xm = float(np.median(ps[:, 0]))
            ps_in = ps[(np.abs(ps[:, 0] - xm) < 0.015) & (ps[:, 1] > float(np.percentile(ps[:, 1], 15)))]
            if len(ps_in) >= 60:
                A = np.column_stack([ps_in[:, 0], ps_in[:, 2], np.ones(len(ps_in))])
                coef, _, _, _ = np.linalg.lstsq(A, ps_in[:, 1], rcond=None)
                yaws_fine.append(+math.degrees(math.atan(float(coef[0]))))
                ty_fine = float(coef[1])
        if yaws_fine:
            best_yaw = float(np.mean(yaws_fine))
            axis = np.array([tx_fine, ty_fine, 1.0], dtype=np.float64)
            axis = axis / float(np.linalg.norm(axis))

    # 3. Sub-pixel bottom-tip XY and Gray Box (yaw, center XY) from the SAME orthogonal cameras
    bf = pts_f[(pts_f[:, 2] >= z_min + 0.004) & (pts_f[:, 2] <= z_min + 0.030)] if len(pts_f) else np.zeros((0, 3))
    bs = pts_s[(pts_s[:, 2] >= z_min + 0.004) & (pts_s[:, 2] <= z_min + 0.030)] if len(pts_s) else np.zeros((0, 3))
    _, tip_cx_fit, tip_cy_fit = _fit_orthogonal_faces_xy(bf, bs, interior_half_span=0.014, inlier_tol=0.0020)
    if tip_cx_fit is not None and tip_cy_fit is not None and abs(best_yaw) < 20.0 and float(axis[2]) > math.cos(math.radians(8.0)):
        tip_x, tip_y = tip_cx_fit, tip_cy_fit
    else:
        if len(bf) >= 30:
            bf = bf[bf[:, 0] >= float(np.percentile(bf[:, 0], 30)) - 0.002]
        if len(bs) >= 30:
            bs = bs[bs[:, 1] >= float(np.percentile(bs[:, 1], 30)) - 0.002]
        tip_x = float(np.mean(bs[:, 0])) if len(bs) >= 20 else (float(np.percentile(pts[pts[:, 2] <= z_min + 0.025, 0], 98)) - half_w)
        tip_y = float(np.mean(bf[:, 1])) if len(bf) >= 20 else (float(np.percentile(pts[pts[:, 2] <= z_min + 0.025, 1], 98)) - half_w)

    # Gray box yaw & unbiased center via orthogonal flat-face plane fit (handles rotated boxes!)
    box_yaw_fit, box_cx_fit, box_cy_fit = _fit_orthogonal_faces_xy(box_f, box_s, interior_half_span=0.045, inlier_tol=0.0025)
    box_yaw = float(box_yaw_fit) if box_yaw_fit is not None else 0.0
    if box_cx_fit is not None and box_cy_fit is not None:
        box_cx, box_cy = box_cx_fit, box_cy_fit
    else:
        if len(box_s) >= 60:
            box_s_front = box_s[box_s[:, 1] >= float(np.percentile(box_s[:, 1], 30)) - 0.002]
            box_cx = float(np.mean(box_s_front[:, 0])) if len(box_s_front) >= 30 else hx
        else:
            box_cx = hx
        if len(box_f) >= 60:
            box_f_front = box_f[box_f[:, 0] >= float(np.percentile(box_f[:, 0], 30)) - 0.002]
            box_cy = float(np.mean(box_f_front[:, 1])) if len(box_f_front) >= 30 else hy
        else:
            box_cy = hy

    return axis, best_yaw, box_yaw, np.array([tip_x, tip_y, z_min], dtype=np.float64), box_cx, box_cy


def run(
    ctx: NodeContext,
    perceived_hole_top: list[float],
    peg_half_size: list[float] | None = None,
    max_iterations: int = 6,
) -> Output:
    hx, hy, box_top_z = float(perceived_hole_top[0]), float(perceived_hole_top[1]), float(perceived_hole_top[2])
    half_w = float(peg_half_size[0]) if (peg_half_size and len(peg_half_size) >= 1) else 0.0225

    # Stage EE close above the hole (~35 mm tip clearance) so there is zero descent sag!
    ee_cur = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
    r_cmd = _quat_wxyz_to_rotmat(ee_cur["rotation"])
    p_cmd = np.array([hx - 0.09, hy - 0.06, box_top_z + 0.175], dtype=np.float64)
    q_cmd = _rotmat_to_quat_wxyz(r_cmd)
    ctx.tool(
        "robot.movel",
        pose=[float(p_cmd[0]), float(p_cmd[1]), float(p_cmd[2]), q_cmd["w"], q_cmd["x"], q_cmd["y"], q_cmd["z"]],
        velocity=0.16,
        arm_id=0,
    )

    tilt_deg = 99.0
    yaw_deg = 99.0
    tip_xyz = np.array([hx, hy, box_top_z + 0.035], dtype=np.float64)
    box_cx, box_cy = hx, hy

    snap_dir = Path(__file__).resolve().parents[4] / "outputs" / "hx5_pose_check"
    snap_dir.mkdir(parents=True, exist_ok=True)

    def _save_cam_pair(obs_in: dict[str, Any], prefix: str) -> None:
        for cname in ("left_front", "left_side", "gripper_cam"):
            c = next((cm for cm in obs_in["cameras"] if cm.get("name") == cname), None)
            if c is not None:
                imageio.imwrite(snap_dir / f"{prefix}_{cname}.png", np.asarray(c["rgb"], dtype=np.uint8))

    for _it in range(int(max_iterations)):
        obs = ctx.tool("robot.get_observation")
        if _it == 0:
            _save_cam_pair(obs, "before")
        pts_f, box_f = _extract_cam_clouds(obs, "left_front", hx, hy, box_top_z)
        pts_s, box_s = _extract_cam_clouds(obs, "left_side", hx, hy, box_top_z)
        if len(pts_f) + len(pts_s) < 80:
            break
        axis, peg_yaw, box_yaw, tip_xyz, box_cx, box_cy = _estimate_pose(pts_f, pts_s, box_f, box_s, hx, hy, half_w)
        yaw_deg = ((peg_yaw - box_yaw + 45.0) % 90.0) - 45.0
        tilt_deg = math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))
        err_x = box_cx - float(tip_xyz[0])
        err_y = box_cy - float(tip_xyz[1])
        print(
            f"[align iter {_it}] tilt={tilt_deg:.3f} deg rel_yaw={yaw_deg:+.3f} deg "
            f"(peg={peg_yaw:+.2f}, box={box_yaw:+.2f}) err=({err_x*1000:+.2f}, {err_y*1000:+.2f}) mm tip_z={tip_xyz[2]:.4f}"
        )
        if tilt_deg < 0.12 and abs(yaw_deg) < 0.12 and abs(err_x) < 0.00025 and abs(err_y) < 0.00025:
            break

        # Fast damped integral camera-driven wrist orientation + XY visual servoing
        # Once orientation is <0.12 deg, freeze r_cmd so final XY trim does not perturb tip!
        if tilt_deg >= 0.12 or abs(yaw_deg) >= 0.12:
            z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            cross = np.cross(axis, z_hat)
            sin_a = float(np.linalg.norm(cross))
            cos_a = float(np.dot(axis, z_hat))
            tilt_ang = math.atan2(sin_a, cos_a) * 0.85
            r_tilt = R.from_rotvec((cross / sin_a) * tilt_ang).as_matrix() if sin_a > 1e-6 else np.eye(3)
            r_yaw = R.from_euler("z", -yaw_deg * 0.85, degrees=True).as_matrix()
            r_cmd = r_yaw @ r_tilt @ r_cmd
        q_cmd = _rotmat_to_quat_wxyz(r_cmd)

        ee_now = obs["arms"][0]["ee_pose"]
        p_ee = np.array(
            [float(ee_now["position"]["x"]), float(ee_now["position"]["y"]), float(ee_now["position"]["z"])],
            dtype=np.float64,
        )
        # Use mobile base for X fine alignment (avoids Panda inward/outward wrist X joint limit
        # while keeping tilt/yaw untouched!) and arm wrist for Y, Z, tilt, yaw.
        if abs(err_x) > 0.0003:
            dx_base = float(np.clip(err_x * 0.90, -0.04, 0.04))
            ctx.tool("base.move_delta", dx=dx_base, dy=0.0, dz=0.0, dtheta_deg=0.0)
            p_cmd[0] += dx_base
            p_ee[0] += dx_base

        p_base = np.clip(p_cmd, p_ee - 0.010, p_ee + 0.010)
        dp_y = float(np.clip(err_y * 0.90, -0.05, 0.05))
        # Maintain ~7 mm clearance above hole top during final alignment (virtually zero descent drift!)
        desired_tip_z = box_top_z + 0.007
        dp_z = float(np.clip((desired_tip_z - float(tip_xyz[2])) * 0.85, -0.04, 0.04))
        p_cmd = np.array([p_base[0], p_base[1] + dp_y, p_base[2] + dp_z], dtype=np.float64)

        ctx.tool(
            "robot.movel",
            pose=[float(p_cmd[0]), float(p_cmd[1]), float(p_cmd[2]), q_cmd["w"], q_cmd["x"], q_cmd["y"], q_cmd["z"]],
            velocity=0.12,
            arm_id=0,
        )

    # Final measurement right above the hole entrance
    obs = ctx.tool("robot.get_observation")
    _save_cam_pair(obs, "after")
    ee_fin = obs["arms"][0]["ee_pose"]
    p_ee_fin = np.array(
        [float(ee_fin["position"]["x"]), float(ee_fin["position"]["y"]), float(ee_fin["position"]["z"])],
        dtype=np.float64,
    )
    pts_f, box_f = _extract_cam_clouds(obs, "left_front", hx, hy, box_top_z)
    pts_s, box_s = _extract_cam_clouds(obs, "left_side", hx, hy, box_top_z)
    if len(pts_f) + len(pts_s) >= 80:
        axis, peg_yaw, box_yaw, tip_xyz, box_cx, box_cy = _estimate_pose(pts_f, pts_s, box_f, box_s, hx, hy, half_w)
        yaw_deg = ((peg_yaw - box_yaw + 45.0) % 90.0) - 45.0
        tilt_deg = math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))

    # Anchor hole_entry_pose to converged p_cmd (preserves OSC gravity/nullspace pre-compensation!)
    q_cmd = _rotmat_to_quat_wxyz(r_cmd)
    hole_entry_pose: Se3Pose = {
        "position": {
            "x": float(p_cmd[0] + (box_cx - float(tip_xyz[0]))),
            "y": float(p_cmd[1] + (box_cy - float(tip_xyz[1]))),
            "z": float(p_cmd[2] - (float(tip_xyz[2]) - box_top_z)),
        },
        "rotation": q_cmd,
    }

    return {
        "hole_entry_pose": hole_entry_pose,
        "final_tilt_deg": float(tilt_deg),
        "final_yaw_deg": float(yaw_deg),
        "estimated_tip_pos": [float(v) for v in tip_xyz],
    }
