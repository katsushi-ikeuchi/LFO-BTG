"""Reusable LfO skill (`lfo-align-peg-camera`): zero-oracle orthogonal RGB-D
visual servoing for aligning a held prismatic peg to a (possibly shifted and
rotated) target holed box prior to force-guided insertion.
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
    route: str
    hole_entry_pose: Se3Pose
    final_tilt_deg: float
    final_yaw_deg: float
    estimated_box_yaw_deg: float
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
    blue_mask = (b_ch > 65) & ((b_ch - r_ch) > 35) & ((b_ch - g_ch) > 15)
    peg_pts = _backproject_mask(blue_mask, depth, intr, cpose)
    if len(peg_pts) > 0:
        keep = (
            (np.abs(peg_pts[:, 0] - hx) < 0.28)
            & (np.abs(peg_pts[:, 1] - hy) < 0.28)
            & (peg_pts[:, 2] > box_top_z + 0.005)
            & (peg_pts[:, 2] < box_top_z + 0.55)
        )
        peg_pts = peg_pts[keep]

    all_pts = _backproject_mask(depth < 2.5, depth, intr, cpose)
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


def _front_mask(vals: np.ndarray, pct: float, sign: int, tol: float = 0.0) -> np.ndarray:
    if sign >= 0:
        return vals >= float(np.percentile(vals, pct)) - tol
    return vals <= float(np.percentile(vals, 100.0 - pct)) + tol


def _fit_orthogonal_faces_xy(
    pts_f: np.ndarray,
    pts_s: np.ndarray,
    interior_half_span: float,
    inlier_tol: float = 0.0025,
    front_view_sign: int = 1,
    side_view_sign: int = 1,
) -> tuple[float | None, float | None, float | None]:
    """Fit flat front face (front_camera) and side face (side_camera) to recover
    (yaw_deg, center_x, center_y) via exact zero-oracle identity C = M_f + M_s - P_corner."""
    ay = cx_line = None
    bx = cy_line = None
    yaws = []
    mf = ms = None

    if len(pts_f) >= 80:
        ym = float(np.median(pts_f[:, 1]))
        seed = pts_f[(np.abs(pts_f[:, 1] - ym) < interior_half_span) & _front_mask(pts_f[:, 0], 25, front_view_sign)]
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
                y_lo, y_hi = np.percentile(inliers[:, 1], [1.0, 99.0])
                y_mid = 0.5 * float(y_lo + y_hi)
                mf = np.array([ay * y_mid + cx_line, y_mid], dtype=np.float64)

    if len(pts_s) >= 80:
        xm = float(np.median(pts_s[:, 0]))
        seed = pts_s[(np.abs(pts_s[:, 0] - xm) < interior_half_span) & _front_mask(pts_s[:, 1], 25, side_view_sign)]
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
                x_lo, x_hi = np.percentile(inliers[:, 0], [1.0, 99.0])
                x_mid = 0.5 * float(x_lo + x_hi)
                ms = np.array([x_mid, bx * x_mid + cy_line], dtype=np.float64)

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


def _fit_dominant_plane(
    u: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    inlier_thresh: float = 0.0015,
    n_iters: int = 40,
) -> tuple[float, float, float]:
    """Fit w = a*u + b*z + c.
    If all points fit 1 plane (90th-percentile residual < inlier_thresh), use all points.
    If 2 faces (V-shape) are visible, use deterministic RANSAC to select the larger,
    more front-facing plane and reject the oblique second face as outliers.
    """
    A = np.column_stack([u, z, np.ones(len(u), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, w, rcond=None)
    res = np.abs(w - A @ coef)
    if float(np.percentile(res, 90)) < inlier_thresh:
        return float(coef[0]), float(coef[1]), float(coef[2])

    rng = np.random.default_rng(42)
    n = len(u)
    best_score = -1.0
    best_mask = None
    for _ in range(n_iters):
        idx = rng.choice(n, size=3, replace=False)
        As = A[idx]
        if abs(float(np.linalg.det(As))) < 1e-9:
            continue
        cs = np.linalg.solve(As, w[idx])
        if abs(float(cs[0])) > 1.0 or abs(float(cs[1])) > 0.30:
            continue
        mask = np.abs(w - A @ cs) < inlier_thresh
        cnt = int(np.sum(mask))
        score = float(cnt) / (1.0 + 0.12 * abs(float(cs[0])))
        if score > best_score:
            best_score = score
            best_mask = mask
    if best_mask is not None and int(np.sum(best_mask)) >= 50:
        coef, _, _, _ = np.linalg.lstsq(A[best_mask], w[best_mask], rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def _estimate_pose(
    pts_f: np.ndarray,
    pts_s: np.ndarray,
    box_f: np.ndarray,
    box_s: np.ndarray,
    hx: float,
    hy: float,
    half_w: float,
    front_view_sign: int = 1,
    side_view_sign: int = 1,
) -> tuple[np.ndarray, float, float, np.ndarray, float, float]:
    """Estimate (axis_unit_vec, peg_yaw_deg, box_yaw_deg, bottom_tip_xyz, box_cx, box_cy)."""
    pts = np.vstack([pts_f, pts_s]) if (len(pts_f) > 0 and len(pts_s) > 0) else (pts_f if len(pts_f) > 0 else pts_s)
    z_min = float(np.percentile(pts[:, 2], 0.1))
    z_max = float(np.percentile(pts[:, 2], 99.5))
    span_z = z_max - z_min

    # Stage A: 6-slice orthogonal midpoint SVD axis over unoccluded lower 75 mm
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

    # Stage A coarse yaw (mod 90 deg in [-45, +45]) via 2D tight bounding-box fit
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

    # Stage B: Robust 1-plane vs 2-plane (RANSAC dominant front-facing face) least-squares fit
    if float(axis[2]) > math.cos(math.radians(8.0)):
        pf = pts_f[(pts_f[:, 2] >= lo_z) & (pts_f[:, 2] <= hi_z)] if len(pts_f) else np.zeros((0, 3))
        ps = pts_s[(pts_s[:, 2] >= lo_z) & (pts_s[:, 2] <= hi_z)] if len(pts_s) else np.zeros((0, 3))
        yaws_fine = []
        tx_fine = float(axis[0] / max(1e-6, float(axis[2])))
        ty_fine = float(axis[1] / max(1e-6, float(axis[2])))
        if len(pf) >= 100:
            a_f, b_f, _ = _fit_dominant_plane(pf[:, 1], pf[:, 2], pf[:, 0])
            yaws_fine.append(-math.degrees(math.atan(a_f)))
            tx_fine = b_f
        if len(ps) >= 100:
            a_s, b_s, _ = _fit_dominant_plane(ps[:, 0], ps[:, 2], ps[:, 1])
            yaws_fine.append(+math.degrees(math.atan(a_s)))
            ty_fine = b_s
        both_agree = (len(yaws_fine) == 2) and (abs(yaws_fine[0] - yaws_fine[1]) < 8.0) and (abs(float(np.mean(yaws_fine))) < 30.0)
        if yaws_fine and (abs(best_yaw) < 20.0 or both_agree):
            best_yaw = float(np.mean(yaws_fine))
            axis = np.array([tx_fine, ty_fine, 1.0], dtype=np.float64)
            axis = axis / float(np.linalg.norm(axis))

    # Bottom-tip XY and Gray Box (yaw, center XY) via exact size-free orthogonal plane fit
    # Use a taller slice (80 mm) projected along the estimated peg axis to z_min so distant
    # onboard cameras (e.g. head_cam at ~1.2 m) always have >= 80 points for exact 2-face fit.
    slice_hi = z_min + (0.080 if float(axis[2]) > math.cos(math.radians(8.0)) else 0.030)
    bf = pts_f[(pts_f[:, 2] >= z_min + 0.004) & (pts_f[:, 2] <= slice_hi)] if len(pts_f) else np.zeros((0, 3))
    bs = pts_s[(pts_s[:, 2] >= z_min + 0.004) & (pts_s[:, 2] <= slice_hi)] if len(pts_s) else np.zeros((0, 3))
    if float(axis[2]) > math.cos(math.radians(8.0)):
        if len(bf) > 0:
            bf = bf.copy()
            bf[:, :2] -= ((bf[:, 2] - z_min)[:, None] / max(1e-6, float(axis[2]))) * axis[:2]
        if len(bs) > 0:
            bs = bs.copy()
            bs[:, :2] -= ((bs[:, 2] - z_min)[:, None] / max(1e-6, float(axis[2]))) * axis[:2]
    _, tip_cx_fit, tip_cy_fit = _fit_orthogonal_faces_xy(
        bf, bs, interior_half_span=max(0.008, half_w * 0.62), inlier_tol=0.0025,
        front_view_sign=front_view_sign, side_view_sign=side_view_sign,
    )
    if tip_cx_fit is not None and tip_cy_fit is not None and abs(best_yaw) < 20.0 and float(axis[2]) > math.cos(math.radians(8.0)):
        tip_x, tip_y = tip_cx_fit, tip_cy_fit
    else:
        if len(bf) >= 20:
            bf = bf[_front_mask(bf[:, 0], 30, front_view_sign, tol=0.002)]
        if len(bs) >= 20:
            bs = bs[_front_mask(bs[:, 1], 30, side_view_sign, tol=0.002)]
        if len(bs) >= 15:
            tip_x = 0.5 * float(np.percentile(bs[:, 0], 2) + np.percentile(bs[:, 0], 98))
        elif len(bf) >= 15:
            tip_x = float(np.median(bf[:, 0])) - float(front_view_sign) * float(half_w)
        else:
            tip_x = float(np.median(pts[pts[:, 2] <= z_min + 0.025, 0]))
        if len(bf) >= 15:
            tip_y = 0.5 * float(np.percentile(bf[:, 1], 2) + np.percentile(bf[:, 1], 98))
        elif len(bs) >= 15:
            tip_y = float(np.median(bs[:, 1])) - float(side_view_sign) * float(half_w)
        else:
            tip_y = float(np.median(pts[pts[:, 2] <= z_min + 0.025, 1]))

    box_yaw_fit, box_cx_fit, box_cy_fit = _fit_orthogonal_faces_xy(
        box_f, box_s, interior_half_span=0.045, inlier_tol=0.0025,
        front_view_sign=front_view_sign, side_view_sign=side_view_sign,
    )
    valid_box_fit = (
        box_cx_fit is not None
        and box_cy_fit is not None
        and abs(box_cx_fit - hx) < 0.09
        and abs(box_cy_fit - hy) < 0.09
    )
    box_yaw = float(box_yaw_fit) if (valid_box_fit and box_yaw_fit is not None) else 0.0
    if valid_box_fit:
        box_cx, box_cy = box_cx_fit, box_cy_fit
    else:
        if len(box_s) >= 60:
            box_s_front = box_s[_front_mask(box_s[:, 1], 30, side_view_sign, tol=0.002)]
            box_cx = float(np.mean(box_s_front[:, 0])) if len(box_s_front) >= 30 else hx
        else:
            box_cx = hx
        if len(box_f) >= 60:
            box_f_front = box_f[_front_mask(box_f[:, 0], 30, front_view_sign, tol=0.002)]
            box_cy = float(np.mean(box_f_front[:, 1])) if len(box_f_front) >= 30 else hy
        else:
            box_cy = hy

    return axis, best_yaw, box_yaw, np.array([tip_x, tip_y, z_min], dtype=np.float64), box_cx, box_cy, valid_box_fit


def run(
    ctx: NodeContext,
    perceived_hole_top: list[float],
    peg_half_size: list[float] | None = None,
    front_camera: str = "left_front",
    side_camera: str = "left_side",
    max_iterations: int = 12,
    hover_clearance_m: float = 0.007,
    use_mobile_base_x: bool = True,
    snapshot_dir: str = "",
    arm_id: int = 0,
    move_to_initial_hover: bool = True,
    servo_gain_ori: float = 0.85,
    servo_gain_xy: float = 0.90,
    safe_base_xz_servo: bool = False,
    front_view_sign: int = 1,
    side_view_sign: int = 1,
    arm_only_fine_thresh_m: float = 0.0,
) -> Output:
    hx, hy, box_top_z = float(perceived_hole_top[0]), float(perceived_hole_top[1]), float(perceived_hole_top[2])
    half_w = float(peg_half_size[0]) if (peg_half_size and len(peg_half_size) >= 1) else 0.0225
    aid = int(arm_id)
    akw = {"arm_id": aid} if aid != 0 else {}

    ee_cur = ctx.tool("robot.get_ee_pose", arm_id=aid)["pose"]
    r_cmd = _quat_wxyz_to_rotmat(ee_cur["rotation"])
    if move_to_initial_hover:
        p_cmd = np.array([hx - 0.09, hy - 0.06, box_top_z + 0.175], dtype=np.float64)
        q_cmd = _rotmat_to_quat_wxyz(r_cmd)
        ctx.tool(
            "robot.movel",
            pose=[float(p_cmd[0]), float(p_cmd[1]), float(p_cmd[2]), q_cmd["w"], q_cmd["x"], q_cmd["y"], q_cmd["z"]],
            velocity=0.16,
            arm_id=aid,
        )
    else:
        p_cmd = np.array(
            [float(ee_cur["position"]["x"]), float(ee_cur["position"]["y"]), float(ee_cur["position"]["z"])],
            dtype=np.float64,
        )

    tilt_deg = 99.0
    yaw_deg = 99.0
    box_yaw = 0.0
    tip_xyz = np.array([hx, hy, box_top_z + 0.035], dtype=np.float64)
    box_cx, box_cy = hx, hy
    locked_box_xy: tuple[float, float] | None = None
    locked_box_yaw: float | None = None
    locked_top_y_hi: float | None = None
    refined_x_from_side = False
    base_locked = False
    p_arm_cmd: np.ndarray | None = None

    # For downward-looking onboard front cameras (e.g. head_cam), the unoccluded flat top face
    # of the box at iter 0 yields sub-millimeter (box_cx, box_cy, box_yaw) immune to side-wall occlusion.
    obs0 = ctx.tool("robot.get_observation")
    cam_f0 = next((c for c in obs0.get("cameras", []) if c["name"] == front_camera), None)
    if cam_f0 is not None:
        rgb0 = np.asarray(cam_f0["rgb"], dtype=np.int16)
        depth0 = np.asarray(cam_f0["depth"], dtype=np.float64)
        if depth0.ndim == 3:
            depth0 = depth0[..., 0]
        gray0 = np.mean(rgb0, axis=-1)
        sat0 = np.max(rgb0, axis=-1) - np.min(rgb0, axis=-1)
        top_all = _backproject_mask((gray0 > 110) & (sat0 < 35) & (depth0 < 2.5), depth0, np.asarray(cam_f0["intrinsics"], dtype=np.float64), cam_f0["pose"])
        if len(top_all) > 0:
            top_keep = (
                (np.abs(top_all[:, 0] - hx) < 0.14)
                & (np.abs(top_all[:, 1] - hy) < 0.14)
                & (top_all[:, 2] >= box_top_z - 0.0018)
                & (top_all[:, 2] <= box_top_z + 0.006)
            )
            top_pts = top_all[top_keep]
            if len(top_pts) >= 250:
                best_byaw = 0.0
                best_bscore = 1e9
                best_bxy = (hx, hy)
                xy0 = top_pts[:, :2]
                for deg in np.linspace(-45.0, 45.0, 1801):
                    rad = math.radians(float(deg))
                    c, s = math.cos(rad), math.sin(rad)
                    rx = c * xy0[:, 0] + s * xy0[:, 1]
                    ry = -s * xy0[:, 0] + c * xy0[:, 1]
                    x_lo, x_hi = np.percentile(rx, [0.5, 99.5])
                    y_lo, y_hi = np.percentile(ry, [0.5, 99.5])
                    sc = float((x_hi - x_lo) + (y_hi - y_lo))
                    if sc < best_bscore:
                        best_bscore = sc
                        best_byaw = float(deg)
                        xm_r = 0.5 * float(x_lo + x_hi)
                        ym_r = 0.5 * float(y_lo + y_hi)
                        best_bxy = (c * xm_r - s * ym_r, s * xm_r + c * ym_r)
                # Sanity check: square box top face perimeter ~0.30 m (0.24..0.38 m)
                if 0.24 < best_bscore < 0.38:
                    bx_lock, by_lock = best_bxy
                    # Refine box_cx with close-up side wrist camera if available (0.2 mm X accuracy)
                    _, box_s0 = _extract_cam_clouds(obs0, side_camera, hx, hy, box_top_z)
                    if len(box_s0) >= 200 and abs(best_byaw) < 2.0:
                        y_edge = float(np.percentile(box_s0[:, 1], 5.0 if int(side_view_sign) < 0 else 95.0))
                        bs0_front = box_s0[np.abs(box_s0[:, 1] - y_edge) <= 0.004]
                        if len(bs0_front) >= 80:
                            sx_lo, sx_hi = np.percentile(bs0_front[:, 0], [0.2, 99.8])
                            sx_mid = 0.5 * float(sx_lo + sx_hi)
                            if (sx_hi - sx_lo) >= 0.174 and abs(sx_mid - bx_lock) < 0.020:
                                bx_lock = sx_mid
                    locked_box_xy = (bx_lock, by_lock)
                    locked_box_yaw = best_byaw
                    locked_top_y_hi = float(np.percentile(top_pts[:, 1], 99.95 if int(side_view_sign) < 0 else 0.05))
                    print(f"[lfo-align-peg-camera] locked unoccluded box top ({front_camera}, {len(top_pts)} pts, box_s0={len(box_s0)}): cx={bx_lock:+.4f} cy={by_lock:+.4f} yaw={best_byaw:+.2f} deg")

    snap_path = Path(snapshot_dir) if snapshot_dir else None
    if snap_path is not None:
        snap_path.mkdir(parents=True, exist_ok=True)

    def _save_snaps(obs_in: dict[str, Any], prefix: str) -> None:
        if snap_path is None:
            return
        for cname in (front_camera, side_camera, "gripper_cam"):
            c = next((cm for cm in obs_in["cameras"] if cm.get("name") == cname), None)
            if c is not None:
                imageio.imwrite(snap_path / f"{prefix}_{cname}.png", np.asarray(c["rgb"], dtype=np.uint8))

    for _it in range(int(max_iterations)):
        obs = ctx.tool("robot.get_observation")
        if _it == 0:
            _save_snaps(obs, "before")
        pts_f, box_f = _extract_cam_clouds(obs, front_camera, hx, hy, box_top_z)
        pts_s, box_s = _extract_cam_clouds(obs, side_camera, hx, hy, box_top_z)
        if len(pts_f) + len(pts_s) < 80:
            break
        axis, peg_yaw, box_yaw, tip_xyz, box_cx, box_cy, valid_box_fit = _estimate_pose(
            pts_f, pts_s, box_f, box_s, hx, hy, half_w,
            front_view_sign=int(front_view_sign), side_view_sign=int(side_view_sign),
        )
        # Occlusion-robust box center tracking: prefer unoccluded top-face lock (head_cam)
        # refined in X once close-up side wrist camera sees the box front face cleanly.
        if locked_box_yaw is not None and locked_box_xy is not None:
            if not refined_x_from_side and len(box_s) >= 200 and abs(locked_box_yaw) < 5.0:
                y_edge = float(np.percentile(box_s[:, 1], 5.0 if int(side_view_sign) < 0 else 95.0))
                bs_front = box_s[np.abs(box_s[:, 1] - y_edge) <= 0.004]
                if len(bs_front) >= 200:
                    sx_lo, sx_hi = np.percentile(bs_front[:, 0], [0.2, 99.8])
                    sx_mid = 0.5 * float(sx_lo + sx_hi)
                    bx_new = sx_mid if ((sx_hi - sx_lo) >= 0.174 and abs(sx_mid - locked_box_xy[0]) < 0.020) else locked_box_xy[0]
                    by_new = locked_box_xy[1]
                    if locked_top_y_hi is not None:
                        sy_mid = 0.5 * (y_edge + locked_top_y_hi)
                        if abs(sy_mid - locked_box_xy[1]) < 0.015:
                            by_new = sy_mid
                    # Always refine box_yaw from the close-up flat front face (immune to edge occlusion)
                    A_b = np.column_stack([bs_front[:, 0], np.ones(len(bs_front))])
                    coef_b, _, _, _ = np.linalg.lstsq(A_b, bs_front[:, 1], rcond=None)
                    yaw_side = float(math.degrees(math.atan(float(coef_b[0]))))
                    if abs(yaw_side - locked_box_yaw) < 5.0:
                        locked_box_yaw = yaw_side
                    locked_box_xy = (bx_new, by_new)
                    refined_x_from_side = True
                    print(f"[lfo-align-peg-camera] refined box_xy/yaw from {side_camera} ({len(bs_front)} pts, span_x={sx_hi-sx_lo:.4f}): cx={bx_new:+.4f} cy={by_new:+.4f} yaw={locked_box_yaw:+.2f} deg")
            box_cx, box_cy = locked_box_xy
            box_yaw = locked_box_yaw
        elif valid_box_fit and abs(box_yaw) < 10.0:
            if locked_box_xy is None:
                locked_box_xy = (box_cx, box_cy)
            elif math.hypot(box_cx - locked_box_xy[0], box_cy - locked_box_xy[1]) <= 0.015:
                locked_box_xy = (0.7 * locked_box_xy[0] + 0.3 * box_cx, 0.7 * locked_box_xy[1] + 0.3 * box_cy)
                box_cx, box_cy = locked_box_xy
            else:
                box_cx, box_cy = locked_box_xy
        elif locked_box_xy is not None:
            box_cx, box_cy = locked_box_xy
        yaw_deg = ((peg_yaw - box_yaw + 45.0) % 90.0) - 45.0
        tilt_deg = math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))
        err_x = box_cx - float(tip_xyz[0])
        err_y = box_cy - float(tip_xyz[1])
        print(
            f"[lfo-align-peg-camera iter {_it}] tilt={tilt_deg:.3f} deg rel_yaw={yaw_deg:+.3f} deg "
            f"(peg={peg_yaw:+.2f}, box={box_yaw:+.2f}) err=({err_x*1000:+.2f}, {err_y*1000:+.2f}) mm "
            f"tip=({tip_xyz[0]:+.4f},{tip_xyz[1]:+.4f},{tip_xyz[2]:.4f}) nf={len(pts_f)} ns={len(pts_s)}"
        )
        if safe_base_xz_servo:
            if (
                tilt_deg < 0.25
                and abs(yaw_deg) < 0.25
                and abs(err_x) < 0.00025
                and abs(err_y) < 0.00025
                and abs(float(tip_xyz[2]) - (box_top_z + float(hover_clearance_m))) < 0.003
            ):
                break
            ee_now = obs["arms"][aid]["ee_pose"]
            if tilt_deg > 3.0 and not base_locked:
                r_cmd = _quat_wxyz_to_rotmat(ee_now["rotation"])
            ori_outlier = base_locked and (tilt_deg > 4.0 or abs(yaw_deg) > 8.0)
            if (not ori_outlier) and (tilt_deg >= 0.12 or abs(yaw_deg) >= 0.12) and (not base_locked or (len(pts_f) >= 150 and len(pts_s) >= 150)):
                if base_locked:
                    ori_gain = 0.45
                    yaw_gain = 0.35
                else:
                    ori_gain = 0.72 if tilt_deg > 1.5 else 0.35
                    yaw_gain = 0.72 if abs(yaw_deg) > 1.5 else 0.35
                z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                cross = np.cross(axis, z_hat)
                sin_a = float(np.linalg.norm(cross))
                cos_a = float(np.dot(axis, z_hat))
                tilt_ang = min(math.radians(7.0), math.atan2(sin_a, cos_a) * ori_gain)
                r_tilt = R.from_rotvec((cross / sin_a) * tilt_ang).as_matrix() if sin_a > 1e-6 else np.eye(3)
                r_yaw = R.from_euler("z", -float(np.clip(yaw_deg * yaw_gain, -8.0, 8.0)), degrees=True).as_matrix()
                r_cmd = r_yaw @ r_tilt @ r_cmd
            q_cmd = _rotmat_to_quat_wxyz(r_cmd)

            gain_xy = 0.65 if (abs(err_x) > 0.006 or abs(err_y) > 0.006) else 0.45
            step_x = float(np.clip(err_x * gain_xy, -0.025, 0.025))
            step_y = float(np.clip(err_y * gain_xy, -0.025, 0.025))
            if tilt_deg > 3.0:
                # Never lower Z while straightening tilt; lift up if peg tip gets within 25 mm of box top!
                min_safe_z = box_top_z + 0.025
                dz = float(np.clip((min_safe_z + 0.010 - float(tip_xyz[2])) * 0.85, 0.0, 0.030)) if float(tip_xyz[2]) < min_safe_z else 0.0
            else:
                target_tip_z = box_top_z + (0.015 if (abs(err_x) > 0.003 or abs(err_y) > 0.003) else float(hover_clearance_m))
                dz = float(np.clip((target_tip_z - float(tip_xyz[2])) * 0.65, -0.025, 0.025))

            if (
                not base_locked
                and float(arm_only_fine_thresh_m) > 0.0
                and tilt_deg <= 1.0
                and abs(err_x) <= float(arm_only_fine_thresh_m)
                and abs(err_y) <= float(arm_only_fine_thresh_m)
                and abs(float(tip_xyz[2]) - (box_top_z + float(hover_clearance_m))) <= 0.015
            ):
                base_locked = True
                bp_lock = ctx.tool("base.get_pose", arm_id=aid)
                print(
                    f"[lfo-align-peg-camera iter {_it}] WHEELED BASE LOCKED at base=({bp_lock.get('x',0):+.3f},{bp_lock.get('y',0):+.3f},{bp_lock.get('z',0):+.3f}) "
                    f"(err=({err_x*1000:+.1f}, {err_y*1000:+.1f}) mm, tilt={tilt_deg:.2f} deg) -> ARM-ONLY fine alignment"
                )

            if base_locked:
                # 100% ARM-ONLY fine XYZ + orientation servo (wheeled base & lifter stay completely stationary!)
                ee_post = ctx.tool("robot.get_ee_pose", arm_id=aid)["pose"]["position"]
                p_ee_now = np.array([float(ee_post["x"]), float(ee_post["y"]), float(ee_post["z"])], dtype=np.float64)
                if p_arm_cmd is None:
                    p_arm_cmd = p_ee_now.copy()
                arm_dx = float(np.clip(err_x * 0.65, -0.006, 0.006))
                arm_dy = float(np.clip(err_y * 0.65, -0.006, 0.006))
                z_err = (box_top_z + float(hover_clearance_m)) - float(tip_xyz[2])
                arm_dz = float(np.clip(z_err * 0.45, -0.003, 0.003)) if abs(z_err) > 0.0015 else 0.0
                # Anti-windup: keep command within +-10 mm of live EE pose so OSC never saturates
                p_arm_cmd = np.clip(p_arm_cmd, p_ee_now - 0.006, p_ee_now + 0.006)
                p_arm_cmd = p_arm_cmd + np.array([arm_dx, arm_dy, arm_dz], dtype=np.float64)
                p_arm_cmd = np.clip(p_arm_cmd, p_ee_now - 0.010, p_ee_now + 0.010)
                p_cmd = p_arm_cmd.copy()
                # Anti-windup on r_cmd: keep orientation target within +-2.5 deg of live EE orientation
                r_ee_now = _quat_wxyz_to_rotmat(ee_now["rotation"])
                r_diff = R.from_matrix(r_cmd @ r_ee_now.T).as_rotvec()
                r_ang = float(np.linalg.norm(r_diff))
                if r_ang > math.radians(2.5):
                    r_cmd = R.from_rotvec(r_diff * (math.radians(2.5) / r_ang)).as_matrix() @ r_ee_now
                    q_cmd = _rotmat_to_quat_wxyz(r_cmd)
            else:
                if abs(step_x) > 0.00008 or abs(step_y) > 0.00008 or abs(dz) > 0.0003:
                    ctx.tool("base.move_delta", dx=step_x, dy=step_y, dz=dz, dtheta_deg=0.0, **akw)
                ee_post = ctx.tool("robot.get_ee_pose", arm_id=aid)["pose"]["position"]
                p_cmd = np.array([float(ee_post["x"]), float(ee_post["y"]), float(ee_post["z"])], dtype=np.float64)
                p_arm_cmd = None
            pose_list = [float(p_cmd[0]), float(p_cmd[1]), float(p_cmd[2]), q_cmd["w"], q_cmd["x"], q_cmd["y"], q_cmd["z"]]
            reg = getattr(ctx, "_tool_registry", None)
            if (not base_locked) and (tilt_deg > 2.5 or abs(yaw_deg) > 2.5) and reg is not None and "robot.movel_smooth_ori" in reg:
                ctx.tool("robot.movel_smooth_ori", pose=pose_list, velocity=0.10, arm_id=aid, n_steps=30, settle_steps=15)
            elif base_locked:
                for _ in range(14):
                    ctx.tool("robot.servol", pose=pose_list, arm_id=aid, origin_link_name="world")
            else:
                ctx.tool("robot.movel", pose=pose_list, velocity=0.12, arm_id=aid)
            continue

        if tilt_deg < 0.12 and abs(yaw_deg) < 0.12 and abs(err_x) < 0.00025 and abs(err_y) < 0.00025:
            break

        if tilt_deg >= 0.12 or abs(yaw_deg) >= 0.12:
            z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            cross = np.cross(axis, z_hat)
            sin_a = float(np.linalg.norm(cross))
            cos_a = float(np.dot(axis, z_hat))
            tilt_ang = math.atan2(sin_a, cos_a) * float(servo_gain_ori)
            r_tilt = R.from_rotvec((cross / sin_a) * tilt_ang).as_matrix() if sin_a > 1e-6 else np.eye(3)
            r_yaw = R.from_euler("z", -yaw_deg * float(servo_gain_ori), degrees=True).as_matrix()
            r_cmd = r_yaw @ r_tilt @ r_cmd
        q_cmd = _rotmat_to_quat_wxyz(r_cmd)

        ee_now = obs["arms"][aid]["ee_pose"]
        p_ee = np.array(
            [float(ee_now["position"]["x"]), float(ee_now["position"]["y"]), float(ee_now["position"]["z"])],
            dtype=np.float64,
        )
        dp_x = 0.0
        if abs(err_x) > 0.0003:
            if use_mobile_base_x:
                dx_base = float(np.clip(err_x * float(servo_gain_xy), -0.04, 0.04))
                ctx.tool("base.move_delta", dx=dx_base, dy=0.0, dz=0.0, dtheta_deg=0.0, **akw)
                p_cmd[0] += dx_base
                p_ee[0] += dx_base
            else:
                dp_x = float(np.clip(err_x * float(servo_gain_xy), -0.05, 0.05))

        p_base = np.clip(p_cmd, p_ee - 0.010, p_ee + 0.010)
        dp_y = float(np.clip(err_y * float(servo_gain_xy), -0.05, 0.05))
        desired_tip_z = box_top_z + float(hover_clearance_m)
        dp_z = float(np.clip((desired_tip_z - float(tip_xyz[2])) * 0.85, -0.04, 0.04))
        p_cmd = np.array([p_base[0] + dp_x, p_base[1] + dp_y, p_base[2] + dp_z], dtype=np.float64)

        ctx.tool(
            "robot.movel",
            pose=[float(p_cmd[0]), float(p_cmd[1]), float(p_cmd[2]), q_cmd["w"], q_cmd["x"], q_cmd["y"], q_cmd["z"]],
            velocity=0.12,
            arm_id=aid,
        )

    obs = ctx.tool("robot.get_observation")
    _save_snaps(obs, "after")
    pts_f, box_f = _extract_cam_clouds(obs, front_camera, hx, hy, box_top_z)
    pts_s, box_s = _extract_cam_clouds(obs, side_camera, hx, hy, box_top_z)
    if len(pts_f) + len(pts_s) >= 80:
        axis, peg_yaw, box_yaw, tip_xyz, box_cx, box_cy, valid_box_fit = _estimate_pose(
            pts_f, pts_s, box_f, box_s, hx, hy, half_w,
            front_view_sign=int(front_view_sign), side_view_sign=int(side_view_sign),
        )
        # Occlusion-robust box center tracking: prefer unoccluded top-face lock (head_cam)
        # refined in X once close-up side wrist camera sees the box front face cleanly.
        if locked_box_yaw is not None and locked_box_xy is not None:
            if not refined_x_from_side and len(box_s) >= 200 and abs(locked_box_yaw) < 5.0:
                y_edge = float(np.percentile(box_s[:, 1], 5.0 if int(side_view_sign) < 0 else 95.0))
                bs_front = box_s[np.abs(box_s[:, 1] - y_edge) <= 0.004]
                if len(bs_front) >= 200:
                    sx_lo, sx_hi = np.percentile(bs_front[:, 0], [0.2, 99.8])
                    sx_mid = 0.5 * float(sx_lo + sx_hi)
                    bx_new = sx_mid if ((sx_hi - sx_lo) >= 0.174 and abs(sx_mid - locked_box_xy[0]) < 0.020) else locked_box_xy[0]
                    by_new = locked_box_xy[1]
                    if locked_top_y_hi is not None:
                        sy_mid = 0.5 * (y_edge + locked_top_y_hi)
                        if abs(sy_mid - locked_box_xy[1]) < 0.015:
                            by_new = sy_mid
                    # Always refine box_yaw from the close-up flat front face (immune to edge occlusion)
                    A_b = np.column_stack([bs_front[:, 0], np.ones(len(bs_front))])
                    coef_b, _, _, _ = np.linalg.lstsq(A_b, bs_front[:, 1], rcond=None)
                    yaw_side = float(math.degrees(math.atan(float(coef_b[0]))))
                    if abs(yaw_side - locked_box_yaw) < 5.0:
                        locked_box_yaw = yaw_side
                    locked_box_xy = (bx_new, by_new)
                    refined_x_from_side = True
                    print(f"[lfo-align-peg-camera] refined box_xy/yaw from {side_camera} ({len(bs_front)} pts, span_x={sx_hi-sx_lo:.4f}): cx={bx_new:+.4f} cy={by_new:+.4f} yaw={locked_box_yaw:+.2f} deg")
            box_cx, box_cy = locked_box_xy
            box_yaw = locked_box_yaw
        elif valid_box_fit and abs(box_yaw) < 10.0:
            if locked_box_xy is None:
                locked_box_xy = (box_cx, box_cy)
            elif math.hypot(box_cx - locked_box_xy[0], box_cy - locked_box_xy[1]) <= 0.015:
                locked_box_xy = (0.7 * locked_box_xy[0] + 0.3 * box_cx, 0.7 * locked_box_xy[1] + 0.3 * box_cy)
                box_cx, box_cy = locked_box_xy
            else:
                box_cx, box_cy = locked_box_xy
        elif locked_box_xy is not None:
            box_cx, box_cy = locked_box_xy
        yaw_deg = ((peg_yaw - box_yaw + 45.0) % 90.0) - 45.0
        tilt_deg = math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))

    q_cmd = _rotmat_to_quat_wxyz(r_cmd)
    if safe_base_xz_servo:
        if base_locked and p_arm_cmd is not None:
            hole_entry_pose: Se3Pose = {
                "position": {"x": float(p_arm_cmd[0]), "y": float(p_arm_cmd[1]), "z": float(p_arm_cmd[2])},
                "rotation": q_cmd,
            }
        else:
            ee_fin = ctx.tool("robot.get_ee_pose", arm_id=aid)["pose"]["position"]
            hole_entry_pose = {
                "position": {"x": float(ee_fin["x"]), "y": float(ee_fin["y"]), "z": float(ee_fin["z"])},
                "rotation": q_cmd,
            }
    else:
        hole_entry_pose = {
            "position": {
                "x": float(p_cmd[0] + (box_cx - float(tip_xyz[0]))),
                "y": float(p_cmd[1] + (box_cy - float(tip_xyz[1]))),
                "z": float(p_cmd[2] - (float(tip_xyz[2]) - box_top_z)),
            },
            "rotation": q_cmd,
        }

    return {
        "route": "aligned",
        "hole_entry_pose": hole_entry_pose,
        "final_tilt_deg": float(tilt_deg),
        "final_yaw_deg": float(yaw_deg),
        "estimated_box_yaw_deg": float(box_yaw),
        "estimated_tip_pos": [float(v) for v in tip_xyz],
    }
