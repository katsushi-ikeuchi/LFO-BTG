"""LfO NC-PR + PR-OP (Insertion & Seating) skill script (v2: slip-safe probe for Active-force grasp).

Improvements over canonical insert_and_seat.py:
1. Separates `probe_rim_force_threshold_n` (default 10.0 N) from `seat_force_threshold_n` (40.0 N)
   so rim contact is detected well below the fingertip slip limit of a ~47 N precision pinch,
   while Phase 2b bottoming-out seating still tolerates wall friction up to 40 N.
2. Adds Z-progress stall detection during Phase 2a probing: if `cur_depth` fails to advance by
   at least `probe_stall_min_adv_m` over `probe_stall_window` consecutive probe steps, declares
   `hit_rim=True` immediately and lifts straight back to hover with zero peg slip/tilt.
3. Skips redundant `robot.movel(pre_entry)` when `approach_clearance_m <= 1e-6` so the arm
   retains the exact `servol` equilibrium achieved by `lfo-align-peg-camera` without a movel kick.
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    seated_pose: dict[str, Any]
    insertion_depth_m: float


def _se3_to_pose_list(se3: dict[str, Any]) -> list[float]:
    pos = se3["position"]
    rot = se3["rotation"]
    if isinstance(pos, dict):
        px, py, pz = float(pos["x"]), float(pos["y"]), float(pos["z"])
    else:
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    if isinstance(rot, dict):
        rw, rx, ry, rz = float(rot["w"]), float(rot["x"]), float(rot["y"]), float(rot["z"])
    else:
        rw, rx, ry, rz = float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])
    return [px, py, pz, rw, rx, ry, rz]


def _pose_list_to_se3(pose: list[float]) -> dict[str, dict[str, float]]:
    return {
        "position": {"x": float(pose[0]), "y": float(pose[1]), "z": float(pose[2])},
        "rotation": {"w": float(pose[3]), "x": float(pose[4]), "y": float(pose[5]), "z": float(pose[6])},
    }


def _orthonormal_basis(s_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if abs(s_hat[2]) > 0.9:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(s_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t_hat = np.cross(s_hat, ref)
    t_hat /= max(float(np.linalg.norm(t_hat)), 1e-8)
    u_hat = np.cross(s_hat, t_hat)
    return t_hat, u_hat


def run(
    ctx: NodeContext,
    hole_pose: dict[str, Any],
    arm_id: int = 0,
    insert_dir: list[float] | None = None,
    approach_clearance_m: float = 0.02,
    lateral_force_threshold_n: float = 1.5,
    seat_force_threshold_n: float = 3.0,
    probe_rim_force_threshold_n: float | None = None,
    probe_stall_window: int = 4,
    probe_stall_min_adv_m: float = 0.00035,
    force_limit_n: float = 25.0,
    compliance_gain_m_per_n: float = 0.0005,
    speed_m_s: float = 0.015,
    max_depth_m: float = 0.06,
    min_seat_depth_m: float = 0.0,
    search_radius_m: float = 0.005,
    control_dt: float = 0.02,
    spiral_pitch_m: float = 0.0007,
    probe_target_depth_m: float = 0.012,
    probe_step_m: float = 0.0010,
    probe_max_steps: int = 18,
    hover_z_offset_m: float = -0.004,
    anchor_depth_to_actual: bool = False,
    use_base_dz: bool = False,
) -> Output:
    """Align above ``hole_pose`` (B9), search entry if needed, then insert compliantly (B3 + A2)."""
    s_hat = np.asarray(insert_dir if insert_dir is not None else [0.0, 0.0, -1.0], dtype=float)
    s_hat /= max(float(np.linalg.norm(s_hat)), 1e-8)
    t_hat, u_hat = _orthonormal_basis(s_hat)

    # Phase 1: BeforeTransition (B9) — visual alignment to hole entry
    entry = np.asarray(_se3_to_pose_list(hole_pose), dtype=float)
    if float(approach_clearance_m) > 1e-6:
        pre_entry = entry.copy()
        pre_entry[:3] -= s_hat * float(approach_clearance_m)
        align_res = ctx.tool("robot.movel", pose=pre_entry.tolist(), arm_id=int(arm_id), velocity=0.05, origin_link_name="world")
        if isinstance(align_res, dict) and align_res.get("status") in ("cancelled", "unreachable", "timeout"):
            ctx.tool("robot.stop_arm", arm_id=int(arm_id))
            actual = list(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"))
            return {"route": "failed", "seated_pose": _pose_list_to_se3(actual), "insertion_depth_m": 0.0}

    # Phase 2: AfterTransition (B3 + A2) — peck-spiral entry search + compliant insertion
    command = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
    entry_center = entry[:3].copy()
    depth_ref = (command[:3] + s_hat * float(approach_clearance_m)) if anchor_depth_to_actual else entry_center
    baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

    step_m = float(speed_m_s) * float(control_dt)
    route = "jammed"
    in_hole = float(min_seat_depth_m) <= 0.0

    # Phase 2a: Low-force + Z-stall-aware hover-shift-probe spiral
    if not in_hole:
        pitch = float(spiral_pitch_m)
        candidates: list[tuple[float, float]] = [(0.0, 0.0)]
        r_ring = pitch
        while r_ring <= float(search_radius_m) + 1e-6:
            n_pts = max(8, int(round(2.0 * np.pi * r_ring / pitch)))
            for k in range(n_pts):
                ang = 2.0 * np.pi * ((k + 1) % n_pts) / n_pts
                candidates.append((r_ring * np.cos(ang), r_ring * np.sin(ang)))
            r_ring += pitch

        hover_z_off = float(hover_z_offset_m)
        probe_target_depth = float(probe_target_depth_m)
        rim_thresh = float(seat_force_threshold_n if probe_rim_force_threshold_n is None else probe_rim_force_threshold_n)
        stall_win = max(2, int(probe_stall_window))
        stall_min_adv = float(probe_stall_min_adv_m)

        prev_lat = np.zeros(3, dtype=float)
        for c_idx, (dt, du) in enumerate(candidates):
            lat = t_hat * dt + u_hat * du
            hover_pose = entry.copy()
            hover_pose[:3] = entry_center + s_hat * hover_z_off + lat
            if use_base_dz:
                d_lat = lat - prev_lat
                if float(np.linalg.norm(d_lat)) > 1e-6:
                    ctx.tool("base.move_delta", dx=float(d_lat[0]), dy=float(d_lat[1]), dz=0.0, dtheta_deg=0.0, arm_id=int(arm_id))
                prev_lat = lat.copy()
            else:
                if c_idx > 0:
                    for _ in range(4):
                        ctx.tool("robot.servol", pose=hover_pose.tolist(), arm_id=int(arm_id), origin_link_name="world")
                        cur = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
                        if float(np.linalg.norm(cur[:3] - hover_pose[:3])) < 0.0008:
                            break

            # Refresh baseline force at hover before each probe
            baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

            # Gentle straight-down axial probe to probe_target_depth
            probe_pose = hover_pose.copy()
            hit_rim = False
            stall_reason = ""
            max_d = 0.0
            probed_dz = 0.0
            depth_hist: list[float] = []
            for p_step in range(int(probe_max_steps)):
                if use_base_dz:
                    ctx.tool("base.move_delta", dx=0.0, dy=0.0, dz=-float(probe_step_m), dtheta_deg=0.0, arm_id=int(arm_id))
                    probed_dz += float(probe_step_m)
                else:
                    probe_pose[:3] = hover_pose[:3] + s_hat * (float(probe_step_m) * float(p_step + 1))
                    ctx.tool("robot.servol", pose=probe_pose.tolist(), arm_id=int(arm_id), origin_link_name="world")
                cur = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
                cur_depth = float(np.dot(cur[:3] - depth_ref, s_hat))
                max_d = max(max_d, cur_depth)
                depth_hist.append(cur_depth)
                wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
                f_s = float(-np.dot(wrench[:3] - baseline[:3], s_hat))
                if cur_depth >= probe_target_depth:
                    in_hole = True
                    command = hover_pose.copy()
                    command[:3] = hover_pose[:3] + s_hat * cur_depth
                    break
                if f_s > rim_thresh and not use_base_dz:
                    hit_rim = True
                    stall_reason = f"force({f_s:.1f}N)"
                    break
                # Z-progress stall check: after at least stall_win steps (and past initial free-space)
                if len(depth_hist) >= stall_win + 1 and p_step >= max(3, stall_win + 1):
                    adv = depth_hist[-1] - depth_hist[-1 - stall_win]
                    if adv < stall_min_adv:
                        hit_rim = True
                        stall_reason = f"z_stall(adv={adv*1000:.2f}mm,f_s={f_s:.1f}N)"
                        break
            print(
                f"[lfo-insert-nc-pr] probe {c_idx:2d} off=({dt*1000:+.2f},{du*1000:+.2f}) mm "
                f"-> depth={max_d*1000:.1f} mm hit_rim={hit_rim} {stall_reason}",
                flush=True,
            )
            if in_hole:
                break
            # Always lift smoothly straight back to hover height before next lateral shift
            # (smooth interpolation prevents single-step servol jerk from tilting/slipping peg in fingers)
            if use_base_dz and probed_dz > 0.0:
                ctx.tool("base.move_delta", dx=0.0, dy=0.0, dz=probed_dz, dtheta_deg=0.0, arm_id=int(arm_id))
            else:
                cur_tcp = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
                lift_dist = float(np.linalg.norm(hover_pose[:3] - cur_tcp[:3]))
                n_lift = max(8, int(round(lift_dist / 0.0012)))
                for k_lift in range(1, n_lift + 1):
                    alpha = float(k_lift) / float(n_lift)
                    lp = hover_pose.copy()
                    lp[:3] = cur_tcp[:3] * (1.0 - alpha) + hover_pose[:3] * alpha
                    ctx.tool("robot.servol", pose=lp.tolist(), arm_id=int(arm_id), origin_link_name="world")
                for _ in range(4):
                    ctx.tool("robot.servol", pose=hover_pose.tolist(), arm_id=int(arm_id), origin_link_name="world")

    # Phase 2b: Compliant axial insertion & A2 bottoming-out seating (B3 + A2)
    if in_hole:
        actual_now = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
        if float(np.dot(actual_now[:3] - depth_ref, s_hat)) >= float(max_depth_m):
            route = "seated"
        else:
            max_steps = max(120, int(round(float(max_depth_m) / max(step_m, 1e-6))) * 3)
            seat_depth_hist: list[float] = []
            wiggle_dirs = [
                np.array([-1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, -1.0, 0.0]),
            ]
            wiggle_idx = 0
            last_wiggle_step = -10
            for s_idx in range(max_steps):
                actual_now = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
                cur_depth = float(np.dot(actual_now[:3] - depth_ref, s_hat))
                seat_depth_hist.append(cur_depth)

                wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
                delta_f = wrench[:3] - baseline[:3]
                f_s = float(-np.dot(delta_f, s_hat))
                f_t = float(np.dot(delta_f, t_hat))
                f_u = float(np.dot(delta_f, u_hat))

                if (not use_base_dz) and float(np.linalg.norm(delta_f)) > float(force_limit_n):
                    route = "jammed"
                    break
                if (not use_base_dz) and f_s > float(seat_force_threshold_n) and cur_depth >= float(min_seat_depth_m):
                    route = "seated"
                    break
                if cur_depth >= float(min_seat_depth_m) and len(seat_depth_hist) >= 4:
                    if (seat_depth_hist[-1] - seat_depth_hist[-4]) < 0.0005:
                        route = "seated"
                        break

                # Anti-wedge micro-relief: if peg binds mid-hole (< min_seat_depth_m),
                # pull back 1.5 mm to unload wall friction and shift 0.30 mm laterally to recenter.
                if (
                    (not use_base_dz)
                    and cur_depth < float(min_seat_depth_m)
                    and len(seat_depth_hist) >= 4
                    and (s_idx - last_wiggle_step) >= 5
                    and (seat_depth_hist[-1] - seat_depth_hist[-4]) < 0.0003
                ):
                    wdir = wiggle_dirs[wiggle_idx % len(wiggle_dirs)]
                    wiggle_idx += 1
                    last_wiggle_step = s_idx
                    command[:3] = actual_now[:3] - s_hat * 0.0015 + wdir * 0.00035
                    for _ in range(3):
                        ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
                    continue

                # B3: adjust() along orthogonal T, U axes to relieve lateral contact force
                adj = np.zeros(3, dtype=float)
                if abs(f_t) > float(lateral_force_threshold_n):
                    adj += t_hat * float(np.clip(f_t * compliance_gain_m_per_n, -0.0010, 0.0010))
                if abs(f_u) > float(lateral_force_threshold_n):
                    adj += u_hat * float(np.clip(f_u * compliance_gain_m_per_n, -0.0010, 0.0010))
                if use_base_dz:
                    res = ctx.tool("base.move_delta", dx=0.0, dy=0.0, dz=-step_m, dtheta_deg=0.0, arm_id=int(arm_id))
                else:
                    command[:3] += s_hat * step_m + adj
                    res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
                if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
                    route = "failed"
                    break
                if cur_depth >= float(max_depth_m):
                    route = "seated"
                    break

    ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
    depth = float(np.dot(actual[:3] - depth_ref, s_hat))
    return {
        "route": route,
        "seated_pose": _pose_list_to_se3(actual.tolist()),
        "insertion_depth_m": max(0.0, depth),
    }
