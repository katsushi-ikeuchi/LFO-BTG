"""End-to-end LfO Sponge Wiping Demo on robosuite Wipe (Franka Panda + Desk + Sponge).

Executes four unmodified canonical LfO skill scripts from ``lfo_skills/skills/``:
  1. ``lfo-bring-nc-nc``  (NC-NC)   : Move sponge above the start of the dirt line
  2. ``lfo-place-nc-pc``  (NC-PC-a) : Lower sponge until contact force f_s > 2.5 N (A2)
  3. ``lfo-wipe-pc1-pc1`` (PC1-PC1) : Wipe along the dirt line regulating normal force f_u (B2)
  4. ``lfo-pick-pc-nc``   (PC-NC-a) : Lift sponge straight up off the desk into free space (A3)

Saves an MP4 video and before/after PNG snapshots under ``examples/lfo_verify/wipe_demo/``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import robosuite as suite
from gap.runtime.context import NodeContext
from gap_core.tools import ToolRegistry
from robosuite.controllers import load_controller_config
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import quat2mat


def _load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> list[float]:
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def main() -> None:
    np.random.seed(42)

    out_dir = Path(__file__).resolve().parent / "wipe_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    skills_root = Path(__file__).resolve().parents[2] / "lfo_skills" / "skills"
    bring_mod = _load_script(skills_root / "lfo-bring-nc-nc/scripts/bring_to_pose.py")
    place_mod = _load_script(skills_root / "lfo-place-nc-pc/scripts/place_until_contact.py")
    wipe_mod = _load_script(skills_root / "lfo-wipe-pc1-pc1/scripts/wipe_surface.py")
    pick_mod = _load_script(skills_root / "lfo-pick-pc-nc/scripts/pick_detach.py")

    # Desk: 50 cm x 80 cm x 5 cm at z = 0.90 m; Sponge: 12 cm x 5 cm x 3 cm (WipingGripper)
    ctrl = load_controller_config(default_controller="OSC_POSE")
    env = suite.make(
        env_name="Wipe",
        robots="Panda",
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="agentview",
        camera_heights=480,
        camera_widths=640,
        control_freq=20,
        horizon=1000,
    )

    frames: list[np.ndarray] = []
    normal_force_log: list[float] = []

    try:
        obs = env.reset()
        robot = env.robots[0]
        sim = env.sim

        def capture_frame(current_obs: dict[str, Any]) -> None:
            rgb = current_obs["agentview_image"][::-1]  # flip MuJoCo OpenGL vertical axis
            frames.append(rgb.copy())

        capture_frame(obs)
        imageio.imwrite(out_dir / "before.png", frames[0])

        # Compute gripper subtree mass once for exact gravity compensation
        m_grip = sum(
            float(sim.model.body_mass[b])
            for b in range(sim.model.nbody)
            if (sim.model.body_id2name(b) or "").startswith("gripper0_")
        )
        g_world = np.asarray(sim.model.opt.gravity, dtype=np.float64).reshape(3)
        sensor_id = sim.model.sensor_name2id("gripper0_force_ee")
        site_id = int(sim.model.sensor_objid[sensor_id])

        def get_tcp_pose(arm_id: int = 0, origin_link_name: str = "world") -> list[float]:
            del arm_id, origin_link_name
            pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            quat_wxyz = _quat_xyzw_to_wxyz(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
            return [float(pos[0]), float(pos[1]), float(pos[2]), *quat_wxyz]

        def get_tcp_force(arm_id: int = 0, origin_link_name: str = "world") -> list[float]:
            del arm_id, origin_link_name
            f_local = np.asarray(robot.ee_force, dtype=np.float64).reshape(3)
            t_local = np.asarray(robot.ee_torque, dtype=np.float64).reshape(3)
            r_site = np.asarray(sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
            f_world = r_site @ (-f_local) - m_grip * g_world
            t_world = r_site @ (-t_local)
            normal_force_log.append(float(f_world[2]))
            return [float(v) for v in np.concatenate([f_world, t_world])]

        def servol(pose: list[float], arm_id: int = 0, origin_link_name: str = "world") -> dict[str, str]:
            nonlocal obs
            del arm_id, origin_link_name
            tpos = np.asarray(pose[:3], dtype=np.float64)
            tquat_xyzw = np.array([pose[4], pose[5], pose[6], pose[3]], dtype=np.float64)
            cpos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            cquat_xyzw = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
            dpos = tpos - cpos
            dori = orientation_error(quat2mat(tquat_xyzw), quat2mat(cquat_xyzw))
            action = np.empty(6, dtype=np.float64)
            action[:3] = np.clip(dpos / 0.05, -1.0, 1.0)
            action[3:6] = np.clip(dori / 0.5, -1.0, 1.0)
            obs, _, _, _ = env.step(action)
            capture_frame(obs)
            return {"status": "ok"}

        def movel(
            pose: list[float],
            arm_id: int = 0,
            velocity: float = 0.08,
            origin_link_name: str = "world",
        ) -> dict[str, str]:
            del velocity
            for _ in range(80):
                servol(pose, arm_id=arm_id, origin_link_name=origin_link_name)
                cpos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                if float(np.linalg.norm(np.asarray(pose[:3]) - cpos)) < 0.005:
                    break
            return {"status": "completed"}

        def stop_arm(arm_id: int = 0) -> dict[str, str]:
            nonlocal obs
            del arm_id
            obs, _, _, _ = env.step(np.zeros(6, dtype=np.float64))
            capture_frame(obs)
            return {"status": "stopped"}

        reg = ToolRegistry()
        reg.register_callable("robot.get_tcp_pose", get_tcp_pose, summary="Get sponge TCP pose in world frame.")
        reg.register_callable("robot.get_tcp_force", get_tcp_force, summary="Get gravity-compensated 6-axis wrist wrench.")
        reg.register_callable("robot.servol", servol, summary="One-step OSC_POSE Cartesian servo.")
        reg.register_callable("robot.movel", movel, summary="Linear Cartesian move to target TCP pose.")
        reg.register_callable("robot.stop_arm", stop_arm, summary="Hold current pose for one step.")
        ctx = NodeContext(reg)

        # Extract ordered waypoints along the dirt curve (markers are generated sequentially)
        m_pos = np.array([sim.data.get_body_xpos(m.root_body) for m in env.model.mujoco_arena.markers])
        waypoint_indices = [0, len(m_pos) // 3, (2 * len(m_pos)) // 3, len(m_pos) - 1]
        waypoints = [m_pos[i] for i in waypoint_indices]
        p_start = waypoints[0]

        init_pose = get_tcp_pose()
        init_rot = {"w": init_pose[3], "x": init_pose[4], "y": init_pose[5], "z": init_pose[6]}

        print(f"[SCENE] Desk: 50x80x5 cm @ z=0.90m | Sponge: 12x5x3 cm | Markers: {len(env.model.mujoco_arena.markers)}")
        print(f"[SCENE] Dirt waypoints: {[w.round(3).tolist() for w in waypoints]}")
        print(f"[FORCE] Free-space wrench: {np.round(get_tcp_force(), 3)}")

        # 1. lfo-bring-nc-nc: move sponge 8 cm above start of dirt line
        pre_place_pose = {
            "position": {"x": float(p_start[0]), "y": float(p_start[1]), "z": float(p_start[2] + 0.08)},
            "rotation": init_rot,
        }
        res_bring = bring_mod.run(ctx, target_pose=pre_place_pose, arm_id=0, velocity=0.10)
        print("[1/4 lfo-bring-nc-nc]", res_bring["route"], "pos=", {k: round(v, 4) for k, v in res_bring["ee_pose_after"]["position"].items()})

        # 2. lfo-place-nc-pc (A2): lower sponge until opposing contact force f_s > 2.5 N
        res_place = place_mod.run(
            ctx,
            ee_pose_before=res_bring["ee_pose_after"],
            arm_id=0,
            attach_dir=[0.0, 0.0, -1.0],
            force_threshold_n=2.5,
            force_limit_n=50.0,
            speed_m_s=0.05,
            max_distance_m=0.12,
            control_dt=0.05,
        )
        print(
            "[2/4 lfo-place-nc-pc]",
            res_place["route"],
            f"contact_z={res_place['contact_pose']['position']['z']:.4f}m",
            f"peak_force={res_place['peak_force_n']:.2f}N",
        )

        # 3. lfo-wipe-pc1-pc1 (B2): multi-segment wipe along the dirt curve maintaining normal force ~ 12 N
        last_pose = res_place["contact_pose"]
        for seg_idx in range(len(waypoints) - 1):
            cur_xy = np.array([last_pose["position"]["x"], last_pose["position"]["y"], 0.0])
            nxt_xy = np.array([float(waypoints[seg_idx + 1][0]), float(waypoints[seg_idx + 1][1]), 0.0])
            seg_vec = nxt_xy - cur_xy
            seg_dist = float(np.linalg.norm(seg_vec))
            if seg_dist < 1e-3:
                continue
            seg_dir = (seg_vec / seg_dist).tolist()
            res_wipe = wipe_mod.run(
                ctx,
                contact_pose=last_pose,
                arm_id=0,
                wipe_dir=seg_dir,
                surface_normal=[0.0, 0.0, 1.0],
                wipe_distance_m=seg_dist,
                target_force_n=25.0,
                delta_zero_n=0.5,
                delta_col_n=60.0,
                normal_gain_m_per_n=0.0005,
                speed_m_s=0.05,
                control_dt=0.05,
            )
            last_pose = res_wipe["ee_pose_after"]
            print(
                f"[3/4 lfo-wipe-pc1-pc1 seg {seg_idx + 1}/{len(waypoints) - 1}]",
                res_wipe["route"],
                f"dist={seg_dist:.3f}m",
                f"mean_normal_force={res_wipe['mean_normal_force_n']:.2f}N",
                f"wiped_so_far={len(env.wiped_markers)}/{len(env.model.mujoco_arena.markers)}",
            )

        # 4. lfo-pick-pc-nc (A3): detach vertically +0.12 m off the desk
        res_pick = pick_mod.run(
            ctx,
            ee_pose_at_grasp=last_pose,
            arm_id=0,
            detach_dir=[0.0, 0.0, 1.0],
            lift_distance_m=0.12,
            velocity=0.08,
        )
        print(
            "[4/4 lfo-pick-pc-nc]",
            res_pick["route"],
            f"after_z={res_pick['ee_pose_after']['position']['z']:.4f}m",
        )

        wiped_count = len(env.wiped_markers)
        total_markers = len(env.model.mujoco_arena.markers)
        print(f"[RESULT] Wiped markers: {wiped_count}/{total_markers} ({100.0 * wiped_count / total_markers:.1f}%)")

        imageio.imwrite(out_dir / "after.png", frames[-1])
        video_path = out_dir / "sponge_wipe_demo.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"[VIDEO] Saved {len(frames)} frames to {video_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
