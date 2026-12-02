"""End-to-end LfO Demo: Grasp Sponge -> Wipe Dirt Elsewhere -> Return Sponge to Original Spot.

Scene (custom robosuite SingleArmEnv with Franka Panda + PandaGripper):
  - Desk  : 80 cm x 80 cm x 5 cm tabletop at z = 0.80 m
  - Sponge: 5 cm x 8 cm x 4 cm yellow foam block on a green home pad at (-0.02, -0.18)
  - Dirt  : 16 brown stain markers on the right side of the desk (x in [-0.05, 0.01], y in [0.06, 0.22])

Uses unmodified canonical LfO skill scripts from ``lfo_skills/skills/``:
  1. Approach & Grasp sponge at its home spot (``lfo-bring-nc-nc`` + close gripper)
  2. ``lfo-pick-pc-nc``   (PC-NC-a / A3): Lift grasped sponge +10 cm off the desk
  3. ``lfo-bring-nc-nc``  (NC-NC   / A1): Transport sponge above the dirt patch
  4. ``lfo-place-nc-pc``  (NC-PC-a / A2): Lower sponge until contact force f_s > 2.5 N
  5. ``lfo-wipe-pc1-pc1`` (PC1-PC1 / B2): Two-pass force-regulated wipe erasing the dirt
  6. ``lfo-pick-pc-nc``   (PC-NC-a / A3): Lift sponge +10 cm off the desk
  7. ``lfo-bring-nc-nc``  (NC-NC   / A1): Return sponge above its original home spot
  8. ``lfo-place-nc-pc``  (NC-PC-a / A2): Lower sponge onto home spot until f_s > 2.5 N
  9. Release gripper & retract (``lfo-pick-pc-nc``)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from gap.runtime.context import NodeContext
from gap_core.tools import ToolRegistry
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import quat2mat


class SpongeWipeDeskEnv(SingleArmEnv):
    """Franka Panda + parallel-jaw gripper + graspable yellow sponge + erasable dirt patch."""

    def __init__(self, **kwargs):
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_friction = (0.08, 5e-3, 1e-4)
        self.table_offset = np.array([0.0, 0.0, 0.80])
        self.sponge_home_xy = np.array([-0.02, -0.18])
        self.sponge_half_size = np.array([0.036, 0.026, 0.020])  # 7.2 x 5.2 x 4.0 cm (clears 8 cm Panda jaws cleanly)
        self.dirt_positions: list[np.ndarray] = []
        self.wiped_indices: set[int] = set()
        super().__init__(robots="Panda", **kwargs)

    def reward(self, action=None):
        return float(len(self.wiped_indices)) / max(1, len(self.dirt_positions))

    def _load_model(self):
        super()._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        # Yellow sponge (graspable rigid block with high grip friction and low foam density)
        self.sponge = BoxObject(
            name="sponge",
            size=self.sponge_half_size.tolist(),
            rgba=[0.96, 0.85, 0.12, 1.0],
            friction=[2.5, 0.05, 0.001],
            density=120.0,
        )

        # Subtle green home pad marking the sponge's original spot (visual-only)
        self.home_pad = BoxObject(
            name="home_pad",
            size=[0.052, 0.042, 0.0006],
            rgba=[0.20, 0.72, 0.42, 0.55],
            joints=None,
            obj_type="visual",
            duplicate_collision_geoms=False,
        )

        # 16 brown circular dirt spots on the right side of the desk (2 rows x 8 cols)
        self.dirt_objects = []
        self.dirt_positions = []
        xs = [-0.045, 0.015]
        ys = np.linspace(0.06, 0.22, 8)
        idx = 0
        for x in xs:
            for y in ys:
                obj = CylinderObject(
                    name=f"dirt_{idx}",
                    size=[0.022, 0.0008],
                    rgba=[0.36, 0.22, 0.10, 0.95],
                    joints=None,
                    obj_type="visual",
                    duplicate_collision_geoms=False,
                )
                self.dirt_objects.append(obj)
                self.dirt_positions.append(np.array([float(x), float(y), float(self.table_offset[2] + 0.001)]))
                idx += 1

        all_objects = [self.sponge, self.home_pad, *self.dirt_objects]
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=all_objects,
        )

    def _setup_references(self):
        super()._setup_references()
        self.sponge_body_id = self.sim.model.body_name2id(self.sponge.root_body)
        self.sponge_joint_name = self.sponge.joints[0]
        self.home_pad_body_id = self.sim.model.body_name2id(self.home_pad.root_body)
        self.dirt_geom_ids = [
            self.sim.model.geom_name2id(obj.visual_geoms[0]) for obj in self.dirt_objects
        ]
        self.dirt_body_ids = [
            self.sim.model.body_name2id(obj.root_body) for obj in self.dirt_objects
        ]

    def _reset_internal(self):
        super()._reset_internal()
        self.wiped_indices = set()

        # Place sponge at its home spot on the desk
        sponge_pos = np.array([
            self.sponge_home_xy[0],
            self.sponge_home_xy[1],
            self.table_offset[2] + self.sponge_half_size[2] + 0.001,
        ])
        self.sim.data.set_joint_qpos(
            self.sponge_joint_name,
            np.concatenate([sponge_pos, np.array([1.0, 0.0, 0.0, 0.0])]),
        )

        # Position static visual home pad and dirt markers
        self.sim.model.body_pos[self.home_pad_body_id] = np.array([
            self.sponge_home_xy[0],
            self.sponge_home_xy[1],
            self.table_offset[2] + 0.0008,
        ])
        for i, (bid, gid, pos) in enumerate(zip(self.dirt_body_ids, self.dirt_geom_ids, self.dirt_positions)):
            self.sim.model.body_pos[bid] = pos
            self.sim.model.geom_rgba[gid, 3] = 0.95
        self.sim.forward()

    def get_sponge_pos(self) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self.sponge_body_id], dtype=np.float64).copy()

    def update_wiped_dirt(self, normal_force_n: float) -> int:
        """Erase any dirt marker directly under the sponge when pressing onto the desk."""
        spos = self.get_sponge_pos()
        # Require sponge bottom near table AND positive normal contact force
        if spos[2] > self.table_offset[2] + self.sponge_half_size[2] + 0.012:
            return len(self.wiped_indices)
        if normal_force_n < 1.5:
            return len(self.wiped_indices)
        for i, dpos in enumerate(self.dirt_positions):
            if i in self.wiped_indices:
                continue
            dx = abs(spos[0] - dpos[0])
            dy = abs(spos[1] - dpos[1])
            if dx <= self.sponge_half_size[0] + 0.018 and dy <= self.sponge_half_size[1] + 0.015:
                self.wiped_indices.add(i)
                self.sim.model.geom_rgba[self.dirt_geom_ids[i], 3] = 0.0
        return len(self.wiped_indices)


def _load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> list[float]:
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def main() -> None:
    np.random.seed(7)
    out_dir = Path(__file__).resolve().parent / "grasp_wipe_return_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    skills_root = Path(__file__).resolve().parents[2] / "lfo_skills" / "skills"
    pick_mod = _load_script(skills_root / "lfo-pick-pc-nc/scripts/pick_detach.py")
    bring_mod = _load_script(skills_root / "lfo-bring-nc-nc/scripts/bring_to_pose.py")
    place_mod = _load_script(skills_root / "lfo-place-nc-pc/scripts/place_until_contact.py")
    wipe_mod = _load_script(skills_root / "lfo-wipe-pc1-pc1/scripts/wipe_surface.py")

    ctrl = load_controller_config(default_controller="OSC_POSE")
    env = SpongeWipeDeskEnv(
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="agentview",
        camera_heights=480,
        camera_widths=640,
        control_freq=20,
        horizon=2000,
    )

    frames: list[np.ndarray] = []
    gripper_cmd = -1.0  # -1 = open, +1 = closed

    try:
        obs = env.reset()
        robot = env.robots[0]
        sim = env.sim

        def capture(o: dict[str, Any]) -> None:
            frames.append(o["agentview_image"][::-1].copy())

        # Let sponge settle for 5 steps
        for _ in range(5):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, gripper_cmd], dtype=np.float64))
        capture(obs)
        imageio.imwrite(out_dir / "01_before.png", frames[-1])
        sponge_init = env.get_sponge_pos()

        # Gravity compensation for gripper subtree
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
            env.update_wiped_dirt(float(f_world[2]))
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
            action = np.empty(7, dtype=np.float64)
            action[:3] = np.clip(dpos / 0.05, -1.0, 1.0)
            action[3:6] = np.clip(dori / 0.5, -1.0, 1.0)
            action[6] = gripper_cmd
            obs, _, _, _ = env.step(action)
            capture(obs)
            return {"status": "ok"}

        def movel(
            pose: list[float],
            arm_id: int = 0,
            velocity: float = 0.08,
            origin_link_name: str = "world",
        ) -> dict[str, str]:
            del velocity
            for _ in range(90):
                servol(pose, arm_id=arm_id, origin_link_name=origin_link_name)
                cpos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                if float(np.linalg.norm(np.asarray(pose[:3]) - cpos)) < 0.004:
                    break
            return {"status": "completed"}

        def stop_arm(arm_id: int = 0) -> dict[str, str]:
            nonlocal obs
            del arm_id
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, gripper_cmd], dtype=np.float64))
            capture(obs)
            return {"status": "stopped"}

        def set_gripper(close: bool, steps: int = 20) -> None:
            nonlocal obs, gripper_cmd
            gripper_cmd = 1.0 if close else -1.0
            for _ in range(steps):
                obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, gripper_cmd], dtype=np.float64))
                capture(obs)

        reg = ToolRegistry()
        reg.register_callable("robot.get_tcp_pose", get_tcp_pose, summary="Get EE TCP pose.")
        reg.register_callable("robot.get_tcp_force", get_tcp_force, summary="Get 6-axis external wrist wrench.")
        reg.register_callable("robot.servol", servol, summary="One-step OSC_POSE servo.")
        reg.register_callable("robot.movel", movel, summary="Linear Cartesian move.")
        reg.register_callable("robot.stop_arm", stop_arm, summary="Hold current pose.")
        ctx = NodeContext(reg)

        init_pose = get_tcp_pose()
        down_rot = {"w": init_pose[3], "x": init_pose[4], "y": init_pose[5], "z": init_pose[6]}

        print(f"[SCENE] Desk: 80x80x5 cm @ z=0.80m | Sponge: 4.8x8.0x4.0 cm @ {sponge_init.round(4)}")
        print(f"[SCENE] Dirt markers: {len(env.dirt_positions)} @ x in [-0.045, 0.015], y in [0.06, 0.22]")

        # --- Stage 1: Approach & Grasp sponge at its home spot ---
        above_sponge = {
            "position": {"x": float(sponge_init[0]), "y": float(sponge_init[1]), "z": float(sponge_init[2] + 0.10)},
            "rotation": down_rot,
        }
        grasp_sponge = {
            "position": {"x": float(sponge_init[0]), "y": float(sponge_init[1]), "z": float(sponge_init[2] + 0.002)},
            "rotation": down_rot,
        }
        bring_mod.run(ctx, target_pose=above_sponge, arm_id=0)
        bring_mod.run(ctx, target_pose=grasp_sponge, arm_id=0)
        set_gripper(close=True, steps=25)
        grasp_pose_actual = bring_mod._pose_list_to_se3(get_tcp_pose())
        print("[1/8 GRASP] closed on sponge, sponge_pos=", env.get_sponge_pos().round(4))

        # --- Stage 2: lfo-pick-pc-nc (A3) lift sponge into free space ---
        res_pick1 = pick_mod.run(ctx, ee_pose_at_grasp=grasp_pose_actual, arm_id=0, detach_dir=[0, 0, 1], lift_distance_m=0.10)
        print("[2/8 lfo-pick-pc-nc]", res_pick1["route"], "sponge_pos=", env.get_sponge_pos().round(4))

        # --- Stage 3: lfo-bring-nc-nc (A1) carry sponge above start of dirt row 1 ---
        dirt_start_1 = {
            "position": {"x": -0.045, "y": 0.055, "z": float(env.table_offset[2] + 0.085)},
            "rotation": down_rot,
        }
        res_bring1 = bring_mod.run(ctx, target_pose=dirt_start_1, arm_id=0)
        print("[3/8 lfo-bring-nc-nc]", res_bring1["route"], "sponge_pos=", env.get_sponge_pos().round(4))

        # --- Stage 4: lfo-place-nc-pc (A2) lower sponge until desk contact ---
        res_place1 = place_mod.run(
            ctx,
            ee_pose_before=res_bring1["ee_pose_after"],
            arm_id=0,
            attach_dir=[0, 0, -1],
            force_threshold_n=2.5,
            force_limit_n=40.0,
            speed_m_s=0.04,
            max_distance_m=0.10,
            control_dt=0.05,
        )
        print(f"[4/8 lfo-place-nc-pc] {res_place1['route']} peak_force={res_place1['peak_force_n']:.2f}N sponge_z={env.get_sponge_pos()[2]:.4f}")

        # --- Stage 5: lfo-wipe-pc1-pc1 (B2) 3-segment U-turn wipe across both dirt rows ---
        # Pass 1: +Y along row 1 (x = -0.045, y: 0.055 -> 0.225)
        res_w1 = wipe_mod.run(
            ctx,
            contact_pose=res_place1["contact_pose"],
            arm_id=0,
            wipe_dir=[0, 1, 0],
            surface_normal=[0, 0, 1],
            wipe_distance_m=0.175,
            target_force_n=6.0,
            delta_zero_n=0.3,
            delta_col_n=40.0,
            normal_gain_m_per_n=0.0004,
            speed_m_s=0.045,
            control_dt=0.05,
        )
        # Pass 2: +X shift to row 2 (x: -0.045 -> +0.015)
        res_w2 = wipe_mod.run(
            ctx,
            contact_pose=res_w1["ee_pose_after"],
            arm_id=0,
            wipe_dir=[1, 0, 0],
            surface_normal=[0, 0, 1],
            wipe_distance_m=0.060,
            target_force_n=6.0,
            delta_zero_n=0.3,
            delta_col_n=40.0,
            normal_gain_m_per_n=0.0004,
            speed_m_s=0.045,
            control_dt=0.05,
        )
        # Pass 3: -Y along row 2 (x = +0.015, y: 0.225 -> 0.055)
        res_w3 = wipe_mod.run(
            ctx,
            contact_pose=res_w2["ee_pose_after"],
            arm_id=0,
            wipe_dir=[0, -1, 0],
            surface_normal=[0, 0, 1],
            wipe_distance_m=0.175,
            target_force_n=6.0,
            delta_zero_n=0.3,
            delta_col_n=40.0,
            normal_gain_m_per_n=0.0004,
            speed_m_s=0.045,
            control_dt=0.05,
        )
        imageio.imwrite(out_dir / "02_after_wipe.png", frames[-1])
        print(
            f"[5/8 lfo-wipe-pc1-pc1] routes=({res_w1['route']}, {res_w2['route']}, {res_w3['route']}) "
            f"mean_Fn=({res_w1['mean_normal_force_n']:.2f}, {res_w2['mean_normal_force_n']:.2f}, {res_w3['mean_normal_force_n']:.2f}) N "
            f"wiped={len(env.wiped_indices)}/{len(env.dirt_positions)}"
        )

        # --- Stage 6: lfo-pick-pc-nc (A3) lift sponge off desk after wiping ---
        res_pick2 = pick_mod.run(ctx, ee_pose_at_grasp=res_w3["ee_pose_after"], arm_id=0, detach_dir=[0, 0, 1], lift_distance_m=0.10)
        print("[6/8 lfo-pick-pc-nc]", res_pick2["route"], "sponge_pos=", env.get_sponge_pos().round(4))

        # --- Stage 7: lfo-bring-nc-nc (A1) carry sponge back above its original home spot ---
        return_above = {
            "position": {"x": float(sponge_init[0]), "y": float(sponge_init[1]), "z": float(sponge_init[2] + 0.09)},
            "rotation": down_rot,
        }
        res_bring2 = bring_mod.run(ctx, target_pose=return_above, arm_id=0)
        print("[7/8 lfo-bring-nc-nc]", res_bring2["route"], "sponge_pos=", env.get_sponge_pos().round(4))

        # --- Stage 8: lfo-place-nc-pc (A2) lower sponge back onto home pad until contact ---
        res_place2 = place_mod.run(
            ctx,
            ee_pose_before=res_bring2["ee_pose_after"],
            arm_id=0,
            attach_dir=[0, 0, -1],
            force_threshold_n=2.5,
            force_limit_n=40.0,
            speed_m_s=0.04,
            max_distance_m=0.12,
            control_dt=0.05,
        )
        print(f"[8/8 lfo-place-nc-pc] {res_place2['route']} peak_force={res_place2['peak_force_n']:.2f}N")

        # Release gripper and lift away cleanly
        set_gripper(close=False, steps=20)
        pick_mod.run(ctx, ee_pose_at_grasp=res_place2["contact_pose"], arm_id=0, detach_dir=[0, 0, 1], lift_distance_m=0.12)
        for _ in range(10):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float64))
            capture(obs)

        imageio.imwrite(out_dir / "03_returned.png", frames[-1])
        sponge_final = env.get_sponge_pos()
        err_xy_mm = float(np.linalg.norm(sponge_final[:2] - sponge_init[:2]) * 1000.0)
        err_z_mm = float(abs(sponge_final[2] - sponge_init[2]) * 1000.0)

        print(f"[RESULT] Dirt wiped  : {len(env.wiped_indices)}/{len(env.dirt_positions)} ({100.0 * len(env.wiped_indices) / len(env.dirt_positions):.1f}%)")
        print(f"[RESULT] Sponge init : {sponge_init.round(4)}")
        print(f"[RESULT] Sponge final: {sponge_final.round(4)} (return error: XY={err_xy_mm:.1f} mm, Z={err_z_mm:.1f} mm)")

        video_path = out_dir / "grasp_wipe_return.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"[VIDEO] Saved {len(frames)} frames to {video_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
