"""MuJoCo / robosuite Square Peg-in-Hole environment (exact 1.0 mm clearance).

Geometry:
  - Desk       : 800 mm x 800 mm x 50 mm tabletop (top surface at z = 0.800 m)
  - Square Peg : 30.0 mm x 30.0 mm x 120.0 mm blue square bar standing on the desk
                 at (-0.02, -0.18) with an orange grasp-zone band near its top end
  - Square Box : 140.0 mm x 140.0 mm x 70.0 mm box centered on the desk at (0.00, 0.00)
                 composed of 5 rigid MuJoCo boxes (floor + 4 walls) forming an exact
                 31.0 mm x 31.0 mm x 60.0 mm deep square hole (+1.0 mm clearance,
                 i.e. 0.5 mm per side).
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask


class SquarePegInHoleEnv(SingleArmEnv):
    """Franka Panda + 30 mm square peg + 140 mm center box with 31 mm square hole."""

    def __init__(
        self,
        peg_home_xy: tuple[float, float] = (-0.02, -0.18),
        box_center_xy: tuple[float, float] = (0.00, 0.00),
        **kwargs,
    ):
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_friction = (0.5, 5e-3, 1e-4)
        self.table_offset = np.array([0.0, 0.0, 0.80], dtype=np.float64)

        # Peg: 30.0 mm x 30.0 mm x 120.0 mm
        self.peg_width_m = 0.030
        self.peg_height_m = 0.120
        self.peg_half_size = np.array(
            [self.peg_width_m / 2.0, self.peg_width_m / 2.0, self.peg_height_m / 2.0],
            dtype=np.float64,
        )
        self.peg_home_xy = np.array(peg_home_xy, dtype=np.float64)

        # Box: 140.0 mm x 140.0 mm x 70.0 mm, central hole: 31.0 mm x 31.0 mm x 60.0 mm deep
        self.box_outer_m = 0.140
        self.box_height_m = 0.070
        self.floor_thick_m = 0.010
        self.hole_width_m = self.peg_width_m + 0.001  # exact +1.0 mm clearance (31.0 mm)
        self.hole_depth_m = self.box_height_m - self.floor_thick_m  # 60.0 mm
        self.box_center_xy = np.array(box_center_xy, dtype=np.float64)

        super().__init__(robots="Panda", **kwargs)

    def reward(self, action=None) -> float:
        return 1.0 if self.is_peg_seated() else 0.0

    def is_peg_seated(self) -> bool:
        p = self.get_peg_pos()
        dx = abs(p[0] - self.box_center_xy[0])
        dy = abs(p[1] - self.box_center_xy[1])
        expected_z = self.table_offset[2] + self.floor_thick_m + self.peg_half_size[2]
        return (dx < 0.004) and (dy < 0.004) and (abs(p[2] - expected_z) < 0.006)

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

        # Square peg (blue rigid bar, high grip friction so Panda jaws hold firmly)
        self.peg = BoxObject(
            name="square_peg",
            size=self.peg_half_size.tolist(),
            rgba=[0.18, 0.48, 0.88, 1.0],
            friction=[1.8, 0.05, 0.001],
            density=450.0,
        )

        # Build the 140x140x70 mm box with exact 31.0x31.0x60.0 mm central square hole
        R = self.box_outer_m / 2.0      # 0.0700 m
        h = self.hole_width_m / 2.0     # 0.0155 m
        w_half = (R - h) / 2.0          # 0.02725 m
        c_off = h + w_half              # 0.04275 m
        wall_hz = self.hole_depth_m / 2.0   # 0.030 m
        floor_hz = self.floor_thick_m / 2.0 # 0.005 m

        box_rgba = [0.76, 0.78, 0.82, 1.0]
        floor_rgba = [0.16, 0.17, 0.20, 1.0]  # dark floor so the square hole stands out clearly
        wall_friction = [0.12, 0.005, 0.0001]  # smooth sliding walls for peg insertion

        self._box_specs = [
            ("box_floor", [R, R, floor_hz], [0.0, 0.0, floor_hz], floor_rgba),
            ("box_wall_nx", [w_half, R, wall_hz], [-c_off, 0.0, self.floor_thick_m + wall_hz], box_rgba),
            ("box_wall_px", [w_half, R, wall_hz], [+c_off, 0.0, self.floor_thick_m + wall_hz], box_rgba),
            ("box_wall_ny", [h, w_half, wall_hz], [0.0, -c_off, self.floor_thick_m + wall_hz], box_rgba),
            ("box_wall_py", [h, w_half, wall_hz], [0.0, +c_off, self.floor_thick_m + wall_hz], box_rgba),
        ]

        self.box_parts = []
        for name, half_sz, _rel_pos, rgba in self._box_specs:
            part = BoxObject(
                name=name,
                size=half_sz,
                rgba=rgba,
                friction=wall_friction,
                joints=None,
            )
            self.box_parts.append(part)

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.peg, *self.box_parts],
        )

    def _setup_references(self):
        super()._setup_references()
        self.peg_body_id = self.sim.model.body_name2id(self.peg.root_body)
        self.peg_joint_name = self.peg.joints[0]
        self.box_part_body_ids = [
            self.sim.model.body_name2id(part.root_body) for part in self.box_parts
        ]

    def _reset_internal(self):
        super()._reset_internal()
        # Place square peg standing upright on the desk
        peg_pos = np.array([
            self.peg_home_xy[0],
            self.peg_home_xy[1],
            self.table_offset[2] + self.peg_half_size[2] + 0.0005,
        ])
        self.sim.data.set_joint_qpos(
            self.peg_joint_name,
            np.concatenate([peg_pos, np.array([1.0, 0.0, 0.0, 0.0])]),
        )

        # Position the 5 static box parts at desk center
        for bid, (_name, _sz, rel_pos, _rgba) in zip(self.box_part_body_ids, self._box_specs):
            self.sim.model.body_pos[bid] = np.array([
                self.box_center_xy[0] + rel_pos[0],
                self.box_center_xy[1] + rel_pos[1],
                self.table_offset[2] + rel_pos[2],
            ])
        self.sim.forward()

    def get_peg_pos(self) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self.peg_body_id], dtype=np.float64).copy()

    def get_hole_top_pos(self) -> np.ndarray:
        return np.array([
            self.box_center_xy[0],
            self.box_center_xy[1],
            self.table_offset[2] + self.box_height_m,
        ], dtype=np.float64)


def main() -> None:
    out_dir = Path("/home/ikeuchi/LFO/examples/lfo_verify/peg_in_hole_env_preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctrl = load_controller_config(default_controller="OSC_POSE")
    env = SquarePegInHoleEnv(
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "birdview"],
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        control_freq=20,
        horizon=500,
    )
    try:
        obs = env.reset()
        # Step 20 physics ticks to verify peg stability on the desk
        for _ in range(20):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float64))

        peg_pos = env.get_peg_pos()
        hole_top = env.get_hole_top_pos()
        print(f"[ENV] Desk top z     : {env.table_offset[2]:.3f} m")
        print(f"[ENV] Square Peg     : {env.peg_width_m*1000:.1f} x {env.peg_width_m*1000:.1f} x {env.peg_height_m*1000:.1f} mm @ {peg_pos.round(4)}")
        print(f"[ENV] Center Box     : {env.box_outer_m*1000:.1f} x {env.box_outer_m*1000:.1f} x {env.box_height_m*1000:.1f} mm @ {env.box_center_xy.round(4)}")
        print(f"[ENV] Square Hole    : {env.hole_width_m*1000:.1f} x {env.hole_width_m*1000:.1f} x {env.hole_depth_m*1000:.1f} mm deep (clearance = {(env.hole_width_m - env.peg_width_m)*1000:.1f} mm)")
        print(f"[ENV] Hole top center: {hole_top.round(4)}")

        imageio.imwrite(out_dir / "agentview.png", obs["agentview_image"][::-1])
        imageio.imwrite(out_dir / "birdview.png", obs["birdview_image"][::-1])
        print(f"[IMG] Saved {out_dir / 'agentview.png'} and {out_dir / 'birdview.png'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
