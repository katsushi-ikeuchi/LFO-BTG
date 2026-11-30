"""SimConnector — simulation backends (LIBERO et al.) + the ``sim()`` factory.

Absorbs the ``SimBridgeServicer`` method bodies (Reset / StepOnce /
CheckTaskCompletion / EnableVideoCapture / SaveVideo / GetState's
ground-truth object poses / ApplyPolicyAction) on top of the shared
:class:`gap.connector.core.Connector` robot-control logic.

    import gap
    conn = gap.connector.sim("libero", task="libero_object/0")
    result = gap.execute(graph, conn)   # open-robot-skills auto-discovered
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from gap_core.errors import ToolError
from gap_core.tools import ToolRegistry
from gap_core.types import Observation, make_pose

from gap.connector.core import Capabilities, Connector

logger = logging.getLogger(__name__)


def _parse_task(task: Any) -> tuple[str, int]:
    """Parse ``"suite/task_id"`` (or ``(suite, int)``) into components."""
    if isinstance(task, (tuple, list)) and len(task) == 2:
        return str(task[0]), int(task[1])
    text = str(task)
    if "/" in text:
        suite, _, tid = text.rpartition("/")
        return suite, int(tid)
    return text, 0


class SimConnector(Connector):
    """Connector over an in-process simulation environment."""

    def __init__(
        self,
        env: Any,
        config: Any,
        *,
        camera_names: list[str] | None = None,
        ik: Any | None = None,
        record_video: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__(env, config, camera_names=camera_names, ik=ik)
        self._record_video = bool(record_video)
        self._pending_seed = seed
        self._world_adapter: Any | None = None

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    @property
    def capabilities(self) -> Capabilities:
        env = self.env
        return Capabilities(
            reset=hasattr(env, "reset"),
            success_check=hasattr(env, "task_completed"),
            video=hasattr(env, "enable_video_capture"),
            world_state=self._supports_world_state(),
        )

    def _supports_world_state(self) -> bool:
        """Ground-truth world snapshots need a reachable MuJoCo sim."""
        try:
            from gap.connector.world_adapter import find_mujoco_sim

            return find_mujoco_sim(self.env) is not None
        except Exception:
            return False

    # ------------------------------------------------------------------
    # sim.* tools
    # ------------------------------------------------------------------

    def _register_extra_tools(self, reg: ToolRegistry) -> None:
        rc = reg.register_callable
        rc("sim.reset", self._tool_reset,
           summary="Reset the simulation to its initial state.")
        rc("sim.step", self._tool_step,
           summary="Advance the sim one control step holding pose + gripper.",
           tags=("sim_step",))
        rc("sim.check_success", self._tool_check_success,
           summary="Check task completion; returns task_completed + reward.")
        rc("sim.apply_policy_action", self._tool_apply_policy_action,
           summary="Forward one low-level policy action to the env controller.",
           tags=("sim_step",))
        rc("sim.enable_video", self._tool_enable_video,
           summary="Enable or disable in-sim video frame capture.")
        rc("sim.save_video", self.save_video,
           summary="Encode buffered video frames to an mp4 file.")
        # Optional wrist-wrench & Cartesian 1-step servo tools for MuJoCo/LIBERO
        # simulation envs (used by force-controlled LfO skills).
        if hasattr(self.env, "apply_policy_action") and hasattr(self.env, "handle"):
            rc("robot.get_tcp_force", self._tool_get_tcp_force,
               summary="Read 6-axis gravity-compensated wrist wrench in world frame.")
            rc("robot.servol", self._tool_servol,
               summary="Execute one Cartesian OSC servo step toward a target TCP pose.",
               tags=("sim_step",))
            rc("robot.stop_arm", self._tool_stop_arm,
               summary="Hold the current arm pose for one physics step.",
               tags=("sim_step",))

    # ------------------------------------------------------------------
    # Reset / step / success (absorbed SimBridgeServicer)
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> Observation:
        """Reset the env; returns the initial Observation.

        ``sim(seed=...)`` stashes a pending seed consumed by the first
        no-arg reset (one reset, not two).
        """
        if seed is None:
            seed, self._pending_seed = self._pending_seed, None
        obs, _info = self.env.reset(seed=seed)
        self._gripper_fraction = 1.0
        # AABBs are recomputed per reset (hard reset rebuilds the MjModel).
        if self._world_adapter is not None:
            try:
                self._world_adapter.refresh()
            except Exception:
                logger.debug("world adapter refresh failed", exc_info=True)
        if self._record_video:
            self.start_video()
        return self._build_observation(obs)

    def _tool_reset(self, seed: int = 0) -> dict:
        """sim.reset tool — source semantics: seed 0 means 'unseeded'."""
        return {"observation": self.reset(seed=seed if seed != 0 else None)}

    def _tool_step(self, gripper_fraction: float = -1.0) -> dict:
        """One held-pose sim step; optionally set the gripper first."""
        if gripper_fraction >= 0:
            self.set_gripper(gripper_fraction)
        obs, reward, terminated, truncated, _info = self.step_once()
        return {
            "observation": self._build_observation(obs),
            "reward": float(reward),
            "terminated": terminated,
            "truncated": truncated,
        }

    def check_success(self) -> tuple[bool, float]:
        """Return ``(task_completed, reward)`` from the env's own checker."""
        reward = float(self.env.compute_reward())
        return bool(self.env.task_completed()), reward

    def get_latency_info(self) -> dict[str, Any]:
        """Forward the env's cumulative episode latency, if exposed.

        ``{}`` when the underlying env doesn't implement
        :meth:`get_latency_info` (real-robot / UR-Zed envs today). The
        ``gap run`` and ``gap bench`` printouts gate on the dict being
        non-empty before reporting physical-execution time.
        """
        fn = getattr(self.env, "get_latency_info", None)
        return dict(fn()) if fn is not None else {}

    def _tool_check_success(self) -> dict:
        completed, reward = self.check_success()
        out = {"task_completed": completed, "reward": reward}
        cr_fn = getattr(self.env, "completion_rate", None)
        if cr_fn is not None:
            try:
                out["completion_rate"] = float(cr_fn())
            except Exception:
                pass
        return out

    def _tool_apply_policy_action(self, action: list[float]) -> None:
        """Forward a single low-level action to the env's controller.

        Backends without a passthrough controller return the source's
        FAILED_PRECONDITION error so the caller surfaces a clear error
        rather than driving the robot with the wrong action space.
        """
        action = list(action or [])
        if not action:
            raise ToolError(
                "sim.apply_policy_action", "ApplyPolicyAction: 'action' field is required"
            )
        env = self.env
        applier = getattr(env, "apply_policy_action", None)
        if applier is None:
            raise ToolError(
                "sim.apply_policy_action",
                f"ApplyPolicyAction not supported by env "
                f"{type(env).__name__}; the env class must expose an "
                f"apply_policy_action(action) method (currently only "
                f"FrankaLiberoEnv does).",
            )
        arr = np.asarray(action, dtype=np.float64)
        try:
            applier(arr)
        except Exception as exc:
            logger.exception("apply_policy_action failed")
            raise ToolError(
                "sim.apply_policy_action", f"apply_policy_action failed: {exc}"
            ) from exc
        try:
            obs = env.get_observation()
        except Exception:
            obs = {}
        self._emit_step(
            arr,
            obs,
            float(env.compute_reward() or 0.0),
            bool(getattr(env, "_current_done", False)),
        )

    def _tool_get_tcp_force(
        self, arm_id: int = 0, origin_link_name: str = "world"
    ) -> list[float]:
        """Return 6-axis gravity-compensated external wrist wrench [fx,fy,fz,tx,ty,tz].

        Sign convention: environment-on-tool in world frame (e.g. pushing down
        onto a table yields positive +fz upward normal reaction force).
        """
        del origin_link_name
        try:
            sim = self.env.handle.env.sim
            robot = self.env.handle.env.robots[int(arm_id)]
            f_local = np.asarray(robot.ee_force, dtype=np.float64).reshape(3)
            t_local = np.asarray(robot.ee_torque, dtype=np.float64).reshape(3)
            sensor_name = f"gripper{int(arm_id)}_force_ee"
            sensor_id = sim.model.sensor_name2id(sensor_name)
            site_id = int(sim.model.sensor_objid[sensor_id])
            r_site = np.asarray(sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)

            prefix = f"gripper{int(arm_id)}_"
            m_grip = sum(
                float(sim.model.body_mass[b])
                for b in range(sim.model.nbody)
                if (sim.model.body_id2name(b) or "").startswith(prefix)
            )
            g_world = np.asarray(sim.model.opt.gravity, dtype=np.float64).reshape(3)
            f_world = r_site @ (-f_local) - m_grip * g_world
            t_world = r_site @ (-t_local)
            return [float(v) for v in np.concatenate([f_world, t_world])]
        except Exception as exc:
            raise ToolError("robot.get_tcp_force", f"failed to read wrist force: {exc}") from exc

    def _tool_servol(
        self, pose: Any, arm_id: int = 0, origin_link_name: str = "world"
    ) -> dict[str, str]:
        """Advance one OSC_POSE servo step toward a world-frame TCP ``pose``."""
        del origin_link_name
        from robosuite.utils.control_utils import orientation_error
        from robosuite.utils.transform_utils import quat2mat

        if isinstance(pose, dict):
            pos = pose["position"]
            rot = pose.get("rotation")
            tpos = (
                np.array([float(pos["x"]), float(pos["y"]), float(pos["z"])], dtype=np.float64)
                if isinstance(pos, dict)
                else np.asarray(pos, dtype=np.float64).reshape(3)
            )
            if rot is None:
                tquat_xyzw = None
            elif isinstance(rot, dict):
                tquat_xyzw = np.array(
                    [float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])],
                    dtype=np.float64,
                )
            else:
                tquat_xyzw = np.array(
                    [float(rot[1]), float(rot[2]), float(rot[3]), float(rot[0])],
                    dtype=np.float64,
                )
        else:
            arr = [float(v) for v in pose]
            tpos = np.array(arr[:3], dtype=np.float64)
            tquat_xyzw = np.array([arr[4], arr[5], arr[6], arr[3]], dtype=np.float64)

        cur = self.get_ee_pose(arm_id=int(arm_id))
        cp = cur["position"]
        cq = cur["rotation"]
        cur_link_pos = np.array([float(cp["x"]), float(cp["y"]), float(cp["z"])], dtype=np.float64)
        cur_mat = quat2mat(
            np.array([float(cq["x"]), float(cq["y"]), float(cq["z"]), float(cq["w"])], dtype=np.float64)
        )
        # Convert hand link pose to fingertip TCP pose (default tcp_offset = [0, 0, -0.10]).
        cur_tcp_pos = cur_link_pos + cur_mat @ (-self._default_tcp_offset())

        dpos = tpos - cur_tcp_pos
        dori = (
            orientation_error(quat2mat(tquat_xyzw), cur_mat)
            if tquat_xyzw is not None
            else np.zeros(3, dtype=np.float64)
        )
        gcmd = 1.0 - 2.0 * float(self._gripper_fraction)
        out_p, out_r = 0.05, 0.5
        action = np.empty(7, dtype=np.float64)
        action[:3] = np.clip(dpos / out_p, -1.0, 1.0)
        action[3:6] = np.clip(dori / out_r, -1.0, 1.0)
        action[6] = gcmd
        self.env.apply_policy_action(action)
        return {"status": "ok"}

    def _tool_stop_arm(self, arm_id: int = 0) -> dict[str, str]:
        """Hold the current pose for one physics step."""
        del arm_id
        if hasattr(self.env, "_step_once"):
            self.env._step_once()
        return {"status": "stopped"}

    # ------------------------------------------------------------------
    # Ground-truth state / world snapshots
    # ------------------------------------------------------------------

    def get_state(self) -> dict:
        """Ground-truth sim state (absorbed SimBridge.GetState).

        Returns ``{"arm_states": [...], "objects": {name: Se3Pose}}`` built
        from the env obs dict; object poses come from the env's
        ``cube_poses`` entry when the env surfaces it.
        """
        obs = self.env.get_observation()
        dof = self._arm_dof

        objects: dict[str, Any] = {}
        for name, pose_data in obs.get("cube_poses", {}).items():
            pose_arr = np.asarray(pose_data, dtype=np.float64)
            objects[name] = make_pose(pose_arr[:3], pose_arr[3:7])

        arm_states = []
        for arm_id in range(self.num_arms):
            joint_pos = np.asarray(obs.get(f"robot_joint_pos_{arm_id}", np.zeros(dof + 1)))
            cart = np.asarray(obs.get(f"robot_cartesian_pos_{arm_id}", np.zeros(8)))
            ee_pos = cart[:3].copy()
            ee_quat = cart[3:7] if len(cart) >= 7 else np.array([1.0, 0.0, 0.0, 0.0])
            ee_pos = self._base_frame_to_world(ee_pos, arm_id)
            arm_states.append({
                "joint_state": {"positions": joint_pos[:dof].astype(np.float64)},
                "gripper_fraction": (
                    float(joint_pos[dof]) if len(joint_pos) > dof else self._gripper_fraction
                ),
                "ee_pose": make_pose(ee_pos, ee_quat),
            })

        return {"arm_states": arm_states, "objects": objects}

    def world_snapshot(self):
        """Build a :class:`gap.runtime.verify.World` from sim ground truth."""
        if self._world_adapter is None:
            from gap.connector.world_adapter import LiberoWorldAdapter

            self._world_adapter = LiberoWorldAdapter(self.env)
        return self._world_adapter.snapshot()

    # ------------------------------------------------------------------
    # Video (absorbed EnableVideoCapture / SaveVideo)
    # ------------------------------------------------------------------

    def start_video(self, *, clear: bool = True) -> None:
        self._tool_enable_video(enabled=True, clear=clear)

    def _tool_enable_video(self, enabled: bool = True, clear: bool = True) -> None:
        if hasattr(self.env, "enable_video_capture"):
            self.env.enable_video_capture(enabled, clear=clear)
        else:
            logger.warning("Environment does not support enable_video_capture")

    def save_video(self, output_path: str, fps: int = 20, clear: bool = False) -> dict:
        """Encode buffered frames into ``output_path`` (libx264).

        Also writes the env's extra per-camera buffers as
        ``<stem>_<cam>.mp4`` next to the main video.
        """
        try:
            fps = fps if fps > 0 else 20

            if hasattr(self.env, "get_video_frames"):
                frames = self.env.get_video_frames(clear=clear)
            else:
                logger.warning("Environment does not support get_video_frames")
                return {"success": False, "file_path": output_path, "num_frames": 0}

            if not frames or len(frames) == 0:
                return {"success": True, "file_path": output_path, "num_frames": 0}

            import imageio.v3 as iio

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            iio.imwrite(output_path, np.stack(frames), fps=fps, codec="libx264")

            # Extra per-camera videos, captured at the same cadence as the
            # main buffer. Written as <stem>_<cam>.mp4 next to it.
            if hasattr(self.env, "get_extra_video_frames"):
                out_dir = Path(output_path).parent
                stem = Path(output_path).stem
                extra = self.env.get_extra_video_frames(clear=clear)
                for cam, cam_frames in extra.items():
                    if not cam_frames:
                        continue
                    cam_path = out_dir / f"{stem}_{cam}.mp4"
                    iio.imwrite(
                        str(cam_path), np.stack(cam_frames),
                        fps=fps, codec="libx264",
                    )
                    logger.info(
                        "save_video: wrote %s (%d frames)", cam_path, len(cam_frames),
                    )

            return {"success": True, "file_path": output_path, "num_frames": len(frames)}
        except Exception:
            logger.error("save_video failed", exc_info=True)
            return {"success": False, "file_path": output_path, "num_frames": 0}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def sim(
    env: str = "libero",
    *,
    task: Any = "libero_object/0",
    cameras: list[str] | None = None,
    headless: bool = True,
    seed: int | None = None,
    record_video: bool = False,
    **env_kwargs: Any,
) -> SimConnector:
    """Build a :class:`SimConnector` for a registered simulation backend.

    Args:
        env: Registry name (``"libero"``, ...) resolved via
            :func:`gap.envs.registry.resolve`.
        task: ``"suite/task_id"`` (e.g. ``"libero_object/0"``) or a
            ``(suite, task_id)`` tuple.
        cameras: Camera-name override (default: the env's
            ``EnvConfig.default_cameras``).
        headless: When False, enable on-screen/offline rendering even
            without video recording.
        seed: Seed applied by the connector's first ``reset()``.
        record_video: Construct with render enabled and start frame capture
            on reset.
        **env_kwargs: Extra keyword arguments forwarded to the env factory.
    """
    try:
        from gap.envs.registry import resolve
    except ImportError as e:
        raise ImportError(
            "gap.envs is not available — the simulation env layer is required "
            "for gap.connector.sim(). Install the [libero] extra and ensure "
            "gap.envs is importable."
        ) from e

    factory, key = resolve(env)
    if isinstance(task, int):
        suite_name, task_id = key, int(task)
    else:
        suite_name, task_id = _parse_task(task)
    enable_render = bool(record_video or not headless)
    env_obj, config = factory(
        suite_name,
        task_id,
        camera_names=cameras,
        enable_render=enable_render,
        **env_kwargs,
    )
    logger.info(
        "sim connector: env=%s key=%s suite=%s task=%d render=%s",
        env, key, suite_name, task_id, enable_render,
    )
    return SimConnector(
        env_obj,
        config,
        camera_names=cameras,
        record_video=record_video,
        seed=seed,
    )


__all__ = ["SimConnector", "sim"]
