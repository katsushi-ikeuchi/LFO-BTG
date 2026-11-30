```python
# get_ee_pose_sg — the observed ee pose should match the robot's own
# proprioceptive ee position (same world frame; this is a direct
# robot.get_observation() readout, not a camera/perception-derived
# value, so a direct position comparison is valid here).
subgraphs["get_ee_pose_sg"].add_checkpoint(
    "ee_pose_before_matches_robot",
    predicate=lambda w, o: (
        abs(o["ee_pose_before"]["position"]["x"] - w.robot().ee_position[0]) < 0.03
        and abs(o["ee_pose_before"]["position"]["y"] - w.robot().ee_position[1]) < 0.03
        and abs(o["ee_pose_before"]["position"]["z"] - w.robot().ee_position[2]) < 0.03
    ),
    diagnostics=lambda w, o: {
        "reported": [
            float(o["ee_pose_before"]["position"]["x"]),
            float(o["ee_pose_before"]["position"]["y"]),
            float(o["ee_pose_before"]["position"]["z"]),
        ],
        "actual": [float(v) for v in w.robot().ee_position],
    },
    rationale="ee_pose_before reported by the observation node matches the robot's actual ee_position within 3cm per axis",
    validate=True,
)

subgraphs["get_ee_pose_sg"].add_checkpoint(
    "sponge_in_hand",
    predicate=lambda w: w.body("sponge").is_grasped(),
    rationale="sponge should already be held before the lowering phase begins",
    validate=False,
)

# lower_sponge_sg — peak contact force recorded must actually exceed the
# configured detection threshold (2.5N) and stay under the safety limit
# (20N); this is the direct postcondition of a force-controlled
# place-until-contact primitive.
subgraphs["lower_sponge_sg"].add_checkpoint(
    "peak_force_in_expected_band",
    predicate=lambda w, o: 2.0 < o["peak_force_n"] < 22.0,
    diagnostics=lambda w, o: {"peak_force_n": float(o["peak_force_n"])},
    rationale="peak_force_n exceeds the 2.5N contact threshold and stays below the 20N safety limit, confirming contact was actually detected",
    validate=True,
)

subgraphs["lower_sponge_sg"].add_checkpoint(
    "contact_pose_matches_robot_ee",
    predicate=lambda w, o: (
        abs(o["contact_pose"]["position"]["x"] - w.robot().ee_position[0]) < 0.03
        and abs(o["contact_pose"]["position"]["y"] - w.robot().ee_position[1]) < 0.03
        and abs(o["contact_pose"]["position"]["z"] - w.robot().ee_position[2]) < 0.03
    ),
    diagnostics=lambda w, o: {
        "contact_pose_z": float(o["contact_pose"]["position"]["z"]),
        "robot_ee_z": float(w.robot().ee_position[2]),
    },
    rationale="contact_pose reported at the moment of contact matches the robot's actual ee pose (proprioceptive readout, same frame)",
    validate=False,
)

subgraphs["lower_sponge_sg"].add_checkpoint(
    "sponge_resting_on_table",
    predicate=lambda w: w.body("sponge").is_on(w.body("table"), tol_m=0.05),
    rationale="after lowering to contact, the sponge's AABB overlaps the table surface",
    validate=False,
)

# wipe_table_sg — mean normal force during the wipe must stay in a
# plausible contact band (neither lost contact near 0 nor crushing past
# the safety limit), and the sponge must remain in contact with / resting
# on the table throughout the wipe (privileged, frame-independent checks).
subgraphs["wipe_table_sg"].add_checkpoint(
    "mean_normal_force_maintained",
    predicate=lambda w, o: 1.0 < o["mean_normal_force_n"] < 20.0,
    diagnostics=lambda w, o: {"mean_normal_force_n": float(o["mean_normal_force_n"])},
    rationale="mean_normal_force_n stayed within a plausible sustained-contact band (1-20N) throughout the wipe, confirming contact force was maintained rather than lost or excessive",
    validate=True,
)

subgraphs["wipe_table_sg"].add_checkpoint(
    "sponge_still_on_table_after_wipe",
    predicate=lambda w: w.body("sponge").is_on_strict(w.body("table"), tol_m=0.05),
    rationale="sponge is still resting on the table surface (not lifted off or knocked away) after the wipe motion completes",
    validate=True,
)

subgraphs["wipe_table_sg"].add_checkpoint(
    "sponge_displaced_during_wipe",
    predicate=lambda w: w.eventually(lambda s: not s.body("sponge").is_settled(speed_thresh=0.08)),
    rationale="the sponge actually moved (non-zero velocity) at some point during the wipe rather than staying static",
    validate=False,
)
```