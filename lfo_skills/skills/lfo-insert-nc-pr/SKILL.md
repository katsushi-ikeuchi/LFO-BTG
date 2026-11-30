---
name: lfo-insert-nc-pr
description: >
  LfO industrial assembly skill NC-PR + PR-OP (Insertion and Seating): aligns a
  held peg, bolt, or flange with a target hole using visual pose features
  (BeforeTransition, B9), then inserts compliantly while suppressing lateral
  drag forces f_t, f_u (AfterTransition, B3) until bottoming-out force
  f_s > delta_zero (PR -> OP, A2). Dual-arm capable via `arm_id` (0=right,
  1=left). Use when inserting a bolt, peg, or flange into a mating hole until
  seated.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, insertion, assembly, force-feedback, nc-pr, pr-op, ur5e-duct]
gap:
  requires:
    connector: [robot.get_tcp_pose, robot.get_tcp_force, robot.movel, robot.servol, robot.stop_arm]
  exit_conditions:
    seated: Part inserted into constrained hole (PR) and seated at bottom (OP, f_s > delta_zero); `seated_pose` bound.
    jammed: Lateral force exceeded safety limit or max insertion depth reached without seating.
    failed: Pre-insertion alignment or IK failed.
  required_inputs:
    hole_pose: Se3Pose
  produces_outputs:
    seated_pose: Se3Pose
    insertion_depth_m: float
  canonical_scripts:
    - insert_and_seat: scripts/insert_and_seat.py
  streaming: false
---

# lfo-insert-nc-pr (NC-PR + PR-OP / PTG33)

Implements the two-phase industrial insertion skill from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)* (Fig. 17, Fig. 21, Appendix p.28–29):

1. **NC -> PR (Insertion entry)**:
   - `BeforeTransition` (**B9**): Align lateral coordinates `t, u` to visual hole feature (`feature_t, feature_u`) within `delta_gap`.
   - `AfterTransition` (**B9 / B3**): Suppress orthogonal drag forces `f_t > delta_col`, `f_u > delta_col` via compliant lateral adjustment (`adjust()`).
2. **PR -> OP (Bottoming-out / Seating, PTG33)**:
   - Keep `f_t, f_u` below `delta_col` (**B3**).
   - Terminate when opposing axial force `f_s > delta_zero` (**A2**).

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Arm holding the peg / bolt / flange |
| `feature_t, feature_u` | `hole_pose` (`Se3Pose`) | Visually estimated hole entry pose in world frame |
| `S` | `insert_dir` (`[dx, dy, dz]`) | Unit insertion axis in world frame (default `[0, 0, -1]`) |
| $\Delta_{col}$ | `lateral_force_threshold_n` | Lateral force threshold triggering compliant adjustment (default `1.5` N) |
| $\Delta_{zero}$ | `seat_force_threshold_n` | Axial bottoming-out force threshold (default `3.0` N) |

## Recommended Subgraph State Flow

```text
insert_and_seat ──seated──▶ (release / done)
       ├──jammed──▶ abort
       └──failed──▶ abort
```
