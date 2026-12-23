# LFO-BTG Skill Library (`lfo_skills/`)

Canonical GaP (`gap.execute(workflow.json, conn, skills=[repo / "lfo_skills"])`) skill library for Learning-from-Observation (LfO) manipulation and mobile-manipulation tasks.

## 1. Door-Opening Macro-Skills (New — Zero-Oracle, Width-Agnostic)

| Skill | Entrypoint | Summary |
|---|---|---|
| [`lfo-locate-and-rotate-door-handle`](skills/lfo-locate-and-rotate-door-handle/SKILL.md) | `scripts/locate_and_rotate_door_handle.py` | Onboard `head_cam` RGB-D + color-free GroundingDINO (`"door handle."`, `threshold=0.35`) → base/arm alignment (`arm_id=0/1`) → `lfo-grasp-passive-form-hx5` (RSS-trained 4-finger core hook) → `lfo-rotate-or-rv` circular-arc lever unlatch. |
| [`lfo-pull-hinged-door-arc`](skills/lfo-pull-hinged-door-arc/SKILL.md) | `scripts/pull_hinged_door_arc.py` | Width-agnostic, zero-oracle closed-loop B3 tangent tracking + whole-body `robot.servol(pose=..., base_delta=...)` base follow. Supports both **inward pull** (`swing_dir=-1`) and **outward push** (`swing_dir=+1`) with normal-retract + vertical-lift release. |

### Verified Reference Workflows
- Single-door macro verification: `examples/lfo_verify/graph_apt_locate_and_rotate_door_handle/workflow.json`
- Pull-arc verification: `examples/lfo_verify/graph_apt_open_door_arc/workflow.json`
- Living-Dining → Entrance E2E: `examples/lfo_verify/graph_apt_open_door_arc_to_entrance/workflow.json`
- Entrance outward exit (right/left hand): `examples/lfo_verify/graph_apt_exit_entrance_door/workflow.json`
- **Full continuous Living-Dining → Outdoor E2E**: `examples/lfo_verify/graph_apt_ld_to_outdoor_e2e/workflow.json` (`door_ld=87.7°`, `door_ent=93.0°`, `reward=1.0`, arrival error `20.9 mm`, all hallway side doors `0.0`).

## 2. Grasp Skills (HX5-D20)
- `lfo-grasp-active-force-hx5` — RSS-trained Active-force precision pinch (`models/hx5_rss_active_force.npz`)
- `lfo-grasp-passive-force-hx5` — RSS-trained Passive-force lateral power grasp (`models/hx5_rss_passive_force.npz`)
- `lfo-grasp-passive-form-hx5` — RSS-trained Passive-form / Lazy door-lever core hook (`models/hx5_rss_passive_form.npz`)
- `lfo-grasp-hx5`, `lfo-grasp-axial-hx5`, `lfo-handover-hx5`

## 3. Atomic Motion, Perception & Manipulation Skills
- **Mobile Base**: `lfo-move-dx`, `lfo-move-dy`, `lfo-move-dz`, `lfo-rotate-dt`
- **Arm / Contact / Assembly**: `lfo-bring-nc-nc`, `lfo-pick-pc-nc`, `lfo-place-nc-pc`, `lfo-draweropen-op-pr`, `lfo-draweradjust-pr-pr`, `lfo-drawerclose-pr-op`, `lfo-insert-nc-pr`, `lfo-extract-pr-nc`, `lfo-rotate-or-rv`, `lfo-rotate-rv-rv`, `lfo-rotate-rv-or`, `lfo-wipe-pc1-pc1`
- **Perception**: `lfo-align-peg-camera`, `lfo-inspect-hand-camera`, `lfo-perceive-end-wrist-cam`
