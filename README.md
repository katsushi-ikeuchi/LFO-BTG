# LFO — Standalone LfO Skills + Deterministic GaP v3 Runtime

Self-contained robotics research repository for **Learning-from-Observation (LfO) skill composition** with **Mobile Franka Panda + 20-DOF Robotis HX5-D20 Right Hand**, zero-oracle RGB-D perception, and deterministic GaP v3 DAG execution.

## Paper
- **LFO-BTG: A Symbolic Connection Approach for Decoupling Probabilistic VLM Planning and Execution via First-Principles Skills and Typed Behavior Trees**  
  Yoshihiro Sato, Sunhwi Kang, and Katsushi Ikeuchi  
  📄 [Paper PDF (`docs/2026-12-30-LFO_BTG.pdf`)](docs/2026-12-30-LFO_BTG.pdf)

## Robots
| Robot Name | Embodiment | Environments |
|---|---|---|
| **Bellevue** | Single-arm Franka Panda + Parallel Gripper on mobile base | `examples/lfo_verify/mobile_franka_env.py` (`BellevueEnv`), `examples/lfo_verify/two_desk_mobile_env.py` (`BellevueTwoDeskEnv`) |
| **Redmond** | Dual-arm Kawada NEXTAGE upper body + SEED-Noid 4-wheel lifter + mirrored L/R 20-DOF Robotis HX5-D20 hands | `examples/lfo_verify/nextage_seednoid_env.py`, `examples/lfo_verify/redmond_tshirt_env.py` |

## Architecture Philosophy
- **Offline Plane (Synthesis & Debugging)**: General coding agents (e.g., **Gemini / Antigravity**) read `lfo_skills/*/SKILL.md`, compose `workflow.json`, and debug with camera images and `dag_trace.json`.
- **Online Plane (Deterministic Execution)**: Lightweight `gap` runtime executes validated `workflow.json` deterministically with **zero LLM calls at runtime**, explicit error recovery (`abort -> open_gripper / go_home`), and full per-node audit logs.

## Repository Layout
```text
LFO/
├── lfo_skills/          # 14 verified LfO skill bundles (14/14 PASS)
│   └── skills/
│       ├── lfo-grasp-hx5/          # 20-DOF 5-finger SAC grasp (active_size.zip)
│       ├── lfo-align-peg-camera/   # Zero-oracle orthogonal plane-fit visual servoing
│       ├── lfo-insert-nc-pr/       # Force-guided spiral-probe insertion
│       └── lfo-move-dx/dy/dz, lfo-bring-nc-nc, lfo-pick-pc-nc, ...
├── examples/lfo_verify/ # Simulation environments & GaP v3 workflow runners
├── assets/panda_hx5/    # Robotis HX5-D20 + Franka custom wrist-camera URDF & STL meshes
├── models/              # Trained SAC grasp policy weights (active_size.zip)
├── docs/                # Project paper (2026-12-30-LFO_BTG.pdf) & slides/ (.pptx decks)
├── gap/ & gap-core/     # Lightweight GaP v3 runtime & core contracts
└── third_party/         # Local robosuite (gitignored, installed editable in .venv)
```

## Quickstart

### 1. Validate all 14 LfO skills and workflow graph
```bash
cd LFO-BTG
GAP_SKILLS_PATH=$PWD/lfo_skills .venv/bin/gap skills check
GAP_SKILLS_PATH=$PWD/lfo_skills .venv/bin/gap run --validate-only examples/lfo_verify/graph_two_desk_hx5_peg_in_hole
```

### 2. Run Two-Desk Mobile Franka + HX5-D20 Peg-in-Hole (Zero-Oracle)
```bash
# Nominal box (0 cm, 0 deg)
MUJOCO_GL=egl GAP_SKILLS_PATH=$PWD/lfo_skills \
  .venv/bin/python examples/lfo_verify/run_gap_two_desk_hx5_peg_in_hole.py

# Perturbed box (shifted -1 cm in X, rotated -5 deg yaw)
MUJOCO_GL=egl GAP_SKILLS_PATH=$PWD/lfo_skills \
  .venv/bin/python examples/lfo_verify/run_gap_two_desk_hx5_peg_in_hole.py \
  --box-dx -0.01 --box-yaw -5.0
```

### 3. Reproducible Legacy Environments
- Standard Panda 2-desk (30×30×120 mm peg → 31 mm hole): `examples/lfo_verify/run_gap_two_desk_peg_in_hole.py`
- Standard Panda 1-desk peg-in-hole: `examples/lfo_verify/run_gap_peg_in_hole.py`
- Mobile Franka base motion test: `examples/lfo_verify/run_gap_mobile_franka.py`
- Grasp-wipe-return task: `examples/lfo_verify/run_gap_grasp_wipe_return.py`

## Attribution
- `gap/` and `gap-core/` are adapted from [graph-as-policy](https://github.com/graph-robots/graph-as-policy) (Apache-2.0).
- `third_party/robosuite/` is from [robosuite](https://github.com/ARISE-Initiative/robosuite) (MIT).
- `assets/panda_hx5/` URDF/STL meshes and `models/active_size.zip` originate from Robotis HX5-D20 / CALVIN integration.
