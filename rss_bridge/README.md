# RSS Bridge (`rss_bridge/`)

RoboSimStudio (RSS) physics backend bridge for executing unmodified **LfO-BTG** GaP workflows (`gap.execute(workflow.json, conn, skills=[repo / "lfo_skills"])`) without modifying existing MuJoCo workflows or canonical `lfo_skills/`.

## Architecture
- **Server (`rss_two_desk_server.py`)**: Runs in the independent **RSS `.venv`** (e.g. `RSS_PY=/path/to/robosimstudio_RFA/.venv/bin/python`) and exposes the GaP `ToolRegistry` over localhost HTTP JSON-RPC.
- **Client (`run_gap_client.py`)**: Runs in the **LFO-BTG `.venv`** and executes any `examples/lfo_verify/graph_*/workflow.json` against the RSS server.
- **4-DOF Mobile Redmond Model (`export_redmond_mjcf.py` + `make_mobile_redmond_mjcf.py`)**: Generates `generated_assets/redmond_hx5_mobile.xml` (`base_slide_x`, `base_slide_y`, `base_slide_z`, `base_yaw`) locally (auto-ignored by `.gitignore`).

## Quickstart

### 1. Build the 4-DOF Mobile Redmond MJCF (first time only)
```bash
.venv/bin/python rss_bridge/export_redmond_mjcf.py
.venv/bin/python rss_bridge/make_mobile_redmond_mjcf.py
```

### 2. Run Wall-Avoiding Bimanual Handover + Insertion
```bash
# 70 cm wall (overhead clearance route)
bash rss_bridge/run_wall_test.sh 0.70 outputs/redmond_rss_gap_handover_wall70.mp4

# 120 cm wall (4-DOF mobile base yaw angled approach + side-camera recording)
bash rss_bridge/run_wall_test.sh 1.20 outputs/redmond_rss_gap_handover_wall120.mp4
```
Override the RSS Python interpreter if installed elsewhere:
```bash
RSS_PY=/path/to/robosimstudio/.venv/bin/python bash rss_bridge/run_wall_test.sh 1.20
```

### 3. Run Standard Unmodified Workflows via RSS
```bash
# Terminal 1 (RSS .venv):
/home/ikeuchi/UCB/robosimstudio_RFA/.venv/bin/python rss_bridge/rss_two_desk_server.py --port 18765 --mode handover

# Terminal 2 (LFO-BTG .venv):
.venv/bin/python rss_bridge/run_gap_client.py \
  --port 18765 \
  --graph examples/lfo_verify/graph_nextage_seednoid_handover \
  --video outputs/redmond_rss_gap_handover.mp4
```
For single-arm peg-in-hole, use `--mode single` on the server and `--graph examples/lfo_verify/graph_two_desk_hx5_peg_in_hole` on the client.
