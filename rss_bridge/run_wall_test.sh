#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

WALL_H="${1:-1.20}"
OUT_MP4="${2:-${REPO_ROOT}/outputs/redmond_rss_gap_handover_wall.mp4}"
PORT="${PORT:-18766}"

RSS_PY="${RSS_PY:-/home/ikeuchi/UCB/robosimstudio_RFA/.venv/bin/python}"
GAP_PY="${GAP_PY:-${REPO_ROOT}/.venv/bin/python}"
LOG_FILE="${REPO_ROOT}/outputs/rss_handover_wall.log"

mkdir -p "${REPO_ROOT}/outputs"

if [ ! -f "${SCRIPT_DIR}/generated_assets/redmond_hx5_mobile.xml" ]; then
  echo "[rss_bridge] Generating 4-DOF mobile Redmond MJCF..."
  "${GAP_PY}" "${SCRIPT_DIR}/export_redmond_mjcf.py"
  "${GAP_PY}" "${SCRIPT_DIR}/make_mobile_redmond_mjcf.py"
fi

"${RSS_PY}" "${SCRIPT_DIR}/rss_two_desk_server.py" \
  --port "${PORT}" --mode handover \
  --wall-size 0.10 0.70 "${WALL_H}" \
  > "${LOG_FILE}" 2>&1 &
SRV_PID=$!
trap 'kill "${SRV_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 90); do
  if grep -q "Ready (handover" "${LOG_FILE}" 2>/dev/null; then
    break
  fi
  sleep 1
done

"${GAP_PY}" "${SCRIPT_DIR}/run_gap_client.py" \
  --port "${PORT}" \
  --graph examples/lfo_verify/graph_nextage_seednoid_handover_wall \
  --video "${OUT_MP4}"
