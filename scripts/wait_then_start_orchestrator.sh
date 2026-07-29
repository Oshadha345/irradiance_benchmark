#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 3 ]]; then
  echo "usage: $0 <watch_run_dir> <tmux_target_window> <command...>" >&2
  exit 2
fi

WATCH_RUN_DIR="$1"
TMUX_TARGET_WINDOW="$2"
shift 2

required_files=(
  "best.ckpt"
  "test_metrics.json"
  "efficiency_report.json"
  "erf_overlay.png"
  "status.json"
)

run_complete() {
  local file
  for file in "${required_files[@]}"; do
    if [[ ! -f "${WATCH_RUN_DIR}/${file}" ]]; then
      return 1
    fi
  done
  return 0
}

echo "[handoff] waiting for ${WATCH_RUN_DIR} to complete before switching ${TMUX_TARGET_WINDOW}"
while ! run_complete; do
  sleep 30
done

echo "[handoff] detected completed run. Stopping ${TMUX_TARGET_WINDOW}"
tmux send-keys -t "${TMUX_TARGET_WINDOW}" C-c
sleep 5

echo "[handoff] starting: $*"
exec "$@"
