#!/usr/bin/env bash
# Dev dashboard with auto-reload.
#
# Restarts `dfc-dashboard` whenever a .py under src/ changes. A full process restart
# is used deliberately: the dashboard holds long-lived objects (the viewer services,
# the run registry, the daemon link) and background threads that do not hot-swap.
# The session daemon runs detached, so it survives these restarts.
#
# Usage:   scripts/dev_dashboard.sh [extra dfc-dashboard args]
# Stop:    Ctrl-C (or kill the watchmedo process)
set -euo pipefail

# Conda env that has watchdog (watchmedo) + this package installed (-e).
ENV_BIN="${DFC_ENV_BIN:-/home/flexiv/miniforge3/envs/dual-flexiv-control/bin}"
cd "$(dirname "$0")/.."

echo "[dev] watching src/dual_flexiv_control for *.py changes -> restart dfc-dashboard"
exec "$ENV_BIN/watchmedo" auto-restart \
  --directory=./src/dual_flexiv_control \
  --pattern='*.py' \
  --ignore-patterns='*/__pycache__/*;*.pyc' \
  --recursive \
  --debounce-interval=1 \
  --signal=SIGTERM \
  --kill-after=4 \
  -- "$ENV_BIN/dfc-dashboard" "$@"
