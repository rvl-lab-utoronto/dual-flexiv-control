#!/usr/bin/env bash
# The DFC program server, as the boot-enabled user service dfc-program-server
# (~/.config/systemd/user/dfc-program-server.service, WantedBy=default.target):
# it starts with the user session and comes back if it crashes. This script is a
# shortcut to that service.
#
#   serve.sh start      (re)start it on 127.0.0.1:28100
#   serve.sh stop       stop it until the next start or login
#   serve.sh status
#
# Code, interpreter and runtime directory are set in the unit file.
set -euo pipefail
RUNTIME="${DFC_RUNTIME_DIR:-/home/flexiv/dual-flexiv-control/runtime}"
UNIT=dfc-program-server
PORT="${DFC_PROGRAM_SERVER_PORT:-28100}"
LOG="$RUNTIME/program_server/server.log"

case "${1:-status}" in
    start)
        systemctl --user daemon-reload
        systemctl --user restart "$UNIT"
        echo "program server: (re)started $UNIT on 127.0.0.1:$PORT (log: $LOG)"
        ;;
    stop) systemctl --user stop "$UNIT" && echo "program server: stopped" ;;
    status)
        state="$(curl -s -m 3 "http://127.0.0.1:$PORT/status" | head -c 300 || true)"
        echo "program server: unit $(systemctl --user is-active "$UNIT" 2>/dev/null || true), ${state:-not answering}"
        ;;
    *) echo "usage: serve.sh start|stop|status" >&2; exit 2 ;;
esac
