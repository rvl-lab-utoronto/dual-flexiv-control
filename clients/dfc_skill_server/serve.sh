#!/usr/bin/env bash
# The DFC skill server, as the boot-enabled user service dfc-skill-server
# (~/.config/systemd/user/dfc-skill-server.service, WantedBy=default.target):
# it starts with the user session and comes back if it crashes. This script is a
# shortcut to that service.
#
#   serve.sh start      (re)start it on 127.0.0.1:28100
#   serve.sh stop       stop it until the next start or login
#   serve.sh status
#
# Code, interpreter, skill repository and runtime directory are set in the unit file.
set -euo pipefail
RUNTIME="${DFC_RUNTIME_DIR:-/home/flexiv/dual-flexiv-control/runtime}"
UNIT=dfc-skill-server
PORT="${DFC_SKILL_SERVER_PORT:-28100}"
LOG="$RUNTIME/skill_server/server.log"

case "${1:-status}" in
    start)
        systemctl --user daemon-reload
        systemctl --user restart "$UNIT"
        echo "skill server: (re)started $UNIT on 127.0.0.1:$PORT (log: $LOG)"
        ;;
    stop) systemctl --user stop "$UNIT" && echo "skill server: stopped" ;;
    status)
        state="$(curl -s -m 3 "http://127.0.0.1:$PORT/status" | head -c 400 || true)"
        echo "skill server: unit $(systemctl --user is-active "$UNIT" 2>/dev/null || true), ${state:-not answering}"
        ;;
    *) echo "usage: serve.sh start|stop|status" >&2; exit 2 ;;
esac
