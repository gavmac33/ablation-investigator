#!/bin/bash
# Restart after editing app.py: stop the server, wait for the port to free up, start again.
DIR="$(cd "$(dirname "$0")" && pwd)"
"$DIR/stop.sh"; for i in $(seq 1 20); do lsof -ti tcp:8765 -sTCP:LISTEN >/dev/null || break; sleep 0.5; done
"$DIR/start.sh"
