#!/bin/bash
# Stops the Ablation Investigator server (whatever is listening on port 8765).
PIDS=$(lsof -ti tcp:8765 -sTCP:LISTEN); [ -n "$PIDS" ] && kill $PIDS && echo "stopped $PIDS" || echo "not running"
