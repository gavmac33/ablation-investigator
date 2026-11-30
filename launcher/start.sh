#!/bin/bash
# Ablation Investigator launcher. Edit freely: the Desktop app just runs this file.
# Starts the server if it isn't running (doing first-time setup if needed), then opens the page.
PROJ="${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}"
PORT=8765; URL="http://127.0.0.1:$PORT"
LOG="$PROJ/out/investigator.log"
mkdir -p "$PROJ/out"; exec >>"$PROJ/out/launcher.log" 2>&1; echo "--- launcher $(date)"; set -x
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
notify(){ osascript -e "display notification \"$1\" with title \"Ablation Investigator\"" >/dev/null 2>&1; }
alert(){ osascript -e "display alert \"Ablation Investigator\" message \"$1\"" >/dev/null 2>&1; }
up(){ curl -s -m 2 "$URL/calib" >/dev/null; }

if ! up; then
  cd "$PROJ" || { alert "Project folder $PROJ not found."; exit 1; }
  mkdir -p out
  command -v uv >/dev/null || { alert "uv is not installed. Run: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
  if [ ! -d .venv ]; then notify "First run: installing Python packages…"; uv sync >>"$LOG" 2>&1 || { alert "uv sync failed. See $LOG"; exit 1; }; fi
  if [ ! -s investigator/calib.json ]; then notify "First run: calibrating the refusal direction…"; uv run python investigator/calibrate.py >>"$LOG" 2>&1 || { alert "Calibration failed. See $LOG"; exit 1; }; fi
  notify "Loading the model (about 10 seconds)…"
  echo "=== start $(date) ===" >>"$LOG"
  nohup uv run python investigator/app.py --no-open >>"$LOG" 2>&1 &
  disown
  for i in $(seq 1 120); do up && break; sleep 1; done
  up || { alert "The server didn't start within 2 minutes. Opening the log."; open -a Console "$LOG"; exit 1; }
fi
if [ -d "/Applications/Google Chrome.app" ]; then
  open -na "Google Chrome" --args --app="$URL" --new-window
else
  open "$URL"
fi
