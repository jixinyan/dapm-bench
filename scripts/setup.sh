#!/usr/bin/env bash
# One-time, idempotent setup of the run environment (re-run it at will):
#   1. the simulator's virtual environment (RoboTwin's runtime, cuRobo, the assets),
#      with its environment and data outside the checkout ($ROBOTWIN_VENV, $ROBOTWIN_DATA)
#   2. the agents' virtual environment ($AGENT_VENV) and pytest
# BASE_PY: the CPython 3.11 to build them from (default: python3.11 on PATH).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
log() { printf '[setup] %s\n' "$*"; }

BASE_PY="${BASE_PY:-$(command -v python3.11 || true)}"
[ -x "$BASE_PY" ] || { log "set BASE_PY to a CPython 3.11"; exit 2; }
[ -f "$HEXASHELL_ROOT/scripts/setup/setup_robotwin.sh" ] || { log "no agent runtime: git submodule update --init"; exit 2; }

log "simulator venv $ROBOTWIN_VENV (data $ROBOTWIN_DATA)"
( cd "$HEXASHELL_ROOT" && BASE_PY="$BASE_PY" VENV="$ROBOTWIN_VENV" DATA="$ROBOTWIN_DATA" \
    bash scripts/setup/setup_robotwin.sh )
"$ROBOTWIN_PY" -m pip install -q pytest

if [ ! -x "$AGENT_PY" ]; then
  log "agent venv $AGENT_VENV"
  "$BASE_PY" -m venv "$AGENT_VENV"
fi
"$AGENT_PY" -m pip install -q -r "$HEXASHELL_ROOT/requirements.txt" pytest
log "done: source scripts/env.sh"
