#!/usr/bin/env bash
# One scripted single-agent episode end to end (no model calls): the real-time server in the RoboTwin
# venv, HexaShell's client in the agent venv. Run: bash tests/sim/run_single_smoke.sh
set -euo pipefail
cd "$DAPM_ROOT"
TASK=${TASK:-find_in_bins}
TIER=${TIER:-easy}
SEED=$($ROBOTWIN_PY -c "import json, dapm_bench; print(json.load(open(dapm_bench.__path__[0] + '/seeds/$TASK.json'))['$TIER']['dev'][0])")
OUT=$(mktemp -d /tmp/dapm_single.XXXXXX)
SOCK="$OUT/sim.sock"
export HEXA_EGL_DEVICE=${HEXA_EGL_DEVICE:-1}
$ROBOTWIN_PY -m dapm_bench.sim.server --socket "$SOCK" --mode realtime --rtf 1.0 --tier "$TIER" \
  --out "$OUT/server" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
$HEXASHELL_PY -m dapm_bench.harness.run_single --task "$TASK" --seed "$SEED" --sim-socket "$SOCK" --out "$OUT/agent" \
  --set script="$DAPM_ROOT/tests/sim/scripts/smoke_single.py" --set max_turns=4 | tee "$OUT/summary.json"
wait $SERVER || true
test -f "$OUT/server/result.json" || { echo "no server result.json"; tail -30 "$OUT/server.log"; exit 1; }
ls "$OUT"/agent/*/result.json > /dev/null || { echo "no HexaShell record"; exit 1; }
echo "server: $(cat "$OUT/server/result.json" | tr -d '\n' | cut -c1-300)"
echo "SMOKE_OK $OUT"
