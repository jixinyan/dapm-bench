# The run-time environment; source it (from anywhere: it finds the checkout). Paths outside the checkout (the
# virtual environments, the RoboTwin assets, the SAM3 checkpoint) live under $DAPM_WS; override any of them before
# sourcing.
DAPM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DAPM_ROOT
export HEXASHELL_ROOT="${HEXASHELL_ROOT:-$DAPM_ROOT/third_party/hexashell}"
export DAPM_WS="${DAPM_WS:-$HOME/.dapm-bench}"

# Python environments: the simulator (RoboTwin's runtime, cuRobo, the assets) and the agents
export ROBOTWIN_VENV="${ROBOTWIN_VENV:-$DAPM_WS/venvs/robotwin}"
export ROBOTWIN_DATA="${ROBOTWIN_DATA:-$DAPM_WS/data/robotwin}"
export ROBOTWIN_PY="$ROBOTWIN_VENV/bin/python"
export AGENT_VENV="${AGENT_VENV:-$DAPM_WS/venvs/agent}"
export AGENT_PY="$AGENT_VENV/bin/python"

# the SAM3 service (agents that segment pictures): its Python, checkpoint, port and start script
export SAM3_PYTHON="${SAM3_PYTHON:-python}"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$DAPM_WS/checkpoints/sam3/sam3.pt}"
export SAM3_PORT="${SAM3_PORT:-18300}"
export SAM3_URL="http://127.0.0.1:$SAM3_PORT"
export SAM3_SERVICE="$HEXASHELL_ROOT/scripts/sam3_service.sh"

# what the agent runtime's own scripts read
export HEXASHELL_ENV="$DAPM_ROOT/scripts/env.sh"
export HEXASHELL_PYTHON="$AGENT_PY"
export HEXASHELL_ROBOTWIN_PYTHON="$ROBOTWIN_PY"
export HEXASHELL_ROBOTWIN_ENV="$ROBOTWIN_DATA/env.sh"

# the simulator's asset paths and Vulkan driver (written by setup_robotwin.sh's env stage)
# shellcheck disable=SC1091
[ -f "$ROBOTWIN_DATA/env.sh" ] && source "$ROBOTWIN_DATA/env.sh"

# GPU cards: the validation pipeline's candidates (default card 0), and cards never to use (faulty, or another
# project's)
export DAPM_GPUS="${DAPM_GPUS:-0}"
export DAPM_GPUS_AVOID="${DAPM_GPUS_AVOID:-}"

# a bare `nvidia-smi > /dev/null` (SAPIEN's driver check) is answered without a GPU query (scripts/shim)
case ":$PATH:" in *":$DAPM_ROOT/scripts/shim:"*) ;; *) export PATH="$DAPM_ROOT/scripts/shim:$PATH" ;; esac

export PYTHONPATH="$DAPM_ROOT:$HEXASHELL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
