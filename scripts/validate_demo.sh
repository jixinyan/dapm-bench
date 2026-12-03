#!/usr/bin/env bash
# Validation sweep of the demo bench: run, for every not-ready tier, the step that fixes its first missing check,
# until a whole pass changes nothing (or every tier is ready). Run it inside the checkout:
#   bash scripts/validate_demo.sh [--dry-run] [--tasks "a b c"] [--steps "recheck feasible"]
# Jobs are scheduled by slots: a card hosts up to JOBS_PER_CARD sweep jobs while it has MIN_FREE_MB free; at most
# MAX_CARDS cards carry the benchmark's work (SAM3's included). Never two jobs on the same task x tier at once.
# missing check -> step:  seeds -> seeds --need 3 --merge   feasible -> feasible --record
#                         deletion -> feasible --deletion   recheck -> seeds --recheck
# A seed a recheck rejected is moved to "rejected" first, then replaced by seeds --merge (feasible follows).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

GPUS=(${GPUS:-1 3 4 6})       # cards this sweep may use; never 5 or 7 (other projects); 2 faults (2026-11-24)
MAX_CARDS=${MAX_CARDS:-4}     # distinct cards with any of the benchmark's processes at once, SAM3's card included
SAM3_CARD_IDS=${SAM3_CARD_IDS:-0}   # cards the SAM3 service holds (always counted as in use by the benchmark)
JOBS_PER_CARD=${JOBS_PER_CARD:-3}   # sweep jobs per card (each ~3 GB; more jobs only queue in the driver lock)
MIN_FREE_MB=${MIN_FREE_MB:-6000}    # free memory a card needs when a job is launched on it (jobs grow to ~3 GB)
JOB_MB=${JOB_MB:-3000}              # memory assumed taken by a job launched in the last 90 s (nvidia-smi lags)
TASKS=${TASKS:-demo}          # task names ("a b c") or a group such as demo
STEPS=${STEPS:-}              # fixing steps to run ("recheck feasible"); empty = all
MAX_IDLE_S=${MAX_IDLE_S:-7200}   # nothing running and nothing launchable for this long: abandon the pass
MAX_PASSES=${MAX_PASSES:-8}   # passes over the not-ready rows
MAX_ATTEMPTS=3                # attempts at the same missing check of a row before it is reported stuck
LOGDIR=${TMPDIR:-/tmp}
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --tasks) shift; TASKS="$1" ;;
    --steps) shift; STEPS="$1" ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
export STEPS

[ -f scripts/env.sh ] && source scripts/env.sh
STATUS_PY=${STATUS_PY:-${HEXASHELL_PY:-python3}}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

status_json() { $STATUS_PY -m dapm_bench.validate.status --tasks $TASKS --json; }

# One line per runnable step: "<task> <tier> <step>". Steps: seeds feasible deletion recheck replace.
plan() {
  status_json | $STATUS_PY -c '
import json, os, sys
from pathlib import Path
from dapm_bench.tasks import CAPABILITY
from dapm_bench.validate.feasible import START_STATE_AREAS
from dapm_bench.validate.seeds import SEEDS_DIR
steps = set(os.environ.get("STEPS", "").split())
for r in json.load(sys.stdin):
    if r["ready"]:
        continue
    first = next((m for m in r["missing"] if m != "goal"), None)
    if steps and first not in steps:
        continue          # --steps: this row waits for another pass
    if first == "deletion" and CAPABILITY.get(r["task"], "") in START_STATE_AREAS:
        continue          # P1/P2: a passive_check declaration, no run fixes it
    if first == "recheck":
        path = Path(SEEDS_DIR) / (r["task"] + ".json")
        rec = json.loads(path.read_text()).get(r["tier"], {}) if path.exists() else {}
        res = rec.get("recheck", {})
        if any(res.get(str(s), "ok") != "ok" for s in rec.get("dev", [])):
            first = "replace"
    if first:
        print(r["task"], r["tier"], first)
'
}

# Move the dev seeds a recheck rejected into "rejected" (under the seed-file lock, seeds.drop_rechecked).
drop_rechecked() {
  $STATUS_PY - "$1" "$2" <<'PY'
import sys
from dapm_bench.validate.seeds import drop_rechecked
print("moved to rejected:", drop_rechecked(*sys.argv[1:3]))
PY
}

# ---- slot scheduling -------------------------------------------------------------------------------------------
declare -A ours=() launched=() bench=() foreign=() freemb=() busy_tt=()

OUR_VENVS=${OUR_VENVS:-"$ROBOTWIN_VENV $HEXASHELL_VENV"}   # a process from one of these is the benchmark's
is_ours_pid() {
  local pid=$1 v
  for v in $OUR_VENVS; do
    grep -qaF "$v" "/proc/$pid/cmdline" "/proc/$pid/environ" 2>/dev/null && return 0
    readlink "/proc/$pid/exe" 2>/dev/null | grep -qF "$v" && return 0
  done
  return 1
}

snapshot() {      # every card's free memory and processes in two nvidia-smi calls (each takes the driver's lock,
                  # which every GPU context and render on the server also waits for); fails closed: returns 1
                  # (no launch this round) when it cannot see
  bench=(); foreign=(); freemb=()
  command -v nvidia-smi >/dev/null || return 1
  local gpus apps idx uuid free pid
  local -A card_of=()
  gpus=$(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits 2>/dev/null) || return 1
  [ -n "$gpus" ] || return 1
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
  while IFS=', ' read -r idx uuid free; do
    [ -n "${idx:-}" ] || continue
    free=$(printf '%s' "${free:-}" | tr -dc '0-9')
    freemb[$idx]=${free:-0}                              # no reading: the card is unusable this round
    card_of[$uuid]=$idx
  done <<< "$gpus"
  while IFS=', ' read -r uuid pid; do
    [ -n "${pid:-}" ] || continue
    idx=${card_of[$uuid]:-}
    [ -n "$idx" ] || continue
    if is_ours_pid "$pid"; then bench[$idx]=1; else foreign[$idx]=1; fi
  done <<< "$apps"
}

effective_free() {   # free MB of card $1 minus JOB_MB per job this sweep launched there in the last 90 s
  local g=$1 base=${freemb[$1]:-0} now t recent=0
  now=$(date +%s)
  for t in ${launched[$g]:-}; do [ $(( now - t )) -lt 90 ] && recent=$((recent+1)); done
  echo $(( base - recent * JOB_MB ))
}

cards_in_use() {     # distinct cards with one of the benchmark's processes, SAM3's, or one of this sweep's jobs
  local -A u=(); local g
  for g in "${!bench[@]}" $SAM3_CARD_IDS; do u[$g]=1; done
  for g in "${!ours[@]}"; do [ "${ours[$g]}" -gt 0 ] && u[$g]=1; done
  echo ${#u[@]}
}

pick_card() {        # print the card for the next job, or return 1: a card already in the benchmark's use first, fewest of our jobs
  local g used score best="" bestscore=9999 open=0
  [ "$(cards_in_use)" -lt "$MAX_CARDS" ] && open=1
  for g in "${GPUS[@]}"; do
    [ "${ours[$g]:-0}" -ge "$JOBS_PER_CARD" ] && continue
    [ "$(effective_free "$g")" -lt "$MIN_FREE_MB" ] && continue
    used=0
    if [ -n "${bench[$g]:-}" ] || [ "${ours[$g]:-0}" -gt 0 ] || [[ " $SAM3_CARD_IDS " == *" $g "* ]]; then used=1; fi
    # a card not yet in the benchmark's use (empty, or only foreign processes) may be opened only within the cap
    if [ "$used" = 0 ] && [ "$open" = 0 ]; then continue; fi
    score=$(( (1 - used) * 100 + ${ours[$g]:-0} ))
    [ -n "${foreign[$g]:-}" ] && score=$((score + 50))
    if [ "$score" -lt "$bestscore" ]; then best=$g; bestscore=$score; fi
  done
  [ -n "$best" ] && echo "$best"
}

claim() { ours[$1]=$(( ${ours[$1]:-0} + 1 )); launched[$1]="${launched[$1]:-} $(date +%s)"; }

command_for() {   # task tier step gpu
  case "$3" in
    seeds)    echo "CUDA_VISIBLE_DEVICES=$4 HEXA_EGL_DEVICE=$4 \$ROBOTWIN_PY -m dapm_bench.validate.seeds --task $1 --tier $2 --need 3 --merge" ;;
    feasible) echo "CUDA_VISIBLE_DEVICES=$4 HEXA_EGL_DEVICE=$4 \$HEXASHELL_PY -m dapm_bench.validate.feasible --task $1 --tier $2 --need 3 --gpu $4 --record" ;;
    deletion) echo "CUDA_VISIBLE_DEVICES=$4 HEXA_EGL_DEVICE=$4 \$HEXASHELL_PY -m dapm_bench.validate.feasible --task $1 --tier $2 --deletion --gpu $4" ;;
    recheck)  echo "CUDA_VISIBLE_DEVICES=$4 HEXA_EGL_DEVICE=$4 \$ROBOTWIN_PY -m dapm_bench.validate.seeds --task $1 --tier $2 --recheck" ;;
    replace)  echo "(drop rechecked seeds of $1 $2) && CUDA_VISIBLE_DEVICES=$4 HEXA_EGL_DEVICE=$4 \$ROBOTWIN_PY -m dapm_bench.validate.seeds --task $1 --tier $2 --need 3 --merge" ;;
  esac
}

run_step() {      # task tier step gpu
  local cmd; cmd=$(command_for "$@")
  if [ "$3" = replace ]; then drop_rechecked "$1" "$2"; cmd=${cmd#*&& }; fi
  echo "[gpu $4] $1 $2 $3: $cmd"
  eval "$cmd"
}

if [ "$DRY" = 1 ]; then
  snap_ok=1; snapshot || snap_ok=0
  echo "slots: JOBS_PER_CARD=$JOBS_PER_CARD MIN_FREE_MB=$MIN_FREE_MB MAX_CARDS=$MAX_CARDS GPUS=${GPUS[*]} SAM3 cards=$SAM3_CARD_IDS tasks=$TASKS steps=${STEPS:-all}"
  for g in "${GPUS[@]}"; do
    echo "  card $g: free ${freemb[$g]:-?} MB, bench=$([ -n "${bench[$g]:-}" ] && echo yes || echo no) foreign=$([ -n "${foreign[$g]:-}" ] && echo yes || echo no)"
  done
  if [ "$snap_ok" = 0 ]; then
    echo "  (nvidia-smi unreadable: card state ?, no slot assignment guessed)"
    exit 0
  fi
  mapfile -t remaining < <(plan)
  wave=0; n=0
  while [ ${#remaining[@]} -gt 0 ]; do
    wave=$((wave+1)); ours=(); launched=(); busy_tt=(); next=(); placed=0
    for line in "${remaining[@]}"; do
      [ -z "$line" ] && continue
      set -- $line
      if [ -n "${busy_tt[$1 $2]:-}" ]; then next+=("$line"); continue; fi   # one job per task x tier
      if ! g=$(pick_card); then next+=("$line"); continue; fi
      claim "$g"; busy_tt[$1 $2]=1; placed=$((placed+1)); n=$((n+1))
      echo "[wave $wave] [gpu $g slot ${ours[$g]}/$JOBS_PER_CARD] $1 $2 $3: $(command_for "$1" "$2" "$3" "$g")"
    done
    if [ "$placed" = 0 ]; then echo "(no slot available for ${#next[@]} rows: cap, memory or JOBS_PER_CARD)"; break; fi
    remaining=("${next[@]}")
  done
  echo "(dry run: $n steps in the first pass, $wave wave(s); a wave is what fits in the slots at once)"
  exit 0
fi

declare -A attempts=() lastlog=()
stuck=()
pass=0
while [ "$pass" -lt "$MAX_PASSES" ]; do
  pass=$((pass+1))
  before=$(status_json | md5sum)
  queue=()
  while read -r task tier step; do
    [ -z "${task:-}" ] && continue
    key="$task $tier $step"
    if [ "${attempts[$key]:-0}" -ge "$MAX_ATTEMPTS" ]; then
      [[ " ${stuck[*]:-} " == *" $key@"* ]] || stuck+=("$key@${lastlog[$key]}")
      continue
    fi
    queue+=("$key")
  done < <(plan)
  [ ${#queue[@]} -eq 0 ] && { echo "nothing left to run"; break; }
  # run the queue: launch whatever fits in the slots, reap finished jobs, until queue and running jobs are empty
  declare -A jobcard=() jobtt=()
  ours=(); busy_tt=(); progress=$(date +%s)
  while [ ${#queue[@]} -gt 0 ] || [ ${#jobcard[@]} -gt 0 ]; do
    for pid in "${!jobcard[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null
        ours[${jobcard[$pid]}]=$(( ${ours[${jobcard[$pid]}]} - 1 )); unset "busy_tt[${jobtt[$pid]}]"
        unset "jobcard[$pid]" "jobtt[$pid]"
      fi
    done
    rest=(); started=0
    snap_ok=1
    if [ ${#queue[@]} -gt 0 ]; then snapshot || { snap_ok=0; echo "nvidia-smi unreadable: no launch this round"; }; fi
    for line in "${queue[@]}"; do
      [ "$snap_ok" = 1 ] || { rest+=("$line"); continue; }
      set -- $line
      if [ -n "${busy_tt[$1 $2]:-}" ] || ! g=$(pick_card); then rest+=("$line"); continue; fi
      key="$1 $2 $3"
      attempts[$key]=$(( ${attempts[$key]:-0} + 1 ))
      log="$LOGDIR/sweep_$1_$2_p${pass}_$3.log"; lastlog[$key]=$log
      ( run_step "$1" "$2" "$3" "$g" ) > "$log" 2>&1 &
      pid=$!; claim "$g"; jobcard[$pid]=$g; jobtt[$pid]="$1 $2"; busy_tt[$1 $2]=1; started=$((started+1))
      progress=$(date +%s)
      echo "started [gpu $g slot ${ours[$g]}/$JOBS_PER_CARD] $key  log: $log"
    done
    queue=("${rest[@]}")
    [ ${#jobcard[@]} -gt 0 ] && progress=$(date +%s)
    if [ ${#queue[@]} -gt 0 ] && [ ${#jobcard[@]} -eq 0 ] && [ $(( $(date +%s) - progress )) -ge "$MAX_IDLE_S" ]; then
      echo "pass $pass abandoned: nothing running and nothing launched for ${MAX_IDLE_S}s; waiting for slots:"
      printf '  waiting for slots: %s\n' "${queue[@]}"
      queue=(); break
    fi
    if [ ${#queue[@]} -gt 0 ] || [ ${#jobcard[@]} -gt 0 ]; then
      if [ "$started" = 0 ] && [ ${#jobcard[@]} -eq 0 ]; then sleep 60; else sleep 15; fi
    fi
  done
  after=$(status_json | md5sum)
  echo "pass $pass done: ready/total = $(status_json | $STATUS_PY -c 'import json,sys; r=json.load(sys.stdin); print(sum(x["ready"] for x in r), len(r))')"
  [ "$before" = "$after" ] && { echo "no row changed in pass $pass; stopping"; break; }
done
# rows that used up their attempts without being fixed
while read -r task tier step; do
  [ -z "${task:-}" ] && continue
  key="$task $tier $step"
  if [ "${attempts[$key]:-0}" -ge "$MAX_ATTEMPTS" ] && [[ " ${stuck[*]:-} " != *" $key@"* ]]; then
    stuck+=("$key@${lastlog[$key]}")
  fi
done < <(plan)
echo "==== summary: $(status_json | $STATUS_PY -c 'import json,sys; r=json.load(sys.stdin); print(sum(x["ready"] for x in r), "of", len(r))') tiers ready after $pass pass(es)"
for e in "${stuck[@]:-}"; do [ -n "$e" ] && echo "STUCK (>= $MAX_ATTEMPTS attempts): ${e%@*}  log: ${e#*@}"; done
$STATUS_PY -m dapm_bench.validate.status --tasks $TASKS
