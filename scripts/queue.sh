#!/usr/bin/env bash
# A queue of measurement runs on a ZJU GPU server (docs/DEPLOY.md). Add runs whenever; workers take
# them in order, each running scripts/measure.sh with the job's settings, and stop when the queue is
# empty, so nothing waits idle on a shared machine. measure.sh claims free cards and gives them back,
# and keeps two runs of one model off one answer cache, so several workers can share the server.
#
#   bash scripts/queue.sh add LADDER=qwen35-9b-fp8 GATES=rules-llm,llm-judge   # lists take commas
#   bash scripts/queue.sh add --name neg DATASET=fsdb-dev-negation GATES=rules-llm-judged-and
#   bash scripts/queue.sh add --name dev LADDER=qwen38-27b-fp8 AGENT=fsdb AGENT_FAMILIES=FL,DQ AGENT_SESSIONS=1
#   bash scripts/queue.sh add --name teach LADDER=qwen35-4b TEACH=compiler,judge
#   bash scripts/queue.sh list
#   bash scripts/queue.sh start 2      # two workers in tmux (dmgate-queue-1 and -2): two runs at once
#   bash scripts/queue.sh cancel <id>  # a job still waiting
#   bash scripts/queue.sh work         # one worker in this shell (what start runs in tmux)
#
# A job is a file of settings in $DATA/queue/pending/. A worker takes one by moving it to running/,
# which only one worker can do, and then to done/ or failed/ with the run's name; the run's output
# is in $DATA/queue/logs/<id>.log and its results where measure.sh always puts them. A run of a taught model
# (TAUGHT=t2) waits while the job that trains it (TRAIN=t2, the same rung) is still waiting or running; the
# worker takes the next job meanwhile, or checks again every minute, holding no card.
set -uo pipefail

# shellcheck source=server_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/server_env.sh"
Q="${QUEUE_DIR:-$DATA/queue}"
MEASURE="${MEASURE:-$ROOT/scripts/measure.sh}"
SETTINGS=" LADDER DATASET GATES SESSIONS LLM_TASKS SAMPLE DRY_RUN GPUS TP WORKERS GPU_WAIT_MINUTES STARTS READY_MINUTES MAX_LEN GPU_UTIL AGENT AGENT_FAMILIES AGENT_PROMPTS AGENT_SESSIONS REASONING_PARSER TEACH TEACH_SAMPLES TEACH_FAMILIES TRAIN TRAIN_DATA TRAIN_CARDS TRAIN_ARGS TAUGHT "
LISTS=" LADDER GATES "  # written with commas on the command line, passed to measure.sh with spaces
MAX_WORKERS=4
QUEUE_POLL="${QUEUE_POLL:-60}"  # seconds between looks when every waiting job waits for a training
mkdir -p "$Q"/pending "$Q"/running "$Q"/done "$Q"/failed "$Q"/logs

die() { echo "queue: $*" >&2; exit 1; }
say() { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*"; }
commit() { git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown; }

# valid KEY VALUE: a setting measure.sh knows, with a plain value (letters, digits and . _ , / -)
valid() { [[ "$SETTINGS" == *" $1 "* && "$2" =~ ^[A-Za-z0-9._,/-]*$ ]]; }

add() {
  local name="" lines=() key value
  while (($#)); do
    case "$1" in
      --name) [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9._-]+$ ]] || die "--name takes letters, digits and . _ -"
              name="$2"; shift 2 ;;
      *=*) key="${1%%=*}" value="${1#*=}"
           valid "$key" "$value" || die "not a setting measure.sh takes, or not a plain value: $1 (settings:$SETTINGS)"
           lines+=("$key=$value"); shift ;;
      *) die "write settings as KEY=VALUE: $1" ;;
    esac
  done
  local id file
  id="$(date +%Y%m%d-%H%M%S-%3N)${name:+-$name}"
  file="$Q/pending/$id.job"
  {
    echo "# queued: $(date -Iseconds) at commit $(commit)"
    printf '%s\n' "${lines[@]}"
  } >"$Q/pending/.$id.tmp" && mv "$Q/pending/.$id.tmp" "$file"  # whole, or not at all
  echo "queued $id: ${lines[*]:-the default run}"
}

# move FILE DIR: mv, tried again while the file is still there (a scanner may hold a new file for a
# moment, on Windows). Fails at once when the file is gone: another worker moved it.
move() {
  local tries
  for tries in 1 2 3 4 5; do
    mv "$1" "$2/" 2>/dev/null && return 0
    [[ -e "$1" ]] || return 1
    sleep 1
  done
  return 1
}

setting() { sed -n "s/^$2=//p" "$1" 2>/dev/null | tail -n 1; }  # JOB KEY: the job's value, or nothing

# ready JOB: false while a job that trains the model it measures is waiting or running. A training that
# failed leaves it ready: measure.sh then finds no weights, and the job fails too.
ready() {
  local tag rung f
  tag="$(setting "$1" TAUGHT)"
  [[ -n "$tag" ]] || return 0
  for f in "$Q"/pending/*.job "$Q"/running/*.job; do
    [[ -e "$f" && "$(setting "$f" TRAIN)" == "$tag" ]] || continue
    for rung in $(setting "$1" LADDER | tr ',' ' '); do
      [[ ",$(setting "$f" LADDER)," == *",$rung,"* ]] && return 1
    done
  done
  return 0
}

# take: move the oldest job that is ready to running/ and print its path; 1 when none is left, 2 when those
# left wait for a training.
# Workers take jobs one at a time, behind a lock made with mkdir, which is atomic everywhere: mv is
# an atomic rename on the servers, but under Git Bash on Windows two workers' mv of one file can
# both succeed, and the job then runs twice.
take() {
  local f lock="$Q/.take.lock" waited=0 job="" later=0
  until mkdir "$lock" 2>/dev/null; do
    ((++waited > 300)) && { echo "queue: $lock held for 5 minutes; remove it if no worker is taking a job" >&2; return 1; }
    sleep 1
  done
  for f in "$Q"/pending/*.job; do
    [[ -e "$f" ]] || break
    ready "$f" || { later=1; continue; }
    move "$f" "$Q/running" && { job="$Q/running/${f##*/}"; break; }
  done
  rmdir "$lock"
  [[ -n "$job" ]] && { echo "$job"; return 0; }
  ((later)) && return 2
  return 1
}

run_job() {  # job slot
  local job="$1" slot="$2" id log key value env=() status run note=""
  id="$(basename "$job" .job)"
  log="$Q/logs/$id.log"
  while IFS='=' read -r key value; do
    [[ -z "$key" || "$key" == \#* ]] && continue
    valid "$key" "$value" || { echo "bad setting $key=$value" >"$log"; env=(); status=2; break; }
    [[ "$LISTS" == *" $key "* ]] && value="${value//,/ }"
    env+=("$key=$value")
  done <"$job"
  # A port of the worker's own (ten apart per worker), the first one free: two runs' model servers never meet.
  local port=$((PORT + 10 * slot))
  while port_in_use "$port"; do port=$((port + 1)); done
  local queued_at
  queued_at="$(sed -n 's/^# queued: .* at commit //p' "$job")"
  [[ -n "$queued_at" && "$queued_at" != "$(commit)" ]] && note="the code changed since it was queued ($queued_at -> $(commit))"
  echo "# started: $(date -Iseconds) at commit $(commit), port $port${note:+; $note}" >>"$job"
  say "worker $slot: $id: ${env[*]:-the default run}"
  if [[ "${status:-}" != 2 ]]; then
    env "${env[@]}" PORT="$port" bash "$MEASURE" >"$log" 2>&1
    status=$?
  fi
  run="$(sed -n 's/^run: //p' "$log" | head -n 1)"
  local problems
  problems="$(grep -cE "FAILED|, skipped$|exited while starting|did not answer within|^bad setting" "$log")"
  {
    echo "# finished: $(date -Iseconds), exit $status, run ${run:-none}"
    grep -q "got no answer from the server" "$log" && echo "# note: some requests got no answer (see the log)"
  } >>"$job"
  if [[ "$status" == 0 && "$problems" == 0 ]]; then
    move "$job" "$Q/done"
    say "worker $slot: $id done: run ${run:-none}"
  else
    move "$job" "$Q/failed"
    say "worker $slot: $id FAILED (exit $status, $problems problems): see $log"
  fi
}

work() {  # slot
  local slot="${1:-0}" job
  [[ "$slot" =~ ^[0-9]+$ ]] || die "a worker's slot is a number"
  while :; do
    job="$(take)"
    case $? in
      0) run_job "$job" "$slot" ;;
      2) sleep "$QUEUE_POLL" ;;
      *) break ;;
    esac
  done
  say "worker $slot: the queue is empty, stopping"
}

start() {  # number of workers
  local n="${1:-1}" i
  [[ "$n" =~ ^[0-9]+$ ]] && ((n >= 1 && n <= MAX_WORKERS)) || die "start 1 to $MAX_WORKERS workers"
  command -v tmux >/dev/null || die "tmux is missing: run 'bash scripts/queue.sh work' in a shell that stays open"
  for ((i = 1; i <= n; i++)); do
    if tmux has-session -t "dmgate-queue-$i" 2>/dev/null; then
      echo "worker $i is already running (tmux attach -t dmgate-queue-$i to watch)"
      continue
    fi
    # A running tmux server gives new sessions its own environment, not ours: name the places.
    tmux new-session -d -s "dmgate-queue-$i" \
      "DATA='$DATA' QUEUE_DIR='$Q' MEASURE='$MEASURE' bash '$ROOT/scripts/queue.sh' work $i 2>&1 | tee -a '$Q/logs/worker-$i.log'"
    echo "worker $i started (tmux attach -t dmgate-queue-$i to watch; Ctrl+B then D to leave)"
  done
}

show() {  # state [how many, newest first]
  local state="$1" limit="${2:-0}" files=() f
  for f in "$Q/$state"/*.job; do [[ -e "$f" ]] && files+=("$f"); done
  echo "== $state (${#files[@]})"
  ((limit > 0 && ${#files[@]} > limit)) && files=("${files[@]: -$limit}") && echo "   (the last $limit)"
  for f in "${files[@]}"; do
    printf '   %s  %s\n' "$(basename "$f" .job)" "$(grep -v '^#' "$f" | paste -sd' ' -)"
    sed -n 's/^# \(finished\|note\): /     /p' "$f"
  done
}

list() {
  show running
  show pending
  show failed 5
  show done 5
  local workers
  workers="$(tmux ls 2>/dev/null | grep -o '^dmgate-queue-[0-9]*' | paste -sd' ' -)"
  echo "== workers: ${workers:-none}"
}

cancel() {  # id
  [[ $# -eq 1 && "$1" =~ ^[A-Za-z0-9._-]+$ ]] || die "cancel takes one job id (see list)"
  if [[ -f "$Q/pending/$1.job" ]]; then
    rm "$Q/pending/$1.job" && echo "cancelled $1"
  elif [[ -f "$Q/running/$1.job" ]]; then
    die "$1 is running: its worker's tmux session can stop it (tmux attach, then Ctrl+C)"
  else
    die "no waiting job $1"
  fi
}

command="${1:-list}"
shift || true
case "$command" in
  add) add "$@" ;;
  list) list ;;
  start) start "$@" ;;
  work) work "$@" ;;
  cancel) cancel "$@" ;;
  *) die "commands: add, list, start, work, cancel (see the top of scripts/queue.sh)" ;;
esac
