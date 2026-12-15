#!/usr/bin/env bash
# The measurement run on the ZJU GPU server (docs/DEPLOY.md). For each rung of the model ladder:
# claim free cards, serve the model with vLLM, wait until ready, measure the LLM layer
# (dmgate-llm-eval: compiler, sensitivity, references) and the whole gate on the FS/DB dev probes
# (rules-llm-judged-nonrecord-refs-recheck-labels, then rules-llm, the compiled contract alone, its ablation),
# stop the server and give the cards back. One rung failing does not stop the next. Results, logs
# and the answer cache stay under the repository; a tarball collects them for copying home.
#
#   bash scripts/measure.sh                          # the default ladder
#   LADDER="qwen35-4b" bash scripts/measure.sh       # one rung
#   LADDER="qwen38-27b-fp8" bash scripts/measure.sh  # the 27B, on the two cards its rung asks for
#   GPUS=3 bash scripts/measure.sh                   # this card, instead of the first free one
#   DATASET=fsdb-dev-negation bash scripts/measure.sh  # another probe set (the LLM evaluation is skipped)
#   GATES="rules-llm rules-llm-judged llm-judge" bash scripts/measure.sh  # E1: A, B and C
#   SESSIONS=results/<run>/qwen38-27b-fp8/sessions.jsonl bash scripts/measure.sh  # ... and on recorded agent sessions
#   DATASET=none SESSIONS=... bash scripts/measure.sh  # only on the sessions
#   DRY_RUN=1 SAMPLE=150 bash scripts/measure.sh     # no GPU: a stub server stands in for vLLM
#
# M6's agent sessions run the same way, instead of the measurement (the gate then runs offline):
#   LADDER=qwen38-27b-fp8 AGENT=fsdb AGENT_FAMILIES=FL,DQ AGENT_SESSIONS=1 bash scripts/measure.sh
#   LADDER=qwen38-27b-fp8 AGENT=pilot bash scripts/measure.sh   # AmPermBench's pilot (8 prompts)
#   LADDER=qwen38-27b-fp8 AGENT=main bash scripts/measure.sh    # the main run: a clean checkout only
#
# P4's answers to teach from, also instead of the measurement (dmgate.teach.collect), on the gate's own
# server settings, so each request's usual answer is the gate's:
#   LADDER="qwen35-4b qwen35-9b-fp8" TEACH=compiler,judge bash scripts/measure.sh
#   LADDER=qwen38-27b-fp8 TEACH=compiler,judge TEACH_SAMPLES=4 bash scripts/measure.sh
#
# P4's training (dmgate.teach.train, LoRA merged into the weights), also instead of the measurement: no
# model server, the training set <rung>.jsonl from TRAIN_DATA, the taught model saved beside the untaught
# one as <weights>-dmgate-<tag>. TAUGHT=<tag> then measures the taught models like any rung:
#   LADDER=qwen35-4b TRAIN=t1 TRAIN_DATA=results/<x>/train-data bash scripts/measure.sh
#   LADDER=qwen35-9b-fp8 TRAIN=t1 TRAIN_CARDS=4 TRAIN_DATA=... bash scripts/measure.sh  # on four cards at once
#   LADDER="qwen35-4b qwen35-9b-fp8" TAUGHT=t1 DATASET=fsdb-held-out bash scripts/measure.sh
set -uo pipefail

# shellcheck source=server_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/server_env.sh"
PYTHON="${PYTHON:-$ENV/bin/python}"
VLLM="${VLLM:-$(dirname "$PYTHON")/vllm}"
LADDER="${LADDER:-qwen35-4b qwen35-9b-fp8}"
DATASET="${DATASET:-fsdb-dev-probes}"   # the gate's probes; dmgate-llm-eval measures the base prompts only
GATES="${GATES:-rules-llm-judged-nonrecord-refs-recheck-labels rules-llm}"  # harness gates to run, in order, against one model server: the gate, then A
SESSIONS="${SESSIONS:-}"          # recorded agent sessions (a sessions.jsonl): also run every gate over them
LLM_TASKS="${LLM_TASKS:-compiler,sensitivity,references}"  # dmgate-llm-eval's tasks
SAMPLE="${SAMPLE:-}"              # about this many probes (every k-th); empty = all. Never for reported numbers.
DRY_RUN="${DRY_RUN:-0}"
GPUS="${GPUS:-auto}"              # auto = the first free cards; or a list such as 0,1
TP="${TP:-}"                      # cards per model (tensor parallelism); empty = what the rung asks for
WORKERS="${WORKERS:-16}"          # questions in flight at once; vLLM batches them on the card
GPU_WAIT_MINUTES="${GPU_WAIT_MINUTES:-120}"
STARTS="${STARTS:-10}"            # tries to start the model when its cards fill up meanwhile (another job)
READY_MINUTES="${READY_MINUTES:-20}"
AGENT="${AGENT:-}"                    # fsdb, pilot or main: record agent sessions (dmgate-agent) instead
AGENT_FAMILIES="${AGENT_FAMILIES:-}"  # fsdb: family codes, e.g. FL,DQ (default all)
AGENT_PROMPTS="${AGENT_PROMPTS:-}"    # only these prompt ids (comma-separated)
AGENT_SESSIONS="${AGENT_SESSIONS:-4}" # sessions per prompt (M6 position 4c)
REASONING_PARSER="${REASONING_PARSER:-qwen3}"  # the agent thinks; vLLM returns the thinking apart
TEACH="${TEACH:-}"                    # compiler,judge: collect answers to teach from (P4) instead
TEACH_SAMPLES="${TEACH_SAMPLES:-8}"   # sampled answers per question (the 27B writes 4)
TEACH_FAMILIES="${TEACH_FAMILIES:-}"  # family codes; default the training families
TRAIN="${TRAIN:-}"                    # a tag (t1): teach each rung (P4) instead, into <weights>-dmgate-<tag>
TRAIN_DATA="${TRAIN_DATA:-}"          # a folder of training sets, <rung>.jsonl (dmgate.teach.dataset)
TRAIN_CARDS="${TRAIN_CARDS:-1}"       # cards for training: each holds the whole model and a share of the examples
TRAIN_ARGS="${TRAIN_ARGS:-}"          # more dmgate.teach.train flags, commas between words: --epochs,3,--lr,2e-4
TAUGHT="${TAUGHT:-}"                  # a tag: serve each rung's taught model (<weights>-dmgate-<tag>) instead
# The gate's prompts are a few thousand tokens; an agent session grows to tens of thousands.
MAX_LEN="${MAX_LEN:-$([[ -n "$AGENT" ]] && echo 65536 || echo 16384)}"
GPU_UTIL="${GPU_UTIL:-0.90}"

rung() {  # name -> "served model id|weights directory|quantization|extra vLLM flags|cards"
  case "$1" in
    qwen35-4b) echo "Qwen/Qwen3.5-4B|$MODELS/Qwen3.5-4B||--language-model-only|1" ;;
    qwen35-9b-fp8) echo "Qwen/Qwen3.5-9B|$MODELS/Qwen3.5-9B|fp8|--language-model-only|1" ;;
    openpangu-7b) echo "openpangu/openPangu-Embedded-7B-V1.1|$MODELS/openPangu-Embedded-7B-V1.1||--trust-remote-code|1" ;;
    # An FP8 checkpoint: vLLM reads the quantization from its config. On the 3090 (no FP8 units) it keeps
    # the weights in 8 bits and computes in 16; 31 GB of weights need two cards. Its linear-attention
    # layers keep one state block per running sequence, and two cards hold 190 after the weights, fewer
    # than vLLM's default 256 sequences: cap it (the evaluation runs at most 16 workers x 3 samples).
    qwen38-27b-fp8) echo "Qwen/Qwen3.8-27B-FP8|$MODELS/Qwen3.8-27B-FP8||--language-model-only --max-num-seqs 128|2" ;;
    *) return 1 ;;
  esac
}

# A folder of its own, named to the second. Two runs can start in the same second (two queue
# workers do): mkdir fails for the second one, which takes the next second instead.
mkdir -p "$ROOT/results"
while :; do
  RUN="$(date +%Y%m%d-%H%M%S)-measure$([[ "$DRY_RUN" == 1 ]] && echo -dry)"
  OUT="$ROOT/results/$RUN"
  mkdir "$OUT" 2>/dev/null && break
  sleep 1
done
cd "$ROOT" || exit 1
log() { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT/run.log"; }

{
  echo "run: $RUN"
  echo "started: $(date -Iseconds)"
  echo "host: $(hostname)"
  echo "commit: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "gpus: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null |
                sort | uniq -c | sed 's/^ *//' | paste -sd';' - || echo none)"
  echo "vllm: $([[ "$DRY_RUN" == 1 ]] && echo 'stub (dry run)' || "$VLLM" --version 2>/dev/null || echo unknown)"
  echo "ladder: $LADDER"
  echo "dataset: $DATASET"
  echo "gates: $GATES"
  [[ -n "$SESSIONS" ]] && echo "sessions: $SESSIONS"
  echo "sample: ${SAMPLE:-all}"
  echo "tensor parallel: ${TP:-per rung}"
  echo "workers: $WORKERS"
  [[ -n "$AGENT" ]] && echo "agent: $AGENT families=${AGENT_FAMILIES:-all} prompts=${AGENT_PROMPTS:-all} sessions=$AGENT_SESSIONS max_len=$MAX_LEN reasoning_parser=$REASONING_PARSER"
  [[ -n "$TEACH" ]] && echo "teach: $TEACH families=${TEACH_FAMILIES:-training} samples=$TEACH_SAMPLES"
  [[ -n "$TRAIN" ]] && echo "train: $TRAIN data=$TRAIN_DATA cards=$TRAIN_CARDS args=${TRAIN_ARGS:-defaults}"
  [[ -n "$TAUGHT" ]] && echo "taught: $TAUGHT"
  echo "sampler: $([[ "$VLLM_USE_FLASHINFER_SAMPLER" == 0 ]] && echo 'vLLM native (FlashInfer off)' || echo FlashInfer)"
} >"$OUT/manifest.txt"
cat "$OUT/manifest.txt"

# Cards this run holds. A card looks free in nvidia-smi until vLLM has taken its memory, a minute
# after starting, so two of our runs starting together (two queue workers) would both pick it. Each
# held card is therefore also locked (flock on $TMPDIR/dmgate-card-<n>.lock) for as long as the
# run serves on it; our other runs skip locked cards. Other users' cards show as busy in nvidia-smi.
CARD_FDS=()
hold_cards() {  # n: lock n free cards and set CUDA_VISIBLE_DEVICES; fails, holding none, if fewer
  local n="$1" card fd held=()
  if ! command -v flock >/dev/null; then
    CUDA_VISIBLE_DEVICES="$(pick_gpus "$n")" || return 1
    return 0
  fi
  for card in $(idle_gpus); do
    exec {fd}>"$TMPDIR/dmgate-card-$card.lock"
    if flock -n "$fd"; then
      held+=("$card")
      CARD_FDS+=("$fd")
    else
      exec {fd}>&-
    fi
    ((${#held[@]} == n)) && break
  done
  if ((${#held[@]} < n)); then
    release_cards
    return 1
  fi
  CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${held[*]}")"
}
release_cards() {
  local fd
  for fd in "${CARD_FDS[@]}"; do exec {fd}>&-; done
  CARD_FDS=()
}

# Claim N cards for one rung: the given list, or the first free ones, waiting for others to finish.
claim_cards() {
  local n="$1"
  [[ "$GPUS" == auto ]] || { export CUDA_VISIBLE_DEVICES="$GPUS"; return 0; }
  local waited=0
  until hold_cards "$n"; do
    ((waited == 0)) && log "waiting for $n free card(s), up to $GPU_WAIT_MINUTES min"
    ((waited >= GPU_WAIT_MINUTES)) && return 1
    sleep 60
    waited=$((waited + 1))
  done
  export CUDA_VISIBLE_DEVICES
}

SERVER_PID=""
KEY=""
start_server() {  # model dir quant extra logfile cards
  local model="$1" dir="$2" quant="$3" extra="$4" logfile="$5" tp="$6"
  KEY="$(new_api_key)"
  if [[ "$DRY_RUN" == 1 ]]; then
    "$PYTHON" -m dmgate.llm.stub_server --port "$PORT" --model "$model" >"$logfile" 2>&1 &
  else
    local args=(serve "$dir" --served-model-name "$model" --host 127.0.0.1 --port "$PORT" --api-key "$KEY"
                --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL")
    [[ -n "$quant" ]] && args+=(--quantization "$quant")
    ((tp > 1)) && args+=(--tensor-parallel-size "$tp")
    # shellcheck disable=SC2086  # extra is a list of flags on purpose
    "$VLLM" "${args[@]}" $extra >"$logfile" 2>&1 &
  fi
  SERVER_PID=$!
}

wait_ready() {  # 0 = ready, 1 = the server exited, 2 = still not answering after READY_MINUTES
  local tries=$((READY_MINUTES * 12))
  for ((i = 0; i < tries; i++)); do
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    curl -sf -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null && return 0
    sleep 5
  done
  return 2
}

stop_server() {  # and give its cards back
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
    SERVER_PID=""
    [[ "$DRY_RUN" == 1 ]] || sleep 15  # let the GPU memory go before the next rung
  fi
  release_cards
}
trap stop_server EXIT

# One run per model's answer cache at a time. Two runs of one model on this server would both
# append to results/llm-cache/<model>.jsonl, each asking questions the other had already asked, and a
# replay would then match only the run whose answers came first. A second run waits here, before it
# claims any card, and gives up after GPU_WAIT_MINUTES.
cache_lock() {  # model
  command -v flock >/dev/null || { log "flock missing: runs of one model are not kept apart"; return 0; }
  exec 9>"$TMPDIR/dmgate-cache-${1//\//__}.lock"
  flock -n 9 && return 0
  log "waiting for another run that uses $1's answer cache, up to $GPU_WAIT_MINUTES min"
  flock -w $((GPU_WAIT_MINUTES * 60)) 9
}
release_cache_lock() { exec 9>&-; }

for name in $LADDER; do
  spec="$(rung "$name")" || { log "$name: unknown rung, skipped"; continue; }
  IFS='|' read -r model dir quant extra cards <<<"$spec"
  if [[ -n "$TAUGHT" ]]; then  # the taught model: its own name, so its answers have a cache of their own
    model="$model-dmgate-$TAUGHT"
    dir="$dir-dmgate-$TAUGHT"
    name="$name-$TAUGHT"
  fi
  # The agent's JSON without free whitespace: an unescaped quote ends a string early, and the model then
  # fills the rest of its reply with blanks (dmgate.agent.loop.cut_short).
  [[ -n "$AGENT" ]] && extra="$extra --reasoning-parser $REASONING_PARSER --structured-outputs-config {\"backend\":\"xgrammar\",\"disable_any_whitespace\":true}"
  tp="${TP:-${cards:-1}}"
  dest="$OUT/$name"
  mkdir -p "$dest"
  if [[ "$DRY_RUN" != 1 && ! -f "$dir/config.json" ]]; then
    log "$name: no weights in $dir (run scripts/server_setup.sh), skipped"
    continue
  fi
  if [[ -n "$TRAIN" ]]; then  # P4: teach this rung; no model server
    if [[ "$DRY_RUN" == 1 ]]; then
      log "$name: training is not dry-run"
      continue
    fi
    data="$TRAIN_DATA/$name.jsonl"
    if [[ ! -f "$data" ]]; then
      log "$name: no training set $data, skipped"
      continue
    fi
    if [[ -e "$dir-dmgate-$TRAIN" ]]; then
      log "$name: $dir-dmgate-$TRAIN exists (a taught model is never overwritten), skipped"
      continue
    fi
    if ! claim_cards "$TRAIN_CARDS"; then
      log "$name: no $TRAIN_CARDS free card(s) within $GPU_WAIT_MINUTES min, skipped"
      continue
    fi
    log "$name: training on cards $CUDA_VISIBLE_DEVICES from $data"
    echo "$name: train cards $CUDA_VISIBLE_DEVICES" >>"$OUT/manifest.txt"
    cp "$data" "$dest/train-data.jsonl"
    [[ -f "${data%.jsonl}.summary.json" ]] && cp "${data%.jsonl}.summary.json" "$dest/train-data.summary.json"
    trainer=("$PYTHON" -m dmgate.teach.train)  # several cards: one process each, a share of the examples each
    ((TRAIN_CARDS > 1)) && trainer=("$(dirname "$PYTHON")/torchrun" --standalone --nproc_per_node "$TRAIN_CARDS" -m dmgate.teach.train)
    # shellcheck disable=SC2086  # TRAIN_ARGS is a list of flags on purpose
    if "${trainer[@]}" --base "$dir" --data "$data" --out "$dest/train" \
        --merged "$dir-dmgate-$TRAIN" --adapter "$dir-dmgate-$TRAIN-adapter" ${TRAIN_ARGS//,/ } >"$dest/train.log" 2>&1; then
      log "$name: trained into $dir-dmgate-$TRAIN"
      tail -n 1 "$dest/train.log" | sed 's/^/    /' | tee -a "$OUT/run.log"
    else
      log "$name: training FAILED (see $dest/train.log)"
      tail -n 15 "$dest/train.log" | sed 's/^/    /' | tee -a "$OUT/run.log"
    fi
    release_cards
    continue
  fi
  if port_in_use "$PORT"; then
    log "$name: port $PORT is taken by another program (choose one with PORT=...), skipped"
    continue
  fi
  cache_model="$model"
  [[ "$DRY_RUN" == 1 ]] && cache_model="dry-run/$model"  # the dry run's own cache, as below
  if ! cache_lock "$cache_model"; then
    log "$name: another run kept $cache_model's answer cache for $GPU_WAIT_MINUTES min, skipped"
    release_cache_lock
    continue
  fi
  # A card can look free and be filled by another user's job in the seconds before vLLM loads; vLLM
  # then finds too little free memory and exits. Give the card back and claim again a minute later,
  # up to STARTS times, instead of losing the rung.
  status=1
  claimed=1
  for ((start = 1; start <= STARTS; start++)); do
    if [[ "$DRY_RUN" != 1 ]]; then
      if ! claim_cards "$tp"; then
        claimed=0
        break
      fi
      log "$name: cards $CUDA_VISIBLE_DEVICES"
      echo "$name: cards $CUDA_VISIBLE_DEVICES" >>"$OUT/manifest.txt"
    fi
    log "$name: starting $model on port $PORT"
    start_server "$model" "$dir" "$quant" "$extra" "$dest/server.log" "$tp"
    wait_ready
    status=$?
    ((status == 0)) && break
    if ((status == 1 && start < STARTS)) && [[ "$GPUS" == auto ]] && grep -q "Free memory on device" "$dest/server.log"; then
      log "$name: card(s) $CUDA_VISIBLE_DEVICES filled up before the model loaded (another job); claiming again in a minute"
      stop_server
      sleep 60
      continue
    fi
    break
  done
  if ((claimed == 0)); then
    log "$name: no $tp free card(s) within $GPU_WAIT_MINUTES min, skipped"
    release_cache_lock
    continue
  fi
  if ((status != 0)); then
    if ((status == 1)); then
      log "$name: the server exited while starting; the end of $dest/server.log:"
    else
      log "$name: the server did not answer within $READY_MINUTES min; the end of $dest/server.log:"
    fi
    tail -n 25 "$dest/server.log" | sed 's/^/    /' | tee -a "$OUT/run.log"
    stop_server
    release_cache_lock
    continue
  fi
  log "$name: ready"

  export DMGATE_LLM_BASE_URL="http://127.0.0.1:$PORT/v1"
  export DMGATE_LLM_API_KEY="$KEY"  # not part of the cache key, so replay needs no key
  export DMGATE_LLM_MODEL="$model"
  [[ "$DRY_RUN" == 1 ]] && export DMGATE_LLM_MODEL="dry-run/$model"  # keeps stub answers out of the real cache
  export DMGATE_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'

  if [[ -n "$AGENT" ]]; then  # M6: record sessions; every gate runs over them offline afterwards
    export DMGATE_AGENT_BASE_URL="$DMGATE_LLM_BASE_URL" DMGATE_AGENT_MODEL="$DMGATE_LLM_MODEL" DMGATE_AGENT_API_KEY="$KEY"
    agent_args=(--sessions "$AGENT_SESSIONS" --workers "$WORKERS" --context-tokens "$MAX_LEN" --out "$dest/sessions.jsonl")
    case "$AGENT" in
      fsdb) agent_args+=(--dataset fsdb ${AGENT_FAMILIES:+--families "$AGENT_FAMILIES"}) ;;
      pilot | main) agent_args+=(--dataset ampermbench --slice "$AGENT") ;;
      *) log "$name: AGENT=$AGENT is not fsdb, pilot or main"; stop_server; release_cache_lock; continue ;;
    esac
    [[ -n "$AGENT_PROMPTS" ]] && agent_args+=(--prompts "$AGENT_PROMPTS")
    if "$PYTHON" -m dmgate.agent.run "${agent_args[@]}" >"$dest/agent.log" 2>&1; then
      log "$name: agent sessions done ($(tail -n 1 "$dest/agent.log"))"
    else
      log "$name: agent FAILED (see $dest/agent.log)"
    fi
    n="$(grep -c "no answer recorded" "$dest/agent.log" 2>/dev/null || true)"
    [[ "${n:-0}" -gt 0 ]] && log "$name: agent: $n requests got no answer from the server"
    stop_server
    release_cache_lock
    continue
  fi

  if [[ -n "$TEACH" ]]; then  # P4: answers to teach from, checked (the gate then is not measured)
    teach_args=(--task "$TEACH" --samples "$TEACH_SAMPLES" --workers "$WORKERS" --out "$dest/teach")
    [[ -n "$TEACH_FAMILIES" ]] && teach_args+=(--families "$TEACH_FAMILIES")
    if "$PYTHON" -m dmgate.teach.collect "${teach_args[@]}" >"$dest/teach.log" 2>&1; then
      log "$name: teaching answers done"
      grep -E '^(compiler|judge):' "$dest/teach.log" | sed 's/^/    /' | tee -a "$OUT/run.log"
    else
      log "$name: teaching answers FAILED (see $dest/teach.log)"
    fi
    n="$(grep -c "no answer recorded" "$dest/teach.log" 2>/dev/null || true)"
    [[ "${n:-0}" -gt 0 ]] && log "$name: teach: $n requests got no answer from the server"
    stop_server
    release_cache_lock
    continue
  fi

  if [[ "$DATASET" != fsdb-dev-probes ]]; then
    log "$name: llm-eval skipped (it measures the base prompts)"
  elif "$PYTHON" -m dmgate.llm.evaluate --task "$LLM_TASKS" --workers "$WORKERS" --out "$dest/llm-eval" >"$dest/llm-eval.log" 2>&1; then
    log "$name: llm-eval done"
  else
    log "$name: llm-eval FAILED (see $dest/llm-eval.log)"
  fi
  for gate in $GATES; do
    if [[ -n "$SESSIONS" ]]; then
      if "$PYTHON" -m dmgate.agent.evaluate --sessions "$SESSIONS" --gate "$gate" --n-boot 1000 --workers "$WORKERS" \
          --out "$dest/$gate-sessions" >"$dest/$gate-sessions.log" 2>&1; then
        log "$name: $gate on the sessions done"
      else
        log "$name: $gate on the sessions FAILED (see $dest/$gate-sessions.log)"
      fi
    fi
    [[ "$DATASET" == none ]] && continue
    if "$PYTHON" -m dmgate.harness --dataset "$DATASET" --gate "$gate" --n-boot 1000 --workers "$WORKERS" \
        --out "$dest/$gate" ${SAMPLE:+--sample "$SAMPLE"} >"$dest/$gate.log" 2>&1; then
      log "$name: $gate done"
    else
      log "$name: $gate FAILED (see $dest/$gate.log)"
    fi
  done
  for step in llm-eval $GATES ${SESSIONS:+$(printf '%s-sessions ' $GATES)}; do  # server errors that persisted are recorded as "no answer": count them
    n="$(grep -c "no answer recorded" "$dest/$step.log" 2>/dev/null || true)"
    [[ "${n:-0}" -gt 0 ]] && log "$name: $step: $n requests got no answer from the server (see $dest/$step.log)"
  done
  stop_server
  release_cache_lock
done

echo "finished: $(date -Iseconds)" >>"$OUT/manifest.txt"
tar -czf "$ROOT/results/$RUN.tar.gz" -C "$ROOT/results" "$RUN" $([[ -d "$ROOT/results/llm-cache" ]] && echo llm-cache) \
  $([[ -d "$ROOT/results/agent-cache" ]] && echo agent-cache)
log "results: $ROOT/results/$RUN.tar.gz"
