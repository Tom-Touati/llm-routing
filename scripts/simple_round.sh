#!/usr/bin/env bash
# The very-simple-requests round end to end on a GPU box share (scripts/simple_round.py has the steps):
#   GPU <= 8 GB (Qwen3-8B judge, 6 slots), CPU cores $CPUS (default 0,1), niced so a demo on the same box stays usable.
#   bash scripts/simple_round.sh   -> artifacts/router/simple.{pkl,json}, reports/simple_requests/results.md
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
CPUS=${CPUS:-0,1}
export HF_HOME=~/llm_routing/.hf_cache OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export LLMR_CONS_JUDGE=${LLMR_CONS_JUDGE:-qwen3-8b}
CPU="nice -n 10 taskset -c $CPUS"
J=http://127.0.0.1:8098
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
export LLMR_CPU_PROFILE=${LLMR_CPU_PROFILE:-artifacts/cpu_profile.json}

serve() {   # serve <model_id> <port> <slots> <kv_tokens>
  local MID=$1 PORT=$2 PAR=$3 KV=$4 NAME=llmr_sr_$(echo "$1" | tr -c 'a-zA-Z0-9_\n' '_')
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --gpus all --cpuset-cpus "$CPUS" -p 127.0.0.1:$PORT:$PORT \
    -v "$(readlink -f models/$MID.gguf)":/model.gguf:ro -v ~/.nv_cache:/root/.nv ghcr.io/ggml-org/llama.cpp:server-cuda \
    -m /model.gguf --port $PORT --host 0.0.0.0 -ngl 99 --parallel $PAR -c $KV --kv-unified -ctk q8_0 -ctv q8_0 \
    --jinja --flash-attn on --cont-batching --threads 2 --cache-ram 512 >/dev/null
  for i in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { log "server $MID ready ($PAR slots, $KV KV tokens)"; return 0; }
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ] || { docker logs --tail 30 "$NAME"; return 3; }
    sleep 2
  done
  return 4
}
unserve() { docker rm -f "llmr_sr_$(echo "$1" | tr -c 'a-zA-Z0-9_\n' '_')" >/dev/null 2>&1 || true; }

serve $LLMR_CONS_JUDGE 8098 6 24576 || exit 1
$CPU $PY scripts/simple_round.py generate --url $J --workers 6 && log GENERATE_DONE
$CPU $PY scripts/simple_round.py bench
unserve $LLMR_CONS_JUDGE
# detector on the CPU while the models reply on the GPU
( $CPU $PY scripts/simple_round.py train > runs/logs/simple_train.log 2>&1 && log TRAIN_DONE ) &
for MID in qwen3-0.6b qwen3-1.7b qwen3-4b qwen2.5-coder-1.5b granite-4.2-3b; do
  serve "$MID" 8091 16 32768 || { log "server failed $MID"; continue; }
  $CPU $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8091 \
      --bench data/simple/simple_bench.jsonl --workers 16 --out-dir runs/simple/labels
  unserve "$MID"; sleep 2
done
log ANSWERS_DONE
serve $LLMR_CONS_JUDGE 8098 6 24576 || exit 1
$CPU $PY scripts/simple_round.py grade --url $J --workers 6 && log GRADE_DONE
unserve $LLMR_CONS_JUDGE
wait
$CPU $PY scripts/simple_round.py report > runs/logs/simple_report.log 2>&1 && log REPORT_DONE
log SIMPLE_ROUND_DONE
