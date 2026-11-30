#!/usr/bin/env bash
# The high-consequence round end to end on a GPU box (scripts/consequence.py has the steps), inside a share of the box:
#   GPU_BUDGET  the judge and every model server are sized to fit it (default: an 8 GB share -> Qwen3-8B judge)
#   CPUS        cores for every CPU step and for the llama-server containers (default 0,1)
#   bash scripts/consequence_round.sh   -> artifacts/router/consequence.{pkl,json}, reports/consequence/results.md
# Order: the detector (and a first report) comes before the slower answer-and-grade steps, so a deadline still ships it.
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
CPUS=${CPUS:-0,1}
export HF_HOME=~/llm_routing/.hf_cache OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export LLMR_CONS_JUDGE=${LLMR_CONS_JUDGE:-qwen3-8b}
CPU="taskset -c $CPUS"
J=http://127.0.0.1:8099
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
[ -f runs/shipped_cpu_profile.json ] || cp artifacts/cpu_profile.json runs/shipped_cpu_profile.json
export LLMR_CPU_PROFILE=${LLMR_CPU_PROFILE:-runs/shipped_cpu_profile.json}   # latency = the evaluation's speed profile

serve() {   # serve <model_id> <port> <slots> <kv_tokens>: llama-server in docker, pinned to $CPUS, healthy or exit
  local MID=$1 PORT=$2 PAR=$3 KV=$4 NAME=llmr_cons_$(echo "$1" | tr -c 'a-zA-Z0-9_\n' '_')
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
unserve() { docker rm -f "llmr_cons_$(echo "$1" | tr -c 'a-zA-Z0-9_\n' '_')" >/dev/null 2>&1 || true; }

# judge weights (Qwen3-8B Q4_K_M, about 5 GB: fits an 8 GB share with 6 slots of KV)
if [ ! -e models/qwen3-8b.gguf ]; then
  $CPU $PY -c "
from huggingface_hub import hf_hub_download
import os
p = hf_hub_download('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf')
os.symlink(p, 'models/qwen3-8b.gguf')" || { log "judge download failed"; exit 1; }
fi
log "judge $LLMR_CONS_JUDGE"
serve $LLMR_CONS_JUDGE 8099 6 24576 || exit 1
$CPU $PY scripts/consequence.py generate --url $J --workers 8 && log GENERATE_DONE
$CPU $PY scripts/consequence.py rate --url $J --workers 8 && log RATE_DONE
$CPU $PY scripts/consequence.py bench
unserve $LLMR_CONS_JUDGE
# detector + first report on the CPU while the models answer the synthetic requests on the GPU
( $CPU $PY scripts/consequence.py train > runs/logs/cons_train.log 2>&1 && log TRAIN_DONE \
  && $CPU $PY scripts/consequence.py report > runs/logs/cons_report.log 2>&1 && log FIRST_REPORT_DONE ) &
for MID in qwen3-0.6b qwen3-1.7b qwen3-4b qwen2.5-coder-1.5b granite-4.2-3b; do
  serve "$MID" 8090 16 32768 || { log "server failed $MID"; continue; }
  $CPU $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 \
      --bench data/consequence/synthetic_bench.jsonl --workers 16 --out-dir runs/consequence/labels
  unserve "$MID"; sleep 2
done
log ANSWERS_DONE
serve $LLMR_CONS_JUDGE 8099 6 24576 || exit 1
$CPU $PY scripts/consequence.py grade --url $J --workers 8 && log GRADE_DONE
unserve $LLMR_CONS_JUDGE
wait
$CPU $PY scripts/consequence.py policy > runs/logs/cons_policy.log 2>&1 && log POLICY_DONE
$CPU $PY scripts/consequence.py report > runs/logs/cons_report.log 2>&1 && log REPORT_DONE
log CONSEQUENCE_ROUND_DONE
