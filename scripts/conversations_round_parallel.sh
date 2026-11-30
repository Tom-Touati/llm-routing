#!/usr/bin/env bash
# Deadline variant, after sampling: the test half (data/conversations/bench_test.jsonl), all five models answering at
# once as GPU memory allows, the judge grading in passes as answers arrive. Same servers and code as the full round.
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
CPUS=${CPUS:-6,7}
export HF_HOME=~/llm_routing/.hf_cache OMP_NUM_THREADS=2
CPU="nice -n 10 taskset -c $CPUS"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
wait_gpu() { until [ "$(free_mib)" -ge "$1" ]; do sleep 10; done; }
serve() {   # serve <model_id> <port> <slots> <kv_tokens>
  local MID=$1 PORT=$2 PAR=$3 KV=$4 NAME=llmr_conv_$(echo "$1" | tr -c 'a-zA-Z0-9_\n' '_')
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
unserve() { docker rm -f "llmr_conv_$(echo "$1" | tr -c 'a-zA-Z0-9_\n' '_')" >/dev/null 2>&1 || true; }
answer() {  # answer <model_id> <port> <need MiB>
  wait_gpu $3
  serve "$1" $2 16 24576 || { log "server failed $1"; unserve "$1"; return 1; }
  $CPU $PY -m llm_router.labelling.run_generation --arm "$1" --url http://127.0.0.1:$2 \
      --bench data/conversations/bench_test.jsonl --workers 16 --out-dir runs/conversations/labels
  unserve "$1"; log "ANSWERS $1 done"; touch runs/conversations/labels/.done_$1
}
mkdir -p runs/conversations/labels
rm -f runs/conversations/labels/.done_*
answer qwen3-0.6b 8093 2800 & sleep 25
answer qwen2.5-coder-1.5b 8095 2000 & sleep 25
answer qwen3-1.7b 8096 3500 & sleep 25
answer qwen3-4b 8091 5500 & sleep 25
answer granite-4.2-3b 8092 5500 &
# judge: as soon as there is room, grade in passes until every model has answered and every answer is graded
wait_gpu 7000
serve qwen3-8b 8094 8 24576 || { log "judge server failed"; wait; exit 1; }
while :; do
  ndone=$(ls runs/conversations/labels/.done_* 2>/dev/null | wc -l)
  $CPU $PY scripts/conversations_round.py grade --url http://127.0.0.1:8094 --workers 8 && log "GRADE pass ($ndone models finished)"
  [ "$ndone" -ge 5 ] && break
  sleep 15
done
unserve qwen3-8b
wait
log CONVERSATIONS_ROUND_DONE
