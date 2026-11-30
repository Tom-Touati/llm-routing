#!/usr/bin/env bash
# The realistic-conversations round end to end on a GPU box (scripts/conversations_round.py has the steps):
#   download real first messages (oasst2, two WildChat-1M shards) -> sample -> five models answer -> judge grades.
#   Each server starts only when the GPU has room (other jobs share it); CPU cores $CPUS, niced.
#   bash scripts/conversations_round.sh   -> data/conversations/, runs/conversations/{labels,judge}/
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
CPUS=${CPUS:-6,7}
export HF_HOME=~/llm_routing/.hf_cache OMP_NUM_THREADS=2
CPU="nice -n 10 taskset -c $CPUS"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
RAW=data/external/conversations_raw
HF=https://huggingface.co/datasets

wait_gpu() {   # wait_gpu <MiB free>
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 20; done
}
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

mkdir -p $RAW runs/conversations/labels
get() { [ -s "$RAW/$2" ] || curl -sfL -m 900 -o "$RAW/$2" "$HF/$1"; }
get OpenAssistant/oasst2/resolve/main/data/train-00000-of-00001-88ba0162028a73fc.parquet oasst2_train.parquet || exit 1
get allenai/WildChat-1M/resolve/main/data/train-00003-of-00014.parquet wildchat_00003.parquet || exit 1
get allenai/WildChat-1M/resolve/main/data/train-00009-of-00014.parquet wildchat_00009.parquet || exit 1
log DOWNLOAD_DONE
[ -s data/conversations/bench.jsonl ] || $CPU $PY scripts/conversations_round.py data || exit 1
log DATA_DONE

declare -A NEED=([qwen3-0.6b]=3500 [qwen2.5-coder-1.5b]=3000 [qwen3-1.7b]=4500 [qwen3-4b]=6500 [granite-4.2-3b]=6500)
for MID in qwen3-0.6b qwen2.5-coder-1.5b qwen3-1.7b qwen3-4b granite-4.2-3b; do
  wait_gpu ${NEED[$MID]}
  serve "$MID" 8093 16 32768 || { log "server failed $MID"; unserve "$MID"; continue; }
  $CPU $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8093 \
      --bench data/conversations/bench.jsonl --workers 16 --out-dir runs/conversations/labels
  unserve "$MID"; sleep 3
  log "ANSWERS $MID done"
done
log ANSWERS_DONE
wait_gpu 9000
serve qwen3-8b 8094 8 32768 || exit 1
$CPU $PY scripts/conversations_round.py grade --url http://127.0.0.1:8094 --workers 8 && log GRADE_DONE
unserve qwen3-8b
log CONVERSATIONS_ROUND_DONE
