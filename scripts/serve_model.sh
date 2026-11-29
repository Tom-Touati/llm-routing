#!/usr/bin/env bash
# Start llama-server for one model (GPU) and wait until healthy.
#   scripts/serve_model.sh <model_id> <port> <parallel_slots> <ctx_per_slot> [ngl]
# Uses the official CUDA docker image when available, else ~/llama.cpp/build/bin/llama-server.
# Logs to runs/logs/server_<model_id>.log
set -euo pipefail
MID=$1; PORT=$2; PAR=${3:-16}; CTX=${4:-8192}; NGL=${5:-99}
ROOT=~/llm_routing
mkdir -p $ROOT/runs/logs
MODEL=$ROOT/models/$MID.gguf
[ -e "$MODEL" ] || { echo "missing $MODEL" >&2; exit 2; }
REAL=$(readlink -f "$MODEL")
# One unified KV pool shared by all slots (sized to real usage, not PAR x worst case), q8_0 entries.
# Dense models with full attention would otherwise need PAR*CTX tokens of f16 KV (~19 GB for 48 slots).
KV_BUDGET=${KV_BUDGET:-98304}
TOTAL=$((PAR * CTX)); [ $TOTAL -gt $KV_BUDGET ] && TOTAL=$KV_BUDGET
# --cache-ram: llama-server's host-RAM prompt cache defaults to ~8 GB per server, which OOM-killed
# servers on the 15 GB box when two ran side by side. 1 GB is plenty for labelling.
ARGS="--port $PORT --host 0.0.0.0 -ngl $NGL --parallel $PAR -c $TOTAL --kv-unified -ctk q8_0 -ctv q8_0 --jinja --flash-attn on --cont-batching --metrics --cache-ram ${CACHE_RAM_MIB:-1024}"
NAME=llmr_$(echo "$MID" | tr -c 'a-zA-Z0-9_\n' '_')
IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda
if [ "${LLMR_NATIVE:-0}" != 1 ] && docker info 2>/dev/null | grep nvidia >/dev/null; then
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  mkdir -p ~/.nv_cache
  # Persist the CUDA JIT cache: without it every container start recompiles kernels for the GPU (~2 min).
  docker run -d --name "$NAME" --gpus all -p 127.0.0.1:$PORT:$PORT -v "$REAL":/model.gguf:ro \
    -v ~/.nv_cache:/root/.nv -e CUDA_CACHE_MAXSIZE=4294967296 $IMAGE \
    -m /model.gguf $ARGS >/dev/null
  alive() { [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ]; }
  logs() { docker logs --tail 40 "$NAME" 2>&1; }
  echo "docker:$NAME" > $ROOT/runs/logs/server_$MID.pid
else
  nohup ~/llama.cpp/build/bin/llama-server -m "$REAL" $ARGS > $ROOT/runs/logs/server_$MID.log 2>&1 &
  PID=$!; echo $PID > $ROOT/runs/logs/server_$MID.pid
  alive() { kill -0 $PID 2>/dev/null; }
  logs() { tail -40 $ROOT/runs/logs/server_$MID.log; }
fi
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "server $MID ready on $PORT"; exit 0; fi
  if ! alive; then echo "server $MID died:"; logs; exit 3; fi
  sleep 2
done
echo "server $MID not healthy after 360s"; logs; exit 4
