#!/usr/bin/env bash
# Start llama-server for one model and wait until healthy.
#   scripts/serve_model.sh <model_id> <port> <parallel_slots> <ctx_per_slot> [ngl]
# Logs to runs/logs/server_<model_id>.log; PID in runs/logs/server_<model_id>.pid
set -euo pipefail
MID=$1; PORT=$2; PAR=${3:-16}; CTX=${4:-8192}; NGL=${5:-99}
ROOT=~/llm_routing
mkdir -p $ROOT/runs/logs
MODEL=$ROOT/models/$MID.gguf
[ -e "$MODEL" ] || { echo "missing $MODEL" >&2; exit 2; }
PIDF=$ROOT/runs/logs/server_$MID.pid
if [ -f "$PIDF" ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then kill "$(cat $PIDF)"; sleep 2; fi
nohup ~/llama.cpp/build/bin/llama-server -m "$MODEL" --port "$PORT" --host 127.0.0.1 \
  -ngl "$NGL" --parallel "$PAR" -c $((PAR * CTX)) --jinja --flash-attn on --cont-batching \
  --metrics > $ROOT/runs/logs/server_$MID.log 2>&1 &
echo $! > "$PIDF"
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "server $MID ready on $PORT"; exit 0; fi
  if ! kill -0 "$(cat $PIDF)" 2>/dev/null; then echo "server $MID died:"; tail -30 $ROOT/runs/logs/server_$MID.log; exit 3; fi
  sleep 2
done
echo "server $MID not healthy after 360s"; tail -30 $ROOT/runs/logs/server_$MID.log; exit 4
