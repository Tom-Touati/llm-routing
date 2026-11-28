#!/usr/bin/env bash
# Label every arm, one model on the GPU at a time. Resumable: re-running skips finished prompts.
#   scripts/label_all.sh [bench.jsonl] [extra args for run_generation, e.g. --ids-file pilot_ids.txt]
# Slot count adapts to the GPU (detect_machine.sh). Run inside tmux.
set -uo pipefail
ROOT=~/llm_routing
cd $ROOT
BENCH=${1:-data/benchmark.jsonl}; shift || true
bash scripts/detect_machine.sh >/dev/null
VRAM=$(jq .vram_mb ~/machine_profile.json)
if   [ "$VRAM" -ge 22000 ]; then PAR=32
elif [ "$VRAM" -ge 14000 ]; then PAR=24
else PAR=8; fi
PY=$ROOT/.venv/bin/python
# model -> arms, from configs/models.yaml
mapfile -t PAIRS < <($PY - <<'PY'
import sys; sys.path.insert(0, "src")
from llm_router.arms import load_pool
p = load_pool()
for m in p.models:
    arms = [a for a in p.arms if a.model == m]
    if arms:
        print(m + " " + ",".join(a.id for a in arms) + " " + str(max(a.max_tokens for a in arms)))
PY
)
PORT=8090
for line in "${PAIRS[@]}"; do
  read -r MID ARMS MAXTOK <<< "$line"
  CTX=$((8192 + MAXTOK))
  P=$PAR; [ "$MAXTOK" -gt 1024 ] && P=$((PAR / 2))
  bash scripts/serve_model.sh "$MID" $PORT $P $CTX || { echo "skip $MID (server failed)"; continue; }
  for ARM in ${ARMS//,/ }; do
    $PY -m llm_router.labelling.run_generation --arm "$ARM" --url http://127.0.0.1:$PORT --bench "$BENCH" --workers $P "$@"
  done
  kill "$(cat runs/logs/server_$MID.pid)" 2>/dev/null; sleep 3
done
echo LABEL_ALL_DONE
