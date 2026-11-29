#!/usr/bin/env bash
# Retry question cards that failed in the first pass. They are the long-context prompts: 48 concurrent
# long requests exhausted the shared KV pool. Fewer workers, more output room. Waits for the GPU queue.
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
until grep -q JUDGE_ALL_DONE runs/logs/rest2.log; do sleep 30; done
docker ps -q | xargs -r docker rm -f >/dev/null; rm -f runs/logs/server_*.pid
KV_BUDGET=65536 bash scripts/serve_model.sh qwen3-4b 8090 12 6144 && \
  $PY -m llm_router.facets decompose --url http://127.0.0.1:8090 --judge-id qwen3-4b --workers 12 --max-tokens 1000
bash scripts/stop_model.sh qwen3-4b
echo CARDS_RETRY_DONE
