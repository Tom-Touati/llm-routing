#!/usr/bin/env bash
# Chain after labelling: wait for the main loop and the parallel granite run, redo any missing
# thinking-arm prompts (resumable), then run the judge pipeline. Keeps the GPU busy unattended.
cd ~/llm_routing
until grep -q LABEL_ALL_DONE runs/logs/main.log && { grep -q GRANITE_DONE runs/logs/granite.log || ! tmux has-session -t granite 2>/dev/null; }; do sleep 30; done
echo "labelling done $(date -Is)"
docker ps -q | xargs -r docker rm -f >/dev/null; rm -f runs/logs/server_*.pid
# Redo granite if the parallel run did not complete, and the thinking arm's failed prompts.
bash scripts/serve_model.sh granite-4.2-3b 8090 48 3584 && \
  .venv/bin/python -m llm_router.labelling.run_generation --arm granite-4.2-3b --url http://127.0.0.1:8090 --bench data/benchmark.jsonl --workers 48 --ids-file data/main_ids.txt
bash scripts/stop_model.sh granite-4.2-3b
KV_BUDGET=65536 bash scripts/serve_model.sh qwen3-4b 8090 24 4608 && \
  .venv/bin/python -m llm_router.labelling.run_generation --arm qwen3-4b-think --url http://127.0.0.1:8090 --bench data/benchmark.jsonl --workers 24 --ids-file data/main_ids.txt
bash scripts/stop_model.sh qwen3-4b
echo "relabel done $(date -Is)"
bash scripts/judge_all.sh
echo POST_LABEL_DONE
