#!/usr/bin/env bash
# Chain after labelling (keeps the GPU busy unattended):
#   wait for the parallel granite run -> redo failed coder prompts -> granite (resume) ->
#   redo failed thinking-arm prompts -> judge pipeline (incl. the hidden-state embedding step).
# Every labelling step is resumable, so re-running only fills gaps.
cd ~/llm_routing
until grep -q GRANITE_DONE runs/logs/granite.log || ! tmux has-session -t granite 2>/dev/null; do sleep 30; done
echo "granite parallel run over $(date -Is)"
docker ps -q | xargs -r docker rm -f >/dev/null; rm -f runs/logs/server_*.pid
label() {  # model arm parallel ctx [kv_budget]
  KV_BUDGET=${5:-98304} bash scripts/serve_model.sh "$1" 8090 "$3" "$4" && \
    .venv/bin/python -m llm_router.labelling.run_generation --arm "$2" --url http://127.0.0.1:8090 \
      --bench data/benchmark.jsonl --workers "$3" --ids-file data/main_ids.txt
  bash scripts/stop_model.sh "$1"
}
label qwen2.5-coder-1.5b qwen2.5-coder-1.5b 48 3584
label granite-4.2-3b granite-4.2-3b 48 3584
label qwen3-4b qwen3-4b-think 24 4608 65536
echo "LABEL_ALL_DONE relabel finished $(date -Is)"
bash scripts/judge_all.sh
echo POST_LABEL_DONE
