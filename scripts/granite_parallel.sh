#!/usr/bin/env bash
# Wait until the thinking arm and Arch-Router are finished (GPU memory free), then label the
# granite arm on a second server in parallel with the main loop's coder arm. The main loop will
# later find granite already done (resumable) and skip it.
cd ~/llm_routing
until grep -q "qwen3-4b-think\] finished" runs/logs/main.log && ! tmux has-session -t arch 2>/dev/null; do sleep 20; done
bash scripts/stop_model.sh arch-router-1.5b
sleep 30
KV_BUDGET=49152 bash scripts/serve_model.sh granite-4.2-3b 8091 32 3584 || exit 1
.venv/bin/python -m llm_router.labelling.run_generation --arm granite-4.2-3b --url http://127.0.0.1:8091 \
  --bench data/benchmark.jsonl --workers 32 --ids-file data/main_ids.txt
bash scripts/stop_model.sh granite-4.2-3b
echo GRANITE_DONE
