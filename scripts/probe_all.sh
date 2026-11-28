#!/usr/bin/env bash
# Throughput + GPU utilisation per model (run in tmux). Output: runs/logs/probe.log
cd ~/llm_routing
PAR=${PAR:-32}
for m in ${MODELS:-qwen2.5-coder-1.5b qwen3.5-0.8b qwen3.5-2b qwen3.5-4b granite-4.2-3b}; do
  bash scripts/serve_model.sh "$m" 8090 "$PAR" 4096 >/dev/null || { echo "FAILED $m"; continue; }
  echo "== $m (parallel $PAR)"
  nvidia-smi dmon -s u -c 30 > "runs/logs/dmon_$m.txt" &
  DM=$!
  .venv/bin/python scripts/throughput_probe.py --url http://127.0.0.1:8090 --conc "$PAR" --n 64 --max-tokens 256
  kill $DM 2>/dev/null
  echo "gpu_sm_max: $(awk 'NR>2{print $2}' "runs/logs/dmon_$m.txt" | sort -n | tail -1)"
  bash scripts/stop_model.sh "$m"
done
echo PROBE_DONE
