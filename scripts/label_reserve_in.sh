#!/usr/bin/env bash
# In-distribution reserve sample (reports/prereg_reserve_in.md): the five main arms on the 2,000 committed ids of
# data/reserve/reserve_in.jsonl into runs/labels_reserve_in/. Resumable. Sized for half a T4 (16 slots, <= 8 GB).
set -uo pipefail
ROOT=~/llm_routing; cd $ROOT
PY=$ROOT/.venv/bin/python
export HF_HOME=$ROOT/.hf_cache
PAR=${PAR:-16}
mkdir -p runs/labels_reserve_in runs/logs
for MID in qwen3-0.6b qwen2.5-coder-1.5b qwen3-1.7b granite-4.2-3b qwen3-4b; do
  bash scripts/serve_model.sh "$MID" 8090 $PAR $((3072 + 512)) || { echo "server failed $MID"; continue; }
  taskset -c 2,3 $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 \
      --bench data/reserve/reserve_in.jsonl --ids-file data/reserve/reserve_in_sample_ids.txt \
      --workers $PAR --out-dir runs/labels_reserve_in
  bash scripts/stop_model.sh "$MID"; sleep 2
  echo "ARM_DONE $MID $(date -u +%H:%M)"
done
echo LABEL_RESERVE_DONE
