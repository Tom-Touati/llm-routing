#!/usr/bin/env bash
# Out-of-distribution reserve (reports/prereg_ood.md): the five main arms on data/reserve/reserve_ood.jsonl into
# runs/labels_ood/. Resumable. Logs its start to data/reserve/USAGE.md is done on the workstation.
set -uo pipefail
ROOT=~/llm_routing; cd $ROOT
PY=$ROOT/.venv/bin/python
export HF_HOME=$ROOT/.hf_cache
bash scripts/detect_machine.sh >/dev/null
VRAM=$(jq .vram_mb ~/machine_profile.json)
if [ "$VRAM" -ge 22000 ]; then PAR=64; elif [ "$VRAM" -ge 14000 ]; then PAR=48; else PAR=8; fi
mkdir -p runs/labels_ood runs/logs
for MID in qwen2.5-coder-1.5b qwen3-0.6b qwen3-1.7b qwen3-4b granite-4.2-3b; do
  $PY scripts/download_models.py --ids "$MID" >/dev/null || { echo "download failed $MID"; continue; }
  bash scripts/serve_model.sh "$MID" 8090 $PAR $((3072 + 512)) || { echo "server failed $MID"; continue; }
  $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --bench data/reserve/reserve_ood.jsonl \
      --workers $PAR --out-dir runs/labels_ood
  bash scripts/stop_model.sh "$MID"; sleep 2
  echo "ARM_DONE $MID $(date -u +%H:%M)"
done
echo LABEL_OOD_DONE
