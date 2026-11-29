#!/usr/bin/env bash
# Second labelling wave (reports/prereg_fresh.md): the five main arms on data/benchmark_more.jsonl,
# restricted to data/more_ids_<N>.txt, written to runs/labels_more/ (first-wave labels untouched).
# Resumable. Run inside tmux:  bash scripts/label_more.sh 4000
set -uo pipefail
ROOT=~/llm_routing
cd $ROOT
N=${1:-4000}
IDS=data/more_ids_$N.txt
[ -f "$IDS" ] || head -n "$N" data/more_ids_4000.txt > "$IDS"   # balanced prefix (prereg_fresh amendment 2)
[ "$(wc -l < "$IDS")" -eq "$N" ] || { echo "bad $IDS"; exit 2; }
bash scripts/detect_machine.sh >/dev/null
VRAM=$(jq .vram_mb ~/machine_profile.json)
if   [ "$VRAM" -ge 22000 ]; then PAR=64
elif [ "$VRAM" -ge 14000 ]; then PAR=48
else PAR=8; fi
PY=$ROOT/.venv/bin/python
mkdir -p runs/labels_more runs/logs
PORT=8090
# fastest models first so a partial wave still has complete rows for most prompts
for MID in qwen2.5-coder-1.5b qwen3-0.6b qwen3-1.7b qwen3-4b granite-4.2-3b; do
  bash scripts/serve_model.sh "$MID" $PORT $PAR $((3072 + 512)) || { echo "skip $MID (server failed)"; continue; }
  $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:$PORT --bench data/benchmark_more.jsonl \
      --workers $PAR --ids-file "$IDS" --out-dir runs/labels_more
  bash scripts/stop_model.sh "$MID"; sleep 3
  echo "ARM_DONE $MID $(date -u +%H:%M) $(wc -l < runs/labels_more/$MID.jsonl)"
done
echo LABEL_MORE_DONE
