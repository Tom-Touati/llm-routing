#!/usr/bin/env bash
# Third labelling wave (reports/prereg_scale.md): the five main arms on data/benchmark_more.jsonl rows 4,000+,
# in chunks of 2,000 (every arm completes a chunk before the next starts), into runs/labels_wave3/. Resumable.
# Models are downloaded into ~/llm_routing/.hf_cache and kept between chunks unless the disk is tight.
set -uo pipefail
ROOT=~/llm_routing; cd $ROOT
PY=$ROOT/.venv/bin/python
export HF_HOME=$ROOT/.hf_cache
bash scripts/detect_machine.sh >/dev/null
VRAM=$(jq .vram_mb ~/machine_profile.json)
if   [ "$VRAM" -ge 40000 ]; then PAR=96
elif [ "$VRAM" -ge 22000 ]; then PAR=64
elif [ "$VRAM" -ge 14000 ]; then PAR=48
else PAR=8; fi
mkdir -p runs/labels_wave3 runs/logs data/wave3_chunks
TOTAL=$(wc -l < data/wave3_ids.txt)
CH=2000
for START in $(seq 0 $CH $((TOTAL - 1))); do
  C=data/wave3_chunks/chunk_$START.txt
  tail -n +$((START + 1)) data/wave3_ids.txt | head -n $CH > $C
  for MID in qwen2.5-coder-1.5b qwen3-0.6b qwen3-1.7b qwen3-4b granite-4.2-3b; do
    $PY scripts/download_models.py --ids "$MID" >/dev/null || { echo "download failed $MID"; continue; }
    bash scripts/serve_model.sh "$MID" 8090 $PAR $((3072 + 512)) || { echo "server failed $MID"; continue; }
    $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --bench data/benchmark_more.jsonl \
        --workers $PAR --ids-file $C --out-dir runs/labels_wave3
    bash scripts/stop_model.sh "$MID"; sleep 2
  done
  echo "CHUNK_DONE $START $(date -u +%H:%M) $(wc -l runs/labels_wave3/*.jsonl | tail -1)"
  FREE=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$FREE" -lt 10 ] && echo "low disk: ${FREE}G"
done
echo LABEL_WAVE3_DONE
