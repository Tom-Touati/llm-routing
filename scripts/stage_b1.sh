#!/usr/bin/env bash
# Answer-space work, GPU stage 1 (after the fork's LABEL_MORE_DONE): golden answers (heavy model) and the two
# same-size arms on both waves. Shared disk: each model is downloaded into ~/llm_routing/.hf_cache and deleted
# after use. Uses the native llama.cpp build (the docker image is removed to make room for the 12 GB judge).
set -uo pipefail
ROOT=~/llm_routing; cd $ROOT
PY=$ROOT/.venv/bin/python
export HF_HOME=$ROOT/.hf_cache
mkdir -p runs/logs runs/golden runs/labels runs/labels_more
docker ps -q | xargs -r docker rm -f >/dev/null 2>&1
FREE_GB=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
if [ "$FREE_GB" -lt 16 ]; then   # the 12 GB judge needs room: switch to the native build, drop the 7 GB image
  [ -x ~/llama.cpp/build/bin/llama-server ] || { echo "only ${FREE_GB} GB free and no native llama-server"; exit 2; }
  export LLMR_NATIVE=1 BENCH_BIN=$HOME/llama.cpp/build/bin/llama-server
  docker image rm ghcr.io/ggml-org/llama.cpp:server-cuda >/dev/null 2>&1 && echo "removed docker image"
fi
df -h ~ | tail -1
drop() {  # delete a model we downloaded into .hf_cache
  local REAL; REAL=$(readlink -f models/$1.gguf)
  case "$REAL" in "$(readlink -f $ROOT)"/.hf_cache/*) rm -f "$REAL" models/$1.gguf; echo "deleted $1";; *) echo "kept $REAL";; esac
}
# 1) golden answers (MBPP, IFEval) from gpt-oss-20b, verified by the datasets' own checkers
if $PY scripts/download_models.py --ids gpt-oss-20b; then
  KV_BUDGET=65536 bash scripts/serve_model.sh gpt-oss-20b 8099 16 4096 && \
    $PY scripts/golden.py --url http://127.0.0.1:8099 --model-id gpt-oss-20b --workers 16
  bash scripts/stop_model.sh gpt-oss-20b; drop gpt-oss-20b
fi
echo GOLDEN_DONE
# 2) same-size arms on the first wave (labelled ids) and the second wave (4,000)
for MID in llama-3.2-1b phi-4-mini; do
  $PY scripts/download_models.py --ids "$MID" || { echo "skip $MID"; continue; }
  bash scripts/serve_model.sh "$MID" 8090 48 3584 || { echo "skip $MID (server)"; continue; }
  $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --workers 48 --ids-file data/main_ids.txt
  $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --bench data/benchmark_more.jsonl \
      --workers 48 --ids-file data/more_ids_4000.txt --out-dir runs/labels_more
  bash scripts/stop_model.sh "$MID"; sleep 3
  echo "ARM_DONE $MID $(date -u +%H:%M)"
  # CPU speed for the latency model, same settings as the shipped profile (3 threads, GPU hidden)
  $PY scripts/bench_cpu.py --threads 3 --ids "$MID" --merge --server-bin "${BENCH_BIN:-docker:ghcr.io/ggml-org/llama.cpp:server-cuda}"
  drop "$MID"
done
# calibration: is this box's CPU as fast as the one the shipped profile was measured on?
$PY scripts/download_models.py --ids qwen3-1.7b &&   $PY scripts/bench_cpu.py --threads 3 --merge --ids --calibrate qwen3-1.7b --server-bin "${BENCH_BIN:-docker:ghcr.io/ggml-org/llama.cpp:server-cuda}"
drop qwen3-1.7b
df -h ~ | tail -1
echo STAGE_B1_DONE
