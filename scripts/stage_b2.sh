#!/usr/bin/env bash
# Answer-space work, GPU stage 2: few-shot generations on the fresh test (7 arms) and the best-of-3 local judge
# (qwen3-4b, served once for both). Inputs pushed separately: data/fewshot_fresh.jsonl, data/fewshot_fresh_ids.txt,
# reports/answer_space/fresh/best3_triples.jsonl. Models are downloaded and deleted one at a time.
set -uo pipefail
ROOT=~/llm_routing; cd $ROOT
PY=$ROOT/.venv/bin/python
export HF_HOME=$ROOT/.hf_cache
[ -x ~/llama.cpp/build/bin/llama-server ] && ! docker image inspect ghcr.io/ggml-org/llama.cpp:server-cuda >/dev/null 2>&1 && export LLMR_NATIVE=1
mkdir -p runs/labels_fewshot runs/judge_best3 runs/labels_fresh_agent runs/logs
drop() {
  local REAL; REAL=$(readlink -f models/$1.gguf)
  case "$REAL" in "$(readlink -f $ROOT)"/.hf_cache/*) rm -f "$REAL" models/$1.gguf; echo "deleted $1";; *) echo "kept $REAL";; esac
}
# RouteLLM's BERT router retrained on our labels (gap 6), while the GPU is free; separate torch venv
if [ -x .venv_bert/bin/python ] && [ -f runs/routellm/bert_data.jsonl ] && [ ! -f runs/routellm/bert_oof.npz ]; then
  .venv_bert/bin/python scripts/routellm_bert.py > runs/logs/routellm_bert.log 2>&1; tail -1 runs/logs/routellm_bert.log
fi
for MID in qwen3-4b qwen3-0.6b qwen3-1.7b qwen2.5-coder-1.5b granite-4.2-3b llama-3.2-1b phi-4-mini; do
  $PY scripts/download_models.py --ids "$MID" || { echo "skip $MID"; continue; }
  KV_BUDGET=98304 bash scripts/serve_model.sh "$MID" 8090 32 6656 || { echo "skip $MID (server)"; continue; }
  if [ -f data/fewshot_fresh.jsonl ]; then
    $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --bench data/fewshot_fresh.jsonl \
        --workers 32 --ids-file data/fewshot_fresh_ids.txt --out-dir runs/labels_fewshot
  fi
  # the fork's agent-written interview-style questions (eval framework), five main arms only
  if [ -f data/fresh_set_agent.jsonl ] && [ "$MID" != llama-3.2-1b ] && [ "$MID" != phi-4-mini ]; then
    $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --bench data/fresh_set_agent.jsonl \
        --workers 32 --out-dir runs/labels_fresh_agent
  fi
  # contamination probe (gap 8): does the model complete public questions verbatim? (all 7 arms, ~2 min)
  $PY scripts/contamination_probe.py --arm "$MID" --url http://127.0.0.1:8090
  # label noise (gap 7): 4 more samples at temperature 0.7 on 600 first-wave questions, five main arms
  case "$MID" in llama-3.2-1b|phi-4-mini) ;; *)
    $PY scripts/multi_sample.py --arm "$MID" --url http://127.0.0.1:8090 --n 600 --k 4 --workers 32 ;;
  esac
  if [ "$MID" = qwen3-4b ] && [ -f reports/answer_space/fresh/best3_triples.jsonl ]; then
    $PY scripts/judge_best3.py --triples reports/answer_space/fresh/best3_triples.jsonl --url http://127.0.0.1:8090 \
        --judge-id qwen3-4b --workers 32
    echo BEST3_DONE
  fi
  bash scripts/stop_model.sh "$MID"; sleep 3
  echo "FEWSHOT_DONE $MID $(date -u +%H:%M)"
  drop "$MID"
done
df -h ~ | tail -1
echo STAGE_B2_DONE
