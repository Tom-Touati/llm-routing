#!/usr/bin/env bash
# Re-planned remainder of the judge stage (time budget). Takes over from judge_all.sh right after
# its judge_reference step, reusing the gpt-oss-20b server that is already up on 8099.
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
ARMS_MAIN="qwen3-0.6b qwen3-1.7b qwen3-4b qwen2.5-coder-1.5b granite-4.2-3b"
ARMS_ALL="$ARMS_MAIN qwen3-4b-think"
J=http://127.0.0.1:8099
curl -sf $J/health >/dev/null || KV_BUDGET=65536 bash scripts/serve_model.sh gpt-oss-20b 8099 16 6144
$PY -m llm_router.judge --judge-id gpt-oss-20b --url $J --prompts-filter validation --n-per-usecase 25 --arms qwen3-0.6b qwen3-1.7b qwen3-4b --workers 16
$PY -m llm_router.judge --judge-id gpt-oss-20b --url $J --prompts-filter depth_subset --n-per-usecase 15 --arms $ARMS_ALL --workers 16
bash scripts/stop_model.sh gpt-oss-20b; docker rm -f llmr_gpt_oss_20b >/dev/null 2>&1
echo JUDGE_A_MAIN_DONE

# Question cards + requirement breakdown for every labelled question, written by Qwen3-4B (no thinking).
KV_BUDGET=65536 bash scripts/serve_model.sh qwen3-4b 8090 48 4096 && \
  $PY -m llm_router.facets decompose --url http://127.0.0.1:8090 --judge-id qwen3-4b --workers 48 --max-tokens 700
bash scripts/stop_model.sh qwen3-4b
echo DECOMPOSE_DONE

KV_BUDGET=65536 bash scripts/serve_model.sh gpt-oss-20b 8099 16 6144 && \
  $PY -m llm_router.facets grade --url $J --judge-id gpt-oss-20b --n-per-usecase 25 --arms $ARMS_MAIN --workers 16
bash scripts/stop_model.sh gpt-oss-20b
echo FACET_GRADE_DONE

KV_BUDGET=49152 bash scripts/serve_model.sh phi-4 8099 16 6144 && {
  $PY -m llm_router.judge --judge-id phi-4 --url $J --prompts-filter judge_reference --n-per-usecase 30 --arms qwen3-0.6b qwen3-4b --workers 16
  $PY -m llm_router.judge --judge-id phi-4 --url $J --prompts-filter validation --n-per-usecase 10 --arms qwen3-0.6b qwen3-1.7b qwen3-4b --workers 16
}
bash scripts/stop_model.sh phi-4
echo JUDGE_ALL_DONE
