#!/usr/bin/env bash
# Judge pipeline (run in tmux after labelling): frees the GPU, then
#   judge A (gpt-oss-20b): open-ended prompts (all arms), validation vs auto-graders, depth subset
#   judge B (phi-4, different family): a capped subset of the same, for inter-judge agreement
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
docker ps -q | xargs -r docker rm -f >/dev/null; rm -f runs/logs/server_*.pid
ARMS_MAIN="qwen3-0.6b qwen3-1.7b qwen3-4b qwen2.5-coder-1.5b granite-4.2-3b"
ARMS_ALL="$ARMS_MAIN qwen3-4b-think"

# Short GPU step for the representation work-stream (~3-5 min, GPU otherwise empty here).
bash scripts/embed_hidden.sh || echo "embed_hidden failed (non-fatal)"

KV_BUDGET=65536 bash scripts/serve_model.sh gpt-oss-20b 8099 16 6144 || exit 1
# Priority order: (1) scores the main comparison needs, (2) requirement breakdown (router
# feature + diagnostics), (3) judge validation, (4) requirement-level grading, (5) depth.
$PY -m llm_router.judge --judge-id gpt-oss-20b --url http://127.0.0.1:8099 --prompts-filter judge_reference --n-per-usecase 0 --arms $ARMS_ALL --workers 16
echo JUDGE_REFERENCE_DONE
$PY -m llm_router.facets decompose --url http://127.0.0.1:8099 --workers 16
echo DECOMPOSE_DONE
$PY -m llm_router.judge --judge-id gpt-oss-20b --url http://127.0.0.1:8099 --prompts-filter validation --n-per-usecase 25 --arms qwen3-0.6b qwen3-1.7b qwen3-4b --workers 16
$PY -m llm_router.facets grade --url http://127.0.0.1:8099 --n-per-usecase 50 --arms $ARMS_MAIN --workers 16
echo FACET_GRADE_DONE
$PY -m llm_router.judge --judge-id gpt-oss-20b --url http://127.0.0.1:8099 --prompts-filter depth_subset --n-per-usecase 30 --arms $ARMS_ALL --workers 16
bash scripts/stop_model.sh gpt-oss-20b
echo JUDGE_A_DONE

KV_BUDGET=49152 bash scripts/serve_model.sh phi-4 8099 16 6144 || exit 1
$PY -m llm_router.judge --judge-id phi-4 --url http://127.0.0.1:8099 --prompts-filter judge_reference --n-per-usecase 60 --arms qwen3-0.6b qwen3-4b --workers 16
$PY -m llm_router.judge --judge-id phi-4 --url http://127.0.0.1:8099 --prompts-filter validation --n-per-usecase 25 --arms qwen3-0.6b qwen3-1.7b qwen3-4b --workers 16
bash scripts/stop_model.sh phi-4
echo JUDGE_ALL_DONE
