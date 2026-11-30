#!/usr/bin/env bash
# The high-consequence round end to end on the GPU box (scripts/consequence.py has the steps).
#   bash scripts/consequence_round.sh   -> artifacts/router/consequence.{pkl,json}, reports/consequence/results.md
set -uo pipefail
cd ~/llm_routing
PY=.venv/bin/python
export HF_HOME=~/llm_routing/.hf_cache
# latency = the evaluation's speed profile (the committed artifacts/cpu_profile.json, not this box's own measurement)
[ -f runs/shipped_cpu_profile.json ] || git show HEAD:artifacts/cpu_profile.json > runs/shipped_cpu_profile.json 2>/dev/null   || cp artifacts/cpu_profile.json runs/shipped_cpu_profile.json
export LLMR_CPU_PROFILE=${LLMR_CPU_PROFILE:-runs/shipped_cpu_profile.json}
# the policy step needs the router as trained BEFORE waves 2-3 (wave 1, n_train 3426): snapshot it once
mkdir -p runs/consequence/ref_router
[ -f runs/consequence/ref_router/router.pkl ] || cp artifacts/router/router.pkl artifacts/router/router.json runs/consequence/ref_router/
J=http://127.0.0.1:8099
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

while pgrep -f label_wave3.sh >/dev/null; do sleep 30; done   # wait for any labelling run to free the GPU
$PY scripts/download_models.py --ids gpt-oss-20b >/dev/null || { log "judge download failed"; exit 1; }
log "GPU free"
judge_up() { KV_BUDGET=98304 bash scripts/serve_model.sh gpt-oss-20b 8099 32 4096 || exit 1; }
judge_up
$PY scripts/consequence.py generate --url $J --workers 32 && log GENERATE_DONE
$PY scripts/consequence.py rate --url $J --workers 32 && log RATE_DONE
$PY scripts/consequence.py bench
bash scripts/stop_model.sh gpt-oss-20b
# CPU work (detector) while the arms answer the synthetic requests on the GPU
($PY scripts/consequence.py train > runs/logs/cons_train.log 2>&1 && log TRAIN_DONE) &
for MID in qwen3-0.6b qwen3-1.7b qwen3-4b qwen2.5-coder-1.5b granite-4.2-3b; do
  bash scripts/serve_model.sh "$MID" 8090 48 3584 || { log "server failed $MID"; continue; }
  $PY -m llm_router.labelling.run_generation --arm "$MID" --url http://127.0.0.1:8090 --bench data/consequence/synthetic_bench.jsonl \
      --workers 48 --out-dir runs/consequence/labels
  bash scripts/stop_model.sh "$MID"; sleep 2
done
log ANSWERS_DONE
judge_up
$PY scripts/consequence.py grade --url $J --workers 32 && log GRADE_DONE
bash scripts/stop_model.sh gpt-oss-20b
wait
$PY scripts/consequence.py policy > runs/logs/cons_policy.log 2>&1 && log POLICY_DONE
$PY scripts/consequence.py report > runs/logs/cons_report.log 2>&1 && log REPORT_DONE
log CONSEQUENCE_ROUND_DONE
