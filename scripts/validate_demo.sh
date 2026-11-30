#!/usr/bin/env bash
# End-to-end check of the submission demo, following the README's quick start on a CPU (GPU not used).
#   bash scripts/validate_demo.sh   -> runs/demo/*.txt|jsonl, runs/demo/SUMMARY.txt
# Uses a fresh venv with only the demo extra, as a clean laptop would.
set -uo pipefail
cd ~/llm_routing
OUT=runs/demo; mkdir -p $OUT
THREADS=${THREADS:-4}
export CUDA_VISIBLE_DEVICES=""
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $OUT/SUMMARY.txt; }
: > $OUT/SUMMARY.txt

# 1. clean install, demo extra only (README step)
if [ ! -x .venv_demo/bin/python ]; then
  ~/.local/bin/uv venv -q --python 3.11 .venv_demo
  ~/.local/bin/uv pip install -q --python .venv_demo/bin/python -e ".[demo]" > $OUT/install.txt 2>&1 \
    && log "install ok" || { log "install FAILED"; tail -20 $OUT/install.txt; exit 1; }
fi
source .venv_demo/bin/activate
python -c "import llama_cpp, fastembed; print('llama_cpp', llama_cpp.__version__)" | tee -a $OUT/SUMMARY.txt

# 2. models (README step)
python scripts/download_models.py > $OUT/download.txt 2>&1 && log "models ok: $(ls models/*.gguf | wc -l) gguf, $(du -sh models | cut -f1)" \
  || { log "download FAILED"; tail -20 $OUT/download.txt; exit 1; }

# 3. CPU speed and timing calibration (README step); writes only machine-local files
llm-router bench --threads $THREADS > $OUT/bench.txt 2>&1 && log "bench ok" || log "bench FAILED (see bench.txt)"
cp artifacts/cpu_profile.local.json $OUT/cpu_profile.this_box.json
cp artifacts/router/local_calibration.json $OUT/local_calibration.json

# 4. the sample-input file, every question answered, decision visible, basic router alongside
/usr/bin/time -v llm-router run samples/sample_inputs.txt --vs-basic --preload --threads $THREADS \
  --out $OUT/sample_transcript.jsonl > $OUT/sample_run.txt 2> $OUT/sample_time.txt \
  && log "sample file ok: $(wc -l < $OUT/sample_transcript.jsonl) answers" || log "sample file FAILED"
grep -E "Maximum resident|Elapsed" $OUT/sample_time.txt | tee -a $OUT/SUMMARY.txt

# 4b. the same file on an 8 GB budget: at most 2 models resident (load on demand)
/usr/bin/time -v llm-router run samples/sample_inputs.txt --max-resident 2 --threads $THREADS   --out $OUT/sample_transcript_lowmem.jsonl > $OUT/sample_run_lowmem.txt 2> $OUT/sample_time_lowmem.txt   && log "sample file, 2 resident ok" || log "sample file, 2 resident FAILED"
grep -E "Maximum resident|Elapsed" $OUT/sample_time_lowmem.txt | tee -a $OUT/SUMMARY.txt

# 4c. the same file in fast mode
llm-router run samples/sample_inputs.txt --mode fast --max-resident 2 --threads $THREADS   --out $OUT/sample_transcript_fast.jsonl > $OUT/sample_run_fast.txt 2>&1 && log "sample file, fast ok" || log "sample file, fast FAILED"

# 5. three unseen questions, as in the interview (one-off asks; one with every mode compared)
llm-router ask "Our API returns HTTP 429 for some clients after a deploy. List three likely causes and how to check each." \
  --threads $THREADS > $OUT/unseen_1.txt 2>&1 && log "unseen 1 ok" || log "unseen 1 FAILED"
llm-router ask "Translate to French: The meeting is moved to Thursday at 3 pm, please bring the budget draft." \
  --threads $THREADS --compare-modes --vs-basic > $OUT/unseen_2.txt 2>&1 && log "unseen 2 ok" || log "unseen 2 FAILED"
llm-router ask "A train leaves at 09:40 and arrives at 13:05. How long is the trip in minutes?" \
  --threads $THREADS --mode fast > $OUT/unseen_3.txt 2>&1 && log "unseen 3 ok" || log "unseen 3 FAILED"

# 6. interactive mode, driven through stdin
printf 'What is the boiling point of water at sea level in Fahrenheit?\n:mode accurate\nWrite a SQL query that returns the 5 customers with the highest total order value.\n:q\n' \
  | llm-router chat --threads $THREADS > $OUT/chat.txt 2>&1 && log "chat ok" || log "chat FAILED"

# 7. routing only, every mode, under both timings (relative = the evaluation's choices; absolute = this machine's speeds)
llm-router run samples/sample_inputs.txt --route-only --compare-modes > $OUT/route_only.txt 2>&1 && log "route-only ok" || log "route-only FAILED"
llm-router run samples/sample_inputs.txt --route-only --compare-modes --timing absolute > $OUT/route_only_absolute.txt 2>&1   && log "route-only absolute ok" || log "route-only absolute FAILED"

log "DEMO_VALIDATION_DONE"
