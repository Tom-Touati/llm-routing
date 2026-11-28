#!/usr/bin/env bash
# Final pre-registered test (reports/prereg.md). Waits for the judge's open-ended scores, then runs
# the full campaign on the locked test split and renders the report.
cd ~/llm_routing
until grep -q JUDGE_REFERENCE_DONE runs/logs/post.log 2>/dev/null || [ -s runs/logs/rest.log ]; do sleep 20; done
export LLMR_JUDGE_ID=gpt-oss-20b OMP_NUM_THREADS=2
.venv/bin/python scripts/run_experiments.py --stage test --B 1000 --families no_routing rules_length rules_keywords \
  topic_zeroshot topic_trained topic_gold routellm_bert topic_archrouter knn cluster topic_plus mlp mf \
  > runs/logs/test_stage.log 2>&1
.venv/bin/python scripts/make_report.py reports/test >> runs/logs/test_stage.log 2>&1
echo TEST_STAGE_DONE >> runs/logs/test_stage.log
