#!/usr/bin/env bash
# Wait for judge_all.sh to finish its judge_reference step, stop the old chain (keeping the
# gpt-oss server up), and continue with judge_rest.sh.
cd ~/llm_routing
until grep -q JUDGE_REFERENCE_DONE runs/logs/post.log; do sleep 15; done
tmux kill-session -t post 2>/dev/null
sleep 2
bash scripts/judge_rest.sh > runs/logs/rest.log 2>&1
