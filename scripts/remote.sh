#!/usr/bin/env bash
# Workstation-side helpers (Git Bash). Host/key overridable via env.
#   scripts/remote.sh push            copy code + configs to the box (no data, no venv)
#   scripts/remote.sh pull            copy raw outputs back (labels, judge, facets, external router outputs, logs)
#   scripts/remote.sh sh '<command>'  run a command in ~/llm_routing
set -euo pipefail
HOST=${LLMR_HOST:-ubuntu@13.221.56.173}
KEY=${LLMR_KEY:-$HOME/.ssh/tom_aws.pem}
SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "${1:-}" in
  push)
    tar -C "$ROOT" -czf - --exclude=.venv --exclude=.git --exclude=models --exclude=runs \
        --exclude='*.pyc' --exclude=__pycache__ src scripts configs tests pyproject.toml README.md samples docs \
        data/benchmark.jsonl $( [ -f "$ROOT/data/benchmark_more.jsonl" ] && echo data/benchmark_more.jsonl data/more_split.json $(cd "$ROOT" && ls data/more_ids_*.txt 2>/dev/null) reports/prereg_fresh.md ) $( [ -f "$ROOT/data/wave3_ids.txt" ] && echo data/wave3_ids.txt ) $( [ -f "$ROOT/data/fresh_set_agent.jsonl" ] && echo data/fresh_set_agent.jsonl ) data/pilot_ids.txt data/think_subset.txt data/main_ids.txt reports/prereg.md reports/prereg_exploratory_hidden.md $( [ -f "$ROOT/data/fresh_set.jsonl" ] && echo data/fresh_set.jsonl ) 2>/dev/null \
      | $SSH "$HOST" 'mkdir -p ~/llm_routing && tar -xzf - -C ~/llm_routing && sed -i "s/$//" ~/llm_routing/scripts/*.sh && chmod +x ~/llm_routing/scripts/*.sh'
    echo pushed ;;
  pull)
    $SSH "$HOST" 'cd ~/llm_routing && tar -czf - --ignore-failed-read runs/labels runs/labels_more runs/judge runs/facets data/external runs/logs/*.txt runs/logs/*.log 2>/dev/null' \
      | tar -xzf - -C "$ROOT" && echo pulled ;;
  sh)
    shift; $SSH "$HOST" "cd ~/llm_routing 2>/dev/null || true; $*" ;;
  *) echo "usage: $0 push|pull|sh <cmd>"; exit 1 ;;
esac
